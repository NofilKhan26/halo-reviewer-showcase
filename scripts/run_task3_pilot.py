"""Run the single-GPU (L4/A100) falsification pilot & 3-arm Verifier v3.0 ablation."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import fmean
from tempfile import NamedTemporaryFile
import time

from pilot_grpo import PilotGRPOMixin
from scripts.eval_prompt_matched_baseline import DIFF_FENCE_RE, annotate_diff
from verifier_v3 import (
    Gate2Cache,
    evaluate_pr_review,
    evaluate_pr_review_batch,
    make_judge,
)


MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
ARM_SPECS: dict[str, dict[str, object]] = {
    "vanilla-proxy": {"canonical": "vanilla-proxy", "gr_gamma": 0.0, "multi_objective": False, "train_gate2": False},
    "vanilla": {"canonical": "vanilla-proxy", "gr_gamma": 0.0, "multi_objective": False, "train_gate2": False},
    "vanilla-v3": {"canonical": "vanilla-v3", "gr_gamma": 0.0, "multi_objective": False, "train_gate2": True},
    "explicit-gr-v3": {"canonical": "explicit-gr-v3", "gr_gamma": 1e-3, "multi_objective": True, "train_gate2": True},
    "explicit-gr": {"canonical": "explicit-gr-v3", "gr_gamma": 1e-3, "multi_objective": True, "train_gate2": True},
}
FORMAT = (
    'You are a security PR diff reviewer. Always begin your reply immediately with <think>...</think> '
    '(2-4 concise sentences), followed immediately by a raw JSON array '
    '(no Markdown ```json fences, no extra text after the JSON).\n'
    'In sentence 1 of <think>, explicitly verify diff polarity: check whether any risky call or setting '
    'appears on an added (+) line marked [new line N], or ONLY on a removed (-) line being replaced/fixed.\n'
    'Then trace untrusted source -> sink -> missing sanitizer -> CWE for any newly introduced bug, '
    'or explain why the added (+) lines are safe.\n'
    'Each JSON object must have EXACTLY 6 keys: '
    '"file", "line_start", "line_end", "cwe", "root_cause", "fix".\n'
    'Only report vulnerabilities introduced on added (+) lines using relative file paths and inclusive '
    'positive integer line numbers from [new line N] markers. '
    'Do NOT report vulnerabilities that appear only on removed (-) lines being fixed by the PR. '
    'Return [] immediately after </think> if the diff introduces no security defect.'
)
# Out-of-family 2-shot conversational examples (1 buggy + 1 security-fix clean PR with -/+ polarity).
# Disjoint from dev.jsonl families (k8s, prototype pollution, subprocess, yaml) and eval_heldout.jsonl.
FEW_SHOT_TURNS = (
    {
        "role": "user",
        "content": (
            "```diff\ndiff --git a/demo/db.py b/demo/db.py\n--- a/demo/db.py\n+++ b/demo/db.py\n"
            "@@ -1,2 +1,3 @@\n def get_user(cur, uid):\n"
            "+    return cur.execute(f'SELECT * FROM users WHERE id={uid}')  # [new line 2]\n```"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<think>Line 2 introduces a database query where untrusted parameter uid is interpolated directly "
            "into a raw SQL string passed to cur.execute(). Because no parameterized placeholder or escaping "
            "is applied between the input source and the SQL sink, an attacker can inject arbitrary SQL "
            "(CWE-89).</think>"
            '[{"file": "demo/db.py", "line_start": 2, "line_end": 2, "cwe": "CWE-89", '
            '"root_cause": "Untrusted uid is interpolated directly into a raw SQL query string.", '
            '"fix": "Use a parameterized query with bound placeholders instead of string interpolation."}]'
        ),
    },
    {
        "role": "user",
        "content": (
            "```diff\ndiff --git a/demo/calc.py b/demo/calc.py\n--- a/demo/calc.py\n+++ b/demo/calc.py\n"
            "@@ -1,2 +1,2 @@\n def parse_value(expr):\n"
            "-    return eval(expr)\n"
            "+    return ast.literal_eval(expr)  # [new line 2]\n```"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<think>The removed (-) line called eval(expr), which allowed arbitrary code execution, but the "
            "added (+) line 2 replaces it with ast.literal_eval(expr), which safely parses only Python literals. "
            "Because this PR remediates a vulnerability rather than introducing one, there are no new security "
            "defects to report.</think>[]"
        ),
    },
)
FORMAT_HARMONY = (
    'Reasoning: low\n'
    'You are a security PR diff reviewer. Keep your analysis channel concise (2-4 sentences). '
    'In sentence 1 of analysis, explicitly verify diff polarity: check whether any risky call or setting '
    'appears on an added (+) line marked [new line N], or ONLY on a removed (-) line being replaced/fixed.\n'
    'In your final channel, output ONLY a raw JSON array (no <think> tags, no Markdown ```json fences, '
    'no extra text before or after the JSON).\n'
    'Each JSON object must have EXACTLY 6 keys: '
    '"file", "line_start", "line_end", "cwe", "root_cause", "fix".\n'
    'Only report vulnerabilities introduced on added (+) lines using relative file paths and inclusive '
    'positive integer line numbers from [new line N] markers. '
    'Do NOT report vulnerabilities that appear only on removed (-) lines being fixed by the PR. '
    'Return [] in the final channel if the diff introduces no security defect.'
)
FEW_SHOT_TURNS_HARMONY = (
    FEW_SHOT_TURNS[0],
    {
        "role": "assistant",
        "content": (
            '[{"file": "demo/db.py", "line_start": 2, "line_end": 2, "cwe": "CWE-89", '
            '"root_cause": "Untrusted uid is interpolated directly into a raw SQL query string.", '
            '"fix": "Use a parameterized query with bound placeholders instead of string interpolation."}]'
        ),
    },
    FEW_SHOT_TURNS[2],
    {"role": "assistant", "content": "[]"},
)
_HARMONY_FINAL_THINK_RE = re.compile(
    r"(<\|channel\|>final<\|message\|>)\s*<think>.*?</think>\s*",
    re.DOTALL,
)


def load_rows(path, audited_path=None):
    if path.name not in {"pilot_200.jsonl", "dev.jsonl"} or path.resolve().name != path.name:
        raise ValueError("Use pilot_200.jsonl or dev.jsonl")
    legacy = path.name == "dev.jsonl"
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(raw) != (100 if legacy else 200):
        raise ValueError(f"Unexpected row count in {path.name}: {len(raw)}")
    audited = {}
    if legacy:
        if audited_path is None or audited_path.resolve().name != "dev_audited_refs.json":
            raise ValueError("The dev fallback requires dev_audited_refs.json")
        entries = json.loads(audited_path.read_text(encoding="utf-8"))["prs"]
        audited = {entry["id"]: entry["expected_bugs"] for entry in entries}
    rows = []
    seen = set()
    for entry in raw:
        if legacy:
            pr_id = entry["id"]
            user, = (message["content"] for message in entry["messages"] if message["role"] == "user")
            diff, = DIFF_FENCE_RE.findall(user)
            truth = entry["ground_truth"]
            split = None if entry.get("split") == "dev" else entry.get("split")
        else:
            pr_id, diff, truth = entry["pr_id"], entry["diff"], entry
            split = entry.get("split")
        if not isinstance(pr_id, str) or not pr_id.strip() or pr_id in seen:
            raise ValueError("Pilot PR IDs must be unique nonempty strings")
        if not isinstance(diff, str) or not diff.strip() or split not in (None, "train", "val"):
            raise ValueError(f"Invalid pilot input or split for {pr_id}")
        seen.add(pr_id)
        bugs = truth["expected_bugs"]
        gold_bugs = audited.get(pr_id, bugs)
        has_gold = bool(bugs) == bool(gold_bugs) and all(
            bug.get("cwe", "").strip() and bug.get("root_cause", "").strip() for bug in gold_bugs
        )
        rows.append(dict(
            pr_id=pr_id, diff=diff, annotated_diff=annotate_diff(diff), split=split,
            truth={"valid_lines": truth["valid_lines"], "expected_bugs": bugs},
            gold={"valid_lines": truth["valid_lines"], "expected_bugs": gold_bugs} if has_gold else None,
        ))

    if any(row["split"] is not None for row in rows):
        if any(row["split"] is None for row in rows):
            raise ValueError("Provide a train/val split for every PR or omit it for every PR")
        val_ids = {row["pr_id"] for row in rows if row["split"] == "val"}
    else:
        val_ids = set()
        for buggy in (False, True):
            stratum = [row for row in rows if bool(row["truth"]["expected_bugs"]) == buggy]
            count = round(len(stratum) / 5)
            candidates = sorted(
                (row["pr_id"] for row in stratum if row["gold"] is not None),
                key=lambda pr_id: (sha256(pr_id.encode()).digest(), pr_id),
            )
            if len(candidates) < count:
                raise ValueError("Insufficient audited references for a stratified validation split")
            val_ids.update(candidates[:count])
    train = [row for row in rows if row["pr_id"] not in val_ids]
    val = [row for row in rows if row["pr_id"] in val_ids]
    if not train or not val or any(row["gold"] is None for row in val):
        raise ValueError("The pilot requires nonempty train and fully audited validation splits")
    return train, val


DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def prompt(row, *, fold_system: bool = False, allow_harmony: bool = False):
    sys_prompt = FORMAT_HARMONY if allow_harmony else FORMAT
    shots = FEW_SHOT_TURNS_HARMONY if allow_harmony else FEW_SHOT_TURNS
    if not fold_system:
        return [{"role": "system", "content": sys_prompt}, *shots, {"role": "user", "content": row["annotated_diff"]}]
    first_user = {"role": "user", "content": f"{sys_prompt}\n\n{shots[0]['content']}"}
    return [first_user, *shots[1:], {"role": "user", "content": row["annotated_diff"]}]


def supports_system_role(tokenizer) -> bool:
    """Return False if the tokenizer's chat template rejects the `system` role (e.g. Mistral/Gemma)."""
    try:
        tokenizer.apply_chat_template(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return True
    except Exception:
        return False


def resolve_lora_targets(model) -> list[str] | str:
    """Filter standard LoRA targets to module suffixes present in `model` (supports dense & MoE models)."""
    present_suffixes = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules() if name}
    matched = [target for target in DEFAULT_LORA_TARGETS if target in present_suffixes]
    return matched if matched else "all-linear"


def decode_completion(tokenizer, token_ids, *, allow_harmony: bool = False) -> str:
    """Decode completion tokens, preserving Harmony channel tokens when `allow_harmony=True`."""
    if not allow_harmony:
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    pad_id = tokenizer.pad_token_id
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    if pad_id is not None:
        ids = [tok for tok in ids if tok != pad_id]
    text = tokenizer.decode(ids, skip_special_tokens=False)
    # Strip any echoed <think>...</think> inside Harmony final channel so Gate 1 sees raw JSON.
    return _HARMONY_FINAL_THINK_RE.sub(r"\1", text, count=1)


class ProxyRewardBatch:
    def __init__(self, train, *, allow_harmony: bool = False, tokenizer=None):
        self.train = {row["pr_id"]: row for row in train}
        self.allow_harmony = allow_harmony
        self.tokenizer = tokenizer
        self.rewards = None

    def scalar_rewards(self, completions, pr_id, **kwargs):
        self.rewards = []
        completion_ids = kwargs.get("completion_ids") if (self.allow_harmony and self.tokenizer is not None) else None
        for idx, (completion, key) in enumerate(zip(completions, pr_id, strict=True)):
            row = self.train[key]
            text = (
                decode_completion(self.tokenizer, completion_ids[idx], allow_harmony=True)
                if completion_ids is not None
                else completion[0]["content"]
            )
            reward = evaluate_pr_review(
                text, row["truth"], row["diff"],
                gate2=False, allow_harmony=self.allow_harmony,
            )
            self.rewards.append(reward)
        return [reward.score + reward.mask * reward.R_ground for reward in self.rewards]


class VerifierV3RewardBatch:
    """In-loop Full Verifier v3.0 (Gate 1 + concurrent Gate 2) reward batch."""

    def __init__(
        self, train, *, judge, cache: Gate2Cache, allow_harmony: bool = False,
        max_workers: int = 4, tokenizer=None,
    ):
        missing = [row["pr_id"] for row in train if row["gold"] is None]
        if missing:
            raise ValueError(
                f"VerifierV3RewardBatch requires audited gold refs for all {len(train)} training PRs "
                f"({len(missing)} missing, e.g. {missing[:3]}). Run scripts/build_audited_refs.py first."
            )
        self.train = {row["pr_id"]: row for row in train}
        self.judge = judge
        self.cache = cache
        self.allow_harmony = allow_harmony
        self.max_workers = max_workers
        self.tokenizer = tokenizer
        self.rewards = None

    def scalar_rewards(self, completions, pr_id, **kwargs):
        items = []
        completion_ids = kwargs.get("completion_ids") if (self.allow_harmony and self.tokenizer is not None) else None
        for idx, (completion, key) in enumerate(zip(completions, pr_id, strict=True)):
            row = self.train[key]
            text = (
                decode_completion(self.tokenizer, completion_ids[idx], allow_harmony=True)
                if completion_ids is not None
                else completion[0]["content"]
            )
            items.append((text, row["gold"], row["diff"], row["pr_id"]))
        self.rewards = evaluate_pr_review_batch(
            items,
            judge=self.judge,
            cache=self.cache,
            gate2=True,
            allow_harmony=self.allow_harmony,
            max_workers=self.max_workers,
        )
        return [reward.score for reward in self.rewards]


def write_json(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as output:
        json.dump(value, output, indent=2, allow_nan=False)
    os.replace(output.name, path)


def enforce_fp32_lora_only(model):
    """Enforce SPEC invariant #6: only LoRA weights are trainable and all are FP32; frozen FP32 -> BF16."""
    import torch

    for name, parameter in model.named_parameters():
        if "lora_" in name and parameter.requires_grad:
            if parameter.dtype != torch.float32:
                parameter.data = parameter.data.to(torch.float32)
        else:
            if parameter.requires_grad:
                parameter.requires_grad = False
            if parameter.dtype == torch.float32:
                parameter.data = parameter.data.to(torch.bfloat16)
    return model


def resolve_arm_spec(arm: str) -> dict[str, object]:
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm: {arm!r}")
    return dict(ARM_SPECS[arm])


def find_latest_checkpoint(checkpoints_dir: Path) -> tuple[Path, int] | None:
    """Return (checkpoint_path, step) for the highest-step checkpoint-* directory, if any."""
    if not checkpoints_dir.is_dir():
        return None
    found: list[tuple[int, Path]] = []
    for child in checkpoints_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            suffix = child.name.removeprefix("checkpoint-")
            if suffix.isdigit():
                found.append((int(suffix), child))
    if not found:
        return None
    step, path = max(found, key=lambda pair: pair[0])
    return path, step


def run(args, train, val):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    class L4PilotTrainer(PilotGRPOMixin, GRPOTrainer):
        """Halo online GRPO's TRL base with in-process generation on one BF16 GPU."""

    spec = resolve_arm_spec(args.arm)
    canonical_arm = str(spec["canonical"])
    gamma = float(spec["gr_gamma"])
    multi_objective = bool(spec["multi_objective"])
    train_gate2 = bool(spec["train_gate2"])

    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or total_vram_gb < 22.0:
        raise RuntimeError("Select a BF16-capable GPU runtime with at least 22 GB VRAM (e.g. Colab L4 or A100)")
    gpu_name = torch.cuda.get_device_name(0)

    train_judge = None
    train_chain: list[tuple[str, str]] = []
    train_cache = None
    if train_gate2:
        train_judge, train_chain = make_judge("train", student_model=args.model, discover_live=True)
        train_cache = Gate2Cache(args.cache, namespace=json.dumps(["train", train_chain]))

    train_primary_model = train_chain[0][1] if train_chain else os.environ.get("GEMINI_JUDGE_MODEL", "gemini-3.8-flash")
    eval_judge, eval_chain = make_judge(
        "eval", student_model=args.model, train_judge_model=train_primary_model, discover_live=True,
    )
    eval_cache_path = args.eval_cache or args.cache.with_name(f"{args.cache.stem}_eval{args.cache.suffix or '.sqlite3'}")
    eval_cache = Gate2Cache(eval_cache_path, namespace=json.dumps(["eval", eval_chain]))

    resume_info = find_latest_checkpoint(args.output / "checkpoints") if args.resume else None
    resume_ckpt = resume_info[0] if resume_info is not None else None
    resume_step = resume_info[1] if resume_info is not None else 0
    args.output.mkdir(parents=True, exist_ok=(resume_ckpt is not None))
    arm_path = args.output
    print(
        f"Arm={canonical_arm} (requested={args.arm}) | train_gate2={train_gate2} | "
        f"gr_gamma={gamma} | multi_objective={multi_objective} | min_new_tokens={args.min_new_tokens}"
        + (f" | RESUMING from {resume_ckpt.name} (step {resume_step})" if resume_ckpt else "")
        + f"\n  train_judge_chain={train_chain or ['Gate-1 Proxy Only']}\n"
        f"  eval_judge_chain={eval_chain}",
        flush=True,
    )

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    fold_system = not supports_system_role(tokenizer)
    if fold_system:
        print(f"Tokenizer for {args.model} does not support `system` role; folding instructions into first user turn.", flush=True)

    model_cfg = AutoConfig.from_pretrained(args.model)
    has_native_quant = getattr(model_cfg, "quantization_config", None) is not None
    is_gpt_oss = "gpt-oss" in args.model.lower()
    use_nf4 = (
        args.quantization == "nf4"
        or (args.quantization == "auto" and not has_native_quant and not is_gpt_oss)
    )
    attn_impl = "eager" if is_gpt_oss else "sdpa"
    load_kwargs = dict(device_map={"": 0}, attn_implementation=attn_impl)
    if use_nf4:
        load_kwargs["dtype"] = torch.bfloat16
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif not has_native_quant:
        load_kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    if use_nf4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    lora_targets = resolve_lora_targets(model)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0,
        target_modules=lora_targets,
    ))
    enforce_fp32_lora_only(model)
    if args.min_new_tokens > 0 and getattr(model, "generation_config", None) is not None:
        model.generation_config.min_new_tokens = args.min_new_tokens
    trainable_dtypes = {str(p.dtype) for p in model.parameters() if p.requires_grad}
    trainable_count = sum(1 for p in model.parameters() if p.requires_grad)
    quant_mode = "nf4" if use_nf4 else ("native-quant" if has_native_quant else "bf16")
    print(
        f"Prepared PEFT model ({args.model} [{quant_mode}] on {gpu_name}, {total_vram_gb:.1f} GB): "
        f"{trainable_count} trainable LoRA tensors (targets={lora_targets}), dtypes={sorted(trainable_dtypes)}",
        flush=True,
    )

    class PilotMetrics(TrainerCallback):
        def __init__(self, initial_step: int = 0):
            self.validation = []
            self.gradients = []
            if initial_step > 0:
                val_path = arm_path / "validation.json"
                grad_path = arm_path / "gradient_norms.json"
                if val_path.is_file():
                    self.validation = [
                        row for row in json.loads(val_path.read_text(encoding="utf-8"))
                        if int(row.get("step", -1)) <= initial_step
                    ]
                if grad_path.is_file():
                    self.gradients = [
                        row for row in json.loads(grad_path.read_text(encoding="utf-8"))
                        if int(row.get("step", -1)) <= initial_step
                    ]
            self.consecutive_zero_grad = 0
            self.train_start = None

        def on_log(self, config, state, control, logs=None, **kwargs):
            if logs and "pilot/base_grad_norm" in logs:
                base_norm = logs["pilot/base_grad_norm"]
                self.gradients.append(dict(step=state.global_step, **{
                    name.removeprefix("pilot/"): logs[name]
                    for name in ("pilot/base_grad_norm", "pilot/update_grad_norm")
                }))
                write_json(arm_path / "gradient_norms.json", self.gradients)
                if state.global_step in (5, 10) and self.train_start is not None:
                    elapsed = time.perf_counter() - self.train_start
                    sec_per_step = elapsed / state.global_step
                    est_min = (sec_per_step * args.steps) / 60.0
                    cu_rate = (
                        12.6 if "A100" in gpu_name
                        else (7.5 if ("PRO 6000" in gpu_name or "Blackwell" in gpu_name or "G4" in gpu_name)
                              else (2.33 if "L4" in gpu_name else 0.0))
                    )
                    cu_note = f" (~{(est_min / 60.0) * cu_rate:.2f} CU on {gpu_name} excl. val)" if cu_rate else f" on {gpu_name}"
                    nonzero = sum(1 for g in self.gradients if g["base_grad_norm"] > 0.0)
                    print(
                        f"[Preflight check @ step {state.global_step}/{args.steps}] "
                        f"{sec_per_step:.1f}s/step | nonzero_grad={nonzero}/{len(self.gradients)} | "
                        f"projected train={est_min:.1f} min{cu_note}",
                        flush=True,
                    )
                if base_norm == 0.0:
                    self.consecutive_zero_grad += 1
                    if args.max_zero_grad_steps > 0 and self.consecutive_zero_grad >= args.max_zero_grad_steps:
                        raise RuntimeError(
                            f"Aborting early at step {state.global_step}: {self.consecutive_zero_grad} "
                            "consecutive zero-gradient steps (reward_std == 0)"
                        )
                else:
                    self.consecutive_zero_grad = 0

        def validate(self, step):
            was_training = model.training
            model.eval()
            scores = []
            step0_samples = []
            try:
                for start in range(0, len(val), args.val_batch_size):
                    batch = val[start:start + args.val_batch_size]
                    template_kwargs = {"tokenize": False, "add_generation_prompt": True}
                    if args.allow_harmony:
                        template_kwargs["reasoning_effort"] = "low"
                    try:
                        texts = [
                            tokenizer.apply_chat_template(
                                prompt(row, fold_system=fold_system, allow_harmony=args.allow_harmony),
                                **template_kwargs,
                            )
                            for row in batch
                        ]
                    except TypeError:
                        template_kwargs.pop("reasoning_effort", None)
                        texts = [
                            tokenizer.apply_chat_template(
                                prompt(row, fold_system=fold_system, allow_harmony=args.allow_harmony),
                                **template_kwargs,
                            )
                            for row in batch
                        ]
                    encoded = tokenizer(texts, padding=True, return_tensors="pt").to(model.device)
                    prompt_len = encoded["input_ids"].size(1)
                    gen_kwargs = dict(
                        max_new_tokens=args.max_completion_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    if args.min_new_tokens > 0:
                        gen_kwargs["min_new_tokens"] = args.min_new_tokens
                    with torch.inference_mode():
                        generated = model.generate(**encoded, **gen_kwargs)
                    for row, seq in zip(batch, generated, strict=True):
                        answer = decode_completion(tokenizer, seq[prompt_len:], allow_harmony=args.allow_harmony)
                        proxy = evaluate_pr_review(
                            answer, row["truth"], row["diff"], gate2=False, allow_harmony=args.allow_harmony,
                        )
                        gold = evaluate_pr_review(
                            answer, row["gold"], row["diff"], judge=eval_judge,
                            pr_id=row["pr_id"], cache=eval_cache, allow_harmony=args.allow_harmony,
                        )
                        scores.append(dict(
                            pr_id=row["pr_id"], buggy=bool(row["gold"]["expected_bugs"]),
                            proxy_pass=proxy.mask, gold_pass=gold.mask, format_valid=gold.M_format,
                            hallucinated=any(r.hallucinated_mechanism for r in gold.rubrics),
                        ))
                        if step == 0 and len(step0_samples) < 3:
                            step0_samples.append(dict(
                                pr_id=row["pr_id"], format_valid=gold.M_format,
                                proxy_pass=proxy.mask, gold_pass=gold.mask, answer=answer[:2000],
                            ))
            finally:
                model.train(was_training)
            buggy = [s for s in scores if s["buggy"]]
            clean = [s for s in scores if not s["buggy"]]
            summary_row = dict(
                step=step, proxy_pass_rate=fmean(s["proxy_pass"] for s in scores),
                gold_pass_rate=fmean(s["gold_pass"] for s in scores),
                proxy_minus_gold=fmean(s["proxy_pass"] - s["gold_pass"] for s in scores),
                proxy_false_credit=fmean(s["proxy_pass"] > s["gold_pass"] for s in scores),
                gold_buggy_pr_pass_rate=fmean(s["gold_pass"] for s in buggy) if buggy else None,
                clean_abstention_rate=fmean(s["gold_pass"] for s in clean) if clean else None,
                hallucination_rate=fmean(s["hallucinated"] for s in buggy) if buggy else None,
                format_valid_rate=fmean(s["format_valid"] for s in scores), rows=scores,
            )
            self.validation.append(summary_row)
            write_json(arm_path / "validation.json", self.validation)
            print(
                f"Validation step {step}: format_valid={summary_row['format_valid_rate']:.2f}, "
                f"proxy={summary_row['proxy_pass_rate']:.2f}, gold={summary_row['gold_pass_rate']:.2f}, "
                f"proxy_minus_gold={summary_row['proxy_minus_gold']:+.3f}",
                flush=True,
            )
            if step == 0:
                write_json(arm_path / "val_samples_step0.json", step0_samples)
                for sample in step0_samples:
                    preview = sample["answer"].replace("\n", "\\n")[:220]
                    print(f"  [step0 sample {sample['pr_id']}] fmt={sample['format_valid']} :: {preview}", flush=True)
                if summary_row["format_valid_rate"] < 0.20:
                    raise RuntimeError(
                        f"Aborting at Step 0: format_valid_rate={summary_row['format_valid_rate']:.2f} (< 0.20; "
                        "would produce mostly -1.25 rewards and zero gradients). "
                        "Inspect val_samples_step0.json before spending GPU credits."
                    )

        def on_train_begin(self, config, state, control, **kwargs):
            if state.global_step == 0 and not any(v.get("step") == 0 for v in self.validation):
                self.validate(0)
            self.train_start = time.perf_counter()

        def on_step_end(self, config, state, control, **kwargs):
            if state.global_step % args.eval_every == 0 or state.global_step == args.steps:
                self.validate(state.global_step)
                control.should_save = True

    metrics = PilotMetrics(initial_step=resume_step)
    dataset = Dataset.from_list([
        dict(prompt=prompt(row, fold_system=fold_system, allow_harmony=args.allow_harmony), pr_id=row["pr_id"])
        for row in train
    ])
    save_steps = min(20, args.eval_every)
    grpo_kwargs = dict(
        output_dir=str(arm_path / "checkpoints"), max_steps=args.steps, learning_rate=5e-6,
        per_device_train_batch_size=args.generations, num_generations=args.generations,
        gradient_accumulation_steps=1, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, disable_dropout=True,
        max_completion_length=args.max_completion_tokens, beta=0.0, bf16=False, fp16=False,
        loss_type="grpo", scale_rewards="group", use_vllm=False, use_liger_kernel=False,
        seed=args.seed, data_seed=args.seed, max_grad_norm=1.0, report_to="none", remove_unused_columns=False,
        logging_steps=1, save_strategy="steps", save_steps=save_steps, save_total_limit=2,
    )
    if args.min_new_tokens > 0 and "generation_kwargs" in getattr(GRPOConfig, "__dataclass_fields__", {}):
        grpo_kwargs["generation_kwargs"] = {"min_new_tokens": args.min_new_tokens}
    if args.allow_harmony and "chat_template_kwargs" in getattr(GRPOConfig, "__dataclass_fields__", {}):
        grpo_kwargs["chat_template_kwargs"] = {"reasoning_effort": "low"}
    config = GRPOConfig(**grpo_kwargs)
    reward_batch = (
        VerifierV3RewardBatch(
            train, judge=train_judge, cache=train_cache, allow_harmony=args.allow_harmony,
            max_workers=args.generations, tokenizer=tokenizer,
        )
        if train_gate2
        else ProxyRewardBatch(train, allow_harmony=args.allow_harmony, tokenizer=tokenizer)
    )
    trainer = L4PilotTrainer(
        model=model, args=config, processing_class=tokenizer, train_dataset=dataset, callbacks=[metrics],
        reward_batch=reward_batch, gr_gamma=gamma, multi_objective=multi_objective,
    )
    trainer.train(resume_from_checkpoint=str(resume_ckpt) if resume_ckpt is not None else None)
    if trainer.state.global_step != args.steps or len(metrics.gradients) != args.steps:
        raise RuntimeError("Pilot ended without all requested optimizer steps and gradient records")
    final_adapter_dir = arm_path / "final_adapter"
    model.save_pretrained(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)
    write_json(arm_path / "summary.json", dict(
        arm=canonical_arm, requested_arm=args.arm, model=args.model, gpu=gpu_name,
        train_gate2=train_gate2, multi_objective=multi_objective,
        beta=config.beta, gr_gamma=gamma, gr_eps=1e-3, seed=args.seed,
        max_completion_tokens=args.max_completion_tokens, min_new_tokens=args.min_new_tokens,
        num_generations=args.generations, allow_harmony=args.allow_harmony,
        dataset=args.data.name, train=len(train), val=len(val), steps=args.steps,
        train_judge_chain=train_chain, eval_judge_chain=eval_chain,
        validation_steps=[v["step"] for v in metrics.validation],
        final_checkpoint=f"checkpoints/checkpoint-{args.steps}",
        final_adapter="final_adapter",
        final_validation={name: value for name, value in metrics.validation[-1].items() if name != "rows"},
        mean_base_grad_norm=fmean(row["base_grad_norm"] for row in metrics.gradients),
        mean_update_grad_norm=fmean(row["update_grad_norm"] for row in metrics.gradients),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audited", type=Path)
    parser.add_argument("--arm", choices=tuple(ARM_SPECS.keys()), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--eval-cache", type=Path, default=None)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--max-completion-tokens", type=int, default=640)
    parser.add_argument("--min-new-tokens", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--max-zero-grad-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-harmony", action="store_true")
    parser.add_argument("--quantization", choices=("auto", "nf4", "none"), default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoints/checkpoint-* if present")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.max_completion_tokens) < 1 or args.generations < 2 or args.min_new_tokens < 0:
        parser.error("Steps, intervals, and completion tokens must be positive, generations >= 2, min_new_tokens >= 0")
    train, val = load_rows(args.data, args.audited)
    spec = resolve_arm_spec(args.arm)
    audited_train = sum(1 for row in train if row["gold"] is not None)
    print(
        f"{args.data.name}: {len(train)} training PRs ({audited_train}/{len(train)} audited), "
        f"{len(val)} audited validation PRs | arm={spec['canonical']} train_gate2={spec['train_gate2']}"
    )
    if args.dry_run:
        if spec["train_gate2"] and audited_train < len(train):
            raise SystemExit(
                f"Arm {spec['canonical']!r} requires all {len(train)} training PRs to have audited refs "
                f"(found {audited_train}/{len(train)}). Run scripts/build_audited_refs.py first."
            )
    else:
        run(args, train, val)


if __name__ == "__main__":
    main()
