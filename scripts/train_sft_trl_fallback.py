"""Pinned Hugging Face TRL (0.15.2) SFT fallback for Colab (6-unit Halo smoke-test pivot).

Reads the executable Halo v1.2.0 SFT YAML config (`configs/sft_baseline.yaml`) so
model, immutable `model_revision`, dataset (`data/v1/sft_train.jsonl`), LoRA
hyperparameters, seed, and durable output root stay single-sourced.

Key safeguards:
  - Propagates immutable 40-char `model_revision` to tokenizer, training model, and
    clean reload verification.
  - Pre-formats chat messages into a `"text"` column and applies
    `DataCollatorForCompletionOnlyLM` so loss is computed strictly on assistant tokens.
  - Checks native BF16 capability via `torch.cuda.is_bf16_supported(including_emulation=False)`
    (falling back cleanly to FP16 on non-native/emulated BF16 GPUs or FP32 on CPU).
  - Supports durable resumable checkpoints (`checkpoints/` + `--resume-from-checkpoint`),
    separate `adapter_export/`, and stale-safe `run_metadata.json`.
  - Separates strict `reload_parity_passed` (deterministic pre-save vs. post-reload
    non-blank output equality) from diagnostic `sample_schema_valid` (PR-review JSON
    schema check via `scripts/verifier.py`).

GPU dependencies (`torch`, `transformers`, `trl`, `peft`) are imported lazily inside
training/reload paths so helpers remain AST-valid and unit-testable on CPU.

Note: This fallback covers SFT-only training. Do NOT assume standard TRL GRPO
equals Halo Offline GRPO.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verifier import evaluate_pr_review  # noqa: E402

HEX_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_lf(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2) + "\n")


def load_sft_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate the shared SFT YAML config on CPU (zero GPU imports)."""
    cfg_file = Path(config_path)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"SFT config not found: {config_path}")

    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")

    model_revision = cfg.get("model_revision")
    if not isinstance(model_revision, str) or not HEX_SHA40_RE.match(model_revision):
        raise ValueError(
            "Config 'model_revision' must be a pinned 40-character lowercase hex commit SHA, "
            f"got {model_revision!r}."
        )

    datasets = cfg.get("dataset")
    if not isinstance(datasets, list) or len(datasets) != 1 or not isinstance(datasets[0], str):
        raise ValueError("Config 'dataset' must be a single-element list pointing to a local JSONL file.")

    train_rel = datasets[0]
    if "eval_heldout" in train_rel:
        raise ValueError(
            f"Refusing to train on held-out dataset path {train_rel!r} (AGENTS.md Section 3 violation)."
        )

    test_size = cfg.get("test_size", 0.0)
    if float(test_size) != 0.0:
        raise ValueError(
            f"Automatic train/val splitting must be disabled (test_size=0.0, got {test_size!r}); "
            "run external evaluation via scripts/eval_model.py on data/v1/dev.jsonl."
        )

    if not cfg.get("use_peft", False):
        raise ValueError("TRL SFT fallback requires `use_peft: true` (LoRA adapter mode).")

    return cfg


def _resolve_repo_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def resolve_precision(
    torch_module: Any,
    requested_bf16: bool = True,
) -> tuple[bool, bool, str, Any]:
    """Detect native CUDA BF16 capability (excluding emulation) -> (use_bf16, use_fp16, label, dtype)."""
    has_cuda = bool(torch_module.cuda.is_available())
    use_bf16 = (
        bool(requested_bf16)
        and has_cuda
        and bool(torch_module.cuda.is_bf16_supported(including_emulation=False))
    )
    use_fp16 = has_cuda and not use_bf16
    if use_bf16:
        return True, False, "bf16", torch_module.bfloat16
    if use_fp16:
        return False, True, "fp16", torch_module.float16
    return False, False, "fp32", torch_module.float32


def _is_valid_json_dict_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(parsed, dict)


def missing_checkpoint_artifacts(checkpoint_dir: Path) -> list[str]:
    """Return sorted list of missing or corrupt required resumable LoRA checkpoint artifacts."""
    missing: list[str] = []
    for json_name in ("trainer_state.json", "adapter_config.json"):
        if not _is_valid_json_dict_file(checkpoint_dir / json_name):
            missing.append(json_name)

    has_weights = any(
        (checkpoint_dir / w_name).is_file() and (checkpoint_dir / w_name).stat().st_size > 0
        for w_name in ("adapter_model.safetensors", "adapter_model.bin")
    )
    if not has_weights:
        missing.append("adapter_model.safetensors|adapter_model.bin")

    for state_name in ("optimizer.pt", "scheduler.pt"):
        state_file = checkpoint_dir / state_name
        if not state_file.is_file() or state_file.stat().st_size == 0:
            missing.append(state_name)

    return sorted(missing)


def is_complete_checkpoint(checkpoint_dir: Path) -> bool:
    """Return True iff `checkpoint_dir` contains all required resumable LoRA checkpoint artifacts."""
    return checkpoint_dir.is_dir() and len(missing_checkpoint_artifacts(checkpoint_dir)) == 0


def resolve_resume_checkpoint(
    resume_arg: str | None,
    checkpoints_dir: Path,
) -> str | None:
    """Resolve `--resume-from-checkpoint` (`None`, `auto`, `latest`, or explicit path).

    `auto` and `latest` scan `checkpoint-<step>` directories in descending step order and
    select the newest *complete* checkpoint, skipping incomplete/interrupted checkpoints.
    Explicit paths are validated for completeness and raise ValueError listing missing artifacts.
    """
    if resume_arg is None or not resume_arg.strip():
        return None

    mode = resume_arg.strip()
    mode_lower = mode.lower()
    if mode_lower in ("auto", "latest"):
        candidates: list[tuple[int, Path]] = []
        if checkpoints_dir.is_dir():
            for entry in checkpoints_dir.iterdir():
                if not entry.is_dir():
                    continue
                match = CHECKPOINT_DIR_RE.match(entry.name)
                if match:
                    candidates.append((int(match.group(1)), entry))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _step, ckpt_dir in candidates:
            if is_complete_checkpoint(ckpt_dir):
                return str(ckpt_dir)

        if mode_lower == "latest":
            if candidates:
                raise FileNotFoundError(
                    f"No complete checkpoint-* directories found in {checkpoints_dir} "
                    f"(checked {len(candidates)} incomplete checkpoint(s))."
                )
            raise FileNotFoundError(
                f"No checkpoint-* directories found in {checkpoints_dir} for --resume-from-checkpoint=latest."
            )
        return None

    explicit_path = _resolve_repo_path(mode)
    if not explicit_path.is_dir():
        raise FileNotFoundError(f"Requested resume checkpoint directory does not exist: {explicit_path}")
    missing = missing_checkpoint_artifacts(explicit_path)
    if missing:
        raise ValueError(
            f"Incomplete/interrupted checkpoint directory {explicit_path}: "
            f"missing required artifacts {missing}"
        )
    return str(explicit_path)


def check_sample_schema_valid(decoded_text: str) -> bool:
    """Diagnostic check: whether a sample completion parses as valid PR-review JSON schema."""
    res = evaluate_pr_review(decoded_text, {"valid_lines": {}, "expected_bugs": []})
    return bool(res["schema_valid"])


def _deterministic_generate(
    model: Any,
    tokenizer: Any,
    sample_messages: list[dict[str, str]],
    seed: int,
    max_new_tokens: int = 64,
) -> str:
    """Run deterministic greedy generation and reject blank outputs."""
    import torch
    from transformers import set_seed

    set_seed(seed)
    model.eval()

    prompt_text = tokenizer.apply_chat_template(
        sample_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = generated[0][inputs["input_ids"].shape[1] :]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    if not decoded.strip():
        raise RuntimeError(
            "Deterministic generation check failed: model produced blank output."
        )
    return decoded


def verify_adapter_reload(
    base_model_name: str,
    model_revision: str,
    adapter_dir: Path,
    sample_messages: list[dict[str, str]],
    pre_save_output: str,
    seed: int,
    requested_bf16: bool = True,
) -> dict[str, Any]:
    """Reload base model (at pinned revision) + saved LoRA adapter and verify exact parity."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not pre_save_output.strip():
        raise RuntimeError("Pre-save deterministic output is blank; cannot verify reload.")

    adapter_cfg_path = adapter_dir / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        raise RuntimeError(f"Missing saved adapter_config.json in {adapter_dir}")

    _use_bf16, _use_fp16, precision_label, torch_dtype = resolve_precision(torch, requested_bf16)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        revision=model_revision,
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    reloaded = PeftModel.from_pretrained(base_model, str(adapter_dir))

    post_reload_output = _deterministic_generate(
        model=reloaded,
        tokenizer=tokenizer,
        sample_messages=sample_messages,
        seed=seed,
    )
    if not post_reload_output.strip():
        raise RuntimeError("Adapter reload verification failed: post-reload output is blank.")
    if post_reload_output != pre_save_output:
        raise RuntimeError(
            "Adapter reload verification failed: pre-save and post-reload deterministic outputs differ.\n"
            f"Pre-save:    {pre_save_output!r}\n"
            f"Post-reload: {post_reload_output!r}"
        )

    schema_valid = check_sample_schema_valid(post_reload_output)
    report = {
        "reload_parity_passed": True,
        "sample_schema_valid": schema_valid,
        "model_revision": model_revision,
        "precision": precision_label,
        "adapter_dir": str(adapter_dir),
        "output_preview": post_reload_output[:160],
    }

    del reloaded, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def mark_run_started(
    meta_path: Path,
    base_metadata: dict[str, Any],
    phase: str = "training",
) -> dict[str, Any]:
    """Immediately overwrite `meta_path` to in_progress so stale verified metadata cannot survive."""
    payload = {
        **base_metadata,
        "status": "in_progress",
        "phase": phase,
        "reload_parity_passed": False,
        "sample_schema_valid": None,
        "reload_verification": None,
        "error": None,
    }
    _write_json_lf(meta_path, payload)
    return payload


def mark_run_failed(
    meta_path: Path,
    base_metadata: dict[str, Any],
    exc: BaseException,
    phase: str,
) -> dict[str, Any]:
    """Persist failed run status and error details to `meta_path`."""
    payload = {
        **base_metadata,
        "status": "failed",
        "phase": phase,
        "reload_parity_passed": False,
        "sample_schema_valid": None,
        "reload_verification": None,
        "error": str(exc),
    }
    _write_json_lf(meta_path, payload)
    return payload


def export_and_verify_adapter(
    meta_path: Path,
    base_metadata: dict[str, Any],
    save_fn: Callable[[], None],
    verify_fn: Callable[[], dict[str, Any]] | None,
    skip_reload_check: bool = False,
) -> dict[str, Any]:
    """Export adapter and run reload parity check while preventing stale verified metadata.

    Always overwrites `meta_path` to `status="in_progress"` (`reload_parity_passed=False`)
    before exporting/verifying. On any failure, writes `status="failed"` with error details
    before re-raising so a failed run can never leave stale verified metadata on disk.
    """
    mark_run_started(meta_path, base_metadata, phase="export_verify")

    try:
        save_fn()
        if skip_reload_check or verify_fn is None:
            final_metadata = {
                **base_metadata,
                "status": "unverified_skipped",
                "phase": "complete",
                "reload_parity_passed": False,
                "sample_schema_valid": None,
                "reload_verification": {"skipped": True},
                "error": None,
            }
            _write_json_lf(meta_path, final_metadata)
            return final_metadata

        reload_report = verify_fn()
        if not reload_report.get("reload_parity_passed", False):
            raise RuntimeError("Reload verification did not report reload_parity_passed=True.")

        final_metadata = {
            **base_metadata,
            "status": "verified",
            "phase": "complete",
            "reload_parity_passed": True,
            "sample_schema_valid": bool(reload_report["sample_schema_valid"]),
            "reload_verification": reload_report,
            "error": None,
        }
        _write_json_lf(meta_path, final_metadata)
        return final_metadata
    except Exception as exc:
        mark_run_failed(meta_path, base_metadata, exc, phase="export_verify")
        raise


def execute_training_lifecycle(
    meta_path: Path,
    initial_metadata: dict[str, Any],
    train_fn: Callable[[], dict[str, Any]],
    save_fn: Callable[[], None],
    verify_fn: Callable[[], dict[str, Any]] | None,
    skip_reload_check: bool = False,
) -> dict[str, Any]:
    """Run training + export/verification with pre-training stale metadata invalidation.

    Marks `meta_path` as `status="in_progress"` BEFORE `train_fn()` executes, and writes
    `status="failed"` if training fails prior to export.
    """
    mark_run_started(meta_path, initial_metadata, phase="training")
    try:
        train_updates = train_fn()
    except Exception as exc:
        mark_run_failed(meta_path, initial_metadata, exc, phase="training")
        raise

    merged_metadata = {**initial_metadata, **train_updates}
    return export_and_verify_adapter(
        meta_path=meta_path,
        base_metadata=merged_metadata,
        save_fn=save_fn,
        verify_fn=verify_fn,
        skip_reload_check=skip_reload_check,
    )


def run_training(
    config_path: str | Path,
    output_dir_override: str | None = None,
    max_steps: int = -1,
    resume_from_checkpoint: str | None = None,
    skip_reload_check: bool = False,
) -> dict[str, Any]:
    """Execute pinned TRL 0.15.2 LoRA SFT training and verify deterministic save + reload."""
    cfg = load_sft_config(config_path)
    train_file = _resolve_repo_path(cfg["dataset"][0])
    if not train_file.is_file():
        raise FileNotFoundError(f"Training dataset not found: {train_file}")

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

    seed = int(cfg.get("seed", 2026))
    set_seed(seed)

    model_name = str(cfg["model_name_or_path"])
    model_revision = str(cfg["model_revision"])
    out_dir = _resolve_repo_path(output_dir_override or str(cfg.get("output_dir", "outputs/v1_sft_baseline_trl")))
    checkpoints_dir = out_dir / "checkpoints"
    adapter_dir = out_dir / "adapter_export"
    meta_path = out_dir / "run_metadata.json"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    resolved_resume = resolve_resume_checkpoint(resume_from_checkpoint, checkpoints_dir)

    raw_dataset = load_dataset("json", data_files={"train": str(train_file)})["train"]
    conv_field = str(cfg.get("conversation_field", "messages"))
    if conv_field not in raw_dataset.column_names:
        raise ValueError(
            f"Expected column {conv_field!r} in {train_file}, found {raw_dataset.column_names}"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sample_prompt_messages = raw_dataset[0][conv_field][:2]

    formatted_dataset = raw_dataset.map(
        lambda ex: {
            "text": tokenizer.apply_chat_template(
                ex[conv_field],
                tokenize=False,
                add_generation_prompt=False,
            )
        },
        remove_columns=raw_dataset.column_names,
    )

    response_template = str(cfg.get("assistant_message_template", "<|im_start|>assistant\n"))
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    requested_bf16 = bool(cfg.get("bf16", True))
    use_bf16, use_fp16, precision_label, torch_dtype = resolve_precision(torch, requested_bf16)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=model_revision,
        torch_dtype=torch_dtype,
        attn_implementation=str(cfg.get("attn_implementation", "sdpa")),
        device_map="auto" if torch.cuda.is_available() else None,
    )

    peft_config = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=list(cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
        task_type=str(cfg.get("lora_task_type", "CAUSAL_LM")),
        bias="none",
    )

    raw_warmup = cfg.get("warmup_steps", 0.05)
    if isinstance(raw_warmup, float) and 0.0 < raw_warmup < 1.0:
        trl_warmup_ratio = raw_warmup
        trl_warmup_steps = 0
    else:
        trl_warmup_ratio = 0.0
        trl_warmup_steps = int(raw_warmup)

    sft_args = SFTConfig(
        output_dir=str(checkpoints_dir),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 8)),
        num_train_epochs=float(cfg.get("num_train_epochs", 2.0)),
        max_steps=int(max_steps),
        learning_rate=float(cfg.get("learning_rate", 2.0e-5)),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        lr_scheduler_type=str(cfg.get("lr_scheduler_type", "cosine")),
        warmup_ratio=trl_warmup_ratio,
        warmup_steps=trl_warmup_steps,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs=dict(cfg.get("gradient_checkpointing_kwargs", {"use_reentrant": False})),
        optim=str(cfg.get("optim", "adamw_torch")),
        max_seq_length=int(cfg.get("max_length", 2048)),
        packing=bool(cfg.get("packing", False)),
        dataset_text_field="text",
        eval_strategy="no",
        save_strategy=str(cfg.get("save_strategy", "steps")),
        save_steps=int(cfg.get("save_steps", 10)),
        save_total_limit=int(cfg.get("save_total_limit", 3)),
        save_only_model=False,
        logging_steps=int(cfg.get("logging_steps", 5)),
        report_to=str(cfg.get("report_to", "none")),
        seed=seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=formatted_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        data_collator=collator,
    )

    initial_metadata = {
        "trainer": "trl_sft_fallback",
        "config_path": str(config_path),
        "model_name_or_path": model_name,
        "model_revision": model_revision,
        "precision": precision_label,
        "train_file": cfg["dataset"][0],
        "train_file_sha256": _sha256_file(train_file),
        "train_rows": len(formatted_dataset),
        "seed": seed,
        "max_steps": max_steps,
        "resume_from_checkpoint": resolved_resume,
        "checkpoints_dir": str(checkpoints_dir),
        "adapter_dir": str(adapter_dir),
    }

    pre_save_holder: dict[str, str] = {}

    def _run_train_phase() -> dict[str, Any]:
        train_output = trainer.train(resume_from_checkpoint=resolved_resume)
        return {"train_loss": float(train_output.training_loss)}

    def _save_adapter_and_capture() -> None:
        nonlocal trainer, model
        if not skip_reload_check:
            pre_save_holder["output"] = _deterministic_generate(
                model=trainer.model,
                tokenizer=tokenizer,
                sample_messages=sample_prompt_messages,
                seed=seed,
            )
        trainer.model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _verify_reload() -> dict[str, Any]:
        return verify_adapter_reload(
            base_model_name=model_name,
            model_revision=model_revision,
            adapter_dir=adapter_dir,
            sample_messages=sample_prompt_messages,
            pre_save_output=pre_save_holder["output"],
            seed=seed,
            requested_bf16=requested_bf16,
        )

    return execute_training_lifecycle(
        meta_path=meta_path,
        initial_metadata=initial_metadata,
        train_fn=_run_train_phase,
        save_fn=_save_adapter_and_capture,
        verify_fn=_verify_reload,
        skip_reload_check=skip_reload_check,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pinned Hugging Face TRL 0.15.2 LoRA SFT fallback reading configs/sft_baseline.yaml."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sft_baseline.yaml",
        help="Path to executable Halo SFT YAML config (default: configs/sft_baseline.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Durable output root (e.g., Google Drive path) holding checkpoints/, adapter_export/, and run_metadata.json.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional max training steps override (e.g. --max-steps 5 for smoke test).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Resume training from 'auto' (latest if present, else fresh), 'latest' (require existing), or explicit checkpoint path.",
    )
    parser.add_argument(
        "--skip-reload-check",
        action="store_true",
        help="Skip pre-save vs. post-reload deterministic generation check (not recommended).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    metadata = run_training(
        config_path=args.config,
        output_dir_override=args.output_dir,
        max_steps=args.max_steps,
        resume_from_checkpoint=args.resume_from_checkpoint,
        skip_reload_check=args.skip_reload_check,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
