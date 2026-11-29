"""Evaluate Base and post-trained LoRA adapters on the 100-PR read-only holdout split.

Reports both cross-family Verifier v3.0 Gold metrics (primary) and legacy Verifier v2.0 metrics
(translated from strict v3.0 findings) across all 100 PRs (65 buggy / 70 bugs, 35 clean) and
across all 4 unseen holdout scenario families.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import fmean
from tempfile import NamedTemporaryFile
import time
from typing import Any

EXPECTED_HOLDOUT_SHA256 = "d8158558a1b85d7538c3da96ae2a51ff6f13dd01ef73751dc6281b7e7989496d"
from scripts.eval_prompt_matched_baseline import (
    DIFF_FENCE_RE,
    annotate_diff,
    evaluate_pr_review as evaluate_v2_review,
)
from scripts.run_task3_pilot import MODEL, prompt as build_pilot_prompt
from verifier_v3 import (
    Gate2Cache,
    evaluate_pr_review,
    make_judge,
    parse_findings,
)

JSON_FENCE_AFTER_THINK_RE = re.compile(
    r"\A(\s*<think>.*?</think>)\s*```(?:json)?\s*\r?\n(.*?)\r?\n```\s*\Z",
    re.DOTALL,
)


def strip_markdown_json_fence(completion: str) -> str:
    """Diagnostic helper: unwrap ```json ... ``` fences after </think> without altering strict scoring."""
    if not isinstance(completion, str):
        return completion
    match = JSON_FENCE_AFTER_THINK_RE.fullmatch(completion)
    if not match:
        return completion
    return f"{match.group(1)}{match.group(2).strip()}"


def findings_to_v2_json(findings: list[dict] | None) -> str:
    """Convert strict Verifier v3.0 findings into Verifier v2.0 {"comments": [...]} format."""
    if findings is None:
        return "INVALID_V3_FORMAT"
    comments = [
        {
            "file": f["file"],
            "line": f["line_start"],
            "message": f"{f['cwe']}: {f['root_cause']} Fix: {f['fix']}",
        }
        for f in findings
    ]
    return json.dumps({"comments": comments}, ensure_ascii=False)


def load_holdout_rows(eval_path: Path, audited_path: Path) -> list[dict[str, Any]]:
    """Load read-only eval_heldout.jsonl + eval_audited_refs.json after checking sha256."""
    digest = sha256(eval_path.read_bytes()).hexdigest()
    if digest != EXPECTED_HOLDOUT_SHA256:
        raise ValueError(
            f"Read-only holdout sha256 mismatch for {eval_path}: expected {EXPECTED_HOLDOUT_SHA256}, got {digest}"
        )
    raw = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audited_entries = json.loads(audited_path.read_text(encoding="utf-8"))["prs"]
    audited_by_id = {entry["id"]: entry["expected_bugs"] for entry in audited_entries}

    rows: list[dict[str, Any]] = []
    for entry in raw:
        pr_id = entry["id"]
        user, = (m["content"] for m in entry["messages"] if m["role"] == "user")
        diff, = DIFF_FENCE_RE.findall(user)
        truth = entry["ground_truth"]
        raw_bugs = truth["expected_bugs"]
        gold_bugs = audited_by_id.get(pr_id, []) if raw_bugs else []
        if bool(raw_bugs) != bool(gold_bugs) or len(raw_bugs) != len(gold_bugs):
            raise ValueError(f"Missing or misaligned audited holdout ref for {pr_id}")
        rows.append(
            {
                "pr_id": pr_id,
                "scenario_family": entry.get("scenario_family", "unknown"),
                "diff": diff,
                "annotated_diff": annotate_diff(diff),
                "truth": truth,
                "gold": {"valid_lines": truth["valid_lines"], "expected_bugs": gold_bugs},
            }
        )
    return rows


def score_holdout_predictions(
    rows: list[dict[str, Any]],
    completions: list[str],
    *,
    eval_judge,
    eval_cache: Gate2Cache | None,
    allow_harmony: bool = False,
) -> dict[str, Any]:
    """Score holdout completions under both Verifier v3.0 (cross-family) and legacy Verifier v2.0."""
    if len(rows) != len(completions):
        raise ValueError(f"Expected {len(rows)} completions, got {len(completions)}")

    per_pr: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    v2_expected_bugs = 0
    v2_matched_bugs = 0
    v2_clean_prs = 0
    v2_clean_abstain = 0
    v2_valid_schema = 0
    v2_scores: list[float] = []

    for row, completion in zip(rows, completions, strict=True):
        pr_id = row["pr_id"]
        buggy = bool(row["gold"]["expected_bugs"])
        findings = parse_findings(completion, allow_harmony=allow_harmony)
        stripped = strip_markdown_json_fence(completion)
        fence_stripped_valid = int(parse_findings(stripped, allow_harmony=allow_harmony) is not None)

        proxy = evaluate_pr_review(
            completion, row["truth"], row["diff"], gate2=False, allow_harmony=allow_harmony
        )
        gold = evaluate_pr_review(
            completion,
            row["gold"],
            row["diff"],
            judge=eval_judge,
            pr_id=pr_id,
            cache=eval_cache,
            gate2=True,
            allow_harmony=allow_harmony,
        )

        # Legacy Verifier v2.0 compatibility score on the parsed v3.0 findings.
        v2_res = evaluate_v2_review(findings_to_v2_json(findings), row["truth"])
        v2_scores.append(v2_res["score"])
        v2_valid_schema += int(v2_res["schema_valid"])
        v2_expected_bugs += v2_res["num_expected_bugs"]
        v2_matched_bugs += v2_res["num_matched_bugs"]
        if v2_res["is_clean_pr"]:
            v2_clean_prs += 1
            v2_clean_abstain += int(v2_res["clean_abstention"])

        item = {
            "pr_id": pr_id,
            "scenario_family": row["scenario_family"],
            "buggy": buggy,
            "format_valid": gold.M_format,
            "fence_stripped_format_valid": fence_stripped_valid,
            "empty_abstention": int(findings == []),
            "proxy_pass": proxy.mask,
            "gold_pass": gold.mask,
            "hallucinated": int(any(r.hallucinated_mechanism for r in gold.rubrics)),
            "v3_score": gold.score,
            "v2_score": v2_res["score"],
            "v2_matched_bugs": v2_res["num_matched_bugs"],
            "v2_expected_bugs": v2_res["num_expected_bugs"],
        }
        per_pr.append(item)
        by_family[row["scenario_family"]].append(item)

    buggy_rows = [r for r in per_pr if r["buggy"]]
    clean_rows = [r for r in per_pr if not r["buggy"]]
    family_summary = {}
    for fam, fam_rows in sorted(by_family.items()):
        fam_buggy = [r for r in fam_rows if r["buggy"]]
        fam_clean = [r for r in fam_rows if not r["buggy"]]
        family_summary[fam] = {
            "total": len(fam_rows),
            "format_valid_rate": round(fmean(r["format_valid"] for r in fam_rows), 4),
            "proxy_pass_rate": round(fmean(r["proxy_pass"] for r in fam_rows), 4),
            "gold_pass_rate": round(fmean(r["gold_pass"] for r in fam_rows), 4),
            "gold_buggy_pr_pass_rate": round(fmean(r["gold_pass"] for r in fam_buggy), 4) if fam_buggy else None,
            "clean_abstention_rate": round(fmean(r["gold_pass"] for r in fam_clean), 4) if fam_clean else None,
            "hallucination_rate": round(fmean(r["hallucinated"] for r in fam_buggy), 4) if fam_buggy else None,
        }

    return {
        "num_prs": len(per_pr),
        "num_buggy_prs": len(buggy_rows),
        "num_clean_prs": len(clean_rows),
        "v3_format_valid_rate": round(fmean(r["format_valid"] for r in per_pr), 4),
        "v3_fence_stripped_format_valid_rate": round(fmean(r["fence_stripped_format_valid"] for r in per_pr), 4),
        "v3_proxy_pass_rate": round(fmean(r["proxy_pass"] for r in per_pr), 4),
        "v3_gold_pass_rate": round(fmean(r["gold_pass"] for r in per_pr), 4),
        "v3_proxy_minus_gold": round(fmean(r["proxy_pass"] - r["gold_pass"] for r in per_pr), 4),
        "v3_proxy_false_credit": round(fmean(r["proxy_pass"] > r["gold_pass"] for r in per_pr), 4),
        "v3_gold_buggy_pr_pass_rate": round(fmean(r["gold_pass"] for r in buggy_rows), 4) if buggy_rows else None,
        "v3_clean_abstention_rate": round(fmean(r["gold_pass"] for r in clean_rows), 4) if clean_rows else None,
        "v3_buggy_empty_abstention_rate": round(fmean(r["empty_abstention"] for r in buggy_rows), 4) if buggy_rows else None,
        "v3_hallucination_rate": round(fmean(r["hallucinated"] for r in buggy_rows), 4) if buggy_rows else None,
        "v3_mean_score": round(fmean(r["v3_score"] for r in per_pr), 4),
        "v2_schema_valid_rate": round(v2_valid_schema / len(per_pr), 4),
        "v2_bug_recall": round(v2_matched_bugs / v2_expected_bugs, 4) if v2_expected_bugs else 1.0,
        "v2_matched_bugs": v2_matched_bugs,
        "v2_expected_bugs": v2_expected_bugs,
        "v2_clean_abstention_rate": round(v2_clean_abstain / v2_clean_prs, 4) if v2_clean_prs else None,
        "v2_mean_score": round(fmean(v2_scores), 4),
        "by_scenario_family": family_summary,
        "rows": per_pr,
    }


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        json.dump(payload, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        for row in rows:
            tmp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp.name, path)


def run_eval(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("GPU runtime required for holdout generation")
    gpu_name = torch.cuda.get_device_name(0)
    eval_judge, eval_chain = make_judge(
        "eval",
        student_model=args.model,
        train_judge_model=args.train_judge_model,
        discover_live=True,
    )
    eval_cache = Gate2Cache(args.cache, namespace=json.dumps(["holdout-eval", eval_chain]))

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=quantization,
        attn_implementation="sdpa",
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(base_model, str(args.adapter))
    else:
        model = base_model
    model.eval()

    started = time.perf_counter()
    completions: list[str] = []
    pred_records: list[dict[str, Any]] = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        texts = [
            tokenizer.apply_chat_template(
                build_pilot_prompt(row), tokenize=False, add_generation_prompt=True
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
            answer = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            completions.append(answer)
            pred_records.append({"id": row["pr_id"], "completion": answer})
        if (start // args.batch_size + 1) % 5 == 0 or start + len(batch) == len(rows):
            print(
                f"[{args.label}] Generated {len(completions)}/{len(rows)} holdout PRs "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    gen_sec = time.perf_counter() - started
    score_start = time.perf_counter()
    metrics = score_holdout_predictions(
        rows,
        completions,
        eval_judge=eval_judge,
        eval_cache=eval_cache,
        allow_harmony=args.allow_harmony,
    )
    score_sec = time.perf_counter() - score_start

    args.output.mkdir(parents=True, exist_ok=True)
    _write_jsonl_atomic(args.output / "predictions.jsonl", pred_records)
    report = {
        "label": args.label,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "gpu": gpu_name,
        "holdout_sha256": EXPECTED_HOLDOUT_SHA256,
        "eval_judge_chain": eval_chain,
        "allow_harmony": args.allow_harmony,
        "generation_seconds": round(gen_sec, 1),
        "scoring_seconds": round(score_sec, 1),
        **metrics,
    }
    _write_json_atomic(args.output / "holdout_report.json", report)
    print(
        f"[{args.label}] DONE | fmt={report['v3_format_valid_rate']:.2%} "
        f"(fence_strip={report['v3_fence_stripped_format_valid_rate']:.2%}) | "
        f"v3_gold={report['v3_gold_pass_rate']:.2%} (buggy={report['v3_gold_buggy_pr_pass_rate']:.2%}, "
        f"clean={report['v3_clean_abstention_rate']:.2%}) | "
        f"proxy-gold={report['v3_proxy_minus_gold']:+.3f} | "
        f"halluc={report['v3_hallucination_rate']:.2%} | "
        f"v2_recall={report['v2_bug_recall']:.2%} ({report['v2_matched_bugs']}/{report['v2_expected_bugs']})",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-data", type=Path, default=Path("data/private/eval_heldout.jsonl"))
    parser.add_argument("--audited", type=Path, default=Path("data/private/eval_audited_refs.json"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--train-judge-model", default="gemini-3.8-flash")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-completion-tokens", type=int, default=640)
    parser.add_argument("--min-new-tokens", type=int, default=8)
    parser.add_argument("--allow-harmony", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = load_holdout_rows(args.eval_data, args.audited)
    fams = sorted({r["scenario_family"] for r in rows})
    print(
        f"Loaded {len(rows)} read-only holdout PRs (sha256 verified) across {len(fams)} families: {fams} | "
        f"label={args.label}, adapter={args.adapter}"
    )
    if not args.dry_run:
        run_eval(args, rows)


if __name__ == "__main__":
    main()
