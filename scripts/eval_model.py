"""CLI evaluation harness for Diff-Grounded PR Code Reviewer predictions.

Scores a model's prediction JSONL against `data/eval_heldout.jsonl` using
`scripts/verifier.py` and prints a summary metrics table:
  - Verifier Version
  - Mean Reward
  - Schema Validity %
  - Invalid Reference Rate %
  - Bug Recall %
  - Clean-PR Abstention %
  - Duplicate Surplus Comments
  - Unrelated Grounded Comments
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verifier import VERIFIER_VERSION, evaluate_pr_review, strict_json_loads  # noqa: E402


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = strict_json_loads(stripped)
            except (json.JSONDecodeError, ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{line_num}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_num}: expected JSON object")
            rows.append(obj)
    return rows


def _extract_completion(row: dict[str, Any], index: int) -> str:
    for key in ("completion", "prediction", "response", "output"):
        if key in row:
            value = row[key]
            if isinstance(value, str):
                return value
            return json.dumps(value, allow_nan=False)
    raise ValueError(
        f"Prediction row {index} missing completion text "
        "(expected one of: 'completion', 'prediction', 'response', 'output')."
    )


def _validate_id_value(value: Any, source: str, index: int) -> str | int:
    """Validate an alignment `id` identifier (non-blank str or non-bool int)."""
    if isinstance(value, bool):
        raise ValueError(f"Malformed {source} id at index {index}: booleans are not valid IDs")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(
        f"Malformed {source} id at index {index}: expected non-blank string or integer, "
        f"got {type(value).__name__} ({value!r})"
    )


def _validate_prompt_value(value: Any, source: str, index: int) -> str:
    """Validate an alignment `prompt` value (non-blank string)."""
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(
        f"Malformed {source} prompt at index {index}: expected non-blank string, "
        f"got {type(value).__name__} ({value!r})"
    )


def _align_predictions(
    eval_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> list[str]:
    """Strictly align prediction rows 1-to-1 with eval rows.

    Always enforces exact row counts. If either dataset contains alignment keys
    (`id` or `prompt`), requires a complete shared alignment key across EVERY row
    of both datasets (no partial keys, no malformed identifiers, and no silent
    fallback to positional alignment).
    """
    if len(eval_rows) == 0:
        raise ValueError("Eval dataset is empty.")

    if len(pred_rows) != len(eval_rows):
        raise ValueError(
            f"Prediction count ({len(pred_rows)}) does not match eval set count ({len(eval_rows)})."
        )

    eval_any_id = any("id" in r for r in eval_rows)
    eval_all_id = all("id" in r for r in eval_rows)
    pred_any_id = any("id" in r for r in pred_rows)
    pred_all_id = all("id" in r for r in pred_rows)

    if eval_any_id and not eval_all_id:
        raise ValueError("Inconsistent 'id' key presence across eval rows.")
    if pred_any_id and not pred_all_id:
        raise ValueError("Inconsistent 'id' key presence across prediction rows.")

    eval_any_prompt = any("prompt" in r for r in eval_rows)
    eval_all_prompt = all("prompt" in r for r in eval_rows)
    pred_any_prompt = any("prompt" in r for r in pred_rows)
    pred_all_prompt = all("prompt" in r for r in pred_rows)

    if eval_any_prompt and not eval_all_prompt:
        raise ValueError("Inconsistent 'prompt' key presence across eval rows.")
    if pred_any_prompt and not pred_all_prompt:
        raise ValueError("Inconsistent 'prompt' key presence across prediction rows.")

    # Validate any present identifier/prompt values even before key-matching.
    if eval_all_id:
        for idx, row in enumerate(eval_rows):
            _validate_id_value(row["id"], "eval", idx)
    if pred_all_id:
        for idx, row in enumerate(pred_rows):
            _validate_id_value(row["id"], "prediction", idx)
    if eval_all_prompt:
        for idx, row in enumerate(eval_rows):
            _validate_prompt_value(row["prompt"], "eval", idx)
    if pred_all_prompt:
        for idx, row in enumerate(pred_rows):
            _validate_prompt_value(row["prompt"], "prediction", idx)

    is_keyed = eval_any_id or pred_any_id or eval_any_prompt or pred_any_prompt
    shared_id = eval_all_id and pred_all_id
    shared_prompt = eval_all_prompt and pred_all_prompt

    if is_keyed and not (shared_id or shared_prompt):
        raise ValueError(
            "Keyed eval/prediction inputs require a complete shared alignment key "
            "('id' or 'prompt') across every row of both files; refusing positional fallback."
        )

    if shared_id:
        eval_id_set: set[str | int] = set()
        for idx, row in enumerate(eval_rows):
            row_id = _validate_id_value(row["id"], "eval", idx)
            if row_id in eval_id_set:
                raise ValueError(f"Duplicate eval id at index {idx}: {row_id!r}")
            eval_id_set.add(row_id)

        pred_by_id: dict[str | int, tuple[int, dict[str, Any]]] = {}
        for idx, row in enumerate(pred_rows):
            row_id = _validate_id_value(row["id"], "prediction", idx)
            if row_id in pred_by_id:
                raise ValueError(f"Duplicate prediction id at index {idx}: {row_id!r}")
            pred_by_id[row_id] = (idx, row)

        missing = [r["id"] for r in eval_rows if r["id"] not in pred_by_id]
        extra = [r["id"] for r in pred_rows if r["id"] not in eval_id_set]
        if missing or extra:
            raise ValueError(
                f"Prediction ID alignment mismatch (missing={missing[:5]}, extra={extra[:5]})."
            )

        aligned: list[str] = []
        for eval_row in eval_rows:
            pred_idx, pred_row = pred_by_id[eval_row["id"]]
            if shared_prompt and pred_row["prompt"] != eval_row["prompt"]:
                raise ValueError(
                    f"Prompt mismatch for aligned id {eval_row['id']!r}."
                )
            aligned.append(_extract_completion(pred_row, pred_idx))
        return aligned

    if shared_prompt:
        eval_prompt_set: set[str] = set()
        for idx, row in enumerate(eval_rows):
            prompt = _validate_prompt_value(row["prompt"], "eval", idx)
            if prompt in eval_prompt_set:
                raise ValueError(f"Duplicate eval prompt at index {idx}.")
            eval_prompt_set.add(prompt)

        pred_by_prompt: dict[str, tuple[int, dict[str, Any]]] = {}
        for idx, row in enumerate(pred_rows):
            prompt = _validate_prompt_value(row["prompt"], "prediction", idx)
            if prompt in pred_by_prompt:
                raise ValueError(f"Duplicate prediction prompt at index {idx}.")
            pred_by_prompt[prompt] = (idx, row)

        if set(pred_by_prompt.keys()) != eval_prompt_set:
            missing_count = sum(1 for r in eval_rows if r["prompt"] not in pred_by_prompt)
            extra_count = sum(1 for r in pred_rows if r["prompt"] not in eval_prompt_set)
            raise ValueError(
                f"Prediction prompt alignment mismatch (missing={missing_count}, extra={extra_count})."
            )

        return [
            _extract_completion(pred_by_prompt[r["prompt"]][1], pred_by_prompt[r["prompt"]][0])
            for r in eval_rows
        ]

    # Purely unkeyed inputs (neither file contains 'id' or 'prompt'): positional alignment.
    return [_extract_completion(r, i) for i, r in enumerate(pred_rows)]


def evaluate_predictions(
    predictions_path: str | Path,
    eval_data_path: str | Path,
) -> dict[str, Any]:
    """Run verifier.py across all held-out examples and compute aggregate metrics."""
    eval_rows = _load_jsonl(eval_data_path)
    pred_rows = _load_jsonl(predictions_path)
    completions = _align_predictions(eval_rows, pred_rows)

    total_examples = len(eval_rows)
    total_reward = 0.0
    valid_schema_count = 0
    total_comments = 0
    total_invalid_refs = 0
    total_duplicate_comments = 0
    total_unrelated_comments = 0
    total_expected_bugs = 0
    total_matched_bugs = 0
    total_clean_prs = 0
    total_clean_abstentions = 0

    for idx, (eval_row, completion) in enumerate(zip(eval_rows, completions)):
        gt = eval_row.get("ground_truth")
        row_id = eval_row.get("id", f"row-{idx}")
        if not isinstance(gt, dict):
            raise ValueError(
                f"Invalid ground_truth at eval index {idx} (id={row_id!r}): "
                "expected a 'ground_truth' dictionary."
            )

        try:
            res = evaluate_pr_review(completion, gt)
        except ValueError as exc:
            raise ValueError(
                f"Invalid ground_truth metadata at eval index {idx} (id={row_id!r}): {exc}"
            ) from exc

        total_reward += res["score"]
        if res["schema_valid"]:
            valid_schema_count += 1
        total_comments += res["num_comments"]
        total_invalid_refs += res["num_invalid_refs"]
        total_duplicate_comments += res["duplicate_comment_count"]
        total_unrelated_comments += res["unrelated_comment_count"]
        total_expected_bugs += res["num_expected_bugs"]
        total_matched_bugs += res["num_matched_bugs"]
        if res["is_clean_pr"]:
            total_clean_prs += 1
            if res["clean_abstention"]:
                total_clean_abstentions += 1

    mean_reward = total_reward / total_examples
    schema_validity_pct = (valid_schema_count / total_examples) * 100.0
    invalid_ref_rate_pct = (
        (total_invalid_refs / total_comments) * 100.0 if total_comments > 0 else 0.0
    )
    bug_recall_pct = (
        (total_matched_bugs / total_expected_bugs) * 100.0 if total_expected_bugs > 0 else 100.0
    )
    clean_abstention_pct = (
        (total_clean_abstentions / total_clean_prs) * 100.0 if total_clean_prs > 0 else None
    )

    return {
        "verifier_version": VERIFIER_VERSION,
        "num_examples": total_examples,
        "mean_reward": round(mean_reward, 4),
        "schema_validity_pct": round(schema_validity_pct, 2),
        "invalid_ref_rate_pct": round(invalid_ref_rate_pct, 2),
        "bug_recall_pct": round(bug_recall_pct, 2),
        "clean_abstention_pct": (
            round(clean_abstention_pct, 2) if clean_abstention_pct is not None else None
        ),
        "duplicate_comment_count": total_duplicate_comments,
        "unrelated_comment_count": total_unrelated_comments,
        "counts": {
            "valid_schema": valid_schema_count,
            "total_comments": total_comments,
            "invalid_refs": total_invalid_refs,
            "duplicate_comments": total_duplicate_comments,
            "unrelated_comments": total_unrelated_comments,
            "expected_bugs": total_expected_bugs,
            "matched_bugs": total_matched_bugs,
            "clean_prs": total_clean_prs,
            "clean_abstentions": total_clean_abstentions,
        },
    }


def format_summary_table(metrics: dict[str, Any]) -> str:
    """Format aggregate evaluation metrics as an ASCII summary table."""
    clean_str = (
        f"{metrics['clean_abstention_pct']:.2f}%"
        if metrics["clean_abstention_pct"] is not None
        else "N/A"
    )
    rows = [
        ("Verifier Version", str(metrics.get("verifier_version", VERIFIER_VERSION))),
        ("Examples Evaluated", str(metrics["num_examples"])),
        ("Mean Reward", f"{metrics['mean_reward']:+.4f}"),
        ("Schema Validity %", f"{metrics['schema_validity_pct']:.2f}%"),
        ("Invalid Reference Rate %", f"{metrics['invalid_ref_rate_pct']:.2f}%"),
        ("Bug Recall %", f"{metrics['bug_recall_pct']:.2f}%"),
        ("Clean-PR Abstention %", clean_str),
        ("Duplicate Surplus Comments", str(metrics.get("duplicate_comment_count", 0))),
        ("Unrelated Grounded Comments", str(metrics.get("unrelated_comment_count", 0))),
    ]
    col1_w = max(len(label) for label, _ in rows)
    col2_w = max(len(val) for _, val in rows)
    border = f"+-{'-' * col1_w}-+-{'-' * col2_w}-+"
    header = f"| {'Metric'.ljust(col1_w)} | {'Value'.rjust(col2_w)} |"
    lines = [border, header, border]
    for label, val in rows:
        lines.append(f"| {label.ljust(col1_w)} | {val.rjust(col2_w)} |")
    lines.append(border)
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PR review model predictions against held-out eval data."
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to model predictions JSONL file.",
    )
    parser.add_argument(
        "--eval-data",
        type=str,
        default="data/eval_heldout.jsonl",
        help="Path to held-out evaluation JSONL file (default: data/eval_heldout.jsonl).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save summary metrics as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    metrics = evaluate_predictions(args.predictions, args.eval_data)
    print(format_summary_table(metrics))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
