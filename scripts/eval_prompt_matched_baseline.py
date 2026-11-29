"""Colab L4-ready prompt-matched baseline evaluator for Halo Security PR Reviewer.

Extracts and locks the exact corrective prompt transform from
`admission_corrective_inference.ipynb` and the exact strict JSON output parser
and Verifier v2.0 scoring harness from `eval_model.py` / `verifier_v2.py`.

Default target models:
  - Qwen/Qwen3-4B-Instruct-2507
  - Qwen/Qwen2.5-Coder-7B-Instruct

Usage (Colab L4 with Google Drive):
  python scripts/eval_prompt_matched_baseline.py \
      --drive-root /content/drive/MyDrive/halo-sec-reviewer \
      --mount-drive

Usage (local CPU dry-run verification):
  python scripts/eval_prompt_matched_baseline.py \
      --eval-data data/private/eval_heldout.jsonl \
      --dry-run
"""

from __future__ import annotations

import argparse
import collections
from collections import deque
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Locked Constants (from admission_corrective_inference.ipynb & verifier_v2.py)
# ---------------------------------------------------------------------------

DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
)

VERIFIER_VERSION = "2.0"

HUNK_RE = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:.*)")
DIFF_FENCE_RE = re.compile(
    r"^`{3}diff[ \t]*\r?\n(.*?)^`{3}[ \t]*(?=\r?\n|$)",
    re.MULTILINE | re.DOTALL,
)

# Exact locked corrective instruction from admission_corrective_inference.ipynb
CORRECTIVE_INSTRUCTION = (
    "Report at most two findings. Use one concise sentence per finding. "
    "The [new line N] markers show exact new-file line numbers for eligible added lines. "
    "Use those file paths and numbers for findings, and only report real bugs. "
    'If no such bug exists, return {"comments": []}. Return only the requested JSON.'
)

NOISY_FILE_NAMES = frozenset({"package-lock.json", "yarn.lock"})
NOISY_FILE_SUFFIXES = (".min.js",)
NOISY_DIR_SEGMENTS = frozenset({"dist", "build"})
ALLOWED_ROOT_KEYS = frozenset({"comments"})
ALLOWED_COMMENT_KEYS = frozenset({"file", "line", "message"})

SCHEMA_BASE_REWARD = 0.2
RECALL_MAX_REWARD = 0.8
CLEAN_ABSTENTION_REWARD = 1.0
NOISY_FILE_PENALTY = 0.5
INVALID_REF_PENALTY = 0.4
DUPLICATE_SURPLUS_PENALTY = 0.15
UNRELATED_GROUNDED_PENALTY = 0.10


# ---------------------------------------------------------------------------
# Strict JSON & Path Utilities (exact parity with verifier_v2.py)
# ---------------------------------------------------------------------------


class _StrictJSONError(ValueError):
    """Raised when strict JSON parsing rejects duplicate keys or non-standard constants."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _StrictJSONError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_json_constant(constant: str) -> Any:
    raise _StrictJSONError(f"Invalid JSON constant: {constant!r}")


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly, rejecting duplicate keys and NaN/Infinity constants."""
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _has_control_char(text: str) -> bool:
    return any(ord(ch) <= 0x1F or 0x7F <= ord(ch) <= 0x9F for ch in text)


def _has_windows_drive_prefix(text: str) -> bool:
    return len(text) >= 2 and text[0].isascii() and text[0].isalpha() and text[1] == ":"


def canonicalize_relative_path(file_path: str) -> str | None:
    """Validate and canonicalize a case-sensitive Git-relative path to POSIX form."""
    if not isinstance(file_path, str):
        return None
    if _has_control_char(file_path):
        return None
    raw = file_path.strip()
    if not raw:
        return None
    if raw.startswith("/") or raw.startswith("\\"):
        return None
    if _has_windows_drive_prefix(raw):
        return None
    posix = raw.replace("\\", "/")
    if posix.endswith("/") or "//" in posix:
        return None

    canonical_parts: list[str] = []
    for seg in posix.split("/"):
        if seg == "" or seg == "..":
            return None
        if seg == ".":
            continue
        canonical_parts.append(seg)

    if not canonical_parts or _has_windows_drive_prefix(canonical_parts[0]):
        return None
    return "/".join(canonical_parts)


def is_noisy_file(file_path: str) -> bool:
    """Return True if the path targets a noisy lockfile or build artifact."""
    if not isinstance(file_path, str) or not file_path.strip():
        return False
    canonical = canonicalize_relative_path(file_path)
    probe = canonical if canonical is not None else file_path.strip().replace("\\", "/")
    norm = probe.lower()
    if not norm:
        return False
    parts = [seg for seg in norm.split("/") if seg and seg not in (".", "..")]
    if not parts:
        return False
    if parts[-1] in NOISY_FILE_NAMES:
        return True
    if any(norm.endswith(suffix) for suffix in NOISY_FILE_SUFFIXES):
        return True
    if any(seg in NOISY_DIR_SEGMENTS for seg in parts[:-1]):
        return True
    return False


# ---------------------------------------------------------------------------
# Locked Corrective Prompt Transform (exact parity with CORRECTIVE_CORE)
# ---------------------------------------------------------------------------


def annotate_diff(diff: str, noisy_fn: Callable[[str], bool] = is_noisy_file) -> str:
    """Annotate eligible added lines in a unified diff with `[new line N]` markers."""
    annotated: list[str] = []
    file_path: str | None = None
    saw_new_header = False
    saw_hunk = False
    old_remaining = 0
    new_remaining = 0
    new_line = 0

    for raw in diff.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        ending = raw[len(line) :]
        if old_remaining or new_remaining:
            if line == r"\ No newline at end of file":
                annotated.append(raw)
                continue
            tag = line[:1]
            if tag not in (" ", "-", "+"):
                raise ValueError("Unexpected line inside unified diff hunk.")
            old_remaining -= tag != "+"
            new_remaining -= tag != "-"
            if min(old_remaining, new_remaining) < 0:
                raise ValueError("Unified diff hunk exceeds its stated line counts.")
            if tag == "+":
                if file_path is None or new_line < 1:
                    raise ValueError("Added line has no valid new-file location.")
                if not noisy_fn(file_path):
                    raw = f"+ [new line {new_line}] {line[1:]}{ending}"
            new_line += tag != "-"
        elif line.startswith("diff --git "):
            saw_new_header = False
            file_path = None
        elif line.startswith("+++ "):
            path = line[4:].split("\t", 1)[0]
            if path != "/dev/null" and not path.startswith("b/"):
                raise ValueError("Expected a Git new-file header or /dev/null.")
            file_path = path[2:] if path.startswith("b/") else None
            if file_path == "":
                raise ValueError("Empty new-file path.")
            saw_new_header = True
        elif line.startswith("@@"):
            hunk = HUNK_RE.fullmatch(line)
            if hunk is None or not saw_new_header:
                raise ValueError("Malformed unified diff hunk or missing new-file header.")
            _, old_count, start, new_count = hunk.groups()
            old_remaining = int(old_count) if old_count is not None else 1
            new_remaining = int(new_count) if new_count is not None else 1
            new_line = int(start)
            if new_remaining and new_line < 1:
                raise ValueError("Nonempty new-file hunk has invalid line zero.")
            saw_hunk = True
        elif line.startswith(("+", "-", " ")) and not line.startswith("--- "):
            raise ValueError("Diff content outside a declared hunk.")
        annotated.append(raw)

    if old_remaining or new_remaining or not saw_hunk:
        raise ValueError("No complete unified diff hunk found.")
    return "".join(annotated)


def transform_messages(
    messages: list[dict[str, str]],
    noisy_fn: Callable[[str], bool] = is_noisy_file,
) -> list[dict[str, str]]:
    """Apply the locked corrective prompt transformation to a [system, user] pair."""
    if [message["role"] for message in messages] != ["system", "user"]:
        raise ValueError("Expected exactly one system and one user message.")
    user = messages[1]["content"]
    matches = list(DIFF_FENCE_RE.finditer(user))
    if len(matches) != 1:
        raise ValueError("Expected exactly one fenced unified diff.")
    start, stop = matches[0].span(1)
    annotated = annotate_diff(user[start:stop], noisy_fn)
    return [
        dict(messages[0]),
        {
            "role": "user",
            "content": user[:start] + annotated + user[stop:] + "\n\n" + CORRECTIVE_INSTRUCTION,
        },
    ]


def extract_prompt_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Extract [system, user] messages from an eval JSONL row."""
    messages = row.get("messages")
    if isinstance(messages, list) and len(messages) == 2:
        return [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in messages
        ]
    raise ValueError(f"Row {row.get('id')!r} missing valid 2-message 'messages' list.")


# ---------------------------------------------------------------------------
# Locked Output Parser & Verifier v2.0 Scorer (exact parity with verifier_v2.py)
# ---------------------------------------------------------------------------


def _validate_positive_line(line: Any, context: str) -> int:
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        raise ValueError(f"{context}: line must be a positive integer, got {line!r}")
    return line


def validate_ground_truth(
    ground_truth: Any,
) -> tuple[dict[str, set[int]], list[tuple[str, int, list[str]]]]:
    """Fail-fast validation of ground_truth metadata before scoring."""
    if not isinstance(ground_truth, dict):
        raise ValueError("ground_truth must be a dictionary")
    if "valid_lines" not in ground_truth or not isinstance(ground_truth["valid_lines"], dict):
        raise ValueError("ground_truth must contain a 'valid_lines' dictionary")
    if "expected_bugs" not in ground_truth or not isinstance(ground_truth["expected_bugs"], list):
        raise ValueError("ground_truth must contain an explicit 'expected_bugs' list")

    canonical_valid_lines: dict[str, set[int]] = {}
    for raw_path, raw_lines in ground_truth["valid_lines"].items():
        canon_path = canonicalize_relative_path(raw_path)
        if canon_path is None:
            raise ValueError(f"Invalid relative path in valid_lines: {raw_path!r}")
        if canon_path in canonical_valid_lines:
            raise ValueError(f"Canonical path collision in valid_lines: {raw_path!r}")
        if not isinstance(raw_lines, (list, tuple, set, frozenset)):
            raise ValueError(f"valid_lines[{raw_path!r}] must be a list/set of positive ints")
        canonical_valid_lines[canon_path] = {
            _validate_positive_line(ln, f"valid_lines[{raw_path!r}]")
            for ln in raw_lines
        }

    validated_bugs: list[tuple[str, int, list[str]]] = []
    for idx, bug in enumerate(ground_truth["expected_bugs"]):
        if not isinstance(bug, dict):
            raise ValueError(f"expected_bugs[{idx}] must be a dictionary")
        raw_file = bug.get("file")
        canon_file = canonicalize_relative_path(raw_file)
        if canon_file is None:
            raise ValueError(f"expected_bugs[{idx}]['file'] invalid: {raw_file!r}")
        if is_noisy_file(canon_file):
            raise ValueError(f"expected_bugs[{idx}] targets a noisy file: {canon_file!r}")
        bug_line = _validate_positive_line(bug.get("line"), f"expected_bugs[{idx}]")
        if canon_file not in canonical_valid_lines or bug_line not in canonical_valid_lines[canon_file]:
            raise ValueError(
                f"expected_bugs[{idx}] anchor ({canon_file!r}, {bug_line}) not in valid_lines"
            )
        raw_keywords = bug.get("keywords")
        if not isinstance(raw_keywords, list) or len(raw_keywords) == 0:
            raise ValueError(f"expected_bugs[{idx}]['keywords'] must be non-empty list")
        keywords: list[str] = []
        for kw_idx, kw in enumerate(raw_keywords):
            if not isinstance(kw, str) or not kw.strip():
                raise ValueError(f"expected_bugs[{idx}]['keywords'][{kw_idx}] must be non-empty str")
            keywords.append(kw.lower())
        validated_bugs.append((canon_file, bug_line, keywords))

    return canonical_valid_lines, validated_bugs


def parse_review_comments(completion: str) -> list[dict[str, Any]] | None:
    """Locked strict JSON output parser (exact parity with verifier_v2._parse_review_comments).

    Expected schema:
        {"comments": [{"file": "<path>", "line": <int>, "message": "<non-blank text>"}]}
    """
    if not isinstance(completion, str):
        return None
    try:
        parsed = strict_json_loads(completion)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None

    if not isinstance(parsed, dict) or set(parsed.keys()) != ALLOWED_ROOT_KEYS:
        return None
    comments = parsed["comments"]
    if not isinstance(comments, list):
        return None

    for item in comments:
        if not isinstance(item, dict) or set(item.keys()) != ALLOWED_COMMENT_KEYS:
            return None
        file_val = item["file"]
        line_val = item["line"]
        message_val = item["message"]
        if not isinstance(file_val, str) or not file_val.strip():
            return None
        if not isinstance(line_val, int) or isinstance(line_val, bool):
            return None
        if not isinstance(message_val, str) or not message_val.strip():
            return None
    return comments


def _max_cardinality_bug_matching(
    unique_comments: list[tuple[str, int, str]],
    expected_bugs: list[tuple[str, int, list[str]]],
) -> dict[tuple[str, int], int]:
    """Iterative deterministic Hopcroft-Karp bipartite matching (verifier_v2.py)."""
    n_left = len(unique_comments)
    n_right = len(expected_bugs)
    if n_left == 0 or n_right == 0:
        return {}

    bugs_by_anchor: dict[tuple[str, int], list[tuple[int, list[str]]]] = {}
    for b_idx, (b_file, b_line, b_keywords) in enumerate(expected_bugs):
        bugs_by_anchor.setdefault((b_file, b_line), []).append((b_idx, b_keywords))

    adj: list[list[int]] = [[] for _ in range(n_left)]
    for u_idx, (c_file, c_line, c_msg) in enumerate(unique_comments):
        candidates = bugs_by_anchor.get((c_file, c_line))
        if not candidates:
            continue
        c_msg_lower = c_msg.lower()
        adj[u_idx] = [
            b_idx
            for b_idx, b_keywords in candidates
            if any(kw in c_msg_lower for kw in b_keywords)
        ]

    match_left = [-1] * n_left
    match_right = [-1] * n_right
    inf = n_left + n_right + 1

    while True:
        dist = [inf] * n_left
        queue: deque[int] = deque()
        for u in range(n_left):
            if match_left[u] == -1 and adj[u]:
                dist[u] = 0
                queue.append(u)

        dist_nil = inf
        while queue:
            u = queue.popleft()
            if dist[u] >= dist_nil:
                continue
            next_dist = dist[u] + 1
            for v in adj[u]:
                next_u = match_right[v]
                if next_u == -1:
                    if next_dist < dist_nil:
                        dist_nil = next_dist
                elif dist[next_u] == inf:
                    dist[next_u] = next_dist
                    queue.append(next_u)

        if dist_nil == inf:
            break

        edge_ptr = [0] * n_left
        for start_u in range(n_left):
            if match_left[start_u] != -1 or dist[start_u] != 0:
                continue
            path_u: list[int] = [start_u]
            path_v: list[int] = []
            while path_u:
                u = path_u[-1]
                neighbors = adj[u]
                if edge_ptr[u] < len(neighbors):
                    v = neighbors[edge_ptr[u]]
                    edge_ptr[u] += 1
                    next_u = match_right[v]
                    if next_u == -1:
                        path_v.append(v)
                        for pu, pv in zip(path_u, path_v):
                            match_left[pu] = pv
                            match_right[pv] = pu
                            dist[pu] = inf
                        break
                    if dist[next_u] == dist[u] + 1:
                        path_v.append(v)
                        path_u.append(next_u)
                else:
                    dist[u] = inf
                    path_u.pop()
                    if path_v:
                        path_v.pop()

    matched_by_anchor: dict[tuple[str, int], int] = {}
    for u_idx, matched_bug in enumerate(match_left):
        if matched_bug != -1:
            anchor = (unique_comments[u_idx][0], unique_comments[u_idx][1])
            matched_by_anchor[anchor] = matched_by_anchor.get(anchor, 0) + 1
    return matched_by_anchor


def evaluate_pr_review(completion: str, ground_truth: dict[str, Any]) -> dict[str, Any]:
    """Score a single PR review completion using locked Verifier v2.0 logic."""
    valid_lines, validated_bugs = validate_ground_truth(ground_truth)
    is_clean_pr = len(validated_bugs) == 0

    comments = parse_review_comments(completion)
    if comments is None:
        return {
            "verifier_version": VERIFIER_VERSION,
            "score": -1.0,
            "schema_valid": False,
            "num_comments": 0,
            "num_noisy_comments": 0,
            "num_invalid_refs": 0,
            "num_duplicate_comments": 0,
            "num_unrelated_comments": 0,
            "duplicate_comment_count": 0,
            "unrelated_comment_count": 0,
            "num_expected_bugs": len(validated_bugs),
            "num_matched_bugs": 0,
            "is_clean_pr": is_clean_pr,
            "clean_abstention": False,
            "buggy_empty_abstention": False,
        }

    num_noisy_comments = 0
    num_invalid_refs = 0
    anchor_totals: dict[tuple[str, int], int] = {}
    unique_comment_set: set[tuple[str, int, str]] = set()

    for comment in comments:
        raw_file = comment["file"]
        c_line = comment["line"]
        c_msg = comment["message"]

        canon_file = canonicalize_relative_path(raw_file)
        noisy = is_noisy_file(canon_file if canon_file is not None else raw_file)
        invalid_ref = (
            canon_file is None
            or canon_file not in valid_lines
            or c_line not in valid_lines[canon_file]
        )
        if noisy:
            num_noisy_comments += 1
        if invalid_ref:
            num_invalid_refs += 1
        if not noisy and not invalid_ref:
            assert canon_file is not None
            anchor = (canon_file, c_line)
            anchor_totals[anchor] = anchor_totals.get(anchor, 0) + 1
            unique_comment_set.add((canon_file, c_line, c_msg))

    unique_comments = sorted(unique_comment_set)
    anchor_matched = _max_cardinality_bug_matching(unique_comments, validated_bugs)
    num_matched_bugs = sum(anchor_matched.values())

    num_duplicate_comments = 0
    num_unrelated_comments = 0
    for anchor, total_at_anchor in anchor_totals.items():
        matched_at_anchor = anchor_matched.get(anchor, 0)
        unmatched_at_anchor = total_at_anchor - matched_at_anchor
        if unmatched_at_anchor <= 0:
            continue
        if matched_at_anchor > 0:
            num_duplicate_comments += unmatched_at_anchor
        else:
            num_unrelated_comments += 1
            num_duplicate_comments += unmatched_at_anchor - 1

    clean_abstention = False
    buggy_empty_abstention = False
    if is_clean_pr:
        if len(comments) == 0:
            score = CLEAN_ABSTENTION_REWARD
            clean_abstention = True
        else:
            score = 0.0
    else:
        if len(comments) == 0:
            buggy_empty_abstention = True
        recall = num_matched_bugs / len(validated_bugs)
        score = SCHEMA_BASE_REWARD + (RECALL_MAX_REWARD * recall)

    score -= NOISY_FILE_PENALTY * num_noisy_comments
    score -= INVALID_REF_PENALTY * num_invalid_refs
    score -= DUPLICATE_SURPLUS_PENALTY * num_duplicate_comments
    score -= UNRELATED_GROUNDED_PENALTY * num_unrelated_comments

    final_score = max(-1.0, min(1.0, round(score, 6)))
    return {
        "verifier_version": VERIFIER_VERSION,
        "score": final_score,
        "schema_valid": True,
        "num_comments": len(comments),
        "num_noisy_comments": num_noisy_comments,
        "num_invalid_refs": num_invalid_refs,
        "num_duplicate_comments": num_duplicate_comments,
        "num_unrelated_comments": num_unrelated_comments,
        "duplicate_comment_count": num_duplicate_comments,
        "unrelated_comment_count": num_unrelated_comments,
        "num_expected_bugs": len(validated_bugs),
        "num_matched_bugs": num_matched_bugs,
        "is_clean_pr": is_clean_pr,
        "clean_abstention": clean_abstention,
        "buggy_empty_abstention": buggy_empty_abstention,
    }


# ---------------------------------------------------------------------------
# Alignment, Aggregation & Reporting (exact parity with eval_model.py)
# ---------------------------------------------------------------------------


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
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


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    write_text_atomic(path, payload)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    if isinstance(value, bool):
        raise ValueError(f"Malformed {source} id at index {index}: bool not allowed")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"Malformed {source} id at index {index}: {value!r}")


def _validate_prompt_value(value: Any, source: str, index: int) -> str:
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"Malformed {source} prompt at index {index}: {value!r}")


def align_predictions(
    eval_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> list[str]:
    """Strictly align prediction rows 1-to-1 with eval rows (exact parity with eval_model.py)."""
    if len(eval_rows) == 0:
        raise ValueError("Eval dataset is empty.")
    if len(pred_rows) != len(eval_rows):
        raise ValueError(
            f"Prediction count ({len(pred_rows)}) != eval set count ({len(eval_rows)})."
        )

    eval_all_id = all("id" in r for r in eval_rows)
    pred_all_id = all("id" in r for r in pred_rows)
    eval_any_id = any("id" in r for r in eval_rows)
    pred_any_id = any("id" in r for r in pred_rows)
    if eval_any_id != eval_all_id or pred_any_id != pred_all_id:
        raise ValueError("Inconsistent 'id' key presence across rows.")

    eval_all_prompt = all("prompt" in r for r in eval_rows)
    pred_all_prompt = all("prompt" in r for r in pred_rows)
    eval_any_prompt = any("prompt" in r for r in eval_rows)
    pred_any_prompt = any("prompt" in r for r in pred_rows)
    if eval_any_prompt != eval_all_prompt or pred_any_prompt != pred_all_prompt:
        raise ValueError("Inconsistent 'prompt' key presence across rows.")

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
        raise ValueError("Keyed inputs require a complete shared alignment key ('id' or 'prompt').")

    if shared_id:
        eval_id_set: set[str | int] = set()
        for idx, row in enumerate(eval_rows):
            rid = _validate_id_value(row["id"], "eval", idx)
            if rid in eval_id_set:
                raise ValueError(f"Duplicate eval id: {rid!r}")
            eval_id_set.add(rid)
        pred_by_id: dict[str | int, tuple[int, dict[str, Any]]] = {}
        for idx, row in enumerate(pred_rows):
            rid = _validate_id_value(row["id"], "prediction", idx)
            if rid in pred_by_id:
                raise ValueError(f"Duplicate prediction id: {rid!r}")
            pred_by_id[rid] = (idx, row)
        if set(pred_by_id.keys()) != eval_id_set:
            raise ValueError("Prediction ID alignment mismatch.")
        aligned: list[str] = []
        for eval_row in eval_rows:
            pred_idx, pred_row = pred_by_id[eval_row["id"]]
            if shared_prompt and pred_row["prompt"] != eval_row["prompt"]:
                raise ValueError(f"Prompt mismatch for aligned id {eval_row['id']!r}.")
            aligned.append(_extract_completion(pred_row, pred_idx))
        return aligned

    if shared_prompt:
        pred_by_prompt = {row["prompt"]: (idx, row) for idx, row in enumerate(pred_rows)}
        if len(pred_by_prompt) != len(eval_rows):
            raise ValueError("Duplicate or mismatched prediction prompts.")
        return [
            _extract_completion(pred_by_prompt[r["prompt"]][1], pred_by_prompt[r["prompt"]][0])
            for r in eval_rows
        ]

    return [_extract_completion(r, i) for i, r in enumerate(pred_rows)]


def evaluate_predictions_rows(
    eval_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute aggregate Verifier v2.0 metrics + abstention-collapse diagnostics."""
    completions = align_predictions(eval_rows, pred_rows)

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
    total_buggy_prs = 0
    total_buggy_empty_abstentions = 0

    for idx, (eval_row, completion) in enumerate(zip(eval_rows, completions)):
        gt = eval_row.get("ground_truth")
        row_id = eval_row.get("id", f"row-{idx}")
        if not isinstance(gt, dict):
            raise ValueError(f"Invalid ground_truth at eval index {idx} (id={row_id!r})")
        res = evaluate_pr_review(completion, gt)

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
        else:
            total_buggy_prs += 1
            if res["buggy_empty_abstention"]:
                total_buggy_empty_abstentions += 1

    mean_reward = total_reward / total_examples
    schema_validity_pct = (valid_schema_count / total_examples) * 100.0
    invalid_ref_rate_pct = (
        (total_invalid_refs / total_comments) * 100.0 if total_comments > 0 else 0.0
    )
    line_validity_pct = 100.0 - invalid_ref_rate_pct
    bug_recall_pct = (
        (total_matched_bugs / total_expected_bugs) * 100.0 if total_expected_bugs > 0 else 100.0
    )
    clean_abstention_pct = (
        (total_clean_abstentions / total_clean_prs) * 100.0 if total_clean_prs > 0 else None
    )
    buggy_empty_rate_pct = (
        (total_buggy_empty_abstentions / total_buggy_prs) * 100.0 if total_buggy_prs > 0 else 0.0
    )

    return {
        "verifier_version": VERIFIER_VERSION,
        "num_examples": total_examples,
        "mean_reward": round(mean_reward, 4),
        "schema_validity_pct": round(schema_validity_pct, 2),
        "line_validity_pct": round(line_validity_pct, 2),
        "invalid_ref_rate_pct": round(invalid_ref_rate_pct, 2),
        "bug_recall_pct": round(bug_recall_pct, 2),
        "clean_abstention_pct": (
            round(clean_abstention_pct, 2) if clean_abstention_pct is not None else None
        ),
        "buggy_empty_abstention_pct": round(buggy_empty_rate_pct, 2),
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
            "buggy_prs": total_buggy_prs,
            "buggy_empty_abstentions": total_buggy_empty_abstentions,
        },
    }


def format_summary_table(metrics: dict[str, Any], title: str | None = None) -> str:
    clean_str = (
        f"{metrics['clean_abstention_pct']:.2f}% "
        f"({metrics['counts']['clean_abstentions']}/{metrics['counts']['clean_prs']})"
        if metrics["clean_abstention_pct"] is not None
        else "N/A"
    )
    counts = metrics["counts"]
    rows = [
        ("Verifier Version", str(metrics.get("verifier_version", VERIFIER_VERSION))),
        ("Examples Evaluated", str(metrics["num_examples"])),
        ("Mean Reward (v2.0)", f"{metrics['mean_reward']:+.4f}"),
        (
            "Schema Validity %",
            f"{metrics['schema_validity_pct']:.2f}% ({counts['valid_schema']}/{metrics['num_examples']})",
        ),
        ("Line Validity %", f"{metrics['line_validity_pct']:.2f}%"),
        (
            "Invalid Reference Rate %",
            f"{metrics['invalid_ref_rate_pct']:.2f}% ({counts['invalid_refs']}/{counts['total_comments']})",
        ),
        (
            "Bug Recall % (v2.0)",
            f"{metrics['bug_recall_pct']:.2f}% ({counts['matched_bugs']}/{counts['expected_bugs']})",
        ),
        ("Clean-PR Abstention %", clean_str),
        (
            "Buggy-PR Empty [] %",
            f"{metrics['buggy_empty_abstention_pct']:.2f}% "
            f"({counts['buggy_empty_abstentions']}/{counts['buggy_prs']})",
        ),
        ("Duplicate Surplus Comments", str(metrics.get("duplicate_comment_count", 0))),
        ("Unrelated Grounded Comments", str(metrics.get("unrelated_comment_count", 0))),
    ]
    col1_w = max(len(label) for label, _ in rows)
    col2_w = max(len(val) for _, val in rows)
    border = f"+-{'-' * col1_w}-+-{'-' * col2_w}-+"
    header = f"| {'Metric'.ljust(col1_w)} | {'Value'.rjust(col2_w)} |"
    lines: list[str] = []
    if title:
        lines.append(f"=== {title} ===")
    lines.extend([border, header, border])
    for label, val in rows:
        lines.append(f"| {label.ljust(col1_w)} | {val.rjust(col2_w)} |")
    lines.append(border)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Telemetry & Batching Helpers (parity with admission_corrective_inference.ipynb)
# ---------------------------------------------------------------------------


def build_length_sorted_batches(texts: list[str], batch_size: int) -> list[list[int]]:
    """Group prompt indices by character length descending to minimize padding waste."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def token_outcome(
    token_ids: list[int],
    eos_token_ids: set[int],
    cap: int,
) -> dict[str, Any]:
    if not token_ids or len(token_ids) > cap:
        raise ValueError(f"Unexpected generated token count: {len(token_ids)} (cap={cap})")
    for idx, tid in enumerate(token_ids):
        if tid in eos_token_ids:
            return {"generated_token_count": idx + 1, "termination_reason": "eos"}
    reason = "max_new_tokens" if len(token_ids) == cap else "other_stop"
    return {"generated_token_count": len(token_ids), "termination_reason": reason}


def verify_prediction_keys(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> None:
    def keys(values: list[dict[str, Any]]) -> list[tuple[type, Any, Any]]:
        return [(type(r["id"]), r["id"], r["prompt"]) for r in values]

    if keys(rows) != keys(records):
        raise ValueError("Prediction output differs from original eval IDs, prompts, or order.")


def slugify_model_id(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_").lower()


# ---------------------------------------------------------------------------
# Google Drive & Path Resolution
# ---------------------------------------------------------------------------


def maybe_mount_google_drive(mount_requested: bool, paths: list[Path | None]) -> None:
    """Mount Google Drive in Colab when requested or when target paths live under /content/drive."""
    needs_drive = mount_requested or any(
        p is not None and str(p).startswith("/content/drive") for p in paths
    )
    if not needs_drive:
        return
    drive_mount = Path("/content/drive/MyDrive")
    if drive_mount.exists():
        return
    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError:
        if mount_requested:
            print(
                "[warn] --mount-drive specified, but not running inside Google Colab; skipping mount.",
                file=sys.stderr,
            )
        return
    print("[info] Mounting Google Drive at /content/drive ...")
    drive.mount("/content/drive")


def resolve_eval_data_path(eval_data_arg: str | None, drive_root: Path | None) -> Path:
    candidates: list[Path] = []
    if eval_data_arg:
        p = Path(eval_data_arg)
        candidates.append(p)
        if drive_root is not None and not p.is_absolute():
            candidates.append(drive_root / p)
    else:
        candidates.append(Path("data/private/eval_heldout.jsonl"))
        if drive_root is not None:
            candidates.append(drive_root / "data/private/eval_heldout.jsonl")
            candidates.append(drive_root / "eval_heldout.jsonl")

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not locate eval_heldout.jsonl. Tried: {tried}")


def resolve_output_dir(output_dir_arg: str | None, drive_root: Path | None) -> Path:
    if output_dir_arg:
        return Path(output_dir_arg)
    if drive_root is not None:
        return drive_root / "outputs" / "baseline_prompt_matched"
    return Path("outputs") / "baseline_prompt_matched"


# ---------------------------------------------------------------------------
# Colab L4 Inference Runner
# ---------------------------------------------------------------------------


def run_model_evaluation(
    model_id: str,
    eval_rows: list[dict[str, Any]],
    eval_data_path: Path,
    eval_data_sha: str,
    model_output_dir: Path,
    *,
    revision: str | None = None,
    adapter_dir: str | None = None,
    batch_size: int = 4,
    max_input_tokens: int = 2048,
    max_new_tokens: int = 384,
    precision: str = "bf16",
    attn_implementation: str = "sdpa",
    allow_truncation: bool = False,
) -> dict[str, Any]:
    """Run greedy prompt-matched inference on Colab L4 and score with locked Verifier v2.0."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for model inference. Use --dry-run on CPU to test prompt/parser."
        )

    device_name = torch.cuda.get_device_name(0)
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"GPU {device_name} does not support native BF16. Pass --precision fp16.")
        torch_dtype = torch.bfloat16
    elif precision == "fp16":
        torch_dtype = torch.float16
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    print(
        f"\n[info] Loading {model_id} (rev={revision or 'default'}, precision={precision}, "
        f"attn={attn_implementation}, GPU={device_name})"
    )
    t_start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError(f"Tokenizer for {model_id} has neither pad_token_id nor eos_token_id.")
        tokenizer.pad_token = tokenizer.eos_token

    # Apply locked corrective prompt transformation & verify token lengths before loading weights
    formatted_prompts: list[str] = []
    max_seen_tokens = 0
    for row in eval_rows:
        raw_messages = extract_prompt_messages(row)
        transformed_messages = transform_messages(raw_messages, is_noisy_file)
        prompt_text = tokenizer.apply_chat_template(
            transformed_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        token_len = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        max_seen_tokens = max(max_seen_tokens, token_len)
        if token_len > max_input_tokens and not allow_truncation:
            raise RuntimeError(
                f"Transformed prompt for row {row['id']!r} has {token_len} tokens > "
                f"max_input_tokens={max_input_tokens}. Increase --max-input-tokens or pass --allow-truncation."
            )
        formatted_prompts.append(prompt_text)

    print(
        f"[info] Prepared {len(formatted_prompts)} corrective prompts "
        f"(max_tokens={max_seen_tokens}/{max_input_tokens})."
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        device_map="auto",
    )
    if adapter_dir:
        from peft import PeftModel

        print(f"[info] Loading LoRA adapter from {adapter_dir}")
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    # Collect valid EOS token IDs for telemetry
    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in gen_eos)

    batches = build_length_sorted_batches(formatted_prompts, batch_size)
    completions: list[str | None] = [None] * len(eval_rows)
    telemetry_records: list[dict[str, Any] | None] = [None] * len(eval_rows)

    with torch.inference_mode():
        for b_idx, indices in enumerate(batches, start=1):
            batch_texts = [formatted_prompts[i] for i in indices]
            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=allow_truncation,
                max_length=max_input_tokens,
                add_special_tokens=False,
            ).to(model.device)

            input_width = encoded["input_ids"].shape[1]
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            gen_tokens = generated[:, input_width:]
            decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

            for idx, text, tok_ids in zip(indices, decoded, gen_tokens.tolist()):
                completions[idx] = text.strip()
                outcome = token_outcome(tok_ids, eos_ids, max_new_tokens)
                telemetry_records[idx] = {
                    "id": eval_rows[idx]["id"],
                    "transformed_prompt_sha256": hashlib.sha256(
                        formatted_prompts[idx].encode("utf-8")
                    ).hexdigest(),
                    **outcome,
                }

            if b_idx % 5 == 0 or b_idx == len(batches):
                done = min(b_idx * batch_size, len(eval_rows))
                print(f"[info] {model_id}: {done}/{len(eval_rows)} examples ({time.time() - t_start:.1f}s)")

    # Free GPU memory before scoring / next model
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    if any(c is None for c in completions) or any(t is None for t in telemetry_records):
        raise RuntimeError("Missing completion or telemetry entry after inference.")

    pred_rows = [
        {
            "id": row["id"],
            "prompt": row["prompt"],
            "completion": comp,
        }
        for row, comp in zip(eval_rows, completions)
    ]
    verify_prediction_keys(eval_rows, pred_rows)

    telemetry_list = [t for t in telemetry_records if t is not None]
    term_counts = dict(collections.Counter(r["termination_reason"] for r in telemetry_list))
    elapsed_sec = round(time.time() - t_start, 2)

    metrics = evaluate_predictions_rows(eval_rows, pred_rows)
    inference_meta = {
        "model_id": model_id,
        "model_revision": revision,
        "adapter_dir": adapter_dir,
        "eval_data": str(eval_data_path),
        "eval_data_sha256": eval_data_sha,
        "num_examples": len(eval_rows),
        "precision": precision,
        "attn_implementation": attn_implementation,
        "batch_size": batch_size,
        "max_input_tokens": max_input_tokens,
        "max_seen_input_tokens": max_seen_tokens,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "corrective_instruction_sha256": hashlib.sha256(
            CORRECTIVE_INSTRUCTION.encode("utf-8")
        ).hexdigest(),
        "gpu": device_name,
        "termination_counts": term_counts,
        "elapsed_seconds": elapsed_sec,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    model_output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(model_output_dir / "predictions.jsonl", pred_rows)
    write_jsonl_atomic(model_output_dir / "generation_telemetry.jsonl", telemetry_list)
    write_text_atomic(model_output_dir / "inference.json", json.dumps(inference_meta, indent=2) + "\n")
    write_text_atomic(model_output_dir / "metrics.json", json.dumps(metrics, indent=2) + "\n")

    print("\n" + format_summary_table(metrics, title=model_id))
    print(f"Termination counts: {term_counts}")
    print(f"Saved artifacts to: {model_output_dir}")

    return {"inference": inference_meta, "metrics": metrics}


# ---------------------------------------------------------------------------
# CPU Dry-Run Verification (Prompt Transform + Parser + Scorer)
# ---------------------------------------------------------------------------


def run_dry_run(eval_rows: list[dict[str, Any]], eval_data_path: Path) -> None:
    """Validate prompt transformation, ground truth, and parser/scorer without a GPU."""
    transformed_samples: list[str] = []
    clean_prs = 0
    buggy_prs = 0
    total_bugs = 0

    for row in eval_rows:
        msgs = extract_prompt_messages(row)
        t_msgs = transform_messages(msgs, is_noisy_file)
        transformed_samples.append(t_msgs[1]["content"])
        _, bugs = validate_ground_truth(row["ground_truth"])
        if len(bugs) == 0:
            clean_prs += 1
        else:
            buggy_prs += 1
            total_bugs += len(bugs)

    # Verify locked parser & scorer on all-empty [] predictions (sanity check)
    empty_preds = [
        {"id": r["id"], "prompt": r["prompt"], "completion": '{"comments": []}'}
        for r in eval_rows
    ]
    empty_metrics = evaluate_predictions_rows(eval_rows, empty_preds)

    # Verify strict parser rejects markdown-fenced JSON & malformed keys
    assert parse_review_comments('```json\n{"comments": []}\n```') is None
    assert parse_review_comments('{"comments": [], "extra": 1}') is None
    assert parse_review_comments('{"comments": [{"file": "a.py", "line": true, "message": "x"}]}') is None
    assert parse_review_comments('{"comments": [{"file": "a.py", "line": 10, "message": "bug"}]}') == [
        {"file": "a.py", "line": 10, "message": "bug"}
    ]

    print(f"[dry-run OK] Dataset: {eval_data_path}")
    print(f"  Rows: {len(eval_rows)} (buggy_prs={buggy_prs}, clean_prs={clean_prs}, expected_bugs={total_bugs})")
    print(f"  All {len(transformed_samples)} prompts passed locked corrective diff annotation.")
    print(
        f"  Corrective instruction SHA-256: "
        f"{hashlib.sha256(CORRECTIVE_INSTRUCTION.encode('utf-8')).hexdigest()[:16]}..."
    )
    print("\n" + format_summary_table(empty_metrics, title="Dry-Run Sanity Check (All-Empty [])"))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Colab L4 prompt-matched baseline evaluator for Halo Security PR Reviewer."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="HuggingFace model IDs or local paths to evaluate sequentially.",
    )
    parser.add_argument(
        "--revisions",
        nargs="*",
        default=[],
        help="Optional model=revision pins (e.g. Qwen/Qwen3-4B-Instruct-2507=cdbee75...).",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default=None,
        help="Optional LoRA adapter directory (only valid when evaluating a single model).",
    )
    parser.add_argument(
        "--drive-root",
        type=str,
        default=None,
        help="Optional Google Drive project root (e.g. /content/drive/MyDrive/halo-sec-reviewer).",
    )
    parser.add_argument(
        "--mount-drive",
        action="store_true",
        help="Mount Google Drive at /content/drive when running inside Google Colab.",
    )
    parser.add_argument(
        "--eval-data",
        type=str,
        default=None,
        help="Path to eval_heldout.jsonl (defaults to data/private/eval_heldout.jsonl or under --drive-root).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for predictions, telemetry, and metrics (defaults to <drive-root>/outputs/baseline_prompt_matched or outputs/baseline_prompt_matched).",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Inference batch size (default: 4).")
    parser.add_argument("--max-input-tokens", type=int, default=2048, help="Max prompt tokens (default: 2048).")
    parser.add_argument("--max-new-tokens", type=int, default=384, help="Max generated tokens (default: 384).")
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp16"),
        default="bf16",
        help="Model precision on GPU (default: bf16 for Colab L4).",
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="sdpa",
        help="Transformers attention implementation (default: sdpa).",
    )
    parser.add_argument(
        "--allow-truncation",
        action="store_true",
        help="Allow prompt truncation if a transformed prompt exceeds --max-input-tokens.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only verification of dataset, locked corrective prompt transform, and parser/scorer.",
    )
    parser.add_argument(
        "--score-only",
        type=str,
        default=None,
        help="Score an existing predictions.jsonl against --eval-data without running GPU inference.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    drive_root = Path(args.drive_root) if args.drive_root else None
    maybe_mount_google_drive(
        args.mount_drive,
        [
            drive_root,
            Path(args.eval_data) if args.eval_data else None,
            Path(args.output_dir) if args.output_dir else None,
        ],
    )

    eval_data_path = resolve_eval_data_path(args.eval_data, drive_root)
    eval_rows = load_jsonl(eval_data_path)
    eval_data_sha = sha256_file(eval_data_path)

    if args.dry_run:
        run_dry_run(eval_rows, eval_data_path)
        return

    if args.score_only:
        pred_rows = load_jsonl(args.score_only)
        metrics = evaluate_predictions_rows(eval_rows, pred_rows)
        print(format_summary_table(metrics, title=f"Score-Only: {args.score_only}"))
        return

    if args.adapter_dir and len(args.models) != 1:
        raise ValueError("--adapter-dir can only be used when evaluating a single model.")

    rev_map: dict[str, str] = {}
    for item in args.revisions:
        if "=" not in item:
            raise ValueError(f"Invalid --revisions entry (expected model=rev): {item!r}")
        m_name, m_rev = item.split("=", 1)
        rev_map[m_name.strip()] = m_rev.strip()

    output_dir = resolve_output_dir(args.output_dir, drive_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "eval_data": str(eval_data_path),
        "eval_data_sha256": eval_data_sha,
        "num_examples": len(eval_rows),
        "verifier_version": VERIFIER_VERSION,
        "models": {},
    }

    for model_id in args.models:
        slug = slugify_model_id(model_id)
        result = run_model_evaluation(
            model_id=model_id,
            eval_rows=eval_rows,
            eval_data_path=eval_data_path,
            eval_data_sha=eval_data_sha,
            model_output_dir=output_dir / slug,
            revision=rev_map.get(model_id),
            adapter_dir=args.adapter_dir,
            batch_size=args.batch_size,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            precision=args.precision,
            attn_implementation=args.attn_implementation,
            allow_truncation=args.allow_truncation,
        )
        summary["models"][model_id] = result

    summary_path = output_dir / "comparison_summary.json"
    write_text_atomic(summary_path, json.dumps(summary, indent=2) + "\n")
    print(f"\n[done] Wrote combined comparison summary to: {summary_path}")


if __name__ == "__main__":
    main()
