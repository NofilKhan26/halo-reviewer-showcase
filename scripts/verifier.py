"""Deterministic verifier and dataset validator for Diff-Grounded PR Code Reviews.

Single source of truth for reward calculation (used by offline GRPO data generation
and held-out evaluation). Kept free of GPU/Halo dependencies so local CPU tests
run cleanly.
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

VERIFIER_VERSION = "2.0"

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


class _StrictJSONError(ValueError):
    """Raised when strict JSON parsing rejects duplicate keys or non-standard constants."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON object keys during parsing."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _StrictJSONError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_json_constant(constant: str) -> Any:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity)."""
    raise _StrictJSONError(f"Invalid JSON constant: {constant!r}")


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly, rejecting duplicate keys and non-standard constants.

    May raise json.JSONDecodeError, ValueError (including oversized ints and
    duplicate keys / NaN / Infinity), or RecursionError (deep nesting).
    """
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _has_control_char(text: str) -> bool:
    """Return True if text contains any C0 (0x00-0x1F) or C1 (0x7F-0x9F) control character."""
    return any(ord(ch) <= 0x1F or 0x7F <= ord(ch) <= 0x9F for ch in text)


def _has_windows_drive_prefix(text: str) -> bool:
    """Return True if text begins with a Windows drive prefix such as 'C:'."""
    return len(text) >= 2 and text[0].isascii() and text[0].isalpha() and text[1] == ":"


def canonicalize_relative_path(file_path: str) -> str | None:
    """Validate and canonicalize a case-sensitive Git-relative path to POSIX form.

    Rejects:
      - non-strings or any C0/C1 control characters (0x00-0x1F, 0x7F-0x9F) before trimming
      - empty/whitespace-only strings
      - leading '/' or '\\' (absolute/rooted paths)
      - Windows drive prefixes (e.g. 'C:...')
      - '..' path traversal segments, empty segments ('//'), or trailing slashes

    Accepts './' prefixes and '\\' separators after syntax validation and
    returns a canonical case-sensitive POSIX relative path (e.g. 'src/service.py'),
    or None if invalid.
    """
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

    segments = posix.split("/")
    canonical_parts: list[str] = []
    for seg in segments:
        if seg == "" or seg == "..":
            return None
        if seg == ".":
            continue
        canonical_parts.append(seg)

    if not canonical_parts or _has_windows_drive_prefix(canonical_parts[0]):
        return None

    return "/".join(canonical_parts)


def normalize_path(file_path: str) -> str:
    """Normalize a valid Git-relative path to canonical POSIX form.

    Raises ValueError if `file_path` is not a valid relative path.
    """
    canonical = canonicalize_relative_path(file_path)
    if canonical is None:
        raise ValueError(f"Invalid relative path: {file_path!r}")
    return canonical


def is_noisy_file(file_path: str) -> bool:
    """Return True if the path targets a noisy lockfile or build artifact."""
    if not isinstance(file_path, str) or not file_path.strip():
        return False

    canonical = canonicalize_relative_path(file_path)
    probe = canonical if canonical is not None else file_path.strip().replace("\\", "/")
    norm = probe.lower()
    if not norm:
        return False

    parts = [segment for segment in norm.split("/") if segment and segment not in (".", "..")]
    if not parts:
        return False

    filename = parts[-1]
    if filename in NOISY_FILE_NAMES:
        return True
    if any(norm.endswith(suffix) for suffix in NOISY_FILE_SUFFIXES):
        return True
    if any(segment in NOISY_DIR_SEGMENTS for segment in parts[:-1]):
        return True
    return False


def _validate_positive_line(line: Any, context: str) -> int:
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        raise ValueError(f"{context}: line must be a positive integer, got {line!r}")
    return line


def _validate_ground_truth(
    ground_truth: Any,
) -> tuple[dict[str, set[int]], list[tuple[str, int, list[str]]]]:
    """Fail-fast validation of ground_truth metadata before scoring.

    Returns (canonical_valid_lines, validated_expected_bugs).
    Raises ValueError on any malformed or inconsistent metadata.
    """
    if not isinstance(ground_truth, dict):
        raise ValueError("ground_truth must be a dictionary")

    if "valid_lines" not in ground_truth or not isinstance(ground_truth["valid_lines"], dict):
        raise ValueError("ground_truth must contain a 'valid_lines' dictionary")

    if "expected_bugs" not in ground_truth or not isinstance(ground_truth["expected_bugs"], list):
        raise ValueError(
            "ground_truth must contain an explicit 'expected_bugs' list (use [] for clean PRs)"
        )

    canonical_valid_lines: dict[str, set[int]] = {}
    for raw_path, raw_lines in ground_truth["valid_lines"].items():
        canon_path = canonicalize_relative_path(raw_path)
        if canon_path is None:
            raise ValueError(f"Invalid relative path in valid_lines: {raw_path!r}")
        if canon_path in canonical_valid_lines:
            raise ValueError(
                f"Canonical path collision in valid_lines: {raw_path!r} collides with {canon_path!r}"
            )
        if not isinstance(raw_lines, (list, tuple, set, frozenset)):
            raise ValueError(
                f"valid_lines[{raw_path!r}] must be a list/set of positive integers"
            )
        validated_lines = {
            _validate_positive_line(ln, f"valid_lines[{raw_path!r}]")
            for ln in raw_lines
        }
        canonical_valid_lines[canon_path] = validated_lines

    validated_bugs: list[tuple[str, int, list[str]]] = []
    for idx, bug in enumerate(ground_truth["expected_bugs"]):
        if not isinstance(bug, dict):
            raise ValueError(f"expected_bugs[{idx}] must be a dictionary")

        raw_file = bug.get("file")
        canon_file = canonicalize_relative_path(raw_file)
        if canon_file is None:
            raise ValueError(f"expected_bugs[{idx}]['file'] is not a valid relative path: {raw_file!r}")
        if is_noisy_file(canon_file):
            raise ValueError(f"expected_bugs[{idx}] targets a noisy file: {canon_file!r}")

        bug_line = _validate_positive_line(bug.get("line"), f"expected_bugs[{idx}]")
        if canon_file not in canonical_valid_lines or bug_line not in canonical_valid_lines[canon_file]:
            raise ValueError(
                f"expected_bugs[{idx}] anchor ({canon_file!r}, {bug_line}) is not present in valid_lines"
            )

        raw_keywords = bug.get("keywords")
        if not isinstance(raw_keywords, list) or len(raw_keywords) == 0:
            raise ValueError(f"expected_bugs[{idx}]['keywords'] must be a non-empty list of strings")

        keywords: list[str] = []
        for kw_idx, kw in enumerate(raw_keywords):
            if not isinstance(kw, str) or not kw.strip():
                raise ValueError(
                    f"expected_bugs[{idx}]['keywords'][{kw_idx}] must be a non-empty string"
                )
            keywords.append(kw.lower())

        validated_bugs.append((canon_file, bug_line, keywords))

    return canonical_valid_lines, validated_bugs


def _parse_review_comments(completion: str) -> list[dict[str, Any]] | None:
    """Parse completion JSON and validate the required review comment schema.

    Expected schema:
        {
            "comments": [
                {"file": "<path>", "line": <int>, "message": "<non-blank text>"}
            ]
        }

    Returns the list of comment dicts if valid, otherwise None.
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
    """Iterative deterministic maximum-cardinality bipartite matching (Hopcroft-Karp).

    Operates on canonically deduplicated grounded, non-noisy comments so duplicate
    copies cannot claim multiple expected bugs. Uses fully iterative BFS + explicit-stack
    DFS in fixed index order (no recursion limit risk, no input-size cap).

    Returns a mapping `{anchor: matched_bug_count}` for every anchor with >= 1 match.
    """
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
        # Phase 1: iterative BFS to build shortest augmenting-path layers.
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

        # Phase 2: iterative DFS with explicit stacks and per-phase edge pointers.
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
    """Score a PR review completion and return detailed diagnostic metrics (v2.0).

    Fail-fast metadata validation raises ValueError on corrupt ground_truth.

    Scoring rubric (clamped to [-1.0, 1.0]):
      - Return -1.0 immediately if `completion` fails strict JSON/schema validation.
      - Clean PRs (`len(expected_bugs) == 0`):
        - Empty `comments`: +1.0 (0.2 schema + 0.8 abstention).
        - Non-empty `comments`: 0.0 base before penalties.
      - Buggy PRs (`len(expected_bugs) > 0`):
        - +0.2 base + 0.8 * (matched_bugs / len(expected_bugs)) via iterative
          deterministic maximum-cardinality bipartite matching on canonically
          deduplicated grounded, non-noisy comments.
      - Penalties (both clean and buggy PRs):
        - -0.5 per noisy-file comment (`package-lock.json`, `yarn.lock`, `.min.js`, `dist/`, `build/`).
        - -0.4 per invalid file/line reference not in canonical `valid_lines`.
        - For remaining grounded, non-noisy comments not matched to a bug (mutually exclusive):
          - -0.15 per duplicate surplus comment on an already-represented `(file, line)` anchor.
          - -0.10 per unrelated grounded comment on a distinct unmatched `(file, line)` anchor.
    """
    valid_lines, validated_bugs = _validate_ground_truth(ground_truth)
    is_clean_pr = len(validated_bugs) == 0

    comments = _parse_review_comments(completion)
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

    # Canonically deduplicate and sort grounded, non-noisy comments before matching
    # so duplicate copies cannot claim multiple expected bugs and matching is order-invariant.
    unique_comments = sorted(unique_comment_set)
    anchor_matched = _max_cardinality_bug_matching(unique_comments, validated_bugs)
    num_matched_bugs = sum(anchor_matched.values())

    # Partition all surplus grounded non-noisy comments (including retained duplicates)
    # by canonical (file, line) anchor (mutually exclusive & order-independent).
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
    if is_clean_pr:
        if len(comments) == 0:
            score = CLEAN_ABSTENTION_REWARD
            clean_abstention = True
        else:
            score = 0.0
    else:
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
    }


def score_pr_review(completion: str, ground_truth: dict[str, Any]) -> float:
    """Compute a deterministic scalar reward in [-1.0, 1.0] for a PR review completion."""
    return float(evaluate_pr_review(completion, ground_truth)["score"])


def validate_offline_grpo_jsonl(path: str) -> bool:
    """Validate an Offline GRPO JSONL dataset file for Halo training.

    Every non-empty line must be a JSON object with:
      - `prompt`: non-empty string
      - `completions`: list of strings with length >= 2
      - `rewards`: list of floats/ints (not bool) of the same length as `completions`,
        with every value finite and within [-1.0, 1.0]
      - Identical completion strings within a row must have exact numeric reward equality.

    Raises ValueError on any schema or value violation; returns True if valid.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Offline GRPO file not found: {path}")

    row_count = 0
    with file_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            row_count += 1
            try:
                row = strict_json_loads(stripped)
            except (json.JSONDecodeError, ValueError, RecursionError) as exc:
                raise ValueError(f"Line {line_num}: invalid JSON ({exc})") from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_num}: expected JSON object, got {type(row).__name__}"
                )

            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Line {line_num}: 'prompt' must be a non-empty string")

            completions = row.get("completions")
            if not isinstance(completions, list) or len(completions) < 2:
                raise ValueError(
                    f"Line {line_num}: 'completions' must be a list of length >= 2"
                )
            for idx, comp in enumerate(completions):
                if not isinstance(comp, str):
                    raise ValueError(
                        f"Line {line_num}: completions[{idx}] must be a string"
                    )

            rewards = row.get("rewards")
            if not isinstance(rewards, list) or len(rewards) != len(completions):
                raise ValueError(
                    f"Line {line_num}: 'rewards' must be a list with the same length as 'completions'"
                )

            seen_completion_rewards: dict[str, float] = {}
            for idx, reward in enumerate(rewards):
                if isinstance(reward, bool) or not isinstance(reward, (int, float)):
                    raise ValueError(
                        f"Line {line_num}: rewards[{idx}] must be a float in [-1.0, 1.0]"
                    )
                try:
                    reward_f = float(reward)
                except OverflowError as exc:
                    raise ValueError(
                        f"Line {line_num}: rewards[{idx}] overflows float range (must be in [-1.0, 1.0])"
                    ) from exc
                if not math.isfinite(reward_f) or reward_f < -1.0 or reward_f > 1.0:
                    raise ValueError(
                        f"Line {line_num}: rewards[{idx}]={reward_f} is outside [-1.0, 1.0]"
                    )

                comp = completions[idx]
                if comp in seen_completion_rewards:
                    prev_reward = seen_completion_rewards[comp]
                    if prev_reward != reward_f:
                        raise ValueError(
                            f"Line {line_num}: identical completion at index {idx} has conflicting "
                            f"rewards ({prev_reward} vs {reward_f})"
                        )
                else:
                    seen_completion_rewards[comp] = reward_f

    if row_count == 0:
        raise ValueError(f"Offline GRPO file contains no records: {path}")

    return True
