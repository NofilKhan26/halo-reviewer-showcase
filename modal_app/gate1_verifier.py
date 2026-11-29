"""Serverless Modal Gate-1 verifier for Halo Security PR Reviewer (SPEC §4.1–§4.2).

Deploy on Modal's free starter tier ($30/mo credit):
    pip install modal
    modal setup
    modal deploy modal_app/gate1_verifier.py

Then copy the printed POST endpoint URL into `MODAL_GATE1_URL` (local env or Colab Secrets).
`verifier_v3.modal_gate1_check()` automatically calls this endpoint and falls back to local
deterministic Gate 1 if `MODAL_GATE1_URL` is unset or unreachable.

Security & Privacy Invariant (SPEC §4.2):
  - Minimal-exposure payload: accepts ONLY `completion`, `valid_lines`, `bug_spans`
    (`file`, `line_start`, `line_end`), and `allow_harmony`.
  - Never accepts or inspects ground-truth `cwe`, `root_cause`, `keywords`, or full PR diffs.
  - Purely deterministic: zero LLM calls, zero external network calls.
"""

from __future__ import annotations

import json
import re
from typing import Any

LINE_TOLERANCE = 3
FINDING_FIELDS = frozenset({"file", "line_start", "line_end", "cwe", "root_cause", "fix"})
ALLOWED_BUG_SPAN_FIELDS = frozenset({"file", "line_start", "line_end"})
COMPLETION_PATTERN = re.compile(r"\A\s*<think>(.*?)</think>(.*)\Z", re.DOTALL)
HARMONY_PATTERN = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>.*?<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|\Z)",
    re.DOTALL,
)
CWE_PATTERN = re.compile(r"CWE-[1-9][0-9]*")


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


def _strict_json_loads(raw: str) -> Any:
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _positive_line(value: object) -> bool:
    return type(value) is int and value > 0


def _valid_span(start: object, end: object) -> bool:
    return _positive_line(start) and _positive_line(end) and start <= end


def _has_control_char(text: str) -> bool:
    return any(ord(ch) <= 0x1F or 0x7F <= ord(ch) <= 0x9F for ch in text)


def _has_windows_drive_prefix(text: str) -> bool:
    return len(text) >= 2 and text[0].isascii() and text[0].isalpha() and text[1] == ":"


def canonicalize_relative_path(file_path: object) -> str | None:
    """Validate and canonicalize a case-sensitive Git-relative path to POSIX form."""
    if not isinstance(file_path, str):
        return None
    if _has_control_char(file_path):
        return None
    raw = file_path.strip()
    if not raw or raw.startswith("/") or raw.startswith("\\") or _has_windows_drive_prefix(raw):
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


def normalize_harmony_completion(completion: str) -> str:
    """Translate OpenAI Harmony analysis/final channels into <think>...</think>JSON."""
    if not isinstance(completion, str) or "<|channel|>" not in completion:
        return completion
    match = HARMONY_PATTERN.search(completion)
    if not match:
        return completion
    analysis, final = match.groups()
    return f"<think>{analysis.strip()}</think>{final.strip()}"


def parse_findings(completion: object, *, allow_harmony: bool = False) -> list[dict[str, Any]] | None:
    """Extract and validate findings strictly against SPEC §3 without seeing ground truth."""
    if allow_harmony and isinstance(completion, str):
        completion = normalize_harmony_completion(completion)
    match = COMPLETION_PATTERN.fullmatch(completion) if isinstance(completion, str) else None
    if not match:
        return None
    reasoning, raw_findings = match.groups()
    if not reasoning.strip() or "<think>" in reasoning:
        return None
    try:
        findings = _strict_json_loads(raw_findings)
    except (ValueError, RecursionError):
        return None
    if not isinstance(findings, list):
        return None
    for finding in findings:
        if not isinstance(finding, dict) or finding.keys() != FINDING_FIELDS:
            return None
        file = canonicalize_relative_path(finding["file"])
        if (
            file is None
            or not _valid_span(finding["line_start"], finding["line_end"])
            or not _nonblank(finding["cwe"])
            or not CWE_PATTERN.fullmatch(finding["cwe"])
            or not _nonblank(finding["root_cause"])
            or not _nonblank(finding["fix"])
        ):
            return None
        finding["file"] = file
    return findings


def _parse_valid_lines(raw_valid_lines: object) -> dict[str, set[int]]:
    if not isinstance(raw_valid_lines, dict):
        raise ValueError("valid_lines must be a mapping of file -> list[int]")
    lines_by_file: dict[str, set[int]] = {}
    for raw_file, lines in raw_valid_lines.items():
        file = canonicalize_relative_path(raw_file)
        if file is None or file in lines_by_file:
            raise ValueError("Invalid or duplicate file path in valid_lines")
        if not isinstance(lines, list) or not all(_positive_line(line) for line in lines):
            raise ValueError("valid_lines values must be lists of positive integers")
        lines_by_file[file] = set(lines)
    return lines_by_file


def _parse_bug_spans(
    raw_bug_spans: object,
    lines_by_file: dict[str, set[int]],
) -> list[dict[str, Any]]:
    if not isinstance(raw_bug_spans, list):
        raise ValueError("bug_spans must be a list of minimal-exposure spans")
    spans: list[dict[str, Any]] = []
    for span in raw_bug_spans:
        if not isinstance(span, dict):
            raise ValueError("Each bug_span entry must be an object")
        extra_keys = set(span.keys()) - ALLOWED_BUG_SPAN_FIELDS
        if extra_keys:
            raise ValueError(
                f"Minimal-exposure violation: unexpected fields in bug_spans: {sorted(extra_keys)}"
            )
        file = canonicalize_relative_path(span.get("file"))
        start = span.get("line_start")
        end = span.get("line_end")
        if file is None or file not in lines_by_file or not _valid_span(start, end):
            raise ValueError("Each bug_span requires valid file, line_start, and line_end")
        if start not in lines_by_file[file] or end not in lines_by_file[file]:
            raise ValueError("bug_span endpoints must be in valid_lines")
        spans.append({"file": file, "line_start": start, "line_end": end})
    return spans


def score_gate1_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic Gate-1 format validation and ±3-line span matching.

    Returns the exact response contract expected by `verifier_v3.evaluate_pr_review()`:
        {
            "format_valid": bool,
            "findings": list[dict] | None,
            "matched_bug_indices": list[list[int, list[int]]],
            "worker": "modal-gate1-v3",
        }
    """
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")
    completion = payload.get("completion")
    allow_harmony = bool(payload.get("allow_harmony", False))
    lines_by_file = _parse_valid_lines(payload.get("valid_lines"))
    bug_spans = _parse_bug_spans(payload.get("bug_spans"), lines_by_file)

    findings = parse_findings(completion, allow_harmony=allow_harmony)
    if findings is None:
        return {
            "format_valid": False,
            "findings": None,
            "matched_bug_indices": [],
            "worker": "modal-gate1-v3",
        }

    matched_bug_indices: list[list[Any]] = []
    if bug_spans and findings:
        for f_idx, finding in enumerate(findings):
            file = finding["file"]
            start, end = finding["line_start"], finding["line_end"]
            file_lines = lines_by_file.get(file, set())
            if start not in file_lines or end not in file_lines:
                continue
            nearby_indices = [
                b_idx
                for b_idx, bug in enumerate(bug_spans)
                if bug["file"] == file
                and start <= bug["line_end"] + LINE_TOLERANCE
                and end >= bug["line_start"] - LINE_TOLERANCE
            ]
            if nearby_indices:
                matched_bug_indices.append([f_idx, nearby_indices])

    return {
        "format_valid": True,
        "findings": findings,
        "matched_bug_indices": matched_bug_indices,
        "worker": "modal-gate1-v3",
    }


try:
    import modal
except ImportError:  # Allows offline unit testing without modal installed locally.
    modal = None


if modal is not None:
    app = modal.App("halo-sec-reviewer-gate1")
    image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")

    @app.function(image=image, timeout=30)
    @modal.fastapi_endpoint(method="POST")
    def gate1_verify(payload: dict[str, Any]) -> dict[str, Any]:
        """Serverless POST endpoint for minimal-exposure Gate-1 verification."""
        from fastapi import HTTPException

        try:
            return score_gate1_payload(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.local_entrypoint()
    def smoke() -> None:
        """Quick smoke check via `modal run modal_app/gate1_verifier.py`."""
        sample = {
            "completion": (
                "<think>Added line 10 calls yaml.load without SafeLoader.</think>"
                '[{"file":"app.py","line_start":10,"line_end":10,"cwe":"CWE-502",'
                '"root_cause":"Unsafe yaml.load deserialization.","fix":"Use yaml.safe_load."}]'
            ),
            "valid_lines": {"app.py": [10, 11, 12]},
            "bug_spans": [{"file": "app.py", "line_start": 10, "line_end": 10}],
            "allow_harmony": False,
        }
        print(json.dumps(gate1_verify.remote(sample), indent=2))
