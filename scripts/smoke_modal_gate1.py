"""Live HTTP parity & minimal-exposure smoke test for serverless Modal Gate-1.

Reads `MODAL_GATE1_URL` from the environment (never hardcodes private URLs).
Verifies:
  1. Exact parity between remote Modal Gate-1 and local `verifier_v3.evaluate_pr_review()`
     across grounded buggy, ungrounded, clean abstention, malformed JSON, and Harmony paths.
  2. SPEC §4.2 minimal-exposure enforcement: sending `cwe` or `root_cause` in `bug_spans`
     is rejected with an HTTP error (422 preferred; 500 if deployed without HTTPException wrapper).
"""

from __future__ import annotations

import json
import os
import sys
import time
from urllib import error, request

from verifier_v3 import JudgeRubric, evaluate_pr_review, modal_gate1_check


def _pass_judge(_diff: str, _ref: dict, _finding: dict) -> JudgeRubric:
    return JudgeRubric(
        audit_reasoning="Exact CWE and mechanism match.",
        cwe_match=1,
        root_cause_accurate=1,
        hallucinated_mechanism=False,
        fix_valid=1,
        essential_pass=1,
    )


def main() -> int:
    url = os.environ.get("MODAL_GATE1_URL", "").strip()
    if not url:
        print("ERROR: Set MODAL_GATE1_URL in the environment before running this smoke test.", file=sys.stderr)
        return 2

    buggy_gt = {
        "valid_lines": {"app/auth.py": [10, 11, 12, 13, 14, 15, 20]},
        "expected_bugs": [
            {
                "file": "app/auth.py",
                "line_start": 12,
                "line_end": 12,
                "cwe": "CWE-328",
                "root_cause": "Uses unsalted MD5 for password hashing.",
            }
        ],
    }
    clean_gt = {"valid_lines": {"app/auth.py": [10, 11, 12]}, "expected_bugs": []}
    diff = "@@ -10,1 +10,3 @@\n+hashlib.md5(pw.encode())\n"

    cases = [
        (
            "buggy_grounded_plus3",
            "<think>Line 12 hashes passwords with MD5.</think>"
            '[{"file":"./app/auth.py","line_start":15,"line_end":15,"cwe":"CWE-328",'
            '"root_cause":"Unsalted MD5 password hashing.","fix":"Use argon2id."}]',
            buggy_gt,
            False,
        ),
        (
            "buggy_ungrounded",
            "<think>Line 20 is far away.</think>"
            '[{"file":"app/auth.py","line_start":20,"line_end":20,"cwe":"CWE-328",'
            '"root_cause":"Wrong line.","fix":"Fix line 20."}]',
            buggy_gt,
            False,
        ),
        ("clean_abstain", "<think>Diff looks safe.</think>[]", clean_gt, False),
        ("malformed_fenced", "```json\n[]\n```", buggy_gt, False),
        (
            "harmony_buggy",
            "<|channel|>analysis<|message|>Line 12 uses MD5.<|end|>"
            '<|channel|>final<|message|>[{"file":"app/auth.py","line_start":12,"line_end":12,'
            '"cwe":"CWE-328","root_cause":"MD5","fix":"argon2id"}]<|return|>',
            buggy_gt,
            True,
        ),
    ]

    # 1. Confirm remote worker identifier directly (ensures no silent local fallback).
    t0 = time.perf_counter()
    probe = modal_gate1_check(
        "<think>Diff looks safe.</think>[]",
        {"app/auth.py": {10, 11, 12}},
        [],
        url=url,
        timeout=30.0,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if not isinstance(probe, dict) or probe.get("worker") != "modal-gate1-v3":
        print(f"FAIL: Remote worker probe returned unexpected payload: {probe!r}", file=sys.stderr)
        return 1
    print(f"[PASS] worker_probe: worker={probe['worker']} ({latency_ms:.0f} ms)")

    # 2. Exact parity across all 5 reward paths.
    for name, completion, gt, allow_harmony in cases:
        t0 = time.perf_counter()
        local = evaluate_pr_review(
            completion, gt, diff, judge=_pass_judge, gate2=True,
            allow_harmony=allow_harmony, modal_url="",
        )
        remote = evaluate_pr_review(
            completion, gt, diff, judge=_pass_judge, gate2=True,
            allow_harmony=allow_harmony, modal_url=url,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        if local != remote:
            print(f"FAIL: parity mismatch on {name}:\n  local={local}\n  remote={remote}", file=sys.stderr)
            return 1
        print(f"[PASS] parity/{name}: score={remote.score:+.2f}, channels={remote.channels()} ({ms:.0f} ms)")

    # 3. Minimal-exposure enforcement (SPEC §4.2): cwe + root_cause must be rejected.
    for forbidden_field, value in (("cwe", "CWE-328"), ("root_cause", "Unsalted MD5")):
        leaky = {
            "completion": "<think>Ok</think>[]",
            "valid_lines": {"app/auth.py": [12]},
            "bug_spans": [{"file": "app/auth.py", "line_start": 12, "line_end": 12, forbidden_field: value}],
            "allow_harmony": False,
        }
        req = request.Request(
            url,
            data=json.dumps(leaky).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with request.urlopen(req, timeout=30.0) as resp:
                body = resp.read().decode("utf-8")
            print(
                f"FAIL: minimal-exposure violation NOT rejected for {forbidden_field!r}: {body}",
                file=sys.stderr,
            )
            return 1
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code not in (400, 422, 500):
                print(f"FAIL: unexpected HTTP {exc.code} for {forbidden_field!r}: {body}", file=sys.stderr)
                return 1
            print(f"[PASS] minimal_exposure/{forbidden_field}: rejected with HTTP {exc.code} ({body[:120]})")

    print("\nALL LIVE MODAL GATE-1 CHECKS PASSED (worker + 5/5 parity + 2/2 minimal-exposure).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
