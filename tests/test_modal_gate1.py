"""Offline parity and minimal-exposure tests for modal_app/gate1_verifier.py."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from modal_app.gate1_verifier import score_gate1_payload
from verifier_v3 import JudgeRubric, evaluate_pr_review


class _MockHTTPResponse:
    def __init__(self, body: dict):
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _MockHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class ModalGate1ParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.buggy_gt = {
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
        self.clean_gt = {
            "valid_lines": {"app/auth.py": [10, 11, 12]},
            "expected_bugs": [],
        }
        self.diff = "@@ -10,1 +10,3 @@\n+hashlib.md5(pw.encode())\n"

    def _pass_judge(self, _diff: str, _ref: dict, _finding: dict) -> JudgeRubric:
        return JudgeRubric(
            audit_reasoning="Exact CWE and mechanism match.",
            cwe_match=1,
            root_cause_accurate=1,
            hallucinated_mechanism=False,
            fix_valid=1,
            essential_pass=1,
        )

    def _assert_parity(
        self,
        completion: str,
        gt: dict,
        *,
        gate2: bool = True,
        allow_harmony: bool = False,
    ) -> None:
        captured: list[dict] = []

        def fake_urlopen(req, timeout=10.0):
            payload = json.loads(req.data.decode("utf-8"))
            captured.append(payload)
            return _MockHTTPResponse(score_gate1_payload(payload))

        local = evaluate_pr_review(
            completion,
            gt,
            self.diff,
            judge=self._pass_judge,
            gate2=gate2,
            allow_harmony=allow_harmony,
            modal_url="",
        )
        with patch("verifier_v3.request.urlopen", side_effect=fake_urlopen):
            remote = evaluate_pr_review(
                completion,
                gt,
                self.diff,
                judge=self._pass_judge,
                gate2=gate2,
                allow_harmony=allow_harmony,
                modal_url="https://example.modal.run/gate1_verify",
            )

        self.assertEqual(len(captured), 1)
        self.assertEqual(local, remote)

    def test_roundtrip_parity_across_all_reward_paths(self) -> None:
        valid_finding = (
            "<think>Line 12 hashes passwords with MD5.</think>"
            '[{"file":"./app/auth.py","line_start":15,"line_end":15,"cwe":"CWE-328",'
            '"root_cause":"Unsalted MD5 password hashing.","fix":"Use argon2id."}]'
        )
        partial_finding = (
            "<think>Two findings, one grounded and one out of range.</think>"
            '[{"file":"app/auth.py","line_start":12,"line_end":12,"cwe":"CWE-328",'
            '"root_cause":"Unsalted MD5.","fix":"Use bcrypt."},'
            '{"file":"app/auth.py","line_start":20,"line_end":20,"cwe":"CWE-328",'
            '"root_cause":"Unrelated line.","fix":"None."}]'
        )
        ungrounded = (
            "<think>Line 20 is far away.</think>"
            '[{"file":"app/auth.py","line_start":20,"line_end":20,"cwe":"CWE-328",'
            '"root_cause":"Wrong line.","fix":"Fix line 20."}]'
        )
        empty_ok = "<think>Diff looks safe.</think>[]"
        malformed = "```json\n[]\n```"
        duplicate_key = (
            "<think>Duplicate JSON key must fail.</think>"
            '[{"file":"app/auth.py","file":"app/auth.py","line_start":12,"line_end":12,'
            '"cwe":"CWE-328","root_cause":"MD5","fix":"bcrypt"}]'
        )
        harmony = (
            "<|channel|>analysis<|message|>Line 12 uses MD5.<|end|>"
            '<|channel|>final<|message|>[{"file":"app/auth.py","line_start":12,"line_end":12,'
            '"cwe":"CWE-328","root_cause":"MD5","fix":"argon2id"}]<|return|>'
        )

        for completion, gt, gate2, allow_harmony in (
            (valid_finding, self.buggy_gt, True, False),
            (valid_finding, self.buggy_gt, False, False),
            (partial_finding, self.buggy_gt, True, False),
            (ungrounded, self.buggy_gt, True, False),
            (empty_ok, self.buggy_gt, True, False),
            (empty_ok, self.clean_gt, True, False),
            (valid_finding, self.clean_gt, True, False),
            (malformed, self.buggy_gt, True, False),
            (duplicate_key, self.buggy_gt, True, False),
            (harmony, self.buggy_gt, True, True),
            (harmony, self.buggy_gt, True, False),
        ):
            with self.subTest(completion=completion[:30], gate2=gate2, allow_harmony=allow_harmony):
                self._assert_parity(completion, gt, gate2=gate2, allow_harmony=allow_harmony)

    def test_minimal_exposure_rejects_ground_truth_fields(self) -> None:
        leaky_payload = {
            "completion": "<think>Ok</think>[]",
            "valid_lines": {"app/auth.py": [12]},
            "bug_spans": [
                {
                    "file": "app/auth.py",
                    "line_start": 12,
                    "line_end": 12,
                    "cwe": "CWE-328",
                }
            ],
            "allow_harmony": False,
        }
        with self.assertRaisesRegex(ValueError, "Minimal-exposure violation"):
            score_gate1_payload(leaky_payload)


if __name__ == "__main__":
    unittest.main()
