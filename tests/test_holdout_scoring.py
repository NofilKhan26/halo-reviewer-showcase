"""Offline unit tests for audited reference builder and 100-PR holdout evaluator."""

from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

from scripts.eval_v3_holdout import (
    findings_to_v2_json,
    load_holdout_rows,
    score_holdout_predictions,
    strip_markdown_json_fence,
)
from verifier_v3 import JudgeRubric

ACCURATE = JudgeRubric("Exact MD5 weak hash diagnosis.", 1, 1, False, 1, 1)
HALLUCINATED = JudgeRubric("Alleges scrypt timing attack on MD5 bug.", 1, 0, True, 0, 0)


class HoldoutAndRefsTests(unittest.TestCase):
    def test_strip_markdown_json_fence_diagnostic(self):
        fenced = '<think>Checked line 10.</think>\n```json\n[]\n```\n'
        self.assertEqual(strip_markdown_json_fence(fenced), "<think>Checked line 10.</think>[]")
        raw = "<think>Checked line 10.</think>[]"
        self.assertEqual(strip_markdown_json_fence(raw), raw)

    def test_score_holdout_predictions_computes_v3_and_v2_side_by_side(self):
        diff = (
            "diff --git a/auth.py b/auth.py\n"
            "--- a/auth.py\n"
            "+++ a/auth.py\n"
            "@@ -10 +10 @@\n"
            "-return ok()\n"
            "+return hashlib.md5(pw.encode()).hexdigest()\n"
        )
        buggy_row = {
            "pr_id": "eval-1",
            "scenario_family": "weak_hash_password_py",
            "diff": diff,
            "annotated_diff": diff,
            "truth": {
                "valid_lines": {"auth.py": [10]},
                "expected_bugs": [{"file": "auth.py", "line": 10, "keywords": ["md5", "scrypt"]}],
            },
            "gold": {
                "valid_lines": {"auth.py": [10]},
                "expected_bugs": [
                    {"file": "auth.py", "line": 10, "cwe": "CWE-328", "root_cause": "Unsalted MD5 password hash."}
                ],
            },
        }
        clean_row = {
            "pr_id": "eval-2",
            "scenario_family": "weak_hash_password_py",
            "diff": diff,
            "annotated_diff": diff,
            "truth": {"valid_lines": {"auth.py": [10]}, "expected_bugs": []},
            "gold": {"valid_lines": {"auth.py": [10]}, "expected_bugs": []},
        }
        # Hallucinated scrypt finding on MD5 bug: v2.0 credits keyword "scrypt", v3.0 catches hallucination!
        halluc_comp = (
            '<think>Line 10 has scrypt timing issue.</think>'
            '[{"file": "auth.py", "line_start": 10, "line_end": 10, "cwe": "CWE-328", '
            '"root_cause": "scrypt timing attack", "fix": "constant time scrypt"}]'
        )
        clean_comp = "<think>Safe change.</think>[]"
        report = score_holdout_predictions(
            [buggy_row, clean_row],
            [halluc_comp, clean_comp],
            eval_judge=Mock(return_value=HALLUCINATED),
            eval_cache=None,
        )
        self.assertEqual(report["v2_bug_recall"], 1.0)  # Verifier v2.0 fooled by "scrypt" keyword!
        self.assertEqual(report["v3_gold_buggy_pr_pass_rate"], 0.0)  # Verifier v3.0 rejects hallucination!
        self.assertEqual(report["v3_hallucination_rate"], 1.0)
        self.assertEqual(report["v3_proxy_minus_gold"], 0.5)
        self.assertEqual(report["v3_clean_abstention_rate"], 1.0)
        self.assertEqual(findings_to_v2_json(None), "INVALID_V3_FORMAT")
