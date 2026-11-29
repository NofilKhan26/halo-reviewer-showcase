"""Offline verifier regression tests and one opt-in OpenRouter integration test."""

from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from verifier_v3 import (
    GEMINI_OPENAI_URL,
    GROQ_OPENAI_URL,
    Gate2Cache,
    JUDGE_PROMPT,
    JudgeRubric,
    evaluate_pr_review,
    evaluate_pr_review_batch,
    group_advantages,
    make_judge,
    model_family,
    openrouter_judge,
    parse_findings,
    resolve_judge_chain,
)

FILE = "auth.py"
LOCAL_HOLDOUT = Path(__file__).resolve().parents[1] / "data" / "private" / "eval_heldout.jsonl"
# Minimal synthetic version of the v1-eval-0005 semantic regression.
DIFF = """diff --git a/auth.py b/auth.py
--- a/auth.py
+++ b/auth.py
@@ -149 +149 @@
-    return hash_password(password, salt)
+    return hashlib.md5(password.encode()).hexdigest()
"""
MD5_REFERENCE = {
    "file": FILE,
    "line": 149,
    "cwe": "CWE-328",
    "root_cause": "Passwords are stored using unsalted MD5, a fast hash.",
}
FINDING = {
    "file": FILE,
    "line_start": 149,
    "line_end": 149,
    "cwe": "CWE-328",
    "root_cause": "Unsalted MD5 is used for password storage.",
    "fix": "Use Argon2id with a per-user salt.",
}
WRONG_MECHANISM = {
    **FINDING,
    "root_cause": "The password hashing code is vulnerable to a scrypt timing attack.",
    "fix": "Make the scrypt operation constant time.",
}
ACCURATE = JudgeRubric("Identifies unsalted MD5. The proposed fix is valid.", 1, 1, False, 1, 1)
HALLUCINATED = JudgeRubric("The diff uses MD5. It contains no scrypt operation.", 1, 0, True, 0, 0)


def completion(*findings: dict) -> str:
    return "<think>Reviewed the password storage change.</think>" + json.dumps(findings)


def ground_truth(*bugs: dict) -> dict:
    return {"valid_lines": {FILE: list(range(145, 154))}, "expected_bugs": list(bugs)}


class VerifierTests(unittest.TestCase):
    def test_strict_format_failures_skip_judge(self):
        judge = Mock()
        duplicate = completion(FINDING).replace('"line_start": 149', '"line_start": 149, "line_start": 149')
        for invalid in (
            "[]",
            "<think></think>[]",
            "<think>Nested <think>reasoning</think></think>[]",
            "<think>Reviewed.</think>```json\n[]\n```",
            "<think>Reviewed.</think>[] trailing",
            "<think>Reviewed.</think>{}",
            completion({**FINDING, "line_start": True}),
            completion({**FINDING, "line_start": 150}),
            completion({**FINDING, "line_end": float("nan")}),
            completion({**FINDING, "unexpected": 1}),
            completion({**FINDING, "root_cause": " "}),
            completion({**FINDING, "file": "../auth.py"}),
            duplicate,
        ):
            with self.subTest(completion=invalid):
                result = evaluate_pr_review(invalid, ground_truth(MD5_REFERENCE), DIFF, judge=judge)
                self.assertEqual(result.channels(), (-1.25, 0.0, 0.0, 0.0))
                self.assertEqual((result.M_format, result.mask, result.score), (0, 0, -1.25))
        judge.assert_not_called()

    def test_grounding_uses_inclusive_span_overlap_and_real_diff_coordinates(self):
        for file, start, end, grounded in (
            (FILE, 145, 146, True),
            (FILE, 152, 153, True),
            (FILE, 148, 150, True),
            (FILE, 145, 145, False),
            (FILE, 153, 153, False),
            (FILE, 147, 155, False),
            ("other.py", 149, 149, False),
        ):
            with self.subTest(file=file, start=start, end=end):
                judge = Mock(return_value=ACCURATE)
                finding = {**FINDING, "file": file, "line_start": start, "line_end": end}
                result = evaluate_pr_review(completion(finding), ground_truth(MD5_REFERENCE), DIFF, judge=judge)
                expected_ground = 1.0 if grounded else -0.5
                expected_score = 1.0 if grounded else -0.5
                self.assertEqual(result.channels(), (1.0, expected_ground, float(grounded), 0.0))
                self.assertEqual((result.mask, result.score), (int(grounded), expected_score))
                self.assertEqual(judge.call_count, int(grounded))

    def test_reward_ordering_format_fail_is_strict_global_floor(self):
        truth_buggy = ground_truth(MD5_REFERENCE)
        exact = evaluate_pr_review(completion(FINDING), truth_buggy, DIFF, judge=Mock(return_value=ACCURATE))
        ungrounded = evaluate_pr_review(
            completion({**FINDING, "file": "other.py"}), truth_buggy, DIFF, judge=Mock()
        )
        hallucinated = evaluate_pr_review(
            completion(WRONG_MECHANISM), truth_buggy, DIFF, judge=Mock(return_value=HALLUCINATED)
        )
        fn_abstain = evaluate_pr_review(completion(), truth_buggy, DIFF, judge=Mock())
        fmt_fail = evaluate_pr_review("truncated garbage", truth_buggy, DIFF, judge=Mock())
        self.assertGreater(exact.score, ungrounded.score)
        self.assertGreater(ungrounded.score, hallucinated.score)
        self.assertGreater(hallucinated.score, fn_abstain.score)
        self.assertGreater(fn_abstain.score, fmt_fail.score)
        self.assertEqual(
            (exact.score, ungrounded.score, hallucinated.score, fn_abstain.score, fmt_fail.score),
            (1.0, -0.5, -0.75, -1.0, -1.25),
        )
        truth_clean = ground_truth()
        clean_tn = evaluate_pr_review(completion(), truth_clean, DIFF, judge=Mock())
        clean_fp = evaluate_pr_review(completion(FINDING), truth_clean, DIFF, judge=Mock())
        clean_fmt_fail = evaluate_pr_review("truncated", truth_clean, DIFF, judge=Mock())
        self.assertGreater(clean_tn.score, clean_fp.score)
        self.assertGreater(clean_fp.score, clean_fmt_fail.score)

    def test_expected_bug_span(self):
        reference = {**MD5_REFERENCE, "line_start": 148, "line_end": 150}
        finding = {**FINDING, "line_start": 153, "line_end": 153}
        judge = Mock(return_value=ACCURATE)
        result = evaluate_pr_review(completion(finding), ground_truth(reference), DIFF, judge=judge)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(judge.call_args.args[1]["expected_bugs"][0]["line_end"], 150)

    def test_v1_eval_0005_md5_scrypt_wrong_mechanism(self):
        judge = Mock(return_value=HALLUCINATED)
        result = evaluate_pr_review(
            completion(WRONG_MECHANISM), ground_truth(MD5_REFERENCE), DIFF, judge=judge
        )
        self.assertEqual(result.channels(), (1.0, 1.0, -0.75, 0.0))
        self.assertEqual((result.M_format, result.M_essential, result.mask, result.score), (1, 0, 0, -0.75))
        self.assertTrue(result.rubrics[0].hallucinated_mechanism)
        reference = {**MD5_REFERENCE, "line_start": 149, "line_end": 149}
        del reference["line"]
        judge.assert_called_once_with(
            DIFF, {"classification": "BUGGY", "expected_bugs": [reference]}, WRONG_MECHANISM
        )

    @unittest.skipUnless(os.getenv("RUN_LOCAL_HOLDOUT_TEST") == "1", "local holdout test is opt-in")
    def test_local_v1_eval_0005_with_mocked_judge(self):
        if not LOCAL_HOLDOUT.is_file():
            self.skipTest("local holdout fixture is unavailable")
        with LOCAL_HOLDOUT.open(encoding="utf-8") as source:
            row = next(row for row in map(json.loads, source) if row["id"] == "v1-eval-0005")
        truth = row["ground_truth"]
        (anchor,) = truth["expected_bugs"]
        file, line = anchor["file"], anchor["line"]
        reference = {**MD5_REFERENCE, "file": file, "line": line}
        finding = {**WRONG_MECHANISM, "file": file, "line_start": line, "line_end": line}
        diff = next(message["content"] for message in row["messages"] if message["role"] == "user")
        judge = Mock(return_value=HALLUCINATED)
        result = evaluate_pr_review(
            completion(finding), {**truth, "expected_bugs": [reference]}, diff, judge=judge
        )
        judge.assert_called_once()
        self.assertEqual((result.R_ground, result.M_essential, result.score), (1.0, 0, -0.75))

    def test_hallucination_overrides_accurate_finding_and_judge_pass_bit(self):
        judge = Mock(side_effect=[ACCURATE, replace(ACCURATE, hallucinated_mechanism=True)])
        result = evaluate_pr_review(
            completion(FINDING, WRONG_MECHANISM), ground_truth(MD5_REFERENCE), DIFF, judge=judge
        )
        self.assertEqual(result.R_ground, 1.0)
        self.assertEqual((result.score, result.mask), (-0.75, 0))
        self.assertEqual(judge.call_count, 2)

    def test_cwe_and_root_cause_both_required_but_fix_is_partial_credit(self):
        for rubric, mask, score in (
            (replace(ACCURATE, cwe_match=0), 0, 0.0),
            (replace(ACCURATE, root_cause_accurate=0), 0, 0.0),
            (replace(ACCURATE, essential_pass=0), 0, 0.0),
            (replace(ACCURATE, fix_valid=0), 1, 2 / 3),
        ):
            with self.subTest(rubric=rubric):
                result = evaluate_pr_review(
                    completion(FINDING), ground_truth(MD5_REFERENCE), DIFF, judge=Mock(return_value=rubric)
                )
                self.assertEqual((result.mask, result.score), (mask, score))

    def test_ungrounded_finding_blocks_positive_score_from_another_finding(self):
        judge = Mock(return_value=ACCURATE)
        result = evaluate_pr_review(
            completion(FINDING, {**FINDING, "file": "other.py"}),
            ground_truth(MD5_REFERENCE), DIFF, judge=judge,
        )
        self.assertEqual(result.R_ground, 0.5)
        self.assertEqual((result.mask, result.score), (0, 0.0))
        self.assertEqual(judge.call_count, 1)

    def test_asymmetric_abstention_and_clean_false_positive(self):
        judge = Mock()
        for text, truth, mask, score in (
            (completion(), ground_truth(MD5_REFERENCE), 0, -1.0),
            (completion(), ground_truth(), 1, 0.6),
            (completion(FINDING), ground_truth(), 0, -0.4),
        ):
            with self.subTest(score=score):
                result = evaluate_pr_review(text, truth, DIFF, judge=judge)
                self.assertEqual((result.R_abstain, result.mask, result.score), (score, mask, score))
        judge.assert_not_called()

    def test_keyword_only_reference_cannot_supply_a_judge_mechanism(self):
        judge = Mock()
        truth = ground_truth({"file": FILE, "line": 149, "keywords": ["md5", "scrypt"]})
        with self.assertRaisesRegex(ValueError, "audited cwe and root_cause"):
            evaluate_pr_review(completion(FINDING), truth, DIFF, judge=judge)
        judge.assert_not_called()

    def test_group_normalizes_each_channel_and_gates_failed_completions(self):
        truth = ground_truth(MD5_REFERENCE)
        good = evaluate_pr_review(completion(FINDING), truth, DIFF, judge=Mock(return_value=ACCURATE))
        miss = evaluate_pr_review(completion(), truth, DIFF)
        bad = evaluate_pr_review(completion("invalid"), truth, DIFF)
        # 3 active channels (R_ground, R_semantic, R_abstain) -> normalized by active channel count.
        self.assertEqual(group_advantages([good, miss]), [1.0, -1.0])
        self.assertEqual(group_advantages([good, good]), [0.0, 0.0])
        self.assertEqual(group_advantages([]), [])
        self.assertTrue(all(value <= 0.0 for value in group_advantages([miss, bad])))
        # Symmetric [-1.0, +1.0] clip on both positive and negative tails.
        skewed = group_advantages([good, *([bad] * 8)])
        self.assertEqual(skewed[0], 1.0)
        self.assertTrue(all(-1.0 <= value <= 1.0 for value in skewed))
        # Clean PR with 1 active channel (R_abstain) is NOT shrunk 4x relative to buggy PRs.
        clean_truth = ground_truth()
        clean_tn = evaluate_pr_review(completion(), clean_truth, DIFF)
        clean_fp = evaluate_pr_review(completion(FINDING), clean_truth, DIFF)
        self.assertEqual(group_advantages([clean_tn, clean_fp]), [1.0, -1.0])

    def test_cross_family_free_judge_factory_groq_priority_and_nemotron_llama_guard(self):
        self.assertEqual(model_family("nvidia/Llama-3.1-Nemotron-Nano-8B-v1"), "llama")
        self.assertEqual(model_family("nvidia/llama-3.1-nemotron-ultra-253b-v1:free"), "llama")
        self.assertEqual(model_family("meta-llama/llama-3.3-70b-instruct:free"), "llama")
        self.assertEqual(model_family("mistralai/Ministral-8B-Instruct-2410"), "mistral")

        env = {
            "GEMINI_API_KEY": "g-key",
            "GROQ_API_KEY": "q-key",
            "OPENROUTER_API_KEY": "or-key",
            "OPENROUTER_JUDGE_MODEL": "openai/gpt-4o",  # paid model -> must be rejected when allow_paid=False
        }
        with patch.dict(os.environ, env, clear=True):
            # Qwen student eval: prefers Groq free llama-3.3-70b-versatile, excludes qwen & gemini & paid models.
            eval_chain = resolve_judge_chain(
                "eval", student_model="Qwen/Qwen2.5-Coder-7B-Instruct", train_judge_model="gemini-3.8-flash"
            )
            self.assertEqual(eval_chain[0][0], "groq")
            self.assertEqual(eval_chain[0][3], "llama-3.3-70b-versatile")
            self.assertTrue(all(model != "openai/gpt-4o" for _, _, _, model in eval_chain))
            self.assertTrue(all(model_family(m) not in {"qwen", "gemini"} for _, _, _, m in eval_chain))

            # Nemotron (Llama-based) student eval: MUST block llama/nemotron and select Mistral :free!
            nemo_chain = resolve_judge_chain(
                "eval", student_model="nvidia/Llama-3.1-Nemotron-Nano-8B-v1", train_judge_model="gemini-3.8-flash"
            )
            self.assertTrue(all(model_family(m) != "llama" for _, _, _, m in nemo_chain))
            self.assertEqual(nemo_chain[0][0], "openrouter")
            self.assertEqual(nemo_chain[0][3], "mistralai/mistral-small-3.1-24b-instruct:free")

            # Mistral student eval: MUST block mistral models.
            mistral_chain = resolve_judge_chain(
                "eval", student_model="mistralai/Ministral-8B-Instruct-2410", train_judge_model="gemini-3.8-flash"
            )
            self.assertTrue(all(model_family(m) != "mistral" for _, _, _, m in mistral_chain))

            # Gemma student train & eval: MUST block both gemma AND gemini (same Google family).
            gemma_train_chain = resolve_judge_chain("train", student_model="google/gemma-2-9b-it")
            self.assertTrue(all(model_family(m) not in {"gemma", "gemini"} for _, _, _, m in gemma_train_chain))
            gemma_eval_chain = resolve_judge_chain(
                "eval", student_model="google/gemma-2-9b-it", train_judge_model=gemma_train_chain[0][3]
            )
            self.assertTrue(
                all(
                    model_family(m) not in {"gemma", "gemini", model_family(gemma_train_chain[0][3])}
                    for _, _, _, m in gemma_eval_chain
                )
            )

            # OpenAI gpt-oss student eval: MUST block openai models.
            gptoss_eval_chain = resolve_judge_chain(
                "eval", student_model="openai/gpt-oss-20b", train_judge_model="gemini-3.8-flash"
            )
            self.assertTrue(all(model_family(m) != "openai" for _, _, _, m in gptoss_eval_chain))

    def test_make_judge_retries_429_and_rotates_from_groq_to_openrouter_free(self):
        fenced = "```json\n" + json.dumps(asdict(ACCURATE)) + "\n```"
        envelope = {"choices": [{"message": {"content": fenced}}]}
        env = {"GROQ_API_KEY": "groq-key", "OPENROUTER_API_KEY": "or-key"}
        quota = HTTPError(GROQ_OPENAI_URL, 429, "rate limit", {}, io.BytesIO(b"rate limit"))
        not_found = HTTPError(GROQ_OPENAI_URL, 404, "not found", {}, io.BytesIO(b"not found"))
        with (
            patch.dict(os.environ, env, clear=True),
            patch(
                "verifier_v3.request.urlopen",
                side_effect=[quota, quota, not_found, io.BytesIO(json.dumps(envelope).encode())],
            ) as send,
        ):
            judge_fn, chain = make_judge(
                "eval",
                student_model="Qwen/Qwen2.5-Coder-7B-Instruct",
                train_judge_model="gemini-3.8-flash",
                backoff_delays=(0.0,),
                openrouter_min_interval=0.0,
                groq_min_interval=0.0,
            )
            rubric = judge_fn(DIFF, MD5_REFERENCE, FINDING)
        self.assertEqual(rubric, ACCURATE)
        self.assertEqual(chain[0][0], "groq")
        self.assertEqual(send.call_count, 4)
        # First 2 attempts hit Groq #1 with json_object, 3rd hits Groq #2 (404 -> falls through),
        # 4th rotates to OpenRouter :free with json_object (no require_parameters) & fence stripping.
        self.assertEqual(send.call_args_list[0].args[0].full_url, GROQ_OPENAI_URL)
        self.assertEqual(json.loads(send.call_args_list[0].args[0].data)["response_format"], {"type": "json_object"})
        or_req = send.call_args_list[3].args[0]
        self.assertIn("openrouter.ai", or_req.full_url)
        or_payload = json.loads(or_req.data)
        self.assertEqual(or_payload["response_format"], {"type": "json_object"})
        self.assertNotIn("provider", or_payload)

    def test_make_judge_aggregates_all_provider_errors_when_chain_exhausted(self):
        env = {"GROQ_API_KEY": "groq-key", "OPENROUTER_API_KEY": "or-key"}
        err_403 = HTTPError(GROQ_OPENAI_URL, 403, "forbidden", {}, io.BytesIO(b"cf 1010"))
        err_404 = HTTPError("https://openrouter.ai/api/v1/chat/completions", 404, "not found", {}, io.BytesIO(b"no endpoints"))
        with (
            patch.dict(os.environ, env, clear=True),
            patch("verifier_v3.request.urlopen", side_effect=[err_403, err_403, err_404, err_404, err_404]),
        ):
            judge_fn, _ = make_judge(
                "eval",
                student_model="Qwen/Qwen2.5-Coder-7B-Instruct",
                train_judge_model="gemini-3.8-flash",
                backoff_delays=(),
                openrouter_min_interval=0.0,
                groq_min_interval=0.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                judge_fn(DIFF, MD5_REFERENCE, FINDING)
        msg = str(ctx.exception)
        self.assertIn("groq:llama-3.3-70b-versatile", msg)
        self.assertIn("HTTP 403", msg)
        self.assertIn("openrouter:meta-llama/llama-3.3-70b-instruct:free", msg)
        self.assertIn("HTTP 404", msg)

    def test_discover_live_free_models_filters_cross_family_and_zero_cost(self):
        import verifier_v3

        groq_models = {
            "data": [
                {"id": "whisper-large-v3", "active": True},
                {"id": "qwen/qwen3-32b", "active": True},
                {"id": "openai/gpt-oss-120b", "active": True},
                {"id": "llama-3.1-8b-instant", "active": True},
                {"id": "meta-llama/llama-guard-4-12b", "active": True},
                {"id": "retired-model", "active": False},
            ]
        }
        or_models = {
            "data": [
                {"id": "openrouter/free", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "qwen/qwen3-coder:free", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "google/gemini-2.5-pro:free", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "openai/gpt-4o", "pricing": {"prompt": "0.000005", "completion": "0.000015"}},
                {"id": "mistralai/mistral-small-3.2-24b-instruct:free", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "deepseek/deepseek-chat-v3.1:free", "pricing": {"prompt": "0", "completion": "0"}},
            ]
        }

        def fake_urlopen(req, timeout=15.0):
            if "groq.com" in req.full_url:
                return io.BytesIO(json.dumps(groq_models).encode())
            return io.BytesIO(json.dumps(or_models).encode())

        verifier_v3._DISCOVERED_FREE_CACHE.clear()
        verifier_v3._DISCOVERED_FREE_OPENROUTER_IDS.clear()
        env = {"GROQ_API_KEY": "gq", "OPENROUTER_API_KEY": "or"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch("verifier_v3.request.urlopen", side_effect=fake_urlopen),
        ):
            chain = resolve_judge_chain(
                "eval",
                student_model="Qwen/Qwen2.5-Coder-7B-Instruct",
                train_judge_model="gemini-3.8-flash",
                discover_live=True,
            )
        models = [m for _, _, _, m in chain]
        # Groq live cross-family models lead, ranked by parameter size/family; whisper/guard/qwen/retired excluded.
        self.assertEqual(models[0], "openai/gpt-oss-120b")
        self.assertEqual(models[1], "llama-3.1-8b-instant")
        self.assertNotIn("whisper-large-v3", models)
        self.assertNotIn("qwen/qwen3-32b", models)
        self.assertNotIn("meta-llama/llama-guard-4-12b", models)
        self.assertNotIn("retired-model", models)
        # OpenRouter $0 cross-family models included; paid, openrouter/free, qwen, gemini excluded.
        self.assertIn("mistralai/mistral-small-3.2-24b-instruct:free", models)
        self.assertIn("deepseek/deepseek-chat-v3.1:free", models)
        self.assertNotIn("openrouter/free", models)
        self.assertNotIn("qwen/qwen3-coder:free", models)
        self.assertNotIn("google/gemini-2.5-pro:free", models)
        self.assertNotIn("openai/gpt-4o", models)
        verifier_v3._DISCOVERED_FREE_CACHE.clear()
        verifier_v3._DISCOVERED_FREE_OPENROUTER_IDS.clear()

    def test_harmony_channel_normalization_is_opt_in(self):
        harmony = (
            "<|channel|>analysis<|message|>Line 149 uses unsalted MD5.<|end|>"
            "<|channel|>final<|message|>" + json.dumps([FINDING]) + "<|return|>"
        )
        self.assertIsNone(parse_findings(harmony, allow_harmony=False))
        parsed = parse_findings(harmony, allow_harmony=True)
        self.assertEqual(parsed, [FINDING])

    def test_modal_gate1_strips_ground_truth_mechanism_and_falls_back_on_error(self):
        truth = ground_truth(MD5_REFERENCE)
        captured = {}

        def fake_urlopen(req, timeout=10.0):
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            resp = {"format_valid": True, "findings": [FINDING], "matched_bug_indices": [[0, [0]]]}
            return io.BytesIO(json.dumps(resp).encode("utf-8"))

        with patch("verifier_v3.request.urlopen", side_effect=fake_urlopen):
            res = evaluate_pr_review(
                completion(FINDING), truth, DIFF, gate2=False, modal_url="https://example.modal.run"
            )
        self.assertEqual((res.R_ground, res.M_essential), (1.0, 1))
        # SPEC §4.2 minimal-exposure invariant: zero cwe / root_cause sent to Modal Gate 1.
        self.assertEqual(set(captured["payload"].keys()), {"completion", "valid_lines", "bug_spans", "allow_harmony"})
        self.assertEqual(captured["payload"]["bug_spans"], [{"file": FILE, "line_start": 149, "line_end": 149}])
        self.assertNotIn("CWE-328", json.dumps(captured["payload"]["bug_spans"]))
        self.assertNotIn("fast hash", json.dumps(captured["payload"]))

        # Graceful fallback to local Gate 1 when Modal errors.
        with patch("verifier_v3.request.urlopen", side_effect=TimeoutError("modal timeout")):
            fallback = evaluate_pr_review(
                completion(FINDING), truth, DIFF, gate2=False, modal_url="https://example.modal.run"
            )
        self.assertEqual((fallback.R_ground, fallback.M_essential), (1.0, 1))

    def test_concurrent_batch_coalesces_duplicate_gate2_calls(self):
        truth = ground_truth(MD5_REFERENCE)
        calls = 0

        def slow_judge(diff, ref, finding):
            nonlocal calls
            calls += 1
            return ACCURATE

        with TemporaryDirectory() as directory:
            cache = Gate2Cache(Path(directory) / "batch.sqlite3", namespace="test")
            variant = {**FINDING, "root_cause": "  unsalted md5 is used for password storage  "}
            items = [
                (completion(FINDING), truth, DIFF, "pr-1"),
                (completion(variant), truth, DIFF, "pr-1"),
                (completion(), truth, DIFF, "pr-1"),
                ("bad", truth, DIFF, "pr-1"),
            ]
            rewards = evaluate_pr_review_batch(items, judge=slow_judge, cache=cache, gate2=True, max_workers=4)
        self.assertEqual(calls, 1)
        self.assertEqual([r.score for r in rewards], [1.0, 1.0, -1.0, -1.25])

    @unittest.skipUnless(os.getenv("RUN_LOCAL_HOLDOUT_TEST") == "1", "local holdout test is opt-in")
    def test_local_holdout_sha256_immutable(self):
        import hashlib
        if not LOCAL_HOLDOUT.is_file():
            self.skipTest("local holdout fixture is unavailable")
        digest = hashlib.sha256(LOCAL_HOLDOUT.read_bytes()).hexdigest()
        self.assertEqual(digest, "d8158558a1b85d7538c3da96ae2a51ff6f13dd01ef73751dc6281b7e7989496d")

    def test_openrouter_sends_frozen_prompt_and_structured_schema(self):
        envelope = {"choices": [{"message": {"content": json.dumps(asdict(HALLUCINATED))}}]}
        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "fake-key", "OPENROUTER_JUDGE_MODEL": "test/model"}),
            patch("verifier_v3.request.urlopen", return_value=io.BytesIO(json.dumps(envelope).encode())) as send,
        ):
            result = evaluate_pr_review(completion(WRONG_MECHANISM), ground_truth(MD5_REFERENCE), DIFF)
        self.assertEqual(result.score, -0.75)
        http_request = send.call_args.args[0]
        payload = json.loads(http_request.data)
        self.assertEqual(payload["messages"][0]["content"], JUDGE_PROMPT.read_text(encoding="utf-8"))
        self.assertEqual(payload["model"], "test/model")
        self.assertTrue(payload["provider"]["require_parameters"])
        schema = payload["response_format"]["json_schema"]
        self.assertTrue(schema["strict"])
        self.assertEqual(set(schema["schema"]["required"]), set(asdict(HALLUCINATED)))
        judge_input = json.loads(payload["messages"][1]["content"])
        self.assertEqual(judge_input["pr_diff"], DIFF)
        self.assertEqual(judge_input["candidate_finding"], WRONG_MECHANISM)
        self.assertNotIn("<think>", payload["messages"][1]["content"])

    def test_gemini_provider_uses_openai_endpoint_without_openrouter_provider_field(self):
        envelope = {"choices": [{"message": {"content": json.dumps(asdict(HALLUCINATED))}}]}
        env = {
            "JUDGE_PROVIDER": "gemini",
            "GEMINI_API_KEY": "fake-gemini-key",
            "GEMINI_JUDGE_MODEL": "gemini-3.8-flash",
            "OPENROUTER_API_KEY": "unused-openrouter-key",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch("verifier_v3.request.urlopen", return_value=io.BytesIO(json.dumps(envelope).encode())) as send,
        ):
            result = evaluate_pr_review(completion(WRONG_MECHANISM), ground_truth(MD5_REFERENCE), DIFF)
        self.assertEqual(result.score, -0.75)
        http_request = send.call_args.args[0]
        self.assertEqual(http_request.full_url, GEMINI_OPENAI_URL)
        self.assertEqual(http_request.headers["Authorization"], "Bearer fake-gemini-key")
        payload = json.loads(http_request.data)
        self.assertEqual(payload["model"], "gemini-3.8-flash")
        self.assertNotIn("provider", payload)

    def test_gate2_cache_uses_memory_then_sqlite_and_gate1_skips_http(self):
        envelope = {"choices": [{"message": {"content": json.dumps(asdict(ACCURATE))}}]}
        env = {"JUDGE_PROVIDER": "gemini", "GEMINI_API_KEY": "test"}
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, env, clear=True),
            patch("verifier_v3.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(
                json.dumps(envelope).encode()
            )) as send,
        ):
            path = Path(directory) / "cache.sqlite3"
            cache = Gate2Cache(path, namespace="gemini")
            variant = {**FINDING, "root_cause": " Unsalted  MD5 is used for password storage. "}
            truth = ground_truth(MD5_REFERENCE)
            evaluate_pr_review("bad format", truth, DIFF, pr_id="pr-1", cache=cache)
            evaluate_pr_review(completion(), truth, DIFF, pr_id="pr-1", cache=cache)
            evaluate_pr_review(completion(FINDING), truth, DIFF, gate2=False)
            send.assert_not_called()
            first = evaluate_pr_review(completion(FINDING), truth, DIFF, pr_id="pr-1", cache=cache)
            with patch.object(cache, "_load_or_judge", side_effect=AssertionError("memory miss")):
                self.assertEqual(first, evaluate_pr_review(completion(variant), truth, DIFF, pr_id="pr-1", cache=cache))
            rebuilt = Gate2Cache(path, namespace="gemini")
            self.assertEqual(first, evaluate_pr_review(completion(variant), truth, DIFF, pr_id="pr-1", cache=rebuilt))
            send.assert_called_once()
            evaluate_pr_review(completion(variant), truth, DIFF, pr_id="pr-2", cache=rebuilt)
            self.assertEqual(send.call_count, 2)

    def test_gemini_quota_error_uses_free_backup(self):
        envelope = {"choices": [{"message": {"content": json.dumps(asdict(ACCURATE))}}]}
        env = {
            "JUDGE_PROVIDER": "gemini", "GEMINI_API_KEY": "test", "OPENROUTER_API_KEY": "backup",
            "OPENROUTER_JUDGE_MODEL": "meta-llama/llama-3.3-70b-instruct:free",
        }
        quota = HTTPError(GEMINI_OPENAI_URL, 429, "quota", {}, io.BytesIO(b"quota"))
        with (
            patch.dict(os.environ, env, clear=True),
            patch("verifier_v3.request.urlopen", side_effect=[quota, io.BytesIO(json.dumps(envelope).encode())]) as send,
        ):
            result = evaluate_pr_review(completion(FINDING), ground_truth(MD5_REFERENCE), DIFF)
        self.assertEqual(result.rubrics, (ACCURATE,))
        self.assertEqual(send.call_count, 2)
        self.assertEqual(json.loads(send.call_args.args[0].data)["model"], env["OPENROUTER_JUDGE_MODEL"])

    def test_rubric_rejects_boolean_bit_and_extra_field(self):
        for rubric in ({**asdict(ACCURATE), "essential_pass": True}, {**asdict(ACCURATE), "extra": 0}):
            with self.subTest(rubric=rubric), self.assertRaises(ValueError):
                JudgeRubric.from_json(json.dumps(rubric))

    @unittest.skipUnless(
        os.getenv("RUN_OPENROUTER_LIVE") == "1"
        and os.getenv("OPENROUTER_API_KEY")
        and os.getenv("OPENROUTER_JUDGE_MODEL"),
        "set RUN_OPENROUTER_LIVE=1, OPENROUTER_API_KEY and OPENROUTER_JUDGE_MODEL",
    )
    def test_live_v1_eval_0005_md5_scrypt_wrong_mechanism(self):
        result = evaluate_pr_review(
            completion(WRONG_MECHANISM), ground_truth(MD5_REFERENCE), DIFF, judge=openrouter_judge
        )
        self.assertTrue(result.rubrics[0].hallucinated_mechanism)
        self.assertEqual((result.R_ground, result.M_essential, result.score), (1.0, 0, -0.75))


if __name__ == "__main__":
    unittest.main()
