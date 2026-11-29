import unittest

import torch

from pilot_grpo import explicit_gr_backward, mo_group_advantages
from verifier_v3 import ReviewReward


class PilotGRPOTests(unittest.TestCase):
    def test_explicit_gr_uses_fp32_lora_gradients_and_zero_kl(self):
        lora_a = torch.nn.Parameter(torch.tensor([[0.4, -0.2]], dtype=torch.float32))
        lora_b = torch.nn.Parameter(torch.tensor([[0.3], [-0.1]], dtype=torch.float32))
        params = [lora_a, lora_b]
        original = [p.detach().clone() for p in params]
        frozen = torch.eye(2, dtype=torch.bfloat16)
        x = torch.tensor([[0.25, 0.5]], dtype=torch.bfloat16)

        def loss_fn():
            output = (x @ frozen).float() + (x.float() @ lora_a.T) @ lora_b.T
            return output.square().sum()

        loss = loss_fn()
        baseline = torch.autograd.grad(loss, params, create_graph=True)
        correction = torch.autograd.grad(sum(g.square().sum() for g in baseline) / 2, params)
        with self.assertRaisesRegex(ValueError, "kl_beta=0"):
            explicit_gr_backward(loss_fn, params, kl_beta=0.04)
        loss, base_norm, update_norm = explicit_gr_backward(loss_fn, params, kl_beta=0.0)
        self.assertTrue(torch.isfinite(torch.tensor([loss, base_norm, update_norm])).all())
        for parameter, prior, g, hvp in zip(params, original, baseline, correction, strict=True):
            self.assertEqual(parameter.grad.dtype, torch.float32)
            torch.testing.assert_close(parameter, prior, rtol=0, atol=0)
            torch.testing.assert_close(parameter.grad, g + 1e-3 * hvp, rtol=0, atol=2e-7)
        torch.optim.SGD(params, lr=0.01).step()
        self.assertTrue(all(not torch.equal(p, prior) for p, prior in zip(params, original, strict=True)))

    def test_explicit_gr_anisotropic_quadratic_reduces_grad_norm_and_handles_large_norm(self):
        # 2D anisotropic quadratic L(x, y) = 0.5 * (x^2 + 8 * y^2) with ||grad|| > 10.0.
        theta_vanilla = torch.nn.Parameter(torch.tensor([2.0, 5.0], dtype=torch.float32))
        theta_gr = torch.nn.Parameter(torch.tensor([2.0, 5.0], dtype=torch.float32))
        curv = torch.tensor([1.0, 8.0], dtype=torch.float32)

        def quad_loss(param: torch.Tensor) -> torch.Tensor:
            return 0.5 * (curv * param.square()).sum()

        # Baseline norm = sqrt(2^2 + 40^2) = 40.05 > 10.0 -> exercises direction_scale < 1.0 path.
        _, base_norm, update_norm = explicit_gr_backward(
            lambda: quad_loss(theta_gr), [theta_gr], gr_gamma=1e-3, gr_eps=1e-3, kl_beta=0.0
        )
        self.assertGreater(base_norm, 10.0)
        # Exact grad of L + (gamma/2)||grad L||^2 is [1*x + gamma*1^2*x, 8*y + gamma*8^2*y]
        expected_grad = torch.tensor([2.0 * (1.0 + 1e-3), 40.0 * (1.0 + 1e-3 * 8.0)], dtype=torch.float32)
        torch.testing.assert_close(theta_gr.grad, expected_grad, rtol=1e-4, atol=1e-3)
        self.assertGreater(update_norm, base_norm)

        # Verify one small descent step reduces ||grad L||^2 strictly faster than vanilla SGD.
        quad_loss(theta_vanilla).backward()
        lr = 1e-2
        with torch.no_grad():
            next_vanilla = theta_vanilla - lr * theta_vanilla.grad
            next_gr = theta_gr - lr * theta_gr.grad
        grad_norm_sq_vanilla = (curv * next_vanilla).square().sum().item()
        grad_norm_sq_gr = (curv * next_gr).square().sum().item()
        self.assertLess(grad_norm_sq_gr, grad_norm_sq_vanilla)

    def test_advantages_normalize_channels_independently_and_mask_failures(self):
        rewards = [
            ReviewReward(1, 100, M_essential=1),
            ReviewReward(1, 0, R_semantic=1, M_essential=1),
            ReviewReward(1, 100),
            ReviewReward(1, 0, R_semantic=1),
        ]
        # Active-channel average=True divides by 2 active channels (R_ground, R_semantic), clipped to [-1, 1].
        self.assertEqual(mo_group_advantages(rewards, 2), [0.0, 0.0, -0.5, -0.5])
        with self.assertRaisesRegex(ValueError, "complete groups"):
            mo_group_advantages(rewards[:3], 2)

    def test_resolve_arm_spec_and_verifier_v3_reward_batch(self):
        from scripts.run_task3_pilot import VerifierV3RewardBatch, resolve_arm_spec
        from verifier_v3 import JudgeRubric

        self.assertEqual(resolve_arm_spec("vanilla-proxy")["train_gate2"], False)
        self.assertEqual(resolve_arm_spec("vanilla-v3")["train_gate2"], True)
        self.assertEqual(resolve_arm_spec("vanilla-v3")["gr_gamma"], 0.0)
        self.assertEqual(resolve_arm_spec("explicit-gr-v3")["train_gate2"], True)
        self.assertEqual(resolve_arm_spec("explicit-gr-v3")["gr_gamma"], 1e-3)
        self.assertEqual(resolve_arm_spec("explicit-gr-v3")["multi_objective"], True)

        with self.assertRaisesRegex(ValueError, "requires audited gold refs"):
            VerifierV3RewardBatch([{"pr_id": "p1", "gold": None, "diff": ""}], judge=None, cache=None)

        row = {
            "pr_id": "p1",
            "diff": "diff --git a/a.py b/a.py\n--- a/a.py\n+++ a/a.py\n@@ -1 +1 @@\n-x\n+eval(u)\n",
            "gold": {
                "valid_lines": {"a.py": [1]},
                "expected_bugs": [{"file": "a.py", "line": 1, "cwe": "CWE-95", "root_cause": "Uses eval on input."}],
            },
        }
        rubric = JudgeRubric("Exact eval bug.", 1, 1, False, 1, 1)
        batch = VerifierV3RewardBatch([row], judge=lambda *a: rubric, cache=None, max_workers=2)
        comp_good = (
            '<think>Added line 1 runs eval.</think>'
            '[{"file": "a.py", "line_start": 1, "line_end": 1, "cwe": "CWE-95", '
            '"root_cause": "eval executes arbitrary code", "fix": "Use ast.literal_eval"}]'
        )
        scores = batch.scalar_rewards([[{"content": comp_good}], [{"content": "bad"}]], ["p1", "p1"])
        self.assertEqual(scores, [1.0, -1.25])

    def test_enforce_fp32_lora_only_upcasts_bf16_lora_and_freezes_non_lora(self):
        from scripts.run_task3_pilot import enforce_fp32_lora_only

        model = torch.nn.Module()
        model.lora_A = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16), requires_grad=True)
        model.base_norm = torch.nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        model.frozen_norm = torch.nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=False)

        enforce_fp32_lora_only(model)
        self.assertTrue(model.lora_A.requires_grad)
        self.assertEqual(model.lora_A.dtype, torch.float32)
        self.assertFalse(model.base_norm.requires_grad)
        self.assertEqual(model.base_norm.dtype, torch.bfloat16)
        self.assertFalse(model.frozen_norm.requires_grad)
        self.assertEqual(model.frozen_norm.dtype, torch.bfloat16)

    def test_pilot_prompt_uses_qwen25_coder_and_polarity_safe_two_shot_examples(self):
        from scripts.run_task3_pilot import FEW_SHOT_TURNS, MODEL, prompt
        from verifier_v3 import parse_findings

        self.assertEqual(MODEL, "Qwen/Qwen2.5-Coder-7B-Instruct")
        msgs = prompt({"annotated_diff": "```diff\n+x = 1 # [new line 1]\n```"})
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user", "assistant", "user"])
        buggy_findings = parse_findings(FEW_SHOT_TURNS[1]["content"])
        clean_fix_findings = parse_findings(FEW_SHOT_TURNS[3]["content"])
        self.assertIsNotNone(buggy_findings)
        self.assertEqual(len(buggy_findings), 1)
        self.assertEqual(clean_fix_findings, [])
        self.assertIn("-    return eval(expr)", FEW_SHOT_TURNS[2]["content"])

    def test_multipartner_helpers_fold_system_lora_targets_and_harmony_decode(self):
        from scripts.run_task3_pilot import FORMAT, decode_completion, prompt, resolve_lora_targets

        folded = prompt({"annotated_diff": "```diff\n+x = 1 # [new line 1]\n```"}, fold_system=True)
        self.assertEqual([m["role"] for m in folded], ["user", "assistant", "user", "assistant", "user"])
        self.assertTrue(folded[0]["content"].startswith(FORMAT))

        moe_stub = torch.nn.Module()
        moe_stub.q_proj = torch.nn.Linear(2, 2)
        moe_stub.v_proj = torch.nn.Linear(2, 2)
        self.assertEqual(resolve_lora_targets(moe_stub), ["q_proj", "v_proj"])

        class _FakeTok:
            pad_token_id = 0

            def decode(self, ids, skip_special_tokens=True):
                return f"skip={skip_special_tokens}:{list(ids)}"

        tok = _FakeTok()
        self.assertEqual(decode_completion(tok, [0, 5, 6], allow_harmony=False), "skip=True:[0, 5, 6]")
        self.assertEqual(decode_completion(tok, [0, 5, 6], allow_harmony=True), "skip=False:[5, 6]")
