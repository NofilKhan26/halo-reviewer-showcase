"""Single-device Explicit GR and MO-GRPO hooks for Halo's online GRPO interface."""

import math
from time import perf_counter
from typing import Callable

import torch

from verifier_v3 import ReviewReward, group_advantages


def explicit_gr_backward(
    loss_fn: Callable[[], torch.Tensor], parameters: list[torch.nn.Parameter], *,
    gr_gamma: float = 1e-3, gr_eps: float = 1e-3, kl_beta: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    """Apply the two-pass finite difference to one fixed rollout batch."""
    if kl_beta != 0 or not math.isfinite(gr_eps) or gr_eps <= 0 or not math.isfinite(gr_gamma) or gr_gamma < 0:
        raise ValueError("Explicit GR requires kl_beta=0, positive gr_eps, and nonnegative gr_gamma")
    if not parameters or any(p.dtype != torch.float32 or p.grad is not None for p in parameters):
        raise ValueError("Explicit GR requires FP32 trainable LoRA parameters and cleared gradients")

    def gradients() -> tuple[torch.Tensor, list[torch.Tensor], float]:
        loss = loss_fn()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite GRPO loss")
        buffers = list(torch.autograd.grad(loss, parameters))
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in buffers])).item()
        if not math.isfinite(norm):
            raise FloatingPointError("Non-finite GRPO gradient norm")
        return loss.detach(), buffers, norm

    loss, baseline, baseline_norm = gradients()
    update = baseline
    if gr_gamma and baseline_norm:
        direction_scale = min(1.0, 10.0 / baseline_norm)
        snapshots = [p.detach().clone() for p in parameters]
        try:
            with torch.no_grad():
                for parameter, gradient in zip(parameters, baseline, strict=True):
                    parameter.add_(gradient, alpha=gr_eps * direction_scale)
            _, perturbed, _ = gradients()
        finally:
            with torch.no_grad():
                for parameter, snapshot in zip(parameters, snapshots, strict=True):
                    parameter.copy_(snapshot)
        step_size = gr_eps * direction_scale
        hvp = [
            (g_perturbed - g) / step_size
            for g, g_perturbed in zip(baseline, perturbed, strict=True)
        ]
        hvp_norm = torch.linalg.vector_norm(torch.stack([h.norm() for h in hvp])).item()
        hvp_cap = 10.0 * baseline_norm
        hvp_scale = min(1.0, hvp_cap / hvp_norm) if hvp_norm > 0 else 1.0
        update = [
            g + (gr_gamma * hvp_scale) * h
            for g, h in zip(baseline, hvp, strict=True)
        ]
    update_norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in update])).item()
    if not math.isfinite(update_norm):
        raise FloatingPointError("Non-finite Explicit GR update norm")
    for parameter, gradient in zip(parameters, update, strict=True):
        parameter.grad = gradient
    return loss, baseline_norm, update_norm


def mo_group_advantages(rewards: list[ReviewReward], group_size: int) -> list[float]:
    if group_size < 2 or not rewards or len(rewards) % group_size:
        raise ValueError("MO-GRPO requires complete groups of at least two rollouts")
    return [
        advantage
        for start in range(0, len(rewards), group_size)
        for advantage in group_advantages(rewards[start:start + group_size], average=True)
    ]


class PilotGRPOMixin:
    """Wrap Halo's online GRPO seam or its in-process TRL base on a single L4."""

    def __init__(self, *args, reward_batch, gr_gamma: float, multi_objective: bool, **kwargs):
        self.pilot_reward_batch = reward_batch
        self.gr_gamma = gr_gamma
        self.multi_objective = multi_objective
        super().__init__(*args, reward_funcs=reward_batch.scalar_rewards, **kwargs)
        if (self.beta != 0 or self.accelerator.num_processes != 1 or self.args.fp16 or self.args.bf16
                or self.args.gradient_accumulation_steps != 1 or self.args.use_liger_kernel
                or self.is_deepspeed_enabled or self.is_fsdp_enabled
                or getattr(self, "_balances_rank_tokens", False) or getattr(self, "_packs_microbatches", False)):
            raise ValueError("The pilot requires beta=0 and one device, no AMP, fused loss, or accumulation")
        restored = 0
        for name, p in self.model.named_parameters():
            if p.requires_grad and "lora_" in name and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
                restored += 1
        if restored:
            print(f"PilotGRPOMixin: restored {restored} LoRA tensors to torch.float32 after GRPOTrainer.__init__", flush=True)
        trainable = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
        bad = [(name, str(p.dtype)) for name, p in trainable if "lora_" not in name or p.dtype != torch.float32]
        if not trainable or bad:
            detail = f"offenders={bad[:5]} (total_bad={len(bad)}, total_trainable={len(trainable)})"
            raise ValueError(f"The pilot requires FP32 LoRA-only trainable parameters ({detail})")
        self.pilot_parameters = [p for _, p in trainable]

    def _generate_and_score_completions(self, inputs):
        self.pilot_reward_batch.rewards = None
        result = super()._generate_and_score_completions(inputs)
        rewards = self.pilot_reward_batch.rewards
        if rewards is None or len(rewards) != result["advantages"].numel():
            raise RuntimeError("Reward rows and scored rollout rows are misaligned")
        if self.multi_objective and self.model.training:
            advantages = mo_group_advantages(rewards, self.num_generations)
            result["advantages"] = result["advantages"].new_tensor(advantages)
            log = self._logs["advantages"]
            previous = list(log)[:-len(advantages)]
            log.clear()
            log.extend(previous + advantages)
        return result

    def training_step(self, model, inputs, num_items_in_batch=None):
        started = perf_counter()
        model.train()
        inputs = self._prepare_inputs(inputs)
        if self.gr_gamma and "old_per_token_logps" not in inputs:
            ids = torch.cat((inputs["prompt_ids"], inputs["completion_ids"]), dim=1)
            mask = torch.cat((inputs["prompt_mask"], inputs["completion_mask"]), dim=1)
            with torch.no_grad(), self.compute_loss_context_manager():
                old, _, _ = self._get_per_token_logps_and_entropies(model, ids, mask, inputs["completion_ids"].size(1))
            inputs["old_per_token_logps"] = old

        def rollout_loss():
            with self.compute_loss_context_manager():
                return self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)

        loss, baseline_norm, update_norm = explicit_gr_backward(
            rollout_loss, self.pilot_parameters, gr_gamma=self.gr_gamma, kl_beta=self.beta,
        )
        self._metrics["train"]["pilot/base_grad_norm"].append(baseline_norm)
        self._metrics["train"]["pilot/update_grad_norm"].append(update_norm)
        self._step += 1
        self._metrics["train"]["step_time"].append(perf_counter() - started)
        return loss
