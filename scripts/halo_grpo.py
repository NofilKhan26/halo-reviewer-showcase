"""Explicit GR and the RLR3 multi-objective advantage for Halo's offline trainer."""

from dataclasses import dataclass
from math import isfinite
from statistics import fmean, pstdev
from typing import Literal


CHANNELS = ("R_format", "R_ground", "R_semantic", "R_abstain")
MASKS = ("M_format", "M_essential")


@dataclass
class ReviewGRPOArguments:
    use_gradient_regularization: bool = False
    gr_gamma: float = 1e-3
    gr_eps: float = 1e-3
    advantage_mode: Literal["scalar", "multi_objective"] = "scalar"


def check_gr_settings(kl_beta, gamma, eps):
    if kl_beta != 0.0 or not isfinite(gamma) or gamma < 0 or not isfinite(eps) or eps <= 0:
        raise ValueError("Explicit GR requires kl_beta=0.0, finite gr_gamma >= 0 and finite gr_eps > 0")


def group_advantages(components, *, average=True):
    """Use a population z-score per channel and suppress only positive credit on failed rows."""
    if len(components) < 2:
        raise ValueError("Multi-objective GRPO needs at least two completions per prompt")
    rows = []
    masks = []
    for component in components:
        if not isinstance(component, dict):
            raise ValueError("Each reward_components entry must be an object")
        channels = tuple(component.get(key) for key in CHANNELS)
        gates = tuple(component.get(key) for key in MASKS)
        if any(type(value) not in (int, float) or not isfinite(value) for value in channels):
            raise ValueError(f"Each reward_components entry needs finite channels {CHANNELS}")
        if any(type(gate) not in (bool, int) or gate not in (0, 1) for gate in gates):
            raise ValueError(f"Each reward_components entry needs binary masks {MASKS}")
        rows.append(channels)
        masks.append(gates[0] * gates[1])

    columns = tuple(zip(*rows, strict=True))
    means = tuple(map(fmean, columns))
    spreads = tuple(map(pstdev, columns))
    scale = max(1, sum(spread > 0 for spread in spreads)) if average else 1
    advantages = []
    for row, mask in zip(rows, masks, strict=True):
        terms = ((value - mean) / spread for value, mean, spread in zip(row, means, spreads, strict=True) if spread)
        total = sum(term if term < 0 else term * mask for term in terms)
        advantages.append(max(-1.0, min(1.0, total / scale)))
    return advantages


def _score_split(dataset):
    if dataset is None:
        return None
    if "reward_components" not in dataset.column_names:
        raise ValueError("advantage_mode=multi_objective requires recorded reward_components for every prompt")
    scores = []
    for index, row in enumerate(dataset.select_columns(["completions", "reward_components"])):
        components = row["reward_components"]
        if not isinstance(components, list) or len(components) != len(row["completions"]):
            raise ValueError(f"Prompt group {index}: supply one reward_components object per completion")
        scores.append(group_advantages(components, average=True))
    return scores


def _replace_advantages(dataset, scores):
    if scores is None or not scores:
        return dataset
    expected = ((group_id, len(values)) for group_id, values in enumerate(scores) for _ in values)
    actual = zip(dataset["group_id"], dataset["group_size"], strict=True)
    if any(left != right for left, right in zip(expected, actual, strict=True)):
        raise ValueError("Multi-objective rewards are misaligned with Halo's tokenized completion rows")
    return dataset.remove_columns("advantage").add_column(
        "advantage", [value for values in scores for value in values]
    )


def fp32_adapter_parameters(model, *, restore=False):
    import torch

    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not named or any("lora_" not in name for name, _ in named):
        raise ValueError("Explicit GR requires LoRA-only trainable parameters")
    if restore:
        with torch.no_grad():
            for _, param in named:
                if param.dtype != torch.float32:
                    param.data = param.detach().to(dtype=torch.float32)
    bad = [name for name, param in named if param.dtype != torch.float32]
    if bad:
        raise ValueError(f"Explicit GR requires every trainable LoRA tensor to be FP32: {bad[:5]}")
    return [param for _, param in named]


def explicit_gr_backward(loss_fn, parameters, *, gr_gamma=1e-3, gr_eps=1e-3, kl_beta=0.0):
    """Apply g + gamma H g using two FP32 gradients on a fixed batch."""
    import torch

    check_gr_settings(kl_beta, gr_gamma, gr_eps)
    if not parameters or any(param.dtype != torch.float32 or param.grad is not None for param in parameters):
        raise ValueError("Explicit GR requires FP32 LoRA parameters with cleared gradients")

    def vector_norm(buffers):
        norm = torch.linalg.vector_norm(torch.stack([buffer.norm() for buffer in buffers])).item()
        if not isfinite(norm):
            raise FloatingPointError("Non-finite Explicit GR gradient norm")
        return norm

    def gradient():
        loss = loss_fn()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite Explicit GR loss")
        return loss.detach(), torch.autograd.grad(loss, parameters)

    loss, base = gradient()
    base_norm = vector_norm(base)
    update = base
    if gr_gamma and base_norm:
        delta = gr_eps * min(1.0, 10.0 / base_norm)
        snapshots = [param.detach().clone() for param in parameters]
        try:
            with torch.no_grad():
                for param, buffer in zip(parameters, base, strict=True):
                    param.add_(buffer, alpha=delta)
            _, displaced = gradient()
            hvp = [(after - before) / delta for before, after in zip(base, displaced, strict=True)]
        finally:
            with torch.no_grad():
                for param, original in zip(parameters, snapshots, strict=True):
                    param.copy_(original)
        hvp_norm = vector_norm(hvp)
        scale = min(1.0, 10.0 * base_norm / hvp_norm) if hvp_norm else 1.0
        update = [buffer + (gr_gamma * scale) * correction
                  for buffer, correction in zip(base, hvp, strict=True)]
        vector_norm(update)

    for param, buffer in zip(parameters, update, strict=True):
        param.grad = buffer
    return loss


class ReviewOfflineGRPOMixin:
    """Preserve Halo's loss, grouped loader, optimizer loop and checkpoint hooks."""

    _in_gr_perturbation = False

    def __init__(self, *args, review_args, **kwargs):
        from halo.runtime.consensus import DeferredRankFailure

        config = kwargs["args"]
        self.review_args = review_args
        self._review_scores = None
        if review_args.advantage_mode == "multi_objective":
            if config.kl_beta != 0.0 or config.drop_degenerate_groups or config.best_completion_emphasis:
                raise ValueError("MO-GRPO requires kl_beta=0.0 and disables scalar group dropping and emphasis")
            guard = DeferredRankFailure("Scoring offline multi-objective completion groups")
            self._review_scores = guard.run(lambda: (
                _score_split(kwargs["train_dataset"]), _score_split(kwargs["eval_dataset"]),
            ))
            guard.reject()

        if review_args.use_gradient_regularization:
            check_gr_settings(config.kl_beta, review_args.gr_gamma, review_args.gr_eps)
            if (config.world_size != 1 or config.bf16 or config.fp16 or config.use_chunked_grpo_logprobs
                    or config.gradient_accumulation_steps != 1 or not config.disable_dropout
                    or getattr(config, "use_liger_kernel", False)
                    or (config.gradient_checkpointing
                        and (config.gradient_checkpointing_kwargs or {}).get("use_reentrant") is not False)):
                raise ValueError(
                    "Explicit GR requires one process, one microbatch, disabled dropout, no AMP or fused loss, "
                    "and use_reentrant=false if gradient checkpointing is enabled"
                )
        super().__init__(*args, **kwargs)
        if review_args.use_gradient_regularization:
            if (self.is_fsdp_enabled or self.is_deepspeed_enabled or self._pp_runner is not None
                    or self._use_chunked_grpo_logprobs or self.accelerator.mixed_precision != "no"):
                raise ValueError("Explicit GR requires Halo's unsharded, full-logits, unscaled backward path")
            fp32_adapter_parameters(self.model, restore=True)

    def _finish_offline_init(self, train_dataset, eval_dataset):
        if self._review_scores is not None:
            from halo.runtime.consensus import DeferredRankFailure

            guard = DeferredRankFailure("Aligning multi-objective advantages with tokenized completions")
            replaced = guard.run(lambda: (
                _replace_advantages(train_dataset, self._review_scores[0]),
                _replace_advantages(eval_dataset, self._review_scores[1]),
            ))
            guard.reject()
            train_dataset, eval_dataset = replaced
            self.train_dataset, self.eval_dataset = replaced
            self._review_scores = None
        super()._finish_offline_init(train_dataset, eval_dataset)

    def _record_sign_metrics(self, *args, **kwargs):
        if not self._in_gr_perturbation:
            super()._record_sign_metrics(*args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        if not self.review_args.use_gradient_regularization:
            return super().training_step(model, inputs, num_items_in_batch)

        self._accumulate_unmasked_output_tokens(self._extract_output_token_count(inputs))
        self._accumulate_attention_flops(inputs)
        self._warn_once_on_thin_memory_margin()
        model.train()
        inputs = self._prepare_inputs(inputs)

        def loss_on_batch():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
            self._in_gr_perturbation = True
            return loss

        try:
            return explicit_gr_backward(
                loss_on_batch, fp32_adapter_parameters(model),
                gr_gamma=self.review_args.gr_gamma, gr_eps=self.review_args.gr_eps, kl_beta=self.beta,
            )
        finally:
            self._in_gr_perturbation = False
