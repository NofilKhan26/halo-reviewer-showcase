"""Require complete training state before Halo publishes or resumes a LoRA checkpoint."""

import json
import re
from pathlib import Path


def _present(path):
    return path.is_file() and path.stat().st_size > 0


def validate_checkpoint(checkpoint, *, rank, world_size, optimizer_files, state_file):
    """Check the files needed by this rank, including checkpoints saved before this guard."""
    checkpoint = Path(checkpoint)
    adapter = checkpoint / "resume_adapter" if (checkpoint / "resume_adapter.json").exists() else checkpoint
    rng_file = "rng_state.pth" if world_size == 1 else f"rng_state_{rank}.pth"
    required = [adapter / "adapter_config.json", checkpoint / state_file,
                checkpoint / "scheduler.pt", checkpoint / rng_file]
    required.extend(checkpoint / name for name in optimizer_files[1:])
    missing = [str(path.relative_to(checkpoint)) for path in required if not _present(path)]
    if not any(_present(adapter / name) for name in ("adapter_model.safetensors", "adapter_model.bin")):
        missing.append(str((adapter / "adapter_model.safetensors").relative_to(checkpoint)))
    if not any(_present(checkpoint / name) for name in optimizer_files[0]):
        missing.append(" or ".join(optimizer_files[0]))
    if missing:
        raise ValueError(f"{checkpoint} is missing training state on rank {rank}: {', '.join(missing)}")

    state = json.loads((checkpoint / state_file).read_text(encoding="utf-8"))
    step, horizon = state.get("global_step"), state.get("max_steps")
    match = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name)
    if (type(step) is not int or type(horizon) is not int or not 0 < step <= horizon
            or (match is not None and step != int(match[1]))):
        raise ValueError(f"Invalid global_step/max_steps in {checkpoint / state_file}")
    return step, horizon


class ExactAdapterCheckpointMixin:
    """Use Halo's native I/O and place strict checks around its collective lifecycle."""

    _resume_progress = None

    def _check_training_checkpoint(self, checkpoint, *, publishing=False):
        from halo.checkpoint.format import (
            OPTIMIZER_META_FILE,
            OPTIMIZER_STATE_FILES,
            TRAINER_STATE_FILE,
            UNCOMMITTED_TRAINER_STATE_FILE,
            optimizer_shard_filename,
        )
        from halo.runtime.consensus import DeferredRankFailure

        rank = self.args.process_index
        optimizer_files = (
            ((optimizer_shard_filename(rank),), OPTIMIZER_META_FILE)
            if self._optimizer_store().writes_shards else (OPTIMIZER_STATE_FILES,)
        )
        state_file = UNCOMMITTED_TRAINER_STATE_FILE if publishing else TRAINER_STATE_FILE
        guard = DeferredRankFailure(f"Checking exact-resume state for {checkpoint}")
        result = guard.run(lambda: validate_checkpoint(
            checkpoint, rank=rank, world_size=self.args.world_size,
            optimizer_files=optimizer_files, state_file=state_file,
        ))
        guard.reject()
        return result

    def _optimizer_store(self):
        from halo.checkpoint.parallel.optimizer import OptimizerShardStore

        class ExactOptimizerStore(OptimizerShardStore):
            def _warm_restart(self, checkpoint, msg):
                raise RuntimeError(f"Exact resume requires the original optimizer state at {checkpoint}. {msg}")

        return ExactOptimizerStore(self._checkpoint_load_context())

    def train(self, resume_from_checkpoint=None, *args, **kwargs):
        if resume_from_checkpoint is True:
            from halo.checkpoint.parallel.resume_source import resolve_resume_checkpoint

            resume_from_checkpoint = resolve_resume_checkpoint(self.args.output_dir)
            if resume_from_checkpoint is None:
                raise ValueError(f"No checkpoint in {self.args.output_dir}")
        self._resume_progress = None
        if resume_from_checkpoint:
            from halo.runtime.consensus import reject_divergent_settings

            step, horizon = self._check_training_checkpoint(resume_from_checkpoint)
            reject_divergent_settings(
                {"global_step": step, "max_steps": horizon},
                "exact-resume checkpoint progress",
                "Restore the same checkpoint on each node.",
            )
            if step == horizon:
                raise ValueError(
                    f"{resume_from_checkpoint} already reached its planned step {horizon}. "
                    "Start a new run from the adapter, or resume an interrupted run with its original step budget."
                )
            self._resume_progress = (step, horizon)
        try:
            return super().train(resume_from_checkpoint, *args, **kwargs)
        finally:
            self._resume_progress = None

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self._resume_progress is not None and num_training_steps != self._resume_progress[1]:
            raise ValueError(
                f"Exact resume requires the checkpoint's original schedule horizon ({self._resume_progress[1]} "
                f"steps). The current training plan would use {num_training_steps} steps."
            )
        return super().create_scheduler(num_training_steps, optimizer=optimizer)

    def _publish_checkpoint(self, checkpoint_dir, trial):
        from halo.runtime.collectives import barrier

        # Every rank must finish its RNG write before any node commits trainer_state.json.
        barrier()
        self._check_training_checkpoint(checkpoint_dir, publishing=True)
        super()._publish_checkpoint(checkpoint_dir, trial)
