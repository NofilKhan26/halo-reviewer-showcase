"""Offline checkpoint contract and interrupted-vs-uninterrupted AdamW smoke test."""

import json
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from halo_checkpoint import ExactAdapterCheckpointMixin, validate_checkpoint


def test_distributed_checkpoint_requires_the_local_rng_and_optimizer_shard(tmp_path):
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text('{"global_step": 2, "max_steps": 4}', encoding="utf-8")
    for file in ("adapter_config.json", "adapter_model.safetensors", "scheduler.pt", "optimizer_meta.pt",
                 "rng_state_0.pth", "optimizer_shard_0.pt"):
        (checkpoint / file).write_bytes(b"fixture")
    settings = {"world_size": 2, "state_file": "trainer_state.json"}

    assert validate_checkpoint(checkpoint, rank=0,
                               optimizer_files=(("optimizer_shard_0.pt",), "optimizer_meta.pt"), **settings) == (2, 4)
    with pytest.raises(ValueError, match="rank 1:.*rng_state_1.pth.*optimizer_shard_1.pt"):
        validate_checkpoint(checkpoint, rank=1,
                            optimizer_files=(("optimizer_shard_1.pt",), "optimizer_meta.pt"), **settings)
    (checkpoint / "rng_state_1.pth").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="rank 1:.*optimizer_shard_1.pt"):
        validate_checkpoint(checkpoint, rank=1,
                            optimizer_files=(("optimizer_shard_1.pt",), "optimizer_meta.pt"), **settings)


def test_halo_checkpoint_hook_keeps_cpu_training_step_continuity(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import numpy as np

    class Failure:
        def __init__(self, _what):
            pass

        def run(self, operation):
            return operation()

        def reject(self):
            pass

    class Store:
        writes_shards = False

        def __init__(self, ctx):
            pass

    modules = {
        "halo.checkpoint.format": {
            "TRAINER_STATE_FILE": "trainer_state.json",
            "UNCOMMITTED_TRAINER_STATE_FILE": ".pending_state.json",
            "OPTIMIZER_META_FILE": "optimizer_meta.pt",
            "OPTIMIZER_STATE_FILES": ("optimizer.pt", "optimizer.bin"),
            "optimizer_shard_filename": lambda rank: f"optimizer_shard_{rank}.pt",
        },
        "halo.runtime.consensus": {"DeferredRankFailure": Failure, "reject_divergent_settings": lambda *args: None},
        "halo.runtime.collectives": {"barrier": lambda: None},
        "halo.checkpoint.parallel.optimizer": {"OptimizerShardStore": Store},
    }
    for name, members in modules.items():
        module = ModuleType(name)
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)

    class CPUTrainer:
        """Exercise the mixin against the native lifecycle using small real CPU tensors."""

        def __init__(self, seed):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            self.args = SimpleNamespace(process_index=0, world_size=1)
            self.adapter = torch.nn.Parameter(torch.randn(3))
            self.optimizer = torch.optim.AdamW([self.adapter], lr=0.04)
            self.horizon = 6

        def _checkpoint_load_context(self):
            return None

        def create_scheduler(self, num_training_steps, optimizer=None):
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_training_steps)

        def _publish_checkpoint(self, checkpoint_dir, trial):
            (checkpoint_dir / ".pending_state.json").rename(checkpoint_dir / "trainer_state.json")

        def train(self, resume_from_checkpoint=None, *, stop=None, save=None):
            self.create_scheduler(self.horizon, optimizer=self.optimizer)
            step = 0
            if resume_from_checkpoint is not None:
                checkpoint = Path(resume_from_checkpoint)
                with torch.no_grad():
                    self.adapter.copy_(torch.load(checkpoint / "adapter_model.bin", weights_only=True))
                self.optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", weights_only=True))
                self.scheduler.load_state_dict(torch.load(checkpoint / "scheduler.pt", weights_only=True))
                step = json.loads((checkpoint / "trainer_state.json").read_text())["global_step"]
                py_rng, np_rng, cpu_rng = torch.load(checkpoint / "rng_state.pth", weights_only=True)
                random.setstate(py_rng)
                np.random.set_state((np_rng[0], np.asarray(np_rng[1], dtype=np.uint32), *np_rng[2:]))
                torch.random.set_rng_state(cpu_rng)

            trace = []
            while step < (stop or self.horizon):
                self.optimizer.zero_grad()
                target = torch.randn(3) + random.random() + np.random.rand()
                loss = (self.adapter - target).square().mean()
                loss.backward()
                rate = self.optimizer.param_groups[0]["lr"]
                self.optimizer.step()
                self.scheduler.step()
                step += 1
                trace.append((step, rate, loss.item(), self.adapter.tolist()))

            if save is not None:
                save.mkdir()
                (save / "adapter_config.json").write_text('{"r": 1}', encoding="utf-8")
                torch.save(self.adapter.detach(), save / "adapter_model.bin")
                torch.save(self.optimizer.state_dict(), save / "optimizer.pt")
                torch.save(self.scheduler.state_dict(), save / "scheduler.pt")
                name, keys, *np_tail = np.random.get_state()
                torch.save((random.getstate(), (name, keys.tolist(), *np_tail), torch.random.get_rng_state()),
                           save / "rng_state.pth")
                (save / ".pending_state.json").write_text(
                    json.dumps({"global_step": step, "max_steps": self.horizon}), encoding="utf-8"
                )
                self._publish_checkpoint(save, None)
            return trace

    class Trainer(ExactAdapterCheckpointMixin, CPUTrainer):
        pass

    checkpoint = tmp_path / "checkpoint-2"
    uninterrupted = Trainer(42).train()
    prefix = Trainer(42).train(stop=2, save=checkpoint)
    assert prefix == uninterrupted[:2]

    resumed = Trainer(99)
    assert resumed.train(checkpoint) == uninterrupted[2:]
    mismatched = Trainer(42)
    mismatched.horizon = 8
    with pytest.raises(ValueError, match="original schedule horizon"):
        mismatched.train(checkpoint)
    (checkpoint / "optimizer.pt").unlink()
    with pytest.raises(RuntimeError, match="original optimizer state"):
        resumed._optimizer_store()._warm_restart(checkpoint, "layout changed")
    with pytest.raises(ValueError, match="missing training state.*optimizer.pt"):
        resumed.train(checkpoint)
