"""Launch the pinned Halo SFT or offline GRPO recipe with exact LoRA recovery."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys

from halo_checkpoint import ExactAdapterCheckpointMixin
from halo_grpo import ReviewGRPOArguments, ReviewOfflineGRPOMixin


HALO_COMMIT = "3e9564788ad5456ff25a431674734a4805a2fd3b"
ENTRYPOINTS = {"sft": ("sft.py", "DistributedSFTTrainer"),
               "grpo/offline": ("grpo/offline.py", "OfflineGRPOTrainer")}


def _check_datasets(sources):
    if isinstance(sources, str):
        sources = [sources]
    repo = Path(__file__).resolve().parents[1]
    holdouts = (repo / "data/eval_heldout.jsonl", repo / "data/v1/eval_heldout.jsonl")
    for source in sources:
        path = Path(source).resolve(strict=True)
        if (not path.is_file() or path.suffix.lower() != ".jsonl"
                or "eval_heldout" in path.name.lower()
                or any(holdout.exists() and path.samefile(holdout) for holdout in holdouts)):
            raise ValueError("The review recipes require local training/dev JSONL files outside the frozen holdout")


def _check_recovery_config(script_args, config, model_args):
    if (config.save_only_model or config.ignore_data_skip or script_args.allow_optimizer_warm_restart
            or not model_args.use_peft or script_args.save_sharded_ep):
        raise ValueError(
            "Exact adapter recovery requires use_peft=true, save_only_model=false, ignore_data_skip=false, "
            "allow_optimizer_warm_restart=false and save_sharded_ep=false"
        )
    if getattr(config, "deepspeed", None) or getattr(config, "fsdp", None):
        raise ValueError("Use Halo's native parallelism options for exact adapter recovery")
    _check_datasets(script_args.dataset)


def _load_entrypoint(halo_root, method):
    revision = subprocess.check_output(["git", "-C", str(halo_root), "rev-parse", "HEAD"], text=True).strip()
    if revision != HALO_COMMIT:
        raise ValueError(f"Expected Halo {HALO_COMMIT}, found {revision}")
    subprocess.run(["git", "-C", str(halo_root), "diff", "--quiet", "HEAD", "--", "halo", "scripts/training"],
                   check=True)
    sys.path.insert(0, str(halo_root))
    script, trainer_name = ENTRYPOINTS[method]
    spec = spec_from_file_location("_halo_training_entrypoint", halo_root / "scripts/training" / script)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, trainer_name


def _install_review_hooks(module, trainer_name, *, offline):
    native_trainer = getattr(module, trainer_name)
    native_parse = module.parse_script_args
    native_init = module.init_training_script
    review_args = None

    class RecoveryTrainer(ExactAdapterCheckpointMixin, native_trainer):
        pass

    class ReviewTrainer(ReviewOfflineGRPOMixin, RecoveryTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, review_args=review_args, **kwargs)

    def parse(*dataclasses):
        from halo.runtime.consensus import DeferredRankFailure

        nonlocal review_args

        result = native_parse(*dataclasses, ReviewGRPOArguments) if offline else native_parse(*dataclasses)
        if offline:
            *result, review_args = result
        guard = DeferredRankFailure("Checking the exact-resume recipe and dataset sources")
        guard.run(lambda: _check_recovery_config(*result[:3]))
        guard.reject()
        return result

    def initialize(script_args, config, *args, **kwargs):
        context = native_init(script_args, config, *args, **kwargs)
        if config.resume_from_checkpoint and context.resume_checkpoint is None:
            raise ValueError(f"No complete checkpoint found in {config.output_dir} for exact resume")
        return context

    setattr(module, trainer_name, ReviewTrainer if offline else RecoveryTrainer)
    module.parse_script_args = parse
    module.init_training_script = initialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--halo-root", type=Path, required=True, help="Checkout of the pinned Halo revision")
    parser.add_argument("method", choices=ENTRYPOINTS)
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs=argparse.REMAINDER, help="Halo --key=value overrides")
    args = parser.parse_args()

    halo_root = args.halo_root.resolve(strict=True)
    config = args.config.resolve(strict=True)
    module, trainer_name = _load_entrypoint(halo_root, args.method)
    _install_review_hooks(module, trainer_name, offline=args.method == "grpo/offline")
    overrides = args.overrides[1:] if args.overrides[:1] == ["--"] else args.overrides
    sys.argv = [sys.argv[0], str(config), *overrides]
    module.with_distributed_teardown(module.main)()


if __name__ == "__main__":
    main()
