from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="tof2asl", description="Simulate and reconstruct accelerated 4D ASL angiography.")
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("simulate", help="Cache pseudo-ASL k-space from public IXI TOF volumes")
    stages.add_parser("pretrain", help="Train the static 3D VarNet")
    stages.add_parser("finetune", help="Transfer to the temporal model and fine-tune on two ASL scans")
    stages.add_parser("eval", help="Export reconstructions from held-out acquisitions")
    stages.add_parser("run", help="Run simulation, pretraining, fine-tuning, and evaluation")
    stages.add_parser("smoke", help="Verify the pipeline with a small generated CPU phantom")
    twix = stages.add_parser("import-twix", help="Convert Siemens Cartesian ASL .dat files to one NPZ bundle")
    twix.add_argument("files", type=Path, nargs="+", metavar="DAT", help="One .dat or ordered single-slab .dat files")
    twix.add_argument("--output", type=Path, required=True, help="Destination .npz file")
    twix.add_argument("--matrix", type=int, nargs=3, required=True, metavar=("X", "Y", "Z"),
                      help="Spatial matrix of one slab after readout oversampling removal")
    twix.add_argument("--mode", choices=("prospective", "retrospective"), required=True)
    twix.add_argument("--control-ave", type=int, required=True, help="Twix Ave counter for control")
    twix.add_argument("--label-ave", type=int, required=True, help="Twix Ave counter for label")
    twix.add_argument("--measurement-index", type=int, help="Zero-based Twix measurement index (default: last imaging measurement)")
    twix.add_argument("--slab-starts", type=int, nargs="+", help="Ordered slab offsets on the output grid, starting at zero")
    twix.add_argument("--geometry", type=Path, help="Matching NIfTI for the assembled volume's affine")
    twix.add_argument("--target", type=Path, help="Existing aligned four-frame target NIfTI")
    twix.add_argument("--grid", choices=("mdh", "pics"), default="mdh",
                      help="Center on the Twix k-space counters (default) or use pics.py's array-centered crop")
    for name, stage in stages.choices.items():
        if name not in {"smoke", "import-twix"}:
            stage.add_argument("--config", type=Path, required=True)
        if name in {"eval", "run", "smoke"}:
            stage.add_argument("--baselines", nargs="+", choices=("cs", "llr"), default=())
        if name in {"eval", "run"}:
            stage.add_argument("--legacy-export", action="store_true",
                               help="Also export the original stacked-volume and five-plane NIfTI layouts")
    model = stages.choices["eval"].add_mutually_exclusive_group()
    model.add_argument("--checkpoint", choices=("finetune", "pretrain"),
                       help="Checkpoint from this run's output directory (default: finetune)")
    model.add_argument("--weights", type=Path, help="Standalone .pt or original 3D VarNet .ckpt")
    stages.choices["finetune"].add_argument("--weights", type=Path, help="Static standalone or original 3D VarNet checkpoint")
    for stage in ("eval", "finetune"):
        stages.choices[stage].add_argument("--trust-checkpoint", action="store_true",
                                          help="Allow pickled training metadata from a trusted legacy checkpoint")
    arguments = parser.parse_args()
    try:
        if arguments.stage == "import-twix":
            from .twix import import_twix

            import_twix(arguments.files, arguments.output, tuple(arguments.matrix), mode=arguments.mode,
                        control_ave=arguments.control_ave, label_ave=arguments.label_ave,
                        measurement_index=arguments.measurement_index, slab_starts=arguments.slab_starts,
                        geometry=arguments.geometry, target=arguments.target, grid=arguments.grid)
            return
        if arguments.stage == "smoke":
            from .smoke import smoke

            smoke(tuple(arguments.baselines))
            return
        config = load_config(arguments.config)
        checkpoint = getattr(arguments, "checkpoint", None)
        weights = getattr(arguments, "weights", None)
        trust_checkpoint = getattr(arguments, "trust_checkpoint", False)
        if arguments.stage in {"eval", "finetune"} and checkpoint is None and weights is None:
            weights = config.weights
        if trust_checkpoint and weights is None:
            raise ValueError("--trust-checkpoint requires an external weights file.")
        if arguments.stage in {"pretrain", "finetune", "run"}:
            config.training_scans()
        if arguments.stage in {"eval", "run"} and not config.evaluation:
            raise ValueError("Add at least one held-out scan to inputs.eval.")
        if arguments.stage in {"eval", "run"} and arguments.baselines:
            from .baselines import require_bart

            require_bart()
        if arguments.stage in {"simulate", "run"}:
            from .simulate import simulate

            simulate(config)
        if arguments.stage in {"pretrain", "run"}:
            from .train import pretrain

            pretrain(config)
        if arguments.stage in {"finetune", "run"}:
            from .train import finetune

            finetune(config, weights=weights, trust_checkpoint=trust_checkpoint)
        if arguments.stage in {"eval", "run"}:
            from .evaluate import evaluate

            evaluate(config, tuple(arguments.baselines), checkpoint=checkpoint or "finetune", weights=weights,
                     trust_checkpoint=trust_checkpoint, legacy_export=arguments.legacy_export)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"tof2asl: {error}\n")


if __name__ == "__main__":
    main()
