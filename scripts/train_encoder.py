"""Stage 1: pre-train the DeepSets style encoder with contrastive learning.

    python scripts/train_encoder.py --save-dir runs/encoder_32 --device cuda

Runtime settings (device, workers, save directory, wandb) are flags; experiment
parameters live in the config files.
"""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fps.config import (
    ConfigError,
    DataConfig,
    EncoderConfig,
    PartsConfig,
    add_config_arguments,
    load_config,
    split_overrides,
)
from fps.data.dataset import Split, build_dataset_from_config
from fps.models.encoder import Encoder
from fps.training.contrastive import ContrastiveTrainer, Logger
from fps.utils import count_parameters, set_seed


def make_logger(project: str | None, name: str) -> Logger | None:
    """Create a wandb logger if requested and importable.

    Args:
        project: wandb project, or None to log nothing.
        name: Run name.

    Returns:
        A logger, or None to fall back to the trainer's no-op sink.
    """
    if project is None:
        return None
    try:
        import wandb  # type: ignore[import-not-found]
    except ImportError:
        print("wandb is not installed; continuing without it", file=sys.stderr)
        return None

    run = wandb.init(project=project, name=name)

    class WandbLogger:
        """Forwards metrics to an active wandb run."""

        def log(self, metrics: dict[str, float], step: int) -> None:
            """Send one step's metrics to wandb.

            Args:
                metrics: Metric name to value.
                step: Step the metrics belong to.
            """
            run.log(metrics, step=step)

    return WandbLogger()


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command line arguments, defaulting to sys.argv.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(
        parser,
        data="config/data.yaml",
        parts="config/parts_32.yaml",
        encoder="config/encoder.yaml",
    )
    parser.add_argument("--save-dir", type=Path, default=Path("runs/encoder"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume", type=Path, default=None, help="checkpoint to resume"
    )
    parser.add_argument("--wandb-project", default=None, help="enable wandb logging")
    args = parser.parse_args(argv)

    set_seed(args.seed)

    try:
        overrides = split_overrides(args.overrides, ["data", "parts", "encoder"])
        data_cfg = load_config(DataConfig, args.data_config, overrides["data"])
        parts_cfg = load_config(PartsConfig, args.parts_config, overrides["parts"])
        enc_cfg = load_config(EncoderConfig, args.encoder_config, overrides["encoder"])
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    train_cfg = enc_cfg.train
    loaders: dict[str, DataLoader[dict[str, torch.Tensor]]] = {}
    splits: tuple[Split, ...] = ("train", "valid")
    try:
        for split in splits:
            dataset = build_dataset_from_config(
                data_cfg,
                split=split,
                mode="contrastive",
                num_parts=train_cfg.num_parts.max,
                part_size=parts_cfg.part_size,
            )
            loaders[split] = DataLoader(
                dataset,
                batch_size=train_cfg.batch_size,
                shuffle=split == "train",
                drop_last=True,  # in-batch negatives need a full, uniform batch
                num_workers=args.num_workers,
                pin_memory=True,
            )
            print(f"{split}: {len(dataset)} fonts")
    except (FileNotFoundError, ValueError) as exc:
        print(f"dataset error: {exc}", file=sys.stderr)
        return 1

    if len(loaders["train"]) == 0:
        print(
            f"error: the train split has fewer than batch_size="
            f"{train_cfg.batch_size} fonts, so no full batch can be formed",
            file=sys.stderr,
        )
        return 1

    device = torch.device(args.device)
    model = Encoder(**asdict(enc_cfg.model))
    print(f"encoder parameters: {count_parameters(model)}")
    print(f"in-batch negatives: {train_cfg.num_negatives}")

    trainer = ContrastiveTrainer(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=train_cfg.lr),
        train_loader=loaders["train"],
        valid_loader=loaders["valid"],
        device=device,
        save_dir=args.save_dir,
        min_parts=train_cfg.num_parts.min,
        max_parts=train_cfg.num_parts.max,
        temperature=train_cfg.temperature,
        early_stop_epochs=train_cfg.early_stop_epochs,
        logger=make_logger(args.wandb_project, args.save_dir.name),
    )
    if args.resume is not None:
        trainer.load(args.resume)
        print(f"resumed from {args.resume} at epoch {trainer.state.epoch}")

    state = trainer.run(train_cfg.max_epochs)
    print(f"done: best valid loss {state.best_valid_loss:.4f} at epoch {state.epoch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
