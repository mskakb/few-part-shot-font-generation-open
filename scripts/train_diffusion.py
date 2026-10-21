"""Stage 2: train the class- and style-conditioned diffusion model.

    python scripts/train_diffusion.py \
        --encoder-checkpoint runs/encoder_32/best.pt \
        --save-dir runs/diffusion_32 --device cuda

Experiment parameters live in the config files. The validation and checkpointing
cadence are flags because the paper does not specify them.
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
    DiffusionConfig,
    EncoderConfig,
    PartsConfig,
    add_config_arguments,
    load_config,
    split_overrides,
    to_dict,
)
from fps.data.dataset import Split, build_dataset_from_config
from fps.models.diffusion.blocks import UNet
from fps.models.diffusion.diffusion import DiffusionModel, DiffusionModelConfig
from fps.models.encoder import Encoder
from fps.training.diffusion import DiffusionTrainer
from fps.training.logging import make_logger
from fps.utils import count_parameters, requires_grad, set_seed


def build_diffusion_model(
    diff_cfg: DiffusionConfig, data_cfg: DataConfig
) -> DiffusionModel:
    """Assemble the U-Net and wrap it in the diffusion process.

    Two U-Net arguments are derived rather than configured: the glyph channel count
    and the number of character classes, which follows from the character set.

    Args:
        diff_cfg: Diffusion model settings.
        data_cfg: Dataset settings, supplying the character set.

    Returns:
        The diffusion model, on CPU.
    """
    unet = UNet(
        in_dim=1,
        embed_dim=diff_cfg.unet.embed_dim,
        dim_scales=diff_cfg.unet.dim_scales,
        num_characters=data_cfg.glyph.num_characters,
        characters_embed_dim=diff_cfg.unet.characters_embed_dim,
        part_dim=diff_cfg.unet.part_dim,
        dropout_prob=diff_cfg.unet.dropout,
    )
    return DiffusionModel(
        input_shape=(1, diff_cfg.image_size, diff_cfg.image_size),
        nn_module=unet,
        config=DiffusionModelConfig(**to_dict(diff_cfg.diffusion)),
    )


def load_encoder(model: Encoder, checkpoint: Path | None) -> None:
    """Load pre-trained encoder weights in place.

    Args:
        model: Encoder to populate.
        checkpoint: Stage 1 checkpoint, or None to keep the random initialisation.
    """
    if checkpoint is None:
        print(
            "warning: no --encoder-checkpoint given; starting the style encoder from "
            "a random initialisation rather than Stage 1",
            file=sys.stderr,
        )
        return
    item = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(item["model"])
    print(f"loaded encoder from {checkpoint} (epoch {item['state']['epoch']})")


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
        diffusion="config/diffusion.yaml",
    )
    parser.add_argument("--save-dir", type=Path, default=Path("runs/diffusion"))
    parser.add_argument("--encoder-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--valid-every", type=int, default=1000)
    parser.add_argument("--valid-iters", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=5000)
    args = parser.parse_args(argv)

    set_seed(args.seed)

    try:
        names = ["data", "parts", "encoder", "diffusion"]
        overrides = split_overrides(args.overrides, names)
        data_cfg = load_config(DataConfig, args.data_config, overrides["data"])
        parts_cfg = load_config(PartsConfig, args.parts_config, overrides["parts"])
        enc_cfg = load_config(EncoderConfig, args.encoder_config, overrides["encoder"])
        diff_cfg = load_config(
            DiffusionConfig, args.diffusion_config, overrides["diffusion"]
        )
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    if enc_cfg.model.out_dim != diff_cfg.unet.part_dim:
        print(
            f"config error: encoder.model.out_dim ({enc_cfg.model.out_dim}) must "
            f"match diffusion.unet.part_dim ({diff_cfg.unet.part_dim})",
            file=sys.stderr,
        )
        return 2

    train_cfg = diff_cfg.train
    loaders: dict[str, DataLoader[dict[str, torch.Tensor]]] = {}
    splits: tuple[Split, ...] = ("train", "valid")
    try:
        for split in splits:
            dataset = build_dataset_from_config(
                data_cfg,
                split=split,
                mode="diffusion",
                num_parts=train_cfg.num_parts.max,
                part_size=parts_cfg.part_size,
                image_size=diff_cfg.image_size,
                exclude_source_char=parts_cfg.whole_glyph,
            )
            loaders[split] = DataLoader(
                dataset,
                batch_size=train_cfg.batch_size,
                shuffle=split == "train",
                drop_last=True,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            print(f"{split}: {len(dataset)} glyphs")
    except (FileNotFoundError, ValueError) as exc:
        print(f"dataset error: {exc}", file=sys.stderr)
        return 1

    for split in splits:
        if len(loaders[split]) == 0:
            print(
                f"error: the {split} split has fewer than batch_size="
                f"{train_cfg.batch_size} glyphs",
                file=sys.stderr,
            )
            return 1

    device = torch.device(args.device)
    encoder = Encoder(**asdict(enc_cfg.model))
    load_encoder(encoder, args.encoder_checkpoint)
    model = build_diffusion_model(diff_cfg, data_cfg)

    params: list[dict[str, object]] = [
        {"params": list(model.parameters()), "lr": train_cfg.lr}
    ]
    if train_cfg.finetune_encoder:
        params.append({"params": list(encoder.parameters()), "lr": train_cfg.lr})
    else:
        requires_grad(encoder, False)

    print(f"diffusion parameters: {count_parameters(model)}")
    print(
        f"encoder parameters: {count_parameters(encoder, trainable=False)} "
        f"(finetune={train_cfg.finetune_encoder})"
    )

    trainer = DiffusionTrainer(
        model=model,
        encoder=encoder,
        optimizer=torch.optim.Adam(params),
        train_loader=loaders["train"],
        valid_loader=loaders["valid"],
        device=device,
        save_dir=args.save_dir,
        min_parts=train_cfg.num_parts.min,
        max_parts=train_cfg.num_parts.max,
        finetune_encoder=train_cfg.finetune_encoder,
        valid_every=args.valid_every,
        valid_iters=args.valid_iters,
        save_every=args.save_every,
        logger=make_logger(args.wandb_project, args.save_dir.name, args.save_dir),
    )
    if args.resume is not None:
        trainer.load(args.resume)
        print(f"resumed from {args.resume} at iteration {trainer.state.iteration}")

    state = trainer.run(train_cfg.iterations)
    print(
        f"done: {state.iteration} iterations, "
        f"best valid loss {state.best_valid_loss:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
