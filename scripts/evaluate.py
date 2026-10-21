"""Measure generation quality on the frozen test set and draw the result figures.

    python scripts/evaluate.py --checkpoint runs/diffusion_32/best.pt \\
        --parts-config config/parts_32.yaml --num-parts 1 13 26

Run it once per part size into the same --out-dir. Each run adds its own results
files, and the Figure 8 panels are redrawn from everything present, so the two part
sizes end up as two lines on one plot.

Per-image rows are what gets written; aggregates are derived from them. Figure 9
needs the individual values, and so does any later question about which fonts or
letters a model struggles with.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import polars as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from fps.config import (
    ConfigError,
    DataConfig,
    DiffusionConfig,
    EncoderConfig,
    PartsConfig,
    add_config_arguments,
    load_config,
    split_overrides,
)
from fps.data.testset import TestsetDataset
from fps.evaluation.classifier import load_classifier
from fps.evaluation.fid import classification_accuracy, grouped_fid
from fps.evaluation.generate import Generator, build_generator
from fps.evaluation.metrics import (
    MS_SSIM_MIN_SIZE,
    mean_of,
    detect_keypoints,
    l1,
    local_l1,
    ms_ssim,
    ssim,
)
from fps.evaluation.plots import plot_classwise, plot_metric_vs_num_parts
from fps.utils import set_seed

METRICS = ("l1", "local_l1", "ssim", "ms_ssim")

# Side of the regions local L1 compares. The paper does not state it. 24 is a 32x32
# part at the 128px render size scaled to the 96px generation size, and it is kept
# the same for every part size so that all rows of Table 1 share one metric.
LOCAL_PATCH_SIZE = 24


def json_safe(value: object) -> object:
    """Replace NaN with null so the output is valid JSON.

    json.dumps emits a bare ``NaN`` token by default, which strict parsers reject.
    NaN is a real outcome here -- a metric can be undefined for a cell -- so it is
    represented rather than dropped.

    Args:
        value: Any value headed for the summary file.

    Returns:
        The value, or None if it is a NaN float.
    """
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def column_mean(results: pl.DataFrame, column: str) -> float:
    """Mean of one metric column.

    Args:
        results: Per-image results.
        column: Column to average.

    Returns:
        The mean over the images where the metric is defined, or NaN if it is
        defined for none. polars types an aggregate as any
        scalar it could hold, so it is narrowed here rather than at each call.
    """
    value = results[column].fill_nan(None).mean()
    return float(value) if isinstance(value, (int, float)) else float("nan")


def results_name(part_size: int, num_parts: int) -> str:
    """File name of the per-image results for one grid cell.

    Args:
        part_size: Side length of the parts.
        num_parts: Number of parts conditioning each target.

    Returns:
        File name relative to the output directory.
    """
    return f"results_ps{part_size}_k{num_parts}.parquet"


def images_dirname(part_size: int, num_parts: int) -> str:
    """Directory the generated images of one grid cell are saved to.

    Args:
        part_size: Side length of the parts.
        num_parts: Number of conditioning parts.

    Returns:
        Directory name relative to the output directory.
    """
    return f"images_ps{part_size}_k{num_parts}"


def save_image(image: torch.Tensor, path: Path) -> None:
    """Write one (1, H, W) image in [0, 1] as an 8-bit grayscale PNG.

    Args:
        image: Image tensor.
        path: Destination file.
    """
    array = (image[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(array, mode="L").save(path)


def subsample_fonts(
    dataset: TestsetDataset, max_fonts: int, seed: int
) -> Subset[dict[str, torch.Tensor]]:
    """Keep the targets of a fixed random subset of the evaluated fonts.

    Args:
        dataset: Frozen test set.
        max_fonts: Number of fonts to keep.
        seed: Seed of the font draw, so every model sees the same fonts.

    Returns:
        The targets of the chosen fonts, in the test set's order.
    """
    font_ids = dataset.testset["font_id"].to_list()
    fonts = sorted(set(font_ids))
    keep = set(random.Random(seed).sample(fonts, min(max_fonts, len(fonts))))
    return Subset(dataset, [i for i, f in enumerate(font_ids) if f in keep])


def evaluate_cell(
    generator: Generator,
    dataset: Dataset[dict[str, torch.Tensor]],
    characters: str,
    batch_size: int,
    num_steps: int,
    local_patch_size: int,
    device: torch.device,
    num_workers: int,
    with_ms_ssim: bool = True,
    image_dir: Path | None = None,
) -> tuple[pl.DataFrame, torch.Tensor, torch.Tensor]:
    """Generate and score every target in one grid cell.

    Args:
        generator: Loaded generator.
        dataset: Frozen test set for this cell.
        characters: Character classes in label order.
        batch_size: Targets generated at once.
        num_steps: Reverse-process steps.
        local_patch_size: Region size for the local L1 metric.
        device: Device to run on.
        num_workers: DataLoader workers.
        with_ms_ssim: Whether to score MS-SSIM, which needs a minimum image size.
        image_dir: Directory to save each generated image to as
            ``{font_id}_{char}.png``, or None not to save them.

    Returns:
        Tuple of the per-target rows and the target and generated images. The images
        are kept because FID is a set-level statistic and cannot be accumulated a
        row at a time.
    """
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    rows: dict[str, list[float | int | str]] = {
        "font_id": [],
        "char": [],
        "char_idx": [],
        **{m: [] for m in METRICS},
    }

    reals: list[torch.Tensor] = []
    fakes: list[torch.Tensor] = []
    for batch in tqdm(loader, desc="eval", leave=False):
        target = batch["image"].to(device)
        pred = generator.generate_batch(batch["parts"], batch["char_idx"], num_steps)
        keypoints = detect_keypoints(target)

        rows["font_id"].extend(int(v) for v in batch["font_id"])
        rows["char_idx"].extend(int(v) for v in batch["char_idx"])
        rows["char"].extend(characters[int(v)] for v in batch["char_idx"])
        rows["l1"].extend(l1(pred, target).tolist())
        rows["ssim"].extend(ssim(pred, target).tolist())
        rows["ms_ssim"].extend(
            ms_ssim(pred, target).tolist()
            if with_ms_ssim
            else [float("nan")] * len(pred)
        )
        rows["local_l1"].extend(
            local_l1(pred, target, keypoints, local_patch_size).tolist()
        )
        reals.append(target.cpu())
        fakes.append(pred.cpu())
        if image_dir is not None:
            for image, font_id, char_idx in zip(
                pred, batch["font_id"], batch["char_idx"]
            ):
                name = f"{int(font_id)}_{characters[int(char_idx)]}.png"
                save_image(image, image_dir / name)

    return pl.DataFrame(rows), torch.cat(reals), torch.cat(fakes)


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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/eval"))
    parser.add_argument("--split", default="test", choices=("train", "valid", "test"))
    parser.add_argument("--num-parts", type=int, nargs="+", default=[1, 13, 26])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument(
        "--local-patch-size",
        type=int,
        default=LOCAL_PATCH_SIZE,
        help=f"region size for local L1 (default: {LOCAL_PATCH_SIZE})",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--max-fonts",
        type=int,
        default=None,
        help="evaluate a fixed random subset of this many fonts (default: all)",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="save every generated image, for the result viewer",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument(
        "--style-classifier",
        type=Path,
        default=None,
        help="checkpoint from train_classifier.py --mode style, enabling StyleFID",
    )
    parser.add_argument(
        "--content-classifier",
        type=Path,
        default=None,
        help="checkpoint from train_classifier.py --mode content, enabling "
        "ContentFID and content accuracy",
    )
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

    root = Path(data_cfg.root)
    characters = data_cfg.glyph.characters
    num_steps = args.num_steps or diff_cfg.sample.num_steps
    local_patch_size = args.local_patch_size
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        generator = build_generator(
            args.checkpoint, data_cfg, enc_cfg, diff_cfg, device, args.eta, args.seed
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"checkpoint error: {exc}", file=sys.stderr)
        return 1

    print(
        f"part size {parts_cfg.part_size}, K={args.num_parts}, {num_steps} steps, "
        f"local L1 patch {local_patch_size}"
    )

    # Loaded up front rather than after a run's worth of sampling.
    try:
        style_model = (
            load_classifier(args.style_classifier, device)
            if args.style_classifier
            else None
        )
        content_model = (
            load_classifier(args.content_classifier, device)
            if args.content_classifier
            else None
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"classifier error: {exc}", file=sys.stderr)
        return 1
    if style_model is None and content_model is None:
        print(
            "note: no classifier given, so StyleFID and ContentFID are skipped; "
            "train them with scripts/train_classifier.py",
            file=sys.stderr,
        )

    # Checked up front rather than letting it fail after a run's worth of sampling.
    with_ms_ssim = diff_cfg.image_size >= MS_SSIM_MIN_SIZE
    if not with_ms_ssim:
        print(
            f"warning: image_size {diff_cfg.image_size} is below the "
            f"{MS_SSIM_MIN_SIZE} MS-SSIM needs; that column will be NaN",
            file=sys.stderr,
        )

    set_summary: dict[tuple[int, int], dict[str, float]] = {}
    for k in args.num_parts:
        try:
            dataset = TestsetDataset(
                root,
                part_size=parts_cfg.part_size,
                num_parts=k,
                split=args.split,
                seed=args.seed,
                image_size=diff_cfg.image_size,
                exclude_source_char=parts_cfg.whole_glyph,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"dataset error: {exc}", file=sys.stderr)
            return 1

        cell: TestsetDataset | Subset[dict[str, torch.Tensor]] = dataset
        if args.max_fonts is not None:
            cell = subsample_fonts(dataset, args.max_fonts, args.seed)
        image_dir = None
        if args.save_images:
            image_dir = args.out_dir / images_dirname(parts_cfg.part_size, k)
            image_dir.mkdir(parents=True, exist_ok=True)

        print(f"K={k}: {len(cell)} targets")
        results, reals, fakes = evaluate_cell(
            generator,
            cell,
            characters,
            args.batch_size,
            num_steps,
            local_patch_size,
            device,
            args.num_workers,
            with_ms_ssim,
            image_dir,
        )
        results = results.with_columns(
            part_size=pl.lit(parts_cfg.part_size, dtype=pl.Int16),
            num_parts=pl.lit(k, dtype=pl.Int16),
        )
        results.write_parquet(args.out_dir / results_name(parts_cfg.part_size, k))
        means = {m: column_mean(results, m) for m in METRICS}

        # FID is a property of a set, so it is computed once per cell rather than
        # per row, and grouped the way the reference implementation groups it:
        # by font for style, by character for content.
        set_metrics: dict[str, float] = {}
        if style_model is not None:
            value, _ = grouped_fid(
                reals, fakes, results["font_id"].to_list(), style_model
            )
            set_metrics["style_fid"] = value
        if content_model is not None:
            value, _ = grouped_fid(
                reals, fakes, results["char_idx"].to_list(), content_model
            )
            set_metrics["content_fid"] = value
            set_metrics["content_acc"] = classification_accuracy(
                content_model, fakes, results["char_idx"].to_list()
            )
        set_summary[(parts_cfg.part_size, k)] = set_metrics

        print(
            "  "
            + "  ".join(f"{m}={v:.4f}" for m, v in {**means, **set_metrics}.items())
        )

    # Redraw from every cell present, so a second run with the other part size
    # extends the figures rather than replacing them.
    files = sorted(args.out_dir.glob("results_ps*_k*.parquet"))
    combined = pl.concat([pl.read_parquet(f) for f in files], how="vertical")

    summary = (
        combined.group_by("part_size", "num_parts")
        .agg([pl.len().alias("n")] + [mean_of(m) for m in METRICS])
        .sort("part_size", "num_parts")
    )
    # Merged with whatever this run measured; cells from earlier runs keep the
    # per-image metrics they already have and simply carry no FID entry.
    rows = summary.to_dicts()
    for row in rows:
        row.update(set_summary.get((row["part_size"], row["num_parts"]), {}))
    safe = [{k: json_safe(v) for k, v in row.items()} for row in rows]
    (args.out_dir / "summary.json").write_text(
        json.dumps(safe, indent=2), encoding="utf-8"
    )
    print(summary)

    plot_metric_vs_num_parts(combined, args.out_dir / "fig8_metrics_vs_k.png")
    for (part_size, k), group in combined.group_by(
        ["part_size", "num_parts"], maintain_order=True
    ):
        plot_classwise(group, args.out_dir / f"fig9_classwise_ps{part_size}_k{k}.png")

    print(f"wrote results and figures to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
