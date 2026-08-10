"""Generate alphabets from part sets and lay them out as contact sheets.

Reproduces the paper's qualitative figures:

  Fig. 6/7  vary the number of parts for one font
      python scripts/generate.py --checkpoint runs/diffusion_32/best.pt \\
          --num-parts 1 13 26 --samples-per-k 3 --num-fonts 2

  Fig. 6    compare part sizes by running it once per parts config
      python scripts/generate.py --parts-config config/parts_64.yaml ...

Unlike the quantitative evaluation, one part set conditions the whole alphabet here,
which is what makes a row comparable letter to letter.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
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
from fps.data.dataset import load_gray
from fps.evaluation.generate import (
    build_generator,
    load_font_parts,
    load_target_alphabet,
    save_grid,
    save_images,
)
from fps.utils import set_seed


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
    parser.add_argument("--out-dir", type=Path, default=Path("runs/generated"))
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--font-id", type=int, nargs="*", default=None, help="specific fonts to render"
    )
    parser.add_argument(
        "--num-fonts", type=int, default=2, help="fonts to take when --font-id is unset"
    )
    parser.add_argument(
        "--num-parts",
        type=int,
        nargs="+",
        default=[1, 13, 26],
        help="part-set sizes to render, one row each",
    )
    parser.add_argument(
        "--samples-per-k",
        type=int,
        default=1,
        help="different part subsets to draw per size",
    )
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eta", type=float, default=1.0)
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
    device = torch.device(args.device)

    try:
        fonts = load_font_parts(root, parts_cfg.part_size, args.split)
    except FileNotFoundError as exc:
        print(f"dataset error: {exc}", file=sys.stderr)
        return 1
    if args.font_id is not None:
        wanted = set(args.font_id)
        fonts = [f for f in fonts if f.font_id in wanted]
        missing = wanted - {f.font_id for f in fonts}
        if missing:
            print(
                f"error: font id(s) {sorted(missing)} are not in split "
                f"{args.split!r} with parts of size {parts_cfg.part_size}",
                file=sys.stderr,
            )
            return 1
    else:
        fonts = fonts[: args.num_fonts]
    if not fonts:
        print(f"error: no fonts in split {args.split!r}", file=sys.stderr)
        return 1

    try:
        generator = build_generator(
            args.checkpoint, data_cfg, enc_cfg, diff_cfg, device, args.eta, args.seed
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"checkpoint error: {exc}", file=sys.stderr)
        return 1

    char_indices = torch.arange(len(characters))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(fonts)} font(s), part size {parts_cfg.part_size}, {num_steps} steps")

    for font in tqdm(fonts, desc="fonts"):
        font_dir = args.out_dir / font.name
        target = load_target_alphabet(
            root, font.font_id, characters, diff_cfg.image_size
        )
        save_images(target, list(characters), font_dir / "target")

        all_parts = torch.stack(
            [load_gray(root / p) for p in font.paths]
        )  # (P, 1, s, s)
        rows: list[list[torch.Tensor]] = [list(all_parts), list(target)]
        manifest = []

        for k in args.num_parts:
            for sample in range(args.samples_per_k):
                # Seeded per (font, k, sample) so a row is reproducible on its own,
                # independent of which other rows are being rendered. Mixed
                # explicitly rather than with hash(), whose value is only guaranteed
                # stable for some types.
                row_seed = args.seed * 1_000_003 + font.font_id * 1009 + k * 31 + sample
                positions = font.subset(k, seed=row_seed)
                chosen = all_parts[positions]
                tag = f"k{k}_s{sample}"
                images = generator.generate(chosen, char_indices, num_steps)
                save_images(images, list(characters), font_dir / tag)
                save_images(
                    chosen, [str(i) for i in positions], font_dir / f"parts_{tag}"
                )
                rows.append(list(chosen) + list(images))
                manifest.append(
                    {
                        "tag": tag,
                        "k": k,
                        "sample": sample,
                        "part_idx": [font.part_idx[p] for p in positions],
                    }
                )

        save_grid(rows, font_dir / "sheet.png")
        (font_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "font_id": font.font_id,
                    "font": font.name,
                    "part_size": parts_cfg.part_size,
                    "image_size": diff_cfg.image_size,
                    "num_steps": num_steps,
                    "eta": args.eta,
                    "seed": args.seed,
                    "rows": manifest,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"wrote {len(fonts)} font(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
