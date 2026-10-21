"""Extract font parts and build the dataset's Parquet indexes.

Run once per part size:

    python scripts/build_parts.py --parts-config config/parts_32.yaml --workers 8
    python scripts/build_parts.py --parts-config config/parts_64.yaml --workers 8

The font and glyph indexes are rewritten on every run because they do not depend on
the part size.
"""

import argparse
import sys
from pathlib import Path

from fps.config import (
    ConfigError,
    DataConfig,
    PartsConfig,
    add_config_arguments,
    load_config,
    split_overrides,
)
from fps.data.build import build_dataset
from fps.utils import set_seed


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command line arguments, defaulting to sys.argv.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, data="config/data.yaml", parts="config/parts_32.yaml")
    parser.add_argument(
        "--glyph-dir",
        type=Path,
        default=None,
        help="directory of glyph PNGs (default: {data.root}/glyphs)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes used for part extraction (default: 1)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="global seed (default: 42)"
    )
    args = parser.parse_args(argv)

    set_seed(args.seed)

    try:
        overrides = split_overrides(args.overrides, ["data", "parts"])
        data_config = load_config(DataConfig, args.data_config, overrides["data"])
        parts_config = load_config(PartsConfig, args.parts_config, overrides["parts"])
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    mode = "whole glyphs" if parts_config.whole_glyph else f"k={parts_config.k}"
    print(f"building parts_{parts_config.part_size} ({mode}) under {data_config.root}")
    try:
        summary = build_dataset(
            data_config,
            parts_config,
            glyph_dir=args.glyph_dir,
            workers=args.workers,
            show_progress=True,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for key, value in summary.items():
        print(f"{key}: {value}")
    if summary["skipped_fonts"]:
        print(
            f"warning: {summary['skipped_fonts']} font(s) had fewer usable keypoints "
            f"than k={parts_config.k} and were skipped",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
