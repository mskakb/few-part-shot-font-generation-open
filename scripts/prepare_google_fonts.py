"""Render the paper's glyph dataset from a google/fonts checkout.

    git clone --depth 1 https://github.com/google/fonts.git ~/google_fonts
    python scripts/prepare_google_fonts.py --repo ~/google_fonts --workers 16

Writes ``{data.root}/glyphs/{family}_{variant}_{category}_{char}.png`` for every
usable font, and ``{data.root}/google_fonts.parquet`` listing every font considered:
its licence, source file, weight, and why it was rejected if it was. That table is
the record of which fonts, under which licences, the dataset was made from.

Only OFL and Apache 2.0 families are used unless --licenses says otherwise. See
``fps.data.google_fonts`` for the selection rules.
"""

import argparse
import concurrent.futures
import sys
from pathlib import Path

import polars as pl
from tqdm import tqdm

from fps.config import (
    ConfigError,
    DataConfig,
    add_config_arguments,
    load_config,
    split_overrides,
)
from fps.data.google_fonts import (
    ALLOWED_LICENSES,
    FontSource,
    RenderSettings,
    glyph_filename,
    render_font,
    scan_repository,
)

MANIFEST = "google_fonts.parquet"


def render_and_save(
    source: FontSource, characters: str, settings: RenderSettings, out_dir: Path
) -> str | None:
    """Render one font and write its glyphs, all or nothing.

    Args:
        source: Font to render.
        characters: Characters to draw.
        settings: Rendering settings.
        out_dir: Directory the PNGs are written to.

    Returns:
        None on success, otherwise the reason the font was rejected.
    """
    images, reason = render_font(source, characters, settings)
    if reason is not None:
        return reason
    for char, image in images.items():
        image.save(out_dir / glyph_filename(source, char))
    return None


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command line arguments, defaulting to sys.argv.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser, data="config/data.yaml")
    parser.add_argument(
        "--repo", type=Path, required=True, help="google/fonts checkout"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="where to write glyph PNGs (default: {data.root}/glyphs)",
    )
    parser.add_argument(
        "--licenses",
        nargs="+",
        default=list(ALLOWED_LICENSES),
        help=f"METADATA.pb licences to accept (default: {' '.join(ALLOWED_LICENSES)})",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--limit-families",
        type=int,
        default=None,
        help="use only the first N families (for a quick trial)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow writing into a non-empty output directory",
    )
    args = parser.parse_args(argv)

    try:
        overrides = split_overrides(args.overrides, ["data"])
        data_cfg = load_config(DataConfig, args.data_config, overrides["data"])
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    root = Path(data_cfg.root)
    out_dir = args.out_dir or root / "glyphs"
    if out_dir.is_dir() and any(out_dir.iterdir()) and not args.overwrite:
        print(
            f"error: {out_dir} is not empty; pass --overwrite to write into it",
            file=sys.stderr,
        )
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        sources = scan_repository(args.repo, licenses=args.licenses)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.limit_families is not None:
        keep = sorted({s.family for s in sources})[: args.limit_families]
        sources = [s for s in sources if s.family in set(keep)]

    families = len({s.family for s in sources})
    print(f"{len(sources)} fonts in {families} families ({', '.join(args.licenses)})")

    settings = RenderSettings(image_size=data_cfg.glyph.render_size)
    characters = data_cfg.glyph.characters
    reasons: list[str | None] = [None] * len(sources)
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(render_and_save, s, characters, settings, out_dir): i
            for i, s in enumerate(sources)
        }
        for future in tqdm(
            concurrent.futures.as_completed(futures), total=len(futures), desc="fonts"
        ):
            reasons[futures[future]] = future.result()

    manifest = pl.DataFrame(
        {
            "family": [s.family for s in sources],
            "variant": [s.variant for s in sources],
            "category": [s.category for s in sources],
            "license": [s.license for s in sources],
            "style": [s.style for s in sources],
            "weight": pl.Series([s.weight for s in sources], dtype=pl.Int16),
            "variable": [bool(s.axes) for s in sources],
            "source": [str(s.path.relative_to(args.repo)) for s in sources],
            "used": [r is None for r in reasons],
            "reason": reasons,
        }
    )
    root.mkdir(parents=True, exist_ok=True)
    manifest.write_parquet(root / MANIFEST)

    used = manifest.filter(pl.col("used"))
    print(
        f"used {used.height} fonts in {used['family'].n_unique()} families; "
        f"rejected {manifest.height - used.height}"
    )
    rejected = manifest.filter(~pl.col("used"))
    if rejected.height:
        kinds = rejected["reason"].str.extract(r"^([^:]+)").value_counts(sort=True)
        for kind, count in kinds.iter_rows():
            print(f"  {kind}: {count}")
    print(f"wrote glyphs to {out_dir} and the font list to {root / MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
