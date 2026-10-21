"""Summarise a run's evaluation in the terminal and as CSV tables.

    python scripts/analyze.py runs/small_12h

Reads ``RUN/eval/results_ps*_k*.parquet`` and writes to ``RUN/analysis/``:

* ``by_cell.csv``      mean metrics per (part size, K)
* ``by_char.csv``      per character, the view behind Fig. 9
* ``by_category.csv``  per Google Fonts category
* ``by_font.csv``      per font, sorted from best to worst L1
* ``k_gain.csv``       per character, how much L1 improves from the smallest K to
                       the largest, i.e. which letters benefit from more parts

and prints the headline numbers next to the paper's Table 1 row.
"""

import argparse
import sys
from pathlib import Path

import polars as pl

from fps.config import (
    ConfigError,
    DataConfig,
    add_config_arguments,
    load_config,
    split_overrides,
)
from fps.data.build import FONTS_PARQUET
from fps.evaluation.metrics import mean_of
from fps.report.collect import METRICS, PAPER_TABLE1_OURS


def load_results(run: Path, data_root: Path) -> pl.DataFrame:
    """Per-image results of every evaluated cell, with font metadata attached.

    Args:
        run: Run directory.
        data_root: Dataset root, for font names and categories.

    Returns:
        One row per generated image.

    Raises:
        FileNotFoundError: If the run has no evaluation results.
    """
    files = sorted((run / "eval").glob("results_ps*_k*.parquet"))
    if not files:
        raise FileNotFoundError(f"no evaluation results under {run / 'eval'}")
    results = pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed")
    fonts = pl.read_parquet(data_root / FONTS_PARQUET).select(
        pl.col("font_id").cast(results["font_id"].dtype),
        "family",
        "variant",
        "category",
    )
    return results.join(fonts, on="font_id", how="left")


def aggregate(results: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Mean of every metric, and the row count, per group.

    Args:
        results: Per-image results.
        by: Grouping columns, after part size and K.

    Returns:
        One row per group, sorted by the grouping columns.
    """
    keys = ["part_size", "num_parts", *by]
    return (
        results.group_by(keys)
        .agg([pl.len().alias("n"), *[mean_of(m) for m in METRICS]])
        .sort(keys)
    )


def k_gain(results: pl.DataFrame) -> pl.DataFrame:
    """Per character, the L1 change from the smallest to the largest K.

    Args:
        results: Per-image results.

    Returns:
        One row per (part size, character); negative gain means L1 dropped.
    """
    by_char = aggregate(results, ["char"])
    ks = by_char["num_parts"].to_list()
    lo, hi = min(ks), max(ks)
    first = by_char.filter(pl.col("num_parts") == lo).select(
        "part_size", "char", pl.col("l1").alias(f"l1_k{lo}")
    )
    last = by_char.filter(pl.col("num_parts") == hi).select(
        "part_size", "char", pl.col("l1").alias(f"l1_k{hi}")
    )
    return (
        first.join(last, on=["part_size", "char"])
        .with_columns(gain=pl.col(f"l1_k{hi}") - pl.col(f"l1_k{lo}"))
        .sort("gain")
    )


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
    parser.add_argument("run", type=Path, help="run directory")
    parser.add_argument("--top", type=int, default=5, help="rows to print per list")
    args = parser.parse_args(argv)

    try:
        overrides = split_overrides(args.overrides, ["data"])
        data_cfg = load_config(DataConfig, args.data_config, overrides["data"])
        results = load_results(args.run, Path(data_cfg.root))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    out = args.run / "analysis"
    out.mkdir(exist_ok=True)
    tables = {
        "by_cell": aggregate(results, []),
        "by_char": aggregate(results, ["char"]),
        "by_category": aggregate(results, ["category"]),
        "by_font": aggregate(
            results, ["font_id", "family", "variant", "category"]
        ).sort(["part_size", "num_parts", "l1"]),
        "k_gain": k_gain(results),
    }
    for name, table in tables.items():
        table.write_csv(out / f"{name}.csv")

    pl.Config.set_tbl_hide_dataframe_shape(True)
    pl.Config.set_float_precision(3)
    pl.Config.set_tbl_rows(40)
    print("== mean metrics per cell ==")
    print(tables["by_cell"])
    paper = PAPER_TABLE1_OURS
    print(
        f"paper Table 1 (Ours, part {paper['part_size']}, K={paper['num_parts']}): "
        + "  ".join(f"{m}={paper[m]:.3f}" for m in METRICS)
    )

    cells = (
        tables["by_char"].select("part_size", "num_parts").unique().sort("num_parts")
    )
    for part_size, k in cells.iter_rows():
        chars = tables["by_char"].filter(
            (pl.col("part_size") == part_size) & (pl.col("num_parts") == k)
        )
        best = chars.sort("l1").head(args.top)["char"].to_list()
        worst = chars.sort("l1", descending=True).head(args.top)["char"].to_list()
        print(
            f"part {part_size} K={k}: easiest {' '.join(best)} / hardest {' '.join(worst)}"
        )

    print("== per category ==")
    print(
        tables["by_category"].select(
            "part_size", "num_parts", "category", "n", "l1", "ssim"
        )
    )
    gain = tables["k_gain"]
    print(
        "== letters that gain most from more parts (L1 change, smallest to largest K) =="
    )
    print(gain.head(args.top))
    fonts = tables["by_font"].filter(pl.col("num_parts") == pl.col("num_parts").max())
    columns = ["family", "variant", "category", "l1", "ssim"]
    print(f"== best fonts at the largest K ==\n{fonts.head(args.top).select(columns)}")
    print(f"== worst fonts at the largest K ==\n{fonts.tail(args.top).select(columns)}")
    print(f"wrote {', '.join(f'{n}.csv' for n in tables)} to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
