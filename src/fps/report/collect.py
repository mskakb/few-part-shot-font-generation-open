"""Gather everything a run produced into one JSON-ready dictionary.

A run directory is whatever ``experiments/*.sh`` writes::

    RUN/
      stages.jsonl            stage start / end times
      code_commit.txt         commit the run used; code.diff holds local changes
      encoder/metrics.jsonl   Stage 1 curve
      diffusion/metrics.jsonl Stage 2 curve
      cls_{style,content}/    FID feature extractors
      snapshots/iter_N/       samples from intermediate checkpoints
      generated/              qualitative figures
      eval/                   results_ps*_k*.parquet, summary.json, images_ps*_k*/

Every part is optional, so a run can be inspected while it is still going. Image
paths in the output are relative to ``RUN/viewer/``, where the viewer lives; dataset
images are reached through a ``viewer/data`` link to the dataset root.
"""

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import polars as pl

from fps.data.build import FONTS_PARQUET, parts_parquet_name
from fps.evaluation.metrics import mean_of

# Table 1 of the paper, proposed method, part size 32, K = 13.
PAPER_TABLE1_OURS = {
    "part_size": 32,
    "num_parts": 13,
    "l1": 0.171,
    "local_l1": 0.228,
    "ssim": 0.540,
    "ms_ssim": 0.426,
    "style_fid": 15.296,
    "content_fid": 9.060,
}
METRICS = ("l1", "local_l1", "ssim", "ms_ssim")
MAX_CURVE_POINTS = 600

Json = dict[str, Any]


def read_jsonl(path: Path) -> list[Json]:
    """Read a JSON-lines file, skipping a partially written last line.

    Args:
        path: File to read.

    Returns:
        The records, or an empty list if the file does not exist.
    """
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def clean(value: Any) -> Any:
    """Make a value JSON-safe: NaN and infinity become None, floats are rounded.

    Args:
        value: Any value from the run's files.

    Returns:
        The value with every float made finite or None.
    """
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def binned_curve(records: list[Json], key: str, max_points: int) -> list[list[float]]:
    """Reduce a long metric series to at most ``max_points`` bin means.

    Args:
        records: Metric records with ``step`` and ``key``.
        key: Metric to extract.
        max_points: Upper bound on the returned points.

    Returns:
        ``[step, value]`` pairs, each the mean over one bin of steps.
    """
    points = [(r["step"], r[key]) for r in records if r.get(key) is not None]
    if len(points) <= max_points:
        return [[s, v] for s, v in points]
    size = math.ceil(len(points) / max_points)
    out = []
    for start in range(0, len(points), size):
        chunk = points[start : start + size]
        out.append([chunk[-1][0], sum(v for _, v in chunk) / len(chunk)])
    return out


def training_progress(records: list[Json], total: int | None) -> Json:
    """Current step, recent speed and estimated time left of a training run.

    Args:
        records: Metric records with ``step`` and ``time``.
        total: Planned number of steps, if known.

    Returns:
        Dict with step, total, rate (steps per second) and eta (seconds).
    """
    if not records:
        return {"step": 0, "total": total, "rate": None, "eta": None}
    last = records[-1]
    window = records[-min(len(records), 2000) :]
    elapsed = window[-1]["time"] - window[0]["time"]
    steps = window[-1]["step"] - window[0]["step"]
    rate = steps / elapsed if elapsed > 0 else None
    eta = (total - last["step"]) / rate if rate and total else None
    return {
        "step": last["step"],
        "total": total,
        "rate": rate,
        "eta": eta,
        "updated": last["time"],
    }


def planned_total(log: Path) -> int | None:
    """Read the planned step count from the last tqdm bar in a stage log.

    Args:
        log: Stage log file.

    Returns:
        The bar's total, or None if no bar is found.
    """
    if not log.is_file():
        return None
    tail = log.read_bytes()[-20000:].decode("utf-8", errors="replace")
    totals = re.findall(r"\d+/(\d+) \[", tail)
    return int(totals[-1]) if totals else None


def collect_stages(run: Path) -> list[Json]:
    """Pair the start and end events of each stage.

    Args:
        run: Run directory.

    Returns:
        One dict per stage with name, start, end (None while running) and whether
        it is still running.
    """
    stages: dict[str, Json] = {}
    for event in read_jsonl(run / "stages.jsonl"):
        entry = stages.setdefault(event["stage"], {"name": event["stage"]})
        entry[event["event"]] = event["time"]
    for entry in stages.values():
        entry.setdefault("end", None)
        entry["running"] = entry["end"] is None
    return list(stages.values())


def collect_training(run: Path) -> Json:
    """Curves and progress of both training stages and the classifiers.

    Args:
        run: Run directory.

    Returns:
        Dict keyed by ``encoder``, ``diffusion`` and ``classifiers``.
    """
    encoder = read_jsonl(run / "encoder" / "metrics.jsonl")
    diffusion = read_jsonl(run / "diffusion" / "metrics.jsonl")
    classifiers = {}
    for mode in ("style", "content"):
        summary = run / f"cls_{mode}" / "summary.json"
        if summary.is_file():
            classifiers[mode] = json.loads(summary.read_text(encoding="utf-8"))
    return {
        "encoder": {
            "train": binned_curve(encoder, "train_loss", MAX_CURVE_POINTS),
            "valid": binned_curve(encoder, "valid_loss", MAX_CURVE_POINTS),
            "progress": training_progress(
                encoder, planned_total(run / "logs" / "encoder.log")
            ),
        },
        "diffusion": {
            "train": binned_curve(diffusion, "train_loss", MAX_CURVE_POINTS),
            "valid": binned_curve(diffusion, "valid_loss", MAX_CURVE_POINTS),
            "progress": training_progress(
                diffusion, planned_total(run / "logs" / "diffusion.log")
            ),
        },
        "classifiers": classifiers,
    }


def collect_sheets(directory: Path, viewer: Path) -> list[Json]:
    """List the per-font contact sheets that generate.py wrote.

    Args:
        directory: A generate.py output directory.
        viewer: Viewer directory that paths are made relative to.

    Returns:
        One dict per font with its name, sheet path and the rows of the sheet.
    """
    fonts = []
    for manifest in sorted(directory.glob("*/manifest.json")):
        info = json.loads(manifest.read_text(encoding="utf-8"))
        fonts.append(
            {
                "font": info.get("font", manifest.parent.name),
                "font_id": info.get("font_id"),
                "sheet": relative(manifest.parent / "sheet.png", viewer),
                "rows": [
                    {"tag": r["tag"], "k": r["k"], "part_idx": r["part_idx"]}
                    for r in info.get("rows", [])
                ],
                "num_steps": info.get("num_steps"),
            }
        )
    return fonts


def collect_snapshots(run: Path, viewer: Path) -> list[Json]:
    """List intermediate-checkpoint samples in iteration order.

    Args:
        run: Run directory.
        viewer: Viewer directory that paths are made relative to.

    Returns:
        One dict per snapshot with its iteration and its sheets.
    """
    snapshots = []
    for directory in sorted((run / "snapshots").glob("iter_*")):
        fonts = collect_sheets(directory, viewer)
        if fonts:
            iteration = int(directory.name.removeprefix("iter_"))
            snapshots.append({"iteration": iteration, "fonts": fonts})
    return snapshots


def relative(path: Path, start: Path) -> str:
    """Path from one directory to a file, with forward slashes.

    Args:
        path: Target file.
        start: Directory the result is relative to.

    Returns:
        A relative URL path.
    """
    return os.path.relpath(path, start).replace(os.sep, "/")


def collect_dataset(data_root: Path) -> Json:
    """Size of the dataset and how the fonts were selected.

    Args:
        data_root: Dataset root.

    Returns:
        Split sizes, category counts and, if present, the Google Fonts selection.
    """
    out: Json = {}
    fonts_path = data_root / FONTS_PARQUET
    if fonts_path.is_file():
        fonts = pl.read_parquet(fonts_path)
        out["splits"] = (
            fonts.group_by("split")
            .agg(pl.len().alias("fonts"), pl.col("family").n_unique().alias("families"))
            .sort("split")
            .to_dicts()
        )
        out["categories"] = (
            fonts.pivot(
                on="split", index="category", values="font_id", aggregate_function="len"
            )
            .fill_null(0)
            .sort("category")
            .to_dicts()
        )
    manifest = data_root / "google_fonts.parquet"
    if manifest.is_file():
        table = pl.read_parquet(manifest)
        out["google_fonts"] = {
            "considered": table.height,
            "used": int(table["used"].sum()),
            "licenses": table.filter(pl.col("used"))["license"]
            .value_counts()
            .to_dicts(),
            "rejections": table.filter(~pl.col("used"))
            .select(pl.col("reason").str.extract(r"^([^:]+)").alias("reason"))["reason"]
            .value_counts()
            .to_dicts(),
        }
    return out


def collect_evaluation(run: Path, data_root: Path, viewer: Path) -> Json:
    """Per-cell summaries, per-image results and the aggregates the viewer plots.

    Args:
        run: Run directory.
        data_root: Dataset root, for font names and part images.
        viewer: Viewer directory that paths are made relative to.

    Returns:
        Dict with ``summary``, ``figures``, ``rows``, ``fonts``, ``parts`` and the
        per-character and per-category aggregates; empty if nothing was evaluated.
    """
    eval_dir = run / "eval"
    files = sorted(eval_dir.glob("results_ps*_k*.parquet"))
    if not files:
        return {}
    results = pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed")

    fonts = pl.read_parquet(data_root / FONTS_PARQUET).filter(
        pl.col("font_id").is_in(results["font_id"].unique().implode())
    )
    results = results.join(
        fonts.select("font_id", "family", "variant", "category"), on="font_id"
    )

    # Which parts conditioned each target, from the frozen evaluation sets.
    testsets = []
    for part_size, k in results.select("part_size", "num_parts").unique().iter_rows():
        # Whole-glyph runs exclude the target's own glyph and say so in the name.
        names = [f"testset_test_{part_size}_{k}{s}.parquet" for s in ("", "_noself")]
        path = next((data_root / n for n in names if (data_root / n).is_file()), None)
        if path is not None:
            testsets.append(
                pl.read_parquet(path)
                .select("font_id", "char_idx", "part_idx")
                .with_columns(
                    part_size=pl.lit(part_size, dtype=pl.Int16),
                    num_parts=pl.lit(k, dtype=pl.Int16),
                )
            )
    if testsets:
        results = results.join(
            pl.concat(testsets).with_columns(
                pl.col("font_id").cast(results["font_id"].dtype),
                pl.col("char_idx").cast(results["char_idx"].dtype),
            ),
            on=["font_id", "char_idx", "part_size", "num_parts"],
            how="left",
        )

    part_sizes = sorted(results["part_size"].unique().to_list())
    parts: dict[str, dict[int, list[Json]]] = {}
    for size in part_sizes:
        table = pl.read_parquet(data_root / parts_parquet_name(size)).filter(
            pl.col("font_id").is_in(fonts["font_id"].implode())
        )
        font_parts: dict[int, list[Json]] = {}
        for font_id, part_idx, src_char, path, x, y in table.select(
            "font_id", "part_idx", "src_char", "path", "x", "y"
        ).iter_rows():
            font_parts.setdefault(font_id, []).append(
                {
                    "idx": part_idx,
                    "char": src_char,
                    "path": f"data/{path}",
                    "x": x,
                    "y": y,
                }
            )
        parts[str(size)] = font_parts

    images = {
        (s, k): eval_dir / f"images_ps{s}_k{k}"
        for s, k in results.select("part_size", "num_parts").unique().iter_rows()
    }
    rows = []
    for r in results.iter_rows(named=True):
        image_dir = images[(r["part_size"], r["num_parts"])]
        generated = image_dir / f"{r['font_id']}_{r['char']}.png"
        rows.append(
            [
                r["font_id"],
                r["char"],
                r["part_size"],
                r["num_parts"],
                *(r[m] for m in METRICS),
                r.get("part_idx") or [],
                relative(generated, viewer) if image_dir.is_dir() else None,
            ]
        )

    group = ["part_size", "num_parts"]
    means = [mean_of(m) for m in METRICS]
    by_char = results.group_by([*group, "char"]).agg(means).sort([*group, "char"])
    by_category = (
        results.group_by([*group, "category"])
        .agg([pl.len().alias("n"), *means])
        .sort([*group, "category"])
    )
    by_font = results.group_by([*group, "font_id"]).agg(means).sort([*group, "l1"])

    summary_path = eval_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else []
    )
    return {
        "summary": summary,
        "paper": PAPER_TABLE1_OURS,
        "figures": [relative(p, viewer) for p in sorted(eval_dir.glob("fig*.png"))],
        "row_fields": [
            "font_id",
            "char",
            "part_size",
            "num_parts",
            *METRICS,
            "part_idx",
            "image",
        ],
        "rows": rows,
        "fonts": {
            str(font_id): {
                "family": family,
                "variant": variant,
                "category": category,
                "glyph_prefix": f"data/glyphs/{family}_{variant}_{category}_",
            }
            for font_id, family, variant, category in fonts.select(
                "font_id", "family", "variant", "category"
            ).iter_rows()
        },
        "parts": {
            size: {str(k): v for k, v in table.items()} for size, table in parts.items()
        },
        "by_char": by_char.to_dicts(),
        "by_category": by_category.to_dicts(),
        "by_font": by_font.to_dicts(),
    }


def collect_run(run: Path, data_root: Path, viewer: Path) -> Json:
    """Everything the viewer shows for one run.

    Args:
        run: Run directory.
        data_root: Dataset root the run used.
        viewer: Viewer directory that paths are made relative to.

    Returns:
        A JSON-ready dict.
    """
    commit_file = run / "code_commit.txt"
    diff_file = run / "code.diff"
    data: Json = clean(
        {
            "run": {
                "name": run.name,
                "path": str(run),
                "commit": commit_file.read_text().strip()
                if commit_file.is_file()
                else None,
                "local_changes": diff_file.is_file() and diff_file.stat().st_size > 0,
            },
            "stages": collect_stages(run),
            "dataset": collect_dataset(data_root),
            "training": collect_training(run),
            "snapshots": collect_snapshots(run, viewer),
            "generated": collect_sheets(run / "generated", viewer),
            "evaluation": collect_evaluation(run, data_root, viewer),
        }
    )
    return data
