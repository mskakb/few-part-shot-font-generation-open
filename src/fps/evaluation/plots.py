"""Figures for the quantitative results.

Kept apart from the measurement code so that the numbers are produced once and can
be re-plotted without regenerating any images.
"""

from pathlib import Path

import matplotlib

# Chosen before pyplot is imported: the figures are written to disk, never shown, and
# a run on a headless machine must not fail looking for a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from fps.evaluation.metrics import mean_of  # noqa: E402

# Lower is better for the distances, higher for the similarities.
METRIC_LABELS = {
    "l1": ("L1", "down"),
    "local_l1": ("Local L1", "down"),
    "ssim": ("SSIM", "up"),
    "ms_ssim": ("MS-SSIM", "up"),
}


def plot_metric_vs_num_parts(
    results: pl.DataFrame,
    path: str | Path,
    metrics: tuple[str, ...] = ("l1", "local_l1", "ssim"),
) -> None:
    """Draw each metric against the number of parts, one line per part size.

    This is the paper's Figure 8.

    Args:
        results: Per-image results with columns part_size, num_parts and the metrics.
        path: Destination image.
        metrics: Metric columns to draw, one panel each.
    """
    summary = (
        results.group_by("part_size", "num_parts")
        .agg([mean_of(m) for m in metrics])
        .sort("part_size", "num_parts")
    )

    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.2))
    axes = [axes] if len(metrics) == 1 else list(axes)
    for ax, metric in zip(axes, metrics):
        label, direction = METRIC_LABELS.get(metric, (metric, "down"))
        for part_size in sorted(summary["part_size"].unique()):
            rows = summary.filter(pl.col("part_size") == part_size)
            ax.plot(
                rows["num_parts"],
                rows[metric],
                marker="o",
                label=f"part size={part_size}",
            )
        arrow = "↓" if direction == "down" else "↑"
        ax.set_xlabel("Number of parts")
        ax.set_ylabel(f"{label} {arrow}")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_classwise(results: pl.DataFrame, path: str | Path, metric: str = "l1") -> None:
    """Draw the per-character distribution of a metric as a box plot.

    This is the paper's Figure 9, which shows how much generation quality varies by
    letter rather than only in aggregate.

    Args:
        results: Per-image results with a ``char`` column and the metric.
        path: Destination image.
        metric: Metric column to draw.
    """
    ordered = sorted(results["char"].unique())
    data = [
        results.filter(pl.col("char") == c)[metric].drop_nulls().drop_nans().to_list()
        for c in ordered
    ]

    fig, ax = plt.subplots(figsize=(max(6.0, 0.42 * len(ordered)), 3.4))
    ax.boxplot(data, tick_labels=ordered, showfliers=False)
    label, direction = METRIC_LABELS.get(metric, (metric, "down"))
    arrow = "↓" if direction == "down" else "↑"
    ax.set_xlabel("Character")
    ax.set_ylabel(f"{label} {arrow}")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
