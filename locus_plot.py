#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

SPECIES_NAMES = {
    "arabidopsis": "Arabidopsis",
    "human": "Human",
    "mouse": "Mouse",
    "tomato": "Tomato",
    "rice": "Rice",
    "elegans": "Celegans",
}

METRICS = {
    "locus": ("Locus", "locus_f1_recall", "lower right"),
    "transcript": ("Transcript", "transcript_precision_recall", "upper right"),
    "exon": ("Exon", "exon_precision_recall", "lower right"),
}


def load_rows(
    csv_path: Path, metric: str
) -> tuple[list[tuple[str, str, float, float]], list[tuple[str, str, float, float]]]:
    seeds: list[tuple[str, str, float, float]] = []
    surfboards: list[tuple[str, str, float, float]] = []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["metric"] != metric:
                continue
            species = SPECIES_NAMES[row["truth"].split(".")[1]]
            precision = float(row["precision"])
            recall = float(row["recall"])
            tool = row["tool"]
            if tool.startswith("surfboard"):
                base_tool = tool.removeprefix("surfboard (").removesuffix(" seed)")
                surfboards.append((base_tool, species, precision, recall))
            else:
                seeds.append((tool, species, precision, recall))
    return seeds, surfboards


def render_plot(
    output_path: Path,
    metric_label: str,
    species_loc: str,
    seeds: list[tuple[str, str, float, float]],
    surfboards: list[tuple[str, str, float, float]] | None = None,
) -> None:
    tool_colors = {
        "annevo": "#2b8cbe",
        "helixer": "#e34a33",
        "augustus": "#756bb1",
    }
    species_markers = {
        "Arabidopsis": "o",
        "Human": "s",
        "Mouse": "^",
        "Tomato": "D",
        "Rice": "P",
        "Celegans": "v",
    }

    fig = Figure(figsize=(7.5, 7.5), dpi=200)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    if surfboards:
        for tool, species, precision, recall in surfboards:
            ax.scatter(
                [precision],
                [recall],
                facecolors="none",
                edgecolors=tool_colors[tool],
                marker=species_markers[species],
                s=210,
                linewidths=2.0,
                zorder=2,
            )

    for tool, species, precision, recall in seeds:
        ax.scatter(
            [precision],
            [recall],
            c=tool_colors[tool],
            marker=species_markers[species],
            s=210,
            edgecolors="black",
            linewidths=1.0,
            zorder=3,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ticks = np.arange(0.0, 1.01, 0.1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel(f"{metric_label} Precision", fontsize=11.5)
    ax.set_ylabel(f"{metric_label} Recall", fontsize=11.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.5, color="#d0d0d0", zorder=0)

    tool_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=color,
            markersize=8,
            markeredgewidth=0,
            label=tool,
        )
        for tool, color in tool_colors.items()
    ]
    if surfboards:
        tool_handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor="none",
                markeredgecolor="#333333",
                markeredgewidth=1.8,
                markersize=10.5,
                label="surfboard",
            )
        )
    species_handles = [
        Line2D(
            [],
            [],
            marker=marker,
            linestyle="",
            color="#555555",
            markersize=7.5,
            markeredgewidth=0,
            label=species,
        )
        for species, marker in species_markers.items()
    ]

    tool_legend = ax.legend(
        handles=tool_handles,
        title="Tool",
        loc="upper left",
        frameon=True,
        framealpha=0.9,
    )
    ax.add_artist(tool_legend)
    ax.legend(
        handles=species_handles,
        title="Species",
        loc=species_loc,
        ncol=2,
        frameon=True,
        framealpha=0.9,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("accuracy.csv"))
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=tuple(METRICS),
        default=list(METRICS),
    )
    args = parser.parse_args(argv)

    jobs: list[tuple[Path, str, str, list, list | None]] = []
    for metric in args.metrics:
        label, prefix, species_loc = METRICS[metric]
        seeds, surfboards = load_rows(args.csv, metric)
        jobs.append((Path(f"{prefix}.png"), label, species_loc, seeds, None))
        jobs.append(
            (
                Path(f"{prefix}_with_surfboard.png"),
                label,
                species_loc,
                seeds,
                surfboards,
            )
        )

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [
            pool.submit(render_plot, out_path, label, species_loc, seeds, sb_rows)
            for out_path, label, species_loc, seeds, sb_rows in jobs
        ]
        for future in futures:
            future.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
