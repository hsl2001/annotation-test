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


def load_locus_rows(
    csv_path: Path,
) -> tuple[list[tuple[str, str, float, float]], list[tuple[str, str, float, float]]]:
    species_names = {
        "arabidopsis": "Arabidopsis",
        "human": "Human",
        "mouse": "Mouse",
        "tomato": "Tomato",
        "rice": "Rice",
        "elegans": "Celegans",
    }
    seeds: list[tuple[str, str, float, float]] = []
    surfboards: list[tuple[str, str, float, float]] = []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["metric"] != "locus":
                continue
            species = species_names[row["truth"].split(".")[1]]
            precision = float(row["precision"])
            recall = float(row["recall"])
            tool = row["tool"]
            if tool.startswith("surfboard"):
                base_tool = tool.removeprefix("surfboard (").removesuffix(" seed)")
                surfboards.append((base_tool, species, precision, recall))
            else:
                seeds.append((tool, species, precision, recall))
    return seeds, surfboards


def render_locus_plot(
    output_path: Path,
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
    ax.set_xlabel("Locus Precision", fontsize=11.5)
    ax.set_ylabel("Locus Recall", fontsize=11.5)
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
        loc="lower right",
        ncol=2,
        frameon=True,
        framealpha=0.9,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("accuracy.csv"))
    args = parser.parse_args(argv)

    seeds, surfboards = load_locus_rows(args.csv)
    jobs = (
        (Path("locus_f1_recall.png"), None),
        (Path("locus_f1_recall_with_surfboard.png"), surfboards),
    )
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [
            pool.submit(render_locus_plot, out_path, seeds, sb_rows)
            for out_path, sb_rows in jobs
        ]
        for future in futures:
            future.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
