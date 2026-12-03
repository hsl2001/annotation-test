#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_rows(path: str) -> list[dict[str, str]]:
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def plot_species(
    axes: np.ndarray,
    rows: list[dict[str, str]],
    title: str,
) -> None:
    models = [r["model"] for r in rows]
    y = np.arange(len(models))
    metrics_left = [
        ("intron_f1", "Intron F1", "#2b6cb0"),
        ("chain_f1", "Chain F1", "#38a169"),
    ]
    ax_l, ax_r = axes
    width = 0.36
    for idx, (col, label, color) in enumerate(metrics_left):
        vals = [float(r[col]) * 100 for r in rows]
        ax_l.barh(y + (idx - 0.5) * width, vals, height=width, label=label, color=color)
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(models, fontsize=9)
    ax_l.invert_yaxis()
    ax_l.set_xlim(0, 105)
    ax_l.set_xlabel("%")
    ax_l.set_title(f"{title} — Intron & Isoform Chain F1")
    ax_l.grid(axis="x", alpha=0.3)
    ax_l.legend(loc="lower right", fontsize=8)

    metrics_right = [
        ("alt_intron_recall", "Alt Intron R", "#dd6b20"),
        ("es_recall", "ES R", "#805ad5"),
        ("novel_intron_recall", "Novel HS Intron R", "#e53e3e"),
        ("as_minor_recall", "AS Minor Isoform R", "#319795"),
    ]
    w2 = 0.2
    for idx, (col, label, color) in enumerate(metrics_right):
        vals = [float(r[col]) * 100 for r in rows]
        offset = (idx - 1.5) * w2
        ax_r.barh(y + offset, vals, height=w2, label=label, color=color)
    ax_r.set_yticks(y)
    ax_r.set_yticklabels([])
    ax_r.invert_yaxis()
    ax_r.set_xlim(0, 100)
    ax_r.set_xlabel("%")
    ax_r.set_title(f"{title} — Alternative Splicing Recall")
    ax_r.grid(axis="x", alpha=0.3)
    ax_r.legend(loc="lower right", fontsize=8)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    specs = [tuple(item.split("=", 1)) for item in args.inputs]
    fig, axes = plt.subplots(
        len(specs),
        2,
        figsize=(14, 4.8 * len(specs)),
        squeeze=False,
    )
    for row_idx, (title, csv_path) in enumerate(specs):
        plot_species(axes[row_idx], load_rows(csv_path), title)
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
