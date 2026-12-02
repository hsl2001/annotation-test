#!/usr/bin/env python3
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.metrics import silhouette_score

from surfboard.cwt import PERIODS, W0, CwtFeatureBank, cwt_features, read_fasta
from umap_ss_plot import (
    DATASETS,
    KINDS,
    MAX_POSITIVES,
    SEED,
    build_candidates,
    read_annotation,
    sample_candidates,
    splice_sites,
    umap_embedding,
)


def load_prefix_blocks(fasta, truth, max_positives, max_upstream):
    codes = read_fasta(fasta)
    name = next(iter(codes))
    sequence = codes[name]
    masks = splice_sites(read_annotation(truth), name, len(sequence))
    positions, strands, kinds, labels = build_candidates(sequence, masks)
    bank = CwtFeatureBank(sequence, PERIODS, W0)
    index = sample_candidates(kinds, labels, np.random.default_rng(SEED), max_positives)
    pos = positions[index]
    strand = strands[index]
    step = np.where(strand == 0, 1, -1)
    all_pos = np.concatenate(
        [pos - offset * step for offset in range(max_upstream + 1)]
    )
    all_strands = np.tile(strand, max_upstream + 1)
    blocks = np.split(cwt_features(bank, all_pos, all_strands), max_upstream + 1)
    return blocks, labels[index], kinds[index]


def _embed_task(task):
    row, column, k, features, y = task
    embedding = umap_embedding(features)
    score = float(silhouette_score(embedding, y))
    return row, column, k, embedding, score


def plot_silhouette(scores, max_upstream, output):
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    xs = np.arange(max_upstream + 1)
    cmap = plt.get_cmap("tab10")
    for column, kind in enumerate(KINDS):
        ax = axes[column // 2, column % 2]
        for row, (label, _, _) in enumerate(DATASETS):
            ax.plot(
                xs,
                scores[row, column],
                marker="o",
                markersize=4,
                linewidth=1.5,
                color=cmap(row),
                label=label,
            )
        ax.set_title(kind)
        ax.set_xticks(xs)
        ax.grid(alpha=0.25)
        if column // 2 == 1:
            ax.set_xlabel("Upstream bases added (bp)")
        if column % 2 == 0:
            ax.set_ylabel("UMAP silhouette score")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(DATASETS))
    figure.tight_layout(rect=(0, 0.05, 1, 0.99))
    path = f"{output}_sil.png"
    figure.savefig(path, dpi=220)
    plt.close(figure)
    print(f"wrote {path}")


def plot_umap_grid(embeddings, scores, ys, show_ks, output):
    selected_rows = [0, 3]
    row_specs = [(row, column) for row in selected_rows for column in (0, 2)]
    figure, axes = plt.subplots(
        len(row_specs),
        len(show_ks),
        figsize=(3.4 * len(show_ks), 3.4 * len(row_specs)),
    )
    for r_idx, (row, column) in enumerate(row_specs):
        label = DATASETS[row][0]
        kind = KINDS[column]
        y = ys[(row, column)]
        for c_idx, k in enumerate(show_ks):
            ax = axes[r_idx, c_idx]
            emb = embeddings[(row, column, k)]
            score = scores[row, column, k]
            for value, color, marker in ((0, "#1f77b4", "o"), (1, "#d62728", "^")):
                selected = y == value
                ax.scatter(
                    emb[selected, 0],
                    emb[selected, 1],
                    c=color,
                    marker=marker,
                    s=6,
                    alpha=0.65,
                )
            ax.set_title(f"{label} {kind} +{k}bp\nsil={score:.3f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    handles = [
        Line2D([], [], marker="o", linestyle="", color="#1f77b4", label="negative"),
        Line2D([], [], marker="^", linestyle="", color="#d62728", label="positive"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2)
    figure.tight_layout(rect=(0, 0.03, 1, 0.99))
    path = f"{output}_umap.png"
    figure.savefig(path, dpi=220)
    plt.close(figure)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="umap_ss_prefix")
    parser.add_argument("--max-positives", type=int, default=MAX_POSITIVES)
    parser.add_argument("--max-upstream", type=int, default=10)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    tasks = []
    ys = {}
    for row, (label, fasta, truth) in enumerate(DATASETS):
        blocks, labels, kinds = load_prefix_blocks(
            fasta, truth, args.max_positives, args.max_upstream
        )
        print(f"loaded {label}", flush=True)
        for column in range(len(KINDS)):
            mask = kinds == column
            y = labels[mask]
            if mask.sum() < 3 or len(np.unique(y)) < 2:
                continue
            ys[(row, column)] = y
            kind_blocks = [block[mask] for block in blocks]
            for k in range(args.max_upstream + 1):
                features = np.hstack(kind_blocks[: k + 1])
                tasks.append((row, column, k, features, y))

    scores = np.full((len(DATASETS), len(KINDS), args.max_upstream + 1), np.nan)
    embeddings = {}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for row, column, k, emb, score in pool.map(_embed_task, tasks):
            scores[row, column, k] = score
            embeddings[(row, column, k)] = emb

    plot_silhouette(scores, args.max_upstream, args.output)
    show_ks = [k for k in (0, 1, 2, 3, 5, 10) if k <= args.max_upstream]
    plot_umap_grid(embeddings, scores, ys, show_ks, args.output)


if __name__ == "__main__":
    main()
