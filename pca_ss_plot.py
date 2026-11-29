#!/usr/bin/env python3
import argparse

from umap_ss_plot import (
    MAX_POSITIVES,
    WINDOW,
    export_csv,
    pca_embedding,
    plot,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="pca_ss")
    parser.add_argument("--max-positives", type=int, default=MAX_POSITIVES)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()
    if args.csv is not None:
        export_csv(args.csv, args.max_positives, None, pca_embedding)
        export_csv(f"{args.csv}.rt", args.max_positives, WINDOW, pca_embedding)
    else:
        plot(args.output, args.max_positives, None, pca_embedding)
        plot(f"{args.output}_rt", args.max_positives, WINDOW, pca_embedding)


if __name__ == "__main__":
    main()
