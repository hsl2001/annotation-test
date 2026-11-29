#!/usr/bin/env python3
import argparse

from umap_ss_plot import MAX_POSITIVES, WINDOW, export_csv, plot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="umap_ss_rt")
    parser.add_argument("--max-positives", type=int, default=MAX_POSITIVES)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()
    if args.csv is not None:
        export_csv(args.csv, args.max_positives, WINDOW)
    else:
        plot(args.output, args.max_positives, WINDOW)


if __name__ == "__main__":
    main()
