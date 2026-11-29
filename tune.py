from __future__ import annotations

import itertools
import sys

from accuracy import calculate
from surfboard.__main__ import main
from surfboard.gff3 import parse_gff3

DATASETS = {
    "arabidopsis": (
        "data/truth.arabidopsis.chr5.100k.fasta.gz",
        "augustus/augustus-arabidopsis.arabidopsis.chr5.100k.gff3",
        "data/truth.arabidopsis.chr5.100k.gff3.gz",
    ),
    "rice": (
        "data/truth.rice.chr5.100k.fasta.gz",
        "augustus/augustus-rice.rice.chr5.100k.gff3",
        "data/truth.rice.chr5.100k.gff3.gz",
    ),
}


def score(truth_path: str, output: str) -> tuple[float, float]:
    ref = [t for t in parse_gff3(truth_path) if t.spans["CDS"]]
    pred = [t for t in parse_gff3(output) if t.spans["CDS"]]
    metrics = calculate(ref, pred)
    return (
        metrics["exon-segment"].as_dict()["f1"],
        metrics["transcript-CDS-chain"].as_dict()["f1"],
    )


def run(
    dataset: str, k: int, k_cov: float, min_ss_motif: int
) -> tuple[float, float]:
    fasta, seed, truth = DATASETS[dataset]
    output = f"/tmp/tune2_{dataset}_{k}_{k_cov}_{min_ss_motif}.gff3"
    main(
        [
            "--fasta",
            fasta,
            "--seed-gff3",
            seed,
            "--output",
            output,
            "--st-radius",
            "30",
            "--min-seed-overlap",
            "1.0",
            "--k",
            str(k),
            "--k-cov",
            str(k_cov),
            "--min-ss-motif",
            str(min_ss_motif),
            "--workers",
            "8",
        ]
    )
    return score(truth, output)


def main_tune() -> None:
    for dataset in DATASETS:
        for k, k_cov, min_ss_motif in itertools.product(
            (10, 20, 50, 100), (0.1, 0.3, 0.5), (100, 1000)
        ):
            exon, chain = run(dataset, k, k_cov, min_ss_motif)
            print(
                f"{dataset}\t{k}\t{k_cov}\t{min_ss_motif}\t"
                f"{exon:.4f}\t{chain:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    sys.exit(main_tune())
