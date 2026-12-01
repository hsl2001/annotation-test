from __future__ import annotations

import argparse
import os
from pathlib import Path

from surfboard.annotate import build_output_records
from surfboard.chains import build_alt_chains
from surfboard.gff3 import parse_gff3, write_gff3
from surfboard.seq import build_tx_seqs, read_fasta
from surfboard.sites import build_candidates, extract_seed_info, stop_positions_by_mod


def default_output(seed_path: str) -> str:
    name = Path(seed_path).name
    for suffix in (".gff3.gz", ".gff3", ".gff.gz", ".gff"):
        if name.endswith(suffix):
            name = name.removesuffix(suffix)
            break
    return str(Path(seed_path).with_name(f"{name}.polished.gff3"))


def run(args: argparse.Namespace) -> None:
    genome = read_fasta(args.fasta)
    transcripts = parse_gff3(args.seed_gff3)
    for transcript in transcripts:
        if transcript.seqid not in genome:
            raise ValueError(f"seed seqid {transcript.seqid!r} is absent from FASTA")
    tx_seqs = build_tx_seqs(genome)
    seed_sites, valid_pairs, min_intron_len, loci = extract_seed_info(
        transcripts, tx_seqs
    )
    candidates = build_candidates(
        genome, tx_seqs, seed_sites, args.ss_radius, args.workers
    )
    stops_map = stop_positions_by_mod(tx_seqs)
    alt_chains = build_alt_chains(
        loci,
        candidates,
        valid_pairs,
        min_intron_len,
        tx_seqs,
        stops_map,
        args.workers,
    )
    records = build_output_records(transcripts, alt_chains, genome)
    write_gff3(
        args.output,
        records,
        {seqid: len(codes) for seqid, codes in genome.items()},
    )
    if args.target:
        from accuracy import main as accuracy_main

        accuracy_main(
            [
                "-r",
                args.target,
                "-q",
                args.output,
                "-s",
                args.seed_gff3,
                "--protein-coding-only",
            ]
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--seed-gff3", required=True)
    parser.add_argument("--output")
    parser.add_argument("--target")
    parser.add_argument("--ss-radius", type=int, default=30)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = default_output(args.seed_gff3)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
