from __future__ import annotations

import argparse
import os
from pathlib import Path

from surfboard.annotate import (
    assign_transcript_ids,
    build_records,
    chain_to_model,
    filter_seed_overlap,
    filter_single_exon_overlaps,
    group_models,
    transcript_to_model,
    validate_model,
)
from surfboard.chains import build_chains, build_loci
from surfboard.cwt import CwtFeatureBank
from surfboard.gff3 import parse_gff3, write_gff3
from surfboard.seq import read_fasta
from surfboard.sites import (
    build_candidates,
    collect_occurrences,
    extract_seed_sites,
    scan_start_stop,
    stop_positions_by_mod,
)


def default_output(seed_path: str) -> str:
    name = Path(seed_path).name
    for suffix in (".gff3.gz", ".gff3", ".gff.gz", ".gff"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return str(Path(seed_path).with_name(f"{name}.polished.gff3"))


def gene_intervals(transcripts) -> dict[str, tuple[str, int, int, str]]:
    intervals = {}
    for transcript in transcripts:
        exons = transcript.spans.get("exon") or transcript.spans.get("CDS")
        if not exons:
            continue
        start = min(span[0] for span in exons)
        end = max(span[1] for span in exons)
        previous = intervals.get(transcript.gid)
        if previous is None:
            intervals[transcript.gid] = (
                transcript.seqid,
                start,
                end,
                transcript.strand,
            )
        else:
            intervals[transcript.gid] = (
                previous[0],
                min(previous[1], start),
                max(previous[2], end),
                previous[3],
            )
    return intervals


def run(args: argparse.Namespace) -> None:
    genome = read_fasta(args.fasta)
    transcripts = parse_gff3(args.seed_gff3)
    for transcript in transcripts:
        if transcript.seqid not in genome:
            raise ValueError(f"seed seqid {transcript.seqid!r} is absent from FASTA")
    seed_sites, _, single_exon, seed_models = extract_seed_sites(transcripts, genome)
    motif_keys = {(site.motif, site.strand, site.role) for site in seed_sites}
    occurrences = collect_occurrences(genome, motif_keys, seed_sites, args.ss_radius)
    banks = {
        seqid: CwtFeatureBank(codes, radius=args.ss_radius)
        for seqid, codes in genome.items()
    }
    candidates = build_candidates(
        occurrences,
        banks,
        args.min_ss_motif,
        args.k,
        args.k_cov,
        args.random_seed,
    )
    starts, stops = scan_start_stop(genome, candidates, args.st_radius, seed_models)
    loci = build_loci(transcripts, candidates, args.st_radius, args.max_gene_size)
    chains = build_chains(
        loci,
        candidates,
        starts,
        stops,
        args.max_gene_size,
        args.min_seed_overlap,
        args.min_intron_length,
        stop_positions_by_mod(genome),
        args.workers,
    )
    intervals = gene_intervals(transcripts)
    chains = filter_seed_overlap(chains, intervals, genome, args.min_seed_overlap)
    single_models = [
        transcript_to_model(transcript, genome) for transcript in single_exon
    ]
    chains = filter_single_exon_overlaps(chains, single_models, genome)
    models = single_models + [
        chain_to_model(chain, genome, seed_models, intervals) for chain in chains
    ]
    models = [model for model in models if validate_model(model, genome)]
    groups = group_models(models)
    assign_transcript_ids(groups)
    records = build_records(groups)
    write_gff3(
        args.output,
        records,
        {seqid: len(codes) for seqid, codes in genome.items()},
    )
    if args.target:
        from accuracy import main as accuracy_main

        accuracy_main(["-r", args.target, "-q", args.output, "--protein-coding-only"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--seed-gff3", required=True)
    parser.add_argument("--output")
    parser.add_argument("--target")
    parser.add_argument("--min-ss-motif", type=int, default=100)
    parser.add_argument("--ss-radius", type=int, default=50)
    parser.add_argument("--st-radius", type=int, default=300)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--k-cov", type=float, default=0.5)
    parser.add_argument("--max-gene-size", type=int, default=100_000)
    parser.add_argument("--min-seed-overlap", type=float, default=0.5)
    parser.add_argument("--min-intron-length", type=int, default=30)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = default_output(args.seed_gff3)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
