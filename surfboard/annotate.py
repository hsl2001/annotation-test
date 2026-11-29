from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from surfboard.chains import Chain
from surfboard.gff3 import Span, Transcript, merge
from surfboard.seq import to_genomic_interval, to_tx_interval, tx_codes

TYPE_ORDER = {
    "gene": 0,
    "mRNA": 1,
    "exon": 2,
    "CDS": 3,
    "five_prime_UTR": 4,
    "three_prime_UTR": 5,
}


@dataclass
class Model:
    seqid: str
    strand: str
    gid: str
    tid: str
    exons: list[Span]
    cds: list[Span]
    five_prime_utr: list[Span]
    three_prime_utr: list[Span]
    score: float
    seed: bool


def subtract_intervals(spans: list[Span], removals: list[Span]) -> list[Span]:
    pieces = list(spans)
    for remove_start, remove_end in removals:
        remaining = []
        for start, end in pieces:
            if remove_end < start or remove_start > end:
                remaining.append((start, end))
                continue
            if start < remove_start:
                remaining.append((start, remove_start - 1))
            if remove_end < end:
                remaining.append((remove_end + 1, end))
        pieces = remaining
    return sorted(pieces)


def seed_utr_spans(
    transcript: Transcript, genome: dict[str, np.ndarray]
) -> tuple[list[Span], list[Span]]:
    five = transcript.spans.get("five_prime_UTR", [])
    three = transcript.spans.get("three_prime_UTR", [])
    if five or three:
        return merge(five), merge(three)
    exons = transcript.spans.get("exon", [])
    cds = transcript.spans.get("CDS", [])
    if not exons or not cds:
        return [], []
    utr = subtract_intervals(exons, cds)
    first_cds = min(start for start, _ in cds)
    last_cds = max(end for _, end in cds)
    if transcript.strand == "+":
        five = [span for span in utr if span[1] < first_cds]
        three = [span for span in utr if span[0] > last_cds]
    else:
        five = [span for span in utr if span[0] > last_cds]
        three = [span for span in utr if span[1] < first_cds]
    return merge(five), merge(three)


def chain_exons(chain: Chain, genome_length: int) -> list[Span]:
    tx_exons = [(chain.start.tx_start, chain.donors[0].tx_start - 1)]
    for index, (donor, acceptor) in enumerate(zip(chain.donors, chain.acceptors)):
        if index + 1 < len(chain.donors):
            tx_exons.append(
                (acceptor.tx_start + 2, chain.donors[index + 1].tx_start - 1)
            )
        else:
            tx_exons.append((acceptor.tx_start + 2, chain.stop.tx_start + 2))
    return sorted(
        to_genomic_interval(start, end, chain.strand, genome_length)
        for start, end in tx_exons
    )


def overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    return max(0, min(end_a, end_b) - max(start_a, start_b) + 1)


def chain_to_model(
    chain: Chain,
    genome: dict[str, np.ndarray],
    seed_models: dict[tuple[str, int, int, int], Transcript],
    seed_genes: dict[str, tuple[str, int, int, str]],
) -> Model:
    length = len(genome[chain.seqid])
    exons = chain_exons(chain, length)
    cds = list(exons)
    seed = seed_models.get(
        (chain.seqid, chain.strand, chain.start.tx_start, chain.stop.tx_start)
    )
    if seed is not None:
        five, three = seed_utr_spans(seed, genome)
    else:
        five, three = [], []
    gid = ""
    best_overlap = 0
    start, end = exons[0][0], exons[-1][1]
    for candidate_gid in chain.seed_genes:
        gene = seed_genes.get(candidate_gid)
        if gene is None or gene[0] != chain.seqid:
            continue
        value = overlap(start, end, gene[1], gene[2])
        if value > best_overlap:
            best_overlap = value
            gid = candidate_gid
    tid = ""
    if seed is not None and seed.spans.get("CDS") == cds:
        tid = seed.tid
    return Model(
        chain.seqid,
        "+" if chain.strand == 0 else "-",
        gid,
        tid,
        exons,
        cds,
        five,
        three,
        chain.score,
        chain.seed_count > 0,
    )


def transcript_to_model(transcript: Transcript, genome: dict[str, np.ndarray]) -> Model:
    exons = transcript.spans.get("exon", [])
    cds = transcript.spans.get("CDS", [])
    five, three = seed_utr_spans(transcript, genome)
    return Model(
        transcript.seqid,
        transcript.strand,
        transcript.gid,
        transcript.tid,
        exons,
        cds,
        five,
        three,
        0.0,
        True,
    )


def seed_exon_intervals(
    transcripts: list[Transcript],
) -> dict[tuple[str, str], list[Span]]:
    intervals: dict[tuple[str, str], list[Span]] = {}
    for transcript in transcripts:
        for span in transcript.spans.get("exon", []):
            intervals.setdefault((transcript.seqid, transcript.strand), []).append(span)
    return {key: merge(spans) for key, spans in intervals.items()}


def filter_seed_overlap(
    chains: list[Chain],
    seed_exons: dict[tuple[str, str], list[Span]],
    genome: dict[str, np.ndarray],
    min_seed_overlap: float,
) -> list[Chain]:
    kept = []
    for chain in chains:
        exons = chain_exons(chain, len(genome[chain.seqid]))
        total = sum(end - start + 1 for start, end in exons)
        strand = "+" if chain.strand == 0 else "-"
        seed_spans = seed_exons.get((chain.seqid, strand), [])
        if not seed_spans:
            if min_seed_overlap > 0:
                continue
            kept.append(chain)
            continue
        overlap_bases = sum(
            overlap(start, end, seed_start, seed_end)
            for start, end in exons
            for seed_start, seed_end in seed_spans
        )
        if overlap_bases >= min_seed_overlap * total:
            kept.append(chain)
    return kept


def filter_single_exon_overlaps(
    chains: list[Chain], models: list[Model], genome: dict[str, np.ndarray]
) -> list[Chain]:
    by_loc: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for model in models:
        if model.exons:
            by_loc.setdefault((model.seqid, model.strand), []).append(
                (model.exons[0][0], model.exons[-1][1])
            )
    index = {}
    for key, values in by_loc.items():
        values.sort()
        index[key] = ([value[0] for value in values], values)
    kept = []
    for chain in chains:
        exons = chain_exons(chain, len(genome[chain.seqid]))
        start, end = exons[0][0], exons[-1][1]
        strand = "+" if chain.strand == 0 else "-"
        entry = index.get((chain.seqid, strand))
        overlapping = False
        if entry is not None:
            starts, intervals = entry
            position = bisect_right(starts, end) - 1
            while position >= 0:
                interval_start, interval_end = intervals[position]
                if interval_end < start:
                    break
                if interval_start <= end:
                    overlapping = True
                    break
                position -= 1
        if overlapping and chain.seed_count < 2:
            continue
        kept.append(chain)
    return kept


def dedup_models(models: list[Model]) -> list[Model]:
    best: dict[tuple, Model] = {}
    for model in models:
        key = (
            model.seqid,
            model.strand,
            tuple(model.cds) if model.cds else tuple(model.exons),
        )
        previous = best.get(key)
        if previous is None or model.score > previous.score:
            best[key] = model
    return list(best.values())


def group_models(
    models: list[Model],
) -> list[tuple[str, list[Model]]]:
    groups: dict[str, list[Model]] = {}
    novel: list[Model] = []
    for model in models:
        if model.gid:
            groups.setdefault(model.gid, []).append(model)
        else:
            novel.append(model)
    novel.sort(key=lambda model: (model.seqid, model.strand, model.exons[0][0]))
    active: list[list] = []
    novel_groups: list[list] = []
    for model in novel:
        start, end = model.exons[0][0], model.exons[-1][1]
        active = [group for group in active if group[3] >= start]
        overlapping = [
            group
            for group in active
            if group[0] == model.seqid and group[1] == model.strand
        ]
        if overlapping:
            merged = overlapping[0]
            for group in overlapping[1:]:
                merged[4].extend(group[4])
                merged[3] = max(merged[3], group[3])
                active.remove(group)
            merged[4].append(model)
            merged[3] = max(merged[3], end)
        else:
            group = [model.seqid, model.strand, start, end, [model]]
            active.append(group)
            novel_groups.append(group)
    seed_index: dict[tuple[str, int], tuple[list[int], list[tuple[int, int, str]]]] = {}
    for gid, seed_models in groups.items():
        seqid = seed_models[0].seqid
        strand = seed_models[0].strand
        start = min(model.exons[0][0] for model in seed_models)
        end = max(model.exons[-1][1] for model in seed_models)
        seed_index.setdefault((seqid, strand), []).append((start, end, gid))
    for key, values in seed_index.items():
        values.sort()
        seed_index[key] = ([value[0] for value in values], values)
    novel_index = 1
    for seqid, strand, start, end, group_models_ in novel_groups:
        entry = seed_index.get((seqid, strand))
        best_gid = None
        best_overlap = 0
        if entry is not None:
            starts, intervals = entry
            index = bisect_right(starts, end) - 1
            while index >= 0:
                seed_start, seed_end, gid = intervals[index]
                if seed_end < start:
                    break
                value = overlap(start, end, seed_start, seed_end)
                if value > best_overlap:
                    best_overlap = value
                    best_gid = gid
                index -= 1
        if best_gid is not None:
            for model in group_models_:
                model.gid = best_gid
            groups[best_gid].extend(group_models_)
        else:
            gid = f"novel_gene_{novel_index}"
            novel_index += 1
            for model in group_models_:
                model.gid = gid
            groups[gid] = group_models_
    return list(groups.items())


def assign_transcript_ids(groups: list[tuple[str, list[Model]]]) -> None:
    used: set[str] = set()
    novel_index = 1
    for gid, models in groups:
        for model in models:
            if model.tid and model.tid not in used:
                used.add(model.tid)
                continue
            if gid.startswith("novel_gene_"):
                while f"novel_mrna_{novel_index}" in used:
                    novel_index += 1
                model.tid = f"novel_mrna_{novel_index}"
                used.add(model.tid)
                novel_index += 1
            else:
                index = 1
                while f"{gid}.t{index}" in used:
                    index += 1
                model.tid = f"{gid}.t{index}"
                used.add(model.tid)


def cds_phases(model: Model) -> dict[Span, int]:
    ordered = sorted(model.cds, reverse=model.strand == "-")
    phases = {}
    cumulative = 0
    for span in ordered:
        phases[span] = cumulative % 3
        cumulative += span[1] - span[0] + 1
    return phases


def build_records(
    groups: list[tuple[str, list[Model]]],
) -> list[tuple[str, str, str, int, int, str, str, str, dict[str, str]]]:
    records = []
    for gid, models in groups:
        gene_start = min(model.exons[0][0] for model in models)
        gene_end = max(model.exons[-1][1] for model in models)
        seqid = models[0].seqid
        strand = models[0].strand
        records.append(
            (seqid, "sc", "gene", gene_start, gene_end, ".", strand, ".", {"ID": gid})
        )
        for model in models:
            start, end = model.exons[0][0], model.exons[-1][1]
            records.append(
                (
                    model.seqid,
                    "sc",
                    "mRNA",
                    start,
                    end,
                    ".",
                    model.strand,
                    ".",
                    {"ID": model.tid, "Parent": gid},
                )
            )
            for index, span in enumerate(model.exons, 1):
                records.append(
                    (
                        model.seqid,
                        "sc",
                        "exon",
                        span[0],
                        span[1],
                        ".",
                        model.strand,
                        ".",
                        {"ID": f"{model.tid}.exon.{index}", "Parent": model.tid},
                    )
                )
            phases = cds_phases(model)
            for index, span in enumerate(sorted(model.cds), 1):
                records.append(
                    (
                        model.seqid,
                        "sc",
                        "CDS",
                        span[0],
                        span[1],
                        ".",
                        model.strand,
                        str(phases[span]),
                        {"ID": f"{model.tid}.CDS.{index}", "Parent": model.tid},
                    )
                )
            for feature, spans in (
                ("five_prime_UTR", model.five_prime_utr),
                ("three_prime_UTR", model.three_prime_utr),
            ):
                for index, span in enumerate(spans, 1):
                    records.append(
                        (
                            model.seqid,
                            "sc",
                            feature,
                            span[0],
                            span[1],
                            ".",
                            model.strand,
                            ".",
                            {
                                "ID": f"{model.tid}.{feature}.{index}",
                                "Parent": model.tid,
                            },
                        )
                    )
    records.sort(
        key=lambda record: (
            record[0],
            record[3],
            record[4],
            TYPE_ORDER.get(record[2], 99),
        )
    )
    return records


def validate_model(model: Model, genome: dict[str, np.ndarray]) -> bool:
    if not model.cds:
        return True
    total = sum(end - start + 1 for start, end in model.cds)
    if total % 3:
        return False
    for left, right in zip(model.exons, model.exons[1:]):
        if left[1] >= right[0]:
            return False
    strand = 0 if model.strand == "+" else 1
    codes = tx_codes(genome, model.seqid, strand)
    length = len(codes)
    tx_cds = sorted(
        to_tx_interval(start, end - start + 1, strand, length)
        for start, end in model.cds
    )
    first_start = tx_cds[0][0]
    last_end = tx_cds[-1][1]
    start_codon = codes[first_start - 1 : first_start + 2]
    stop_codon = codes[last_end - 3 : last_end]
    if list(start_codon) != [0, 3, 2]:
        return False
    return list(stop_codon) in ([3, 0, 0], [3, 0, 2], [3, 2, 0])
