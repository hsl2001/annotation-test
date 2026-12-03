#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from surfboard.gff3 import parse_gff3

CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")

Intron = tuple[str, int, int]
Chain = tuple[str, tuple[tuple[int, int], ...]]


@dataclass(frozen=True, slots=True)
class Evidence:
    introns: Counter[Intron]
    chains: Counter[Chain]
    retained: Counter[Intron]
    spliced_reads: int


@dataclass(frozen=True, slots=True)
class ModelPred:
    name: str
    introns: set[Intron]
    chains: set[Chain]
    exons: set[tuple[str, int, int]]
    transcripts: int


def parse_cigar_blocks(
    pos: int, cigar: str
) -> tuple[list[tuple[int, int]], tuple[tuple[int, int], ...]]:
    blocks: list[tuple[int, int]] = []
    introns: list[tuple[int, int]] = []
    cursor = pos
    block_start = pos
    for length_str, op in CIGAR_RE.findall(cigar):
        length = int(length_str)
        if op == "N":
            if cursor > block_start:
                blocks.append((block_start, cursor - 1))
            introns.append((cursor, cursor + length - 1))
            cursor += length
            block_start = cursor
        elif op in ("M", "D", "=", "X"):
            cursor += length
    if cursor > block_start:
        blocks.append((block_start, cursor - 1))
    return blocks, tuple(introns)


def read_strand(flag: int, tags: list[str]) -> str | None:
    is_rev = bool(flag & 16)
    for tag in tags:
        if tag.startswith("ts:A:"):
            ts = tag[5:]
            if ts == "+":
                return "-" if is_rev else "+"
            if ts == "-":
                return "+" if is_rev else "-"
    return None


def read_divergence(tags: list[str]) -> float | None:
    for tag in tags:
        if tag.startswith("de:f:"):
            return float(tag[5:])
    return None


def extract_bam_evidence(
    samtools: str,
    bam: str,
    chrom: str,
    max_de: float | None,
) -> Evidence:
    proc = subprocess.Popen(
        [samtools, "view", "-F", "2308", bam, chrom],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    introns: Counter[Intron] = Counter()
    chains: Counter[Chain] = Counter()
    read_blocks: list[tuple[str, list[tuple[int, int]]]] = []
    spliced_reads = 0
    for line in proc.stdout:
        parts = line.rstrip("\n").split("\t")
        cigar = parts[5]
        if "N" not in cigar:
            continue
        tags = parts[11:]
        if max_de is not None:
            de = read_divergence(tags)
            if de is not None and de > max_de:
                continue
        strand = read_strand(int(parts[1]), tags)
        if strand is None:
            continue
        blocks, chain_coords = parse_cigar_blocks(int(parts[3]), cigar)
        if not chain_coords:
            continue
        spliced_reads += 1
        for start, end in chain_coords:
            introns[(strand, start, end)] += 1
        chains[(strand, chain_coords)] += 1
        read_blocks.append((strand, blocks))
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"samtools view failed with {proc.returncode}")
    retained = count_retained_introns(introns, read_blocks)
    return Evidence(introns, chains, retained, spliced_reads)


def count_retained_introns(
    introns: Counter[Intron],
    read_blocks: list[tuple[str, list[tuple[int, int]]]],
) -> Counter[Intron]:
    by_strand: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for strand, start, end in introns:
        by_strand[strand].append((start, end))
    for spans in by_strand.values():
        spans.sort()
    retained: Counter[Intron] = Counter()
    for strand, blocks in read_blocks:
        spans = by_strand.get(strand)
        if not spans:
            continue
        for b_start, b_end in blocks:
            lo, hi = 0, len(spans)
            while lo < hi:
                mid = (lo + hi) // 2
                if spans[mid][0] <= b_start:
                    lo = mid + 1
                else:
                    hi = mid
            idx = lo
            while idx < len(spans) and spans[idx][0] < b_end:
                i_start, i_end = spans[idx]
                if i_end < b_end:
                    retained[(strand, i_start, i_end)] += 1
                idx += 1
    return retained


def spans_to_introns(spans: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    ordered = sorted(spans)
    return tuple(
        (ordered[i][1] + 1, ordered[i + 1][0] - 1) for i in range(len(ordered) - 1)
    )


def extract_gff3_pred(name: str, path: str, chrom: str, feature: str) -> ModelPred:
    transcripts = parse_gff3(path)
    introns: set[Intron] = set()
    chains: set[Chain] = set()
    exons: set[tuple[str, int, int]] = set()
    count = 0
    for tx in transcripts:
        if tx.seqid != chrom or tx.strand not in ("+", "-"):
            continue
        spans = tx.spans.get(feature) or tx.spans.get("CDS") or tx.spans.get("exon")
        if not spans:
            continue
        count += 1
        for start, end in spans:
            exons.add((tx.strand, start, end))
        if len(spans) < 2:
            continue
        coords = spans_to_introns(spans)
        chains.add((tx.strand, coords))
        for start, end in coords:
            introns.add((tx.strand, start, end))
    return ModelPred(name, introns, chains, exons, count)


def classify_alt_introns(
    introns: set[Intron],
    chains: set[Chain],
) -> tuple[set[Intron], set[Intron], set[Intron], set[Intron]]:
    by_strand: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for strand, start, end in introns:
        by_strand[strand].append((start, end))
    alt: set[Intron] = set()
    a5ss: set[Intron] = set()
    a3ss: set[Intron] = set()
    for strand, spans in by_strand.items():
        spans.sort()
        active: list[tuple[int, int]] = []
        for start, end in spans:
            active = [a for a in active if a[1] >= start]
            for p_start, p_end in active:
                if (p_start, p_end) == (start, end):
                    continue
                i1, i2 = (strand, p_start, p_end), (strand, start, end)
                alt.add(i1)
                alt.add(i2)
                if p_start == start:
                    target = a3ss if strand == "+" else a5ss
                    target.add(i1)
                    target.add(i2)
                elif p_end == end:
                    target = a5ss if strand == "+" else a3ss
                    target.add(i1)
                    target.add(i2)
            active.append((start, end))
    es: set[Intron] = set()
    by_chain_start: dict[tuple[str, int], set[int]] = defaultdict(set)
    for strand, coords in chains:
        for i in range(len(coords) - 1):
            by_chain_start[(strand, coords[i][0])].add(coords[i + 1][1])
    for strand, start, end in introns:
        if end in by_chain_start.get((strand, start), ()):
            es.add((strand, start, end))
            alt.add((strand, start, end))
    return alt, a5ss, a3ss, es


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        p_start, p_end = merged[-1]
        if start <= p_end:
            merged[-1] = (p_start, max(p_end, end))
        else:
            merged.append((start, end))
    return merged


def overlaps_any(intervals: list[tuple[int, int]], start: int, end: int) -> bool:
    lo, hi = 0, len(intervals)
    while lo < hi:
        mid = (lo + hi) // 2
        if intervals[mid][1] < start:
            lo = mid + 1
        else:
            hi = mid
    return lo < len(intervals) and intervals[lo][0] <= end


def cluster_as_loci(chain_counts: dict[Chain, int]) -> list[list[Chain]]:
    by_strand: dict[str, list[tuple[int, int, Chain]]] = defaultdict(list)
    for chain in chain_counts:
        strand, coords = chain
        by_strand[strand].append((coords[0][0], coords[-1][1], chain))
    as_loci: list[list[Chain]] = []
    for entries in by_strand.values():
        entries.sort()
        cluster: list[Chain] = []
        cluster_end = -1
        for start, end, chain in entries:
            if not cluster or start <= cluster_end:
                cluster.append(chain)
                cluster_end = max(cluster_end, end)
            else:
                if len(cluster) >= 2:
                    as_loci.append(cluster)
                cluster = [chain]
                cluster_end = end
        if len(cluster) >= 2:
            as_loci.append(cluster)
    return as_loci


def count_pred_ir(pred: ModelPred, ir_introns: set[Intron]) -> int:
    by_strand: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for strand, start, end in pred.exons:
        by_strand[strand].append((start, end))
    for spans in by_strand.values():
        spans.sort()
    hits = 0
    for intron in ir_introns:
        if intron not in pred.introns:
            continue
        strand, i_start, i_end = intron
        for e_start, e_end in by_strand.get(strand, ()):
            if e_start < i_start and e_end > i_end:
                hits += 1
                break
            if e_start >= i_start:
                break
    return hits


def prf(tp: int, ref_n: int, pred_n: int) -> tuple[float, float, float]:
    recall = tp / ref_n if ref_n else 0.0
    precision = tp / pred_n if pred_n else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def evaluate_model(
    pred: ModelPred,
    exp_introns: set[Intron],
    exp_regions: dict[str, list[tuple[int, int]]],
    alt_introns: set[Intron],
    a5ss: set[Intron],
    a3ss: set[Intron],
    es: set[Intron],
    ir_introns: set[Intron],
    novel_introns: set[Intron],
    exp_chains: set[Chain],
    novel_chains: set[Chain],
    as_loci: list[list[Chain]],
    major_chains: set[Chain],
    minor_chains: set[Chain],
) -> dict[str, object]:
    scoped_introns = {
        i for i in pred.introns if overlaps_any(exp_regions.get(i[0], []), i[1], i[2])
    }
    scoped_chains = {
        c
        for c in pred.chains
        if overlaps_any(exp_regions.get(c[0], []), c[1][0][0], c[1][-1][1])
    }
    in_tp = len(scoped_introns & exp_introns)
    in_p, in_r, in_f1 = prf(in_tp, len(exp_introns), len(scoped_introns))
    alt_tp = len(pred.introns & alt_introns)
    a5_tp = len(pred.introns & a5ss)
    a3_tp = len(pred.introns & a3ss)
    es_tp = len(pred.introns & es)
    ir_tp = count_pred_ir(pred, ir_introns)
    nov_in_tp = len(pred.introns & novel_introns)
    ch_tp = len(scoped_chains & exp_chains)
    ch_p, ch_r, ch_f1 = prf(ch_tp, len(exp_chains), len(scoped_chains))
    maj_tp = len(pred.chains & major_chains)
    min_tp = len(pred.chains & minor_chains)
    nov_ch_tp = len(pred.chains & novel_chains)
    multi_as = sum(sum(1 for c in locus if c in pred.chains) >= 2 for locus in as_loci)
    return {
        "model": pred.name,
        "scoped_introns": len(scoped_introns),
        "scoped_chains": len(scoped_chains),
        "intron_tp": in_tp,
        "intron_recall": in_r,
        "intron_precision": in_p,
        "intron_f1": in_f1,
        "alt_intron_recall": alt_tp / len(alt_introns) if alt_introns else 0.0,
        "a5ss_recall": a5_tp / len(a5ss) if a5ss else 0.0,
        "a3ss_recall": a3_tp / len(a3ss) if a3ss else 0.0,
        "es_recall": es_tp / len(es) if es else 0.0,
        "ir_recall": ir_tp / len(ir_introns) if ir_introns else 0.0,
        "novel_intron_tp": nov_in_tp,
        "novel_intron_recall": nov_in_tp / len(novel_introns) if novel_introns else 0.0,
        "chain_tp": ch_tp,
        "chain_recall": ch_r,
        "chain_precision": ch_p,
        "chain_f1": ch_f1,
        "as_major_recall": maj_tp / len(major_chains) if major_chains else 0.0,
        "as_minor_recall": min_tp / len(minor_chains) if minor_chains else 0.0,
        "as_multi_loci_tp": multi_as,
        "as_multi_loci_total": len(as_loci),
        "novel_chain_tp": nov_ch_tp,
        "novel_chain_recall": nov_ch_tp / len(novel_chains) if novel_chains else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samtools", required=True)
    parser.add_argument("--bam", required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--min-support", type=int, required=True)
    parser.add_argument("--max-de", type=float)
    parser.add_argument("--feature", choices=("exon", "CDS"), default="exon")
    parser.add_argument("--out-csv")
    args = parser.parse_args(argv)

    model_specs = [tuple(spec.split("=", 1)) for spec in args.models]
    with ThreadPoolExecutor(max_workers=len(model_specs) + 2) as pool:
        f_ev = pool.submit(
            extract_bam_evidence, args.samtools, args.bam, args.chrom, args.max_de
        )
        f_truth = pool.submit(
            extract_gff3_pred, "truth", args.truth, args.chrom, args.feature
        )
        f_models = [
            pool.submit(extract_gff3_pred, name, path, args.chrom, args.feature)
            for name, path in model_specs
        ]
        ev = f_ev.result()
        truth = f_truth.result()
        preds = [truth, *(f.result() for f in f_models)]

    exp_introns = {k for k, v in ev.introns.items() if v >= args.min_support}
    exp_chain_counts = {k: v for k, v in ev.chains.items() if v >= args.min_support}
    exp_chains = set(exp_chain_counts)
    ir_introns = {k for k in exp_introns if ev.retained.get(k, 0) >= args.min_support}
    alt_introns, a5ss, a3ss, es = classify_alt_introns(exp_introns, exp_chains)
    novel_introns = exp_introns - truth.introns
    novel_chains = exp_chains - truth.chains
    as_loci = cluster_as_loci(exp_chain_counts)
    major_chains = {max(locus, key=lambda c: exp_chain_counts[c]) for locus in as_loci}
    minor_chains = {c for locus in as_loci for c in locus} - major_chains

    raw_regions: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for strand, start, end in exp_introns:
        raw_regions[strand].append((start, end))
    for strand, coords in exp_chains:
        raw_regions[strand].append((coords[0][0], coords[-1][1]))
    exp_regions = {s: merge_intervals(iv) for s, iv in raw_regions.items()}

    print(
        f"chrom={args.chrom} spliced_reads={ev.spliced_reads} "
        f"min_support={args.min_support} feature={args.feature} "
        f"exp_introns={len(exp_introns)} alt={len(alt_introns)} "
        f"(A5SS={len(a5ss)} A3SS={len(a3ss)} ES={len(es)} IR={len(ir_introns)}) "
        f"novel_in={len(novel_introns)} exp_chains={len(exp_chains)} "
        f"as_loci={len(as_loci)} minor={len(minor_chains)} novel_ch={len(novel_chains)}"
    )

    with ThreadPoolExecutor(max_workers=len(preds)) as pool:
        rows = list(
            pool.map(
                lambda p: evaluate_model(
                    p,
                    exp_introns,
                    exp_regions,
                    alt_introns,
                    a5ss,
                    a3ss,
                    es,
                    ir_introns,
                    novel_introns,
                    exp_chains,
                    novel_chains,
                    as_loci,
                    major_chains,
                    minor_chains,
                ),
                preds,
            )
        )

    header = (
        f"{'model':<24} {'inR':>6} {'inP':>6} {'inF1':>6} "
        f"{'altR':>6} {'A5SS':>6} {'A3SS':>6} {'ES':>6} {'IR':>6} {'novIn':>6} "
        f"{'chR':>6} {'chP':>6} {'chF1':>6} {'majR':>6} {'minR':>6} {'AS2+':>9}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['model']:<24} "
            f"{row['intron_recall']:6.1%} {row['intron_precision']:6.1%} {row['intron_f1']:6.1%} "
            f"{row['alt_intron_recall']:6.1%} {row['a5ss_recall']:6.1%} "
            f"{row['a3ss_recall']:6.1%} {row['es_recall']:6.1%} {row['ir_recall']:6.1%} "
            f"{row['novel_intron_recall']:6.1%} "
            f"{row['chain_recall']:6.1%} {row['chain_precision']:6.1%} {row['chain_f1']:6.1%} "
            f"{row['as_major_recall']:6.1%} {row['as_minor_recall']:6.1%} "
            f"{row['as_multi_loci_tp']:4d}/{row['as_multi_loci_total']:<4d}"
        )

    if args.out_csv:
        out_path = Path(args.out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
