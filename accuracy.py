#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

from surfboard.gff3 import Span, Transcript, merge, parse_gff3

Loc = tuple[str, str]
Chain = tuple[str, str, tuple[Span, ...]]
Locus = tuple[set[Chain], set[Chain]]
ORDER = (
    "nt",
    "exon-segment",
    "intron-segment",
    "donor-site",
    "acceptor-site",
    "start-site",
    "stop-site",
    "transcript-CDS-chain",
    "alternative-isoform",
)


@dataclass(frozen=True, slots=True)
class Counts:
    tp: int
    fp: int
    fn: int

    @property
    def reference(self) -> int:
        return self.tp + self.fn

    @property
    def prediction(self) -> int:
        return self.tp + self.fp

    def __add__(self, other: Counts) -> Counts:
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    def as_dict(self) -> dict:
        total = self.reference + self.prediction
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "reference": self.reference,
            "prediction": self.prediction,
            "precision": self.tp / self.prediction
            if self.prediction
            else (0.0 if total else None),
            "recall": self.tp / self.reference if self.reference else None,
            "f1": 2 * self.tp / total if total else None,
        }


def read_gff3(path: str) -> tuple[list[Transcript], dict]:
    transcripts = parse_gff3(path)
    return transcripts, {
        "transcripts_scored": len(transcripts),
        "transcripts_with_CDS": sum(bool(t.spans["CDS"]) for t in transcripts),
        "unique_seqids": len({t.seqid for t in transcripts}),
    }


def chain_keys(transcripts: list[Transcript]) -> set[Chain]:
    return {
        (t.seqid, t.strand, tuple(t.spans.get("CDS") or t.spans["exon"]))
        for t in transcripts
        if t.spans.get("CDS") or t.spans.get("exon")
    }


def group_loci(rchains: set[Chain], pchains: set[Chain]) -> list[Locus]:
    by_loc: dict[Loc, list[tuple[int, int, bool, Chain]]] = defaultdict(list)
    for is_ref, chains in ((True, rchains), (False, pchains)):
        for chain in chains:
            seqid, strand, spans = chain
            by_loc[seqid, strand].append((spans[0][0], spans[-1][1], is_ref, chain))
    loci: list[Locus] = []
    for items in by_loc.values():
        items.sort(key=lambda item: (item[0], item[1]))
        ref_set: set[Chain] = set()
        pred_set: set[Chain] = set()
        cur_end = -1
        for start, end, is_ref, chain in items:
            if (ref_set or pred_set) and start > cur_end:
                loci.append((ref_set, pred_set))
                ref_set, pred_set = set(), set()
                cur_end = end
            else:
                cur_end = max(cur_end, end)
            (ref_set if is_ref else pred_set).add(chain)
        if ref_set or pred_set:
            loci.append((ref_set, pred_set))
    return loci


def exact_counts(ref: set, pred: set) -> Counts:
    tp = len(ref & pred)
    return Counts(tp, len(pred) - tp, len(ref) - tp)


def span_overlap(a: list[Span], b: list[Span]) -> int:
    overlap = 0
    i = j = 0
    while i < len(a) and j < len(b):
        x0, x1 = a[i]
        y0, y1 = b[j]
        overlap += max(0, min(x1, y1) - max(x0, y0) + 1)
        if x1 <= y1:
            i += 1
        else:
            j += 1
    return overlap


def locus_nt_counts(rchains: set[Chain], pchains: set[Chain]) -> Counts:
    rcov = merge([span for _, _, spans in rchains for span in spans])
    pcov = merge([span for _, _, spans in pchains for span in spans])
    nref = sum(y - x + 1 for x, y in rcov)
    npred = sum(y - x + 1 for x, y in pcov)
    tp = span_overlap(rcov, pcov)
    return Counts(tp, npred - tp, nref - tp)


def intron_keys(chains: set[Chain]) -> set[tuple[str, str, int, int]]:
    return {
        (seqid, strand, b + 1, c - 1)
        for seqid, strand, spans in chains
        for (_, b), (c, _) in pairwise(spans)
        if b + 1 < c
    }


def junction_sites(
    introns: set[tuple[str, str, int, int]], site: str
) -> set[tuple[str, str, int]]:
    return {
        (seqid, strand, a if (strand == "+") == (site == "donor") else b)
        for seqid, strand, a, b in introns
    }


def coding_sites(chains: set[Chain], site: str) -> set[tuple[str, str, int]]:
    return {
        (s, d, spans[0][0] if (d == "+") == (site == "start") else spans[-1][1])
        for s, d, spans in chains
    }


def score_locus(locus: Locus) -> dict[str, Counts]:
    rchains, pchains = locus
    ri, pi = intron_keys(rchains), intron_keys(pchains)
    is_alt = len(rchains) > 1 or len(pchains) > 1
    chain_counts = exact_counts(rchains, pchains)
    result = {
        "nt": locus_nt_counts(rchains, pchains),
        "exon-segment": exact_counts(
            {(s, d, a, b) for s, d, spans in rchains for a, b in spans},
            {(s, d, a, b) for s, d, spans in pchains for a, b in spans},
        ),
        "intron-segment": exact_counts(ri, pi),
        "transcript-CDS-chain": chain_counts,
        "alternative-isoform": chain_counts if is_alt else Counts(0, 0, 0),
    }
    for site in ("donor", "acceptor"):
        result[f"{site}-site"] = exact_counts(
            junction_sites(ri, site), junction_sites(pi, site)
        )
    for site in ("start", "stop"):
        result[f"{site}-site"] = exact_counts(
            coding_sites(rchains, site), coding_sites(pchains, site)
        )
    return result


def calculate(ref: list[Transcript], pred: list[Transcript]) -> dict[str, Counts]:
    loci = group_loci(chain_keys(ref), chain_keys(pred))
    totals = {name: Counts(0, 0, 0) for name in ORDER}
    if not loci:
        return totals
    with ThreadPoolExecutor() as pool:
        for partial in pool.map(score_locus, loci):
            for name in ORDER:
                totals[name] = totals[name] + partial[name]
    return totals


def format_value(value: object, pct: bool) -> str:
    return ("NA" if value is None else f"{value:.2%}") if pct else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--reference", required=True)
    parser.add_argument("-q", "--query", required=True)
    parser.add_argument("-s", "--seed")
    parser.add_argument("--protein-coding-only", action="store_true")
    parser.add_argument("--format", choices=("text", "tsv", "json"), default="text")
    args = parser.parse_args(argv)
    try:
        ref, ref_meta = read_gff3(args.reference)
        pred, pred_meta = read_gff3(args.query)
        seed = read_gff3(args.seed)[0] if args.seed else None
        if args.protein_coding_only:
            ref = [t for t in ref if t.spans["CDS"]]
            pred = [t for t in pred if t.spans["CDS"]]
            if seed is not None:
                seed = [t for t in seed if t.spans["CDS"]]
        result = calculate(ref, pred)
        seed_result = calculate(ref, seed) if seed is not None else None
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.format == "json":
        print(
            json.dumps(
                {
                    "settings": {"protein_coding_only": args.protein_coding_only},
                    "reference": {**ref_meta, "transcripts_scored": len(ref)},
                    "query": {**pred_meta, "transcripts_scored": len(pred)},
                    "metrics": {k: result[k].as_dict() for k in ORDER},
                },
                indent=2,
            )
        )
    elif args.format == "tsv":
        keys = (
            "f1",
            "precision",
            "recall",
            "tp",
            "fp",
            "fn",
            "reference",
            "prediction",
        )
        print("\t".join(("metric", *keys)))
        for name in ORDER:
            d = result[name].as_dict()
            print(
                "\t".join(
                    (
                        name,
                        *(
                            "NA"
                            if d[k] is None
                            else f"{d[k]:.8f}"
                            if k in keys[:3]
                            else str(d[k])
                            for k in keys
                        ),
                    )
                )
            )
    else:
        rows: list[tuple[str, ...]] = [
            ("metric", "F1", "precision", "recall", "TP", "FP", "FN")
        ]
        for name in ORDER:
            d = result[name].as_dict()
            sd = seed_result[name].as_dict() if seed_result is not None else None
            rows.append(
                (
                    name,
                    *(
                        format_value(d[k], k in ("f1", "precision", "recall"))
                        + (
                            ""
                            if sd is None
                            else f" ({format_value(sd[k], k in ('f1', 'precision', 'recall'))})"
                        )
                        for k in ("f1", "precision", "recall", "tp", "fp", "fn")
                    ),
                )
            )
        widths = [max(map(len, column)) for column in zip(*rows)]
        for row in rows:
            print("  ".join(value.ljust(width) for value, width in zip(row, widths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
