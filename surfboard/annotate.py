from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from surfboard.gff3 import Span, Transcript

FEATURE_ORDER = {
    "gene": 0,
    "mRNA": 1,
    "exon": 2,
    "five_prime_UTR": 3,
    "CDS": 4,
    "three_prime_UTR": 5,
}
GffRecord = tuple[str, str, str, int, int, str, str, str, dict[str, str]]


@dataclass(frozen=True, slots=True)
class Model:
    seqid: str
    strand: str
    gid: str
    tid: str
    exons: list[Span]
    cds: list[Span]
    utr5: list[Span]
    utr3: list[Span]
    source: str


def _cds_phases(cds: list[Span], strand: str) -> list[str]:
    ordered = list(enumerate(cds))
    if strand == "-":
        ordered.reverse()
    phases = ["0"] * len(cds)
    cum = 0
    for idx, (a, b) in ordered:
        phases[idx] = str((3 - (cum % 3)) % 3)
        cum += b - a + 1
    return phases


def build_output_records(transcripts: list[Transcript]) -> list[GffRecord]:
    by_gene: dict[tuple[str, str, str], list[Model]] = defaultdict(list)
    seen_chains: set[tuple[str, str, tuple[Span, ...]]] = set()

    for tr in transcripts:
        cds = list(tr.spans.get("CDS", []))
        exons = list(tr.spans.get("exon", [])) or list(cds)
        key_spans = tuple(cds or exons)
        if not key_spans:
            continue
        chain_key = (tr.seqid, tr.strand, key_spans)
        if chain_key in seen_chains:
            continue
        seen_chains.add(chain_key)
        by_gene[tr.seqid, tr.strand, tr.gid].append(
            Model(
                tr.seqid,
                tr.strand,
                tr.gid,
                tr.tid,
                exons,
                cds,
                list(tr.spans.get("five_prime_UTR", [])),
                list(tr.spans.get("three_prime_UTR", [])),
                "surfboard",
            )
        )

    records: list[GffRecord] = []
    for (seqid, strand, gid), group in by_gene.items():
        g_start = min(a for m in group for a, _ in m.exons)
        g_end = max(b for m in group for _, b in m.exons)
        records.append(
            (seqid, "surfboard", "gene", g_start, g_end, ".", strand, ".", {"ID": gid})
        )
        for m in group:
            records.append(
                (
                    seqid,
                    m.source,
                    "mRNA",
                    min(a for a, _ in m.exons),
                    max(b for _, b in m.exons),
                    ".",
                    strand,
                    ".",
                    {"ID": m.tid, "Parent": gid},
                )
            )
            feature_groups = (
                ("exon", "exon", m.exons, None),
                ("five_prime_UTR", "utr5", m.utr5, None),
                ("CDS", "cds", m.cds, _cds_phases(m.cds, strand)),
                ("three_prime_UTR", "utr3", m.utr3, None),
            )
            for feature, tag, spans, phases in feature_groups:
                for idx, (a, b) in enumerate(spans, 1):
                    records.append(
                        (
                            seqid,
                            m.source,
                            feature,
                            a,
                            b,
                            ".",
                            strand,
                            phases[idx - 1] if phases is not None else ".",
                            {"ID": f"{m.tid}.{tag}.{idx}", "Parent": m.tid},
                        )
                    )

    records.sort(
        key=lambda r: (
            r[0],
            r[3],
            r[4],
            FEATURE_ORDER.get(r[2], 9),
            r[6],
            r[8].get("ID", ""),
        )
    )
    return records
