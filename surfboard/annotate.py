from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from surfboard.chains import AltChain
from surfboard.gff3 import Span, Transcript, merge
from surfboard.seq import STOP_CODONS, revcomp, to_genomic_interval

STOP_TRIPLETS = set(STOP_CODONS)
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


def _validate_cds(
    cds_genomic: list[Span], strand: str, genome: dict[str, np.ndarray], seqid: str
) -> bool:
    if not cds_genomic:
        return False
    if any(
        cds_genomic[i][1] >= cds_genomic[i + 1][0] for i in range(len(cds_genomic) - 1)
    ):
        return False
    codes = genome[seqid]
    ordered = cds_genomic if strand == "+" else list(reversed(cds_genomic))
    spliced = np.concatenate(
        [
            codes[a - 1 : b] if strand == "+" else revcomp(codes[a - 1 : b])
            for a, b in ordered
        ]
    )
    if len(spliced) < 6 or len(spliced) % 3 != 0:
        return False
    return not any(
        (int(spliced[p]), int(spliced[p + 1]), int(spliced[p + 2])) in STOP_TRIPLETS
        for p in range(0, len(spliced) - 3, 3)
    )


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


def build_output_records(
    seed_transcripts: list[Transcript],
    alt_chains: list[AltChain],
    genome: dict[str, np.ndarray],
) -> list[GffRecord]:
    models: list[Model] = []
    seen_chains: set[tuple[str, str, tuple[Span, ...]]] = set()

    for tr in seed_transcripts:
        cds = list(tr.spans.get("CDS", []))
        exons = list(tr.spans.get("exon", [])) or list(cds)
        utr5 = list(tr.spans.get("five_prime_UTR", []))
        utr3 = list(tr.spans.get("three_prime_UTR", []))
        models.append(
            Model(tr.seqid, tr.strand, tr.gid, tr.tid, exons, cds, utr5, utr3, "seed")
        )
        key_spans = tuple(cds or exons)
        if key_spans:
            seen_chains.add((tr.seqid, tr.strand, key_spans))

    alt_counter: dict[str, int] = defaultdict(int)
    for alt in alt_chains:
        seq_len = len(genome[alt.seqid])
        strand_char = "+" if alt.strand == 0 else "-"
        cds = sorted(
            to_genomic_interval(a, b, alt.strand, seq_len) for a, b in alt.tx_spans
        )
        chain_key = (alt.seqid, strand_char, tuple(cds))
        if chain_key in seen_chains or not _validate_cds(
            cds, strand_char, genome, alt.seqid
        ):
            continue
        seen_chains.add(chain_key)
        alt_counter[alt.gene_id] += 1
        models.append(
            Model(
                alt.seqid,
                strand_char,
                alt.gene_id,
                f"{alt.gene_id}.alt_{alt_counter[alt.gene_id]}",
                merge(cds + alt.utr5 + alt.utr3),
                cds,
                alt.utr5,
                alt.utr3,
                "surfboard",
            )
        )

    by_gene: dict[tuple[str, str, str], list[Model]] = defaultdict(list)
    for model in models:
        by_gene[model.seqid, model.strand, model.gid].append(model)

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
