from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

from surfboard.seq import open_text

Span = tuple[int, int]
TRANSCRIPT_TYPES = {"mRNA", "transcript"}
CHILD_TYPES = {
    "exon",
    "CDS",
    "five_prime_UTR",
    "three_prime_UTR",
    "start_codon",
    "stop_codon",
}


@dataclass
class Transcript:
    seqid: str
    strand: str
    gid: str
    tid: str
    spans: dict[str, list[Span]] = field(default_factory=dict)


def merge(spans: list[Span]) -> list[Span]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def parse_attributes(text: str) -> dict[str, str]:
    attributes: dict[str, str] = {}
    for item in text.split(";"):
        item = item.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in {"ID", "Parent"} and key.endswith("ID") and key[:-2].isdigit():
            key = "ID"
        attributes[key] = unquote(value.strip())
    return attributes


def parse_gff3(path: str | Path) -> list[Transcript]:
    genes: dict[str, tuple[str, str, int, int]] = {}
    transcripts: dict[str, Transcript] = {}
    children: list[tuple[list[str], str, str, str, int, int]] = []
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 9:
                print(f"{path}:{line_number}: malformed GFF3 line")
                continue
            seqid, _, feature, start, end, _, strand, _, attributes_text = fields
            try:
                start, end = int(start), int(end)
            except ValueError:
                print(f"{path}:{line_number}: malformed coordinates")
                continue
            if start > end:
                print(f"{path}:{line_number}: start exceeds end")
                continue
            attributes = parse_attributes(attributes_text)
            if feature == "gene":
                gid = attributes.get("ID") or attributes.get("Name")
                if gid:
                    genes[gid] = (seqid, strand, start, end)
            elif feature in TRANSCRIPT_TYPES:
                tid = attributes.get("ID")
                if not tid:
                    print(f"{path}:{line_number}: transcript without ID")
                    continue
                gid = attributes.get("Parent") or tid
                transcripts[tid] = Transcript(seqid, strand, gid, tid)
                genes.setdefault(gid, (seqid, strand, start, end))
            elif feature in CHILD_TYPES:
                parent = attributes.get("Parent")
                if not parent:
                    print(f"{path}:{line_number}: {feature} without Parent")
                    continue
                children.append((parent.split(","), feature, seqid, strand, start, end))
    for parents, feature, seqid, strand, start, end in children:
        for parent in parents:
            transcript = transcripts.get(parent)
            if transcript is None:
                gene = genes.get(parent)
                if gene is None:
                    gene = (seqid, strand, start, end)
                    genes[parent] = gene
                transcript = Transcript(gene[0], gene[1], parent, parent)
                transcripts[parent] = transcript
            transcript.spans.setdefault(feature, []).append((start, end))
    result = []
    for transcript in transcripts.values():
        for feature in transcript.spans:
            transcript.spans[feature] = merge(transcript.spans[feature])
        transcript.spans.setdefault("exon", [])
        transcript.spans.setdefault("CDS", [])
        if not transcript.spans["exon"] and transcript.spans["CDS"]:
            transcript.spans["exon"] = list(transcript.spans["CDS"])
        if transcript.spans["exon"] or transcript.spans["CDS"]:
            result.append(transcript)
    return result


def format_attributes(attributes: dict[str, str]) -> str:
    return ";".join(f"{key}={value}" for key, value in attributes.items())


def write_gff3(
    path: str | Path,
    records: list[tuple[str, str, str, int, int, str, str, str, dict[str, str]]],
    sequence_regions: dict[str, int],
) -> None:
    path = str(path)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8") as handle:
        handle.write("##gff-version 3\n")
        for seqid, length in sequence_regions.items():
            handle.write(f"##sequence-region {seqid} 1 {length}\n")
        for record in records:
            seqid, source, feature, start, end, score, strand, phase, attributes = (
                record
            )
            handle.write(
                "\t".join(
                    (
                        seqid,
                        source,
                        feature,
                        str(start),
                        str(end),
                        score,
                        strand,
                        phase,
                        format_attributes(attributes),
                    )
                )
                + "\n"
            )
