from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

LUT = np.full(256, 4, np.uint8)
for _code, _value in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3), strict=True):
    LUT[_code] = _value
COMPLEMENT = np.array([3, 2, 1, 0, 4], np.uint8)
STOP_CODONS = ((3, 0, 0), (3, 0, 2), (3, 2, 0))
STOP_TRIPLETS = frozenset(STOP_CODONS)


def open_text(path: str | Path, mode: str = "rt"):
    path = str(path)
    return (gzip.open if path.endswith(".gz") else open)(path, mode, encoding="utf-8")


def read_fasta(path: str | Path) -> dict[str, np.ndarray]:
    records: dict[str, np.ndarray] = {}
    name: str | None = None
    bases = bytearray()

    def finish() -> None:
        nonlocal bases
        if not bases:
            raise ValueError(f"{path}: empty FASTA record {name!r}")
        records[name] = LUT[np.frombuffer(bases, np.uint8)]
        bases = bytearray()

    with open_text(path) as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    finish()
                header = line[1:].split(maxsplit=1)
                if not header or header[0] in records:
                    raise ValueError(
                        f"{path}:{line_number}: missing or duplicate FASTA ID"
                    )
                name = header[0]
            elif line:
                if name is None:
                    raise ValueError(f"{path}:{line_number}: expected a FASTA header")
                bases.extend("".join(line.split()).encode("ascii", errors="replace"))
    if name is None:
        raise ValueError(f"{path}: no FASTA records")
    finish()
    return records


def revcomp(codes: np.ndarray) -> np.ndarray:
    return COMPLEMENT[codes[::-1]]


def build_tx_seqs(genome: dict[str, np.ndarray]) -> dict[tuple[str, int], np.ndarray]:
    return {
        (seqid, strand): (codes if strand == 0 else revcomp(codes))
        for seqid, codes in genome.items()
        for strand in (0, 1)
    }


def to_tx_interval(
    plus_start: int, length: int, strand: int, genome_length: int
) -> tuple[int, int]:
    if strand == 0:
        return plus_start, plus_start + length - 1
    return genome_length - plus_start - length + 2, genome_length - plus_start + 1


def to_genomic_interval(
    tx_start: int, tx_end: int, strand: int, genome_length: int
) -> tuple[int, int]:
    if strand == 0:
        return tx_start, tx_end
    return genome_length - tx_end + 1, genome_length - tx_start + 1
