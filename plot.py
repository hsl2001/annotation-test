#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from numpy.typing import NDArray
from scipy.fft import fft, ifft, next_fast_len

from surfboard.cwt import build_kernel
from surfboard.seq import open_text, read_fasta

matplotlib.use("Agg")
plt.rcParams["svg.fonttype"] = "none"

Interval = tuple[str, int, int, str]
Arr = NDArray[Any]
ArrayPair = tuple[Arr, Arr]
ExclusionSpans = dict[tuple[bool, bool], ArrayPair]
ExonSets = dict[str, list[Interval]]
SpliceSites = dict[str, list[int]]
TranscriptFeatures = tuple[list[Interval], list[Interval]]
MotifTables = tuple[list[ArrayPair], list[Arr]]
RenderTask = tuple[Callable[..., None], tuple[Any, ...]]

PLOT_NAMES: tuple[str, ...] = (
    "exons",
    "introns",
    "exons-mutated",
    "introns-mutated",
    "control",
    "control-aggt",
    "control-aggt-p1",
    "single-exons",
    "first-exons",
    "last-exons",
    "first-last-exons",
    "details",
    "control-no-repeat",
    "control-aggt-no-repeat",
    "control-aggt-p1-no-repeat",
    "control-gtag",
    "control-gtag-no-repeat",
    "regions",
)
PLOT_CHOICES: tuple[str, ...] = ("all", *PLOT_NAMES)
REPEAT_TYPES: frozenset[str] = frozenset(("repeat_region", "mobile_element"))
BOUNDARIES: tuple[str, str] = ("start", "end")
CONTROL_REPLICATES = 2
ABS_RADIUS = 600
WINDOW_RADIUS = 15
PERIODS: tuple[float, ...] = (2.0, 3.0, 4.0)
MAPPINGS: dict[str, NDArray[np.complex64]] = {
    "low-intron": np.array(
        [
            (1.0 + 1.0j) / math.sqrt(2.0),
            (-1.0 - 1.0j) / math.sqrt(2.0),
            (-1.0 + 1.0j) / math.sqrt(2.0),
            (1.0 - 1.0j) / math.sqrt(2.0),
            0.0j,
        ],
        dtype=np.complex64,
    ),
    "bp": np.array(
        [1.0 + 0.0j, 0.0 + 1.0j, 0.0 - 1.0j, -1.0 + 0.0j, 0.0j],
        dtype=np.complex64,
    ),
}


def gff_records(path: Path) -> Iterator[list[str]]:
    with open_text(path) as stream:
        for line_no, line in enumerate(stream, 1):
            if line.startswith("#"):
                if line.rstrip() == "##FASTA":
                    break
                continue
            stripped = line.rstrip("\r\n")
            if not stripped:
                continue
            row = stripped.split("\t")
            if len(row) != 9:
                raise ValueError(f"Expected 9 GFF/GTF columns at line {line_no}")
            yield row


def gff_attributes(text: str) -> dict[str, str]:
    attributes: dict[str, str] = {}
    for field in text.split(";"):
        key, sep, value = field.partition("=")
        if sep:
            attributes[key.strip()] = value
    return attributes


def sort_intervals(intervals: Sequence[Interval] | set[Interval]) -> list[Interval]:
    return sorted(intervals, key=lambda x: (x[2] - x[1] + 1, x))


def merge_spans(spans: list[tuple[int, int]]) -> ArrayPair:
    if not spans:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    spans.sort()
    merged: list[list[int]] = [[spans[0][0], spans[0][1]]]
    for start, end in spans[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    arr = np.asarray(merged, dtype=np.int64)
    return np.ascontiguousarray(arr[:, 0]), np.ascontiguousarray(arr[:, 1])


@dataclass(frozen=True)
class Contig:
    length: int
    plus: int
    minus: int

    def offset(self, strand: str) -> int:
        return self.plus if strand == "+" else self.minus

    def bounds(self, start: int, end: int, strand: str) -> tuple[int, int]:
        if strand not in ("+", "-") or start < 1 or end < start or end > self.length:
            raise ValueError(f"Invalid interval: {start}-{end} ({strand})")
        first = start - 1 if strand == "+" else self.length - end
        return first, first + end - start + 1


def build_contigs(codes: dict[str, NDArray[np.uint8]]) -> dict[str, Contig]:
    contigs: dict[str, Contig] = {}
    offset = 0
    for name, seq in codes.items():
        length = len(seq)
        contigs[name] = Contig(length, offset, offset + length)
        offset += 2 * length
    return contigs


def validate_interval(
    contigs: dict[str, Contig],
    name: str,
    start: int,
    end: int,
    strand: str = "+",
    kind: str = "Contig",
) -> Interval:
    if name not in contigs:
        raise ValueError(f"{kind} absent from CWT matrix: {name}")
    contigs[name].bounds(start, end, strand)
    return (name, start, end, strand)


def parse_regions(specs: Sequence[str], contigs: dict[str, Contig]) -> list[Interval]:
    intervals: list[Interval] = []
    for spec in specs:
        bed_path = Path(spec)
        if bed_path.is_file():
            with open_text(bed_path) as stream:
                for line_no, line in enumerate(stream, 1):
                    stripped = line.rstrip("\r\n")
                    if not stripped or stripped.startswith(("#", "track", "browser")):
                        continue
                    fields = stripped.split("\t")
                    if len(fields) < 3:
                        raise ValueError(
                            f"Expected at least 3 BED columns at line {line_no}"
                        )
                    strand = (
                        fields[5]
                        if len(fields) > 5 and fields[5] in ("+", "-")
                        else "+"
                    )
                    intervals.append(
                        validate_interval(
                            contigs,
                            fields[0],
                            int(fields[1]) + 1,
                            int(fields[2]),
                            strand,
                            "BED contig",
                        )
                    )
            continue

        parts = spec.split(":")
        if len(parts) not in (2, 3) or "-" not in parts[1]:
            raise ValueError(
                f"Invalid region spec {spec!r}; expected "
                "SEQID:START-END[:STRAND] or BED file"
            )
        start_text, end_text = parts[1].split("-", 1)
        strand = parts[2] if len(parts) == 3 else "+"
        intervals.append(
            validate_interval(
                contigs,
                parts[0],
                int(start_text.replace(",", "")),
                int(end_text.replace(",", "")),
                strand,
            )
        )

    if not intervals:
        raise ValueError("No regions found")
    return intervals


class CwtMatrix:
    def __init__(
        self, matrix: np.memmap, contigs: dict[str, Contig], widths: list[float]
    ) -> None:
        self.matrix = matrix
        self.contigs = contigs
        self.widths = widths

    def close(self) -> None:
        if (mm := getattr(self.matrix, "_mmap", None)) is not None:
            mm.close()
        del self.matrix

    @classmethod
    def compute(
        cls,
        codes_by_contig: dict[str, NDArray[np.uint8]],
        contigs: dict[str, Contig],
        periods: tuple[float, ...],
        base: NDArray[np.complex64],
        target_dir: Path,
        chunk: int,
        threads: int,
    ) -> CwtMatrix:
        if not periods or any(not math.isfinite(p) or p < 2 for p in periods):
            raise ValueError("CWT periods must be at least 2 bp")
        kernels = [build_kernel(period) for period in periods]
        radii = [len(kernel) // 2 for kernel in kernels]
        max_radius = max(radii)
        effective_chunk = min(chunk, max(c.length for c in contigs.values()))
        n_fft = next_fast_len(effective_chunk + 4 * max_radius)
        kernel_ffts = [
            np.asarray(fft(kernel[::-1], n=n_fft), dtype=np.complex128)
            for kernel in kernels
        ]
        total_rows = sum(2 * contig.length for contig in contigs.values())
        target_dir.mkdir(parents=True, exist_ok=True)
        matrix = np.lib.format.open_memmap(
            target_dir / "surf-cwt.npy",
            mode="w+",
            dtype=np.float32,
            shape=(total_rows, len(periods)),
        )

        def compute_chunk(job: tuple[str, int]) -> None:
            name, start = job
            contig = contigs[name]
            end = min(contig.length, start + effective_chunk)
            seg_start = max(0, start - max_radius)
            seg_end = min(contig.length, end + max_radius)
            signal = base[codes_by_contig[name][seg_start:seg_end]].astype(
                np.complex128
            )
            sig_fft = np.asarray(fft(signal, n=n_fft), dtype=np.complex128)
            powers = np.empty((end - start, len(periods)), dtype=np.float32)
            for scale_idx, (radius, kernel_fft) in enumerate(
                zip(radii, kernel_ffts, strict=True)
            ):
                conv = np.asarray(ifft(sig_fft * kernel_fft), dtype=np.complex128)
                offset = radius - seg_start
                coeffs = conv[start + offset : end + offset]
                powers[:, scale_idx] = (coeffs.real**2 + coeffs.imag**2).astype(
                    np.float32
                )
            matrix[contig.plus + start : contig.plus + end] = powers

        jobs = [
            (name, start)
            for name, contig in contigs.items()
            for start in range(0, contig.length, effective_chunk)
        ]
        if threads > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                for _ in pool.map(compute_chunk, jobs, buffersize=threads):
                    pass
        else:
            for job in jobs:
                compute_chunk(job)

        for contig in contigs.values():
            matrix[contig.minus : contig.minus + contig.length] = matrix[
                contig.plus : contig.minus
            ][::-1]
        matrix.flush()
        return cls(matrix, contigs, list(periods))

    def aggregate_boundaries(
        self,
        intervals: Sequence[Interval],
        rows: int,
        radius: int = ABS_RADIUS,
    ) -> ArrayPair:
        ordered = sort_intervals(intervals)
        interval_count = len(ordered)
        window_length = 2 * radius + 1
        row_count = min(rows, interval_count)
        row_edges = np.linspace(0, interval_count, row_count + 1).astype(np.int64)
        totals = np.zeros(
            (row_count, 2, window_length, len(self.widths)), dtype=np.float64
        )
        counts = np.zeros((row_count, 2, window_length, 1), dtype=np.int64)

        for row_index in range(row_count):
            complete = [0, 0]
            batch = ordered[int(row_edges[row_index]) : int(row_edges[row_index + 1])]
            for name, start, end, strand in batch:
                contig = self.contigs[name]
                offset = contig.offset(strand)
                first, last = contig.bounds(start, end, strand)
                for boundary_index, center in ((0, first), (1, last - 1)):
                    left = center - radius
                    right = center + radius + 1
                    if 0 <= left and right <= contig.length:
                        totals[row_index, boundary_index] += self.matrix[
                            offset + left : offset + right
                        ]
                        complete[boundary_index] += 1
                        continue
                    clipped_left = max(0, left)
                    clipped_right = min(contig.length, right)
                    if clipped_left >= clipped_right:
                        continue
                    dest = slice(clipped_left - left, clipped_right - left)
                    totals[row_index, boundary_index, dest] += self.matrix[
                        offset + clipped_left : offset + clipped_right
                    ]
                    counts[row_index, boundary_index, dest] += 1
            counts[row_index, 0] += complete[0]
            counts[row_index, 1] += complete[1]

        row_totals = totals.transpose(0, 1, 3, 2)
        row_counts = counts.transpose(0, 1, 3, 2)
        total = row_totals.sum(axis=0)
        count = row_counts.sum(axis=0)
        mean_profile = np.divide(
            total,
            count,
            out=np.full(total.shape, np.nan, dtype=np.float64),
            where=count > 0,
        )
        np.divide(row_totals, row_counts, out=row_totals, where=row_counts > 0)
        row_totals[np.broadcast_to(row_counts == 0, row_totals.shape)] = np.nan
        return row_totals.astype(np.float32), mean_profile


class GenomeData:
    def __init__(
        self,
        gff: Path,
        contigs: dict[str, Contig],
        codes: dict[str, NDArray[np.uint8]],
    ) -> None:
        self.gff = gff
        self.contigs = contigs
        self.codes = codes
        self.names = list(contigs)
        self.name_to_id = {name: index for index, name in enumerate(self.names)}
        self.c_lens = np.array(
            [contigs[name].length for name in self.names], dtype=np.int64
        )
        self.c_offs = np.concatenate(([0], np.cumsum(self.c_lens[:-1])))
        (
            self.exon_sets,
            self.has_repeats,
            self._excl_spans,
            self.splice_sites,
            self.transcript_features,
        ) = self._parse_gff()
        self._motif_cache: dict[bool, MotifTables] = {}

    def _global_offset(self, contig: str) -> int:
        return int(self.c_offs[self.name_to_id[contig]])

    def _parse_gff(
        self,
    ) -> tuple[ExonSets, bool, ExclusionSpans, SpliceSites, list[TranscriptFeatures]]:
        gene_ids: set[str] = set()
        rrna_ids: set[str] = set()
        parents_by_id: dict[str, list[str]] = {}
        exon_rows: list[tuple[list[str], list[str]]] = []
        cds_rows: list[tuple[list[str], list[str]]] = []
        rep_spans: list[tuple[int, int]] = []

        for row in gff_records(self.gff):
            ftype = row[2]
            if ftype in REPEAT_TYPES and row[0] in self.contigs:
                name, start, end = row[0], int(row[3]), int(row[4])
                if start < 1 or end < start or end > self.contigs[name].length:
                    raise ValueError(f"Invalid repeat interval: {name}:{start}-{end}")
                off = self._global_offset(name)
                rep_spans.append((off + start, off + end))
            attrs = gff_attributes(row[8])
            parents = [p for p in attrs.get("Parent", "").split(",") if p]
            is_rrna = (
                ftype == "rRNA"
                or attrs.get("gbkey") == "rRNA"
                or attrs.get("biotype") == "rRNA"
                or attrs.get("gene_biotype") == "rRNA"
                or any(
                    attrs.get(key, "").endswith("ribosomal RNA")
                    for key in ("product", "description")
                )
            )
            if ident := attrs.get("ID"):
                parents_by_id[ident] = parents
                if ftype == "gene":
                    gene_ids.add(ident)
                if is_rrna:
                    rrna_ids.add(ident)
            if not is_rrna:
                if ftype == "exon":
                    exon_rows.append((row, parents))
                elif ftype == "CDS":
                    cds_rows.append((row, parents))

        anc_cache: dict[str, tuple[list[str], bool]] = {}

        def resolve_ancestors(parent: str) -> tuple[list[str], bool]:
            if parent not in anc_cache:
                seen, pending, genes, rrna = set(), [parent], [], False
                while pending:
                    cur = pending.pop()
                    if cur in seen:
                        continue
                    seen.add(cur)
                    if cur in rrna_ids:
                        rrna = True
                    if cur in gene_ids:
                        genes.append(cur)
                    else:
                        pending.extend(parents_by_id.get(cur, ()))
                anc_cache[parent] = (genes, rrna)
            return anc_cache[parent]

        def collect(
            rows: list[tuple[list[str], list[str]]], kind: str
        ) -> tuple[set[Interval], dict[str, list[Interval]]]:
            all_intervals: set[Interval] = set()
            by_tx: dict[str, list[Interval]] = defaultdict(list)
            for row, parents in rows:
                resolved = [resolve_ancestors(parent) for parent in parents]
                if any(rrna for _, rrna in resolved):
                    continue
                iv = validate_interval(
                    self.contigs, row[0], int(row[3]), int(row[4]), row[6], kind
                )
                all_intervals.add(iv)
                for parent, (genes, _) in zip(parents, resolved, strict=True):
                    if genes:
                        by_tx[parent].append(iv)
            return all_intervals, by_tx

        intervals, tx_exons = collect(exon_rows, "Exon contig")
        if not intervals:
            raise ValueError(
                "No exon features found; CDS is not silently substituted for exon"
            )
        _, tx_cds = collect(cds_rows, "CDS contig")

        sites: dict[str, set[int]] = defaultdict(set)
        single_exons: set[Interval] = set()
        first_exons: set[Interval] = set()
        last_exons: set[Interval] = set()
        first_last_start: set[Interval] = set()
        first_last_end: set[Interval] = set()
        introns: set[Interval] = set()

        for raw_exons in tx_exons.values():
            exons = sorted(set(raw_exons), key=lambda x: (x[1], x[2]))
            name, _, _, strand = exons[0]
            plus = strand == "+"
            length = self.contigs[name].length
            terminal_sites = (
                exons[0][1],
                exons[0][1] + 1,
                exons[-1][2] - 1,
                exons[-1][2],
            )
            sites[name].update(
                site - 1 for site in terminal_sites if 1 <= site <= length
            )
            for (_, _, e0, _), (_, s1, _, _) in pairwise(exons):
                lo, hi = e0 + 1, s1 - 1
                if hi >= lo:
                    introns.add((name, lo, hi, strand))
                    sites[name].update(
                        site - 1
                        for site in (lo, lo + 1, hi - 1, hi)
                        if lo <= site <= hi and 1 <= site <= length
                    )
            f_pos = exons[0][1] if plus else exons[-1][2]
            l_pos = exons[-1][2] if plus else exons[0][1]
            first_match = [x for x in exons if (x[1] if plus else x[2]) == f_pos]
            last_match = [x for x in exons if (x[2] if plus else x[1]) == l_pos]
            first_exons.update(first_match)
            last_exons.update(last_match)
            if len(exons) < 2:
                single_exons.update(exons)
            else:
                first_last_start.update(first_match)
                first_last_end.update(last_match)

        exon_spans = [
            (self._global_offset(name) + start, self._global_offset(name) + end)
            for name, start, end, _ in intervals
        ]
        intron_spans = [
            (self._global_offset(name) + start, self._global_offset(name) + end)
            for name, start, end, _ in introns
        ]
        excl: ExclusionSpans = {
            (False, False): merge_spans(exon_spans),
            (False, True): merge_spans(exon_spans + intron_spans),
        }
        if rep_spans:
            excl[True, False] = merge_spans(exon_spans + rep_spans)
            excl[True, True] = merge_spans(exon_spans + intron_spans + rep_spans)

        return (
            {
                "exons": sort_intervals(intervals),
                "introns": sort_intervals(introns),
                "single-exons": sort_intervals(single_exons),
                "first-exons": sort_intervals(first_exons),
                "last-exons": sort_intervals(last_exons),
                "first-last-start": sort_intervals(first_last_start),
                "first-last-end": sort_intervals(first_last_end),
            },
            bool(rep_spans),
            excl,
            {name: sorted(pos) for name, pos in sites.items()},
            [
                (
                    sort_intervals(set(exons)),
                    sort_intervals(set(tx_cds.get(parent, ()))),
                )
                for parent, exons in tx_exons.items()
            ],
        )

    def _motif_tables(self, gtag: bool = False) -> MotifTables:
        if gtag in self._motif_cache:
            return self._motif_cache[gtag]

        if gtag:
            motifs = ((2, 3, 0, 2), (1, 3, 0, 1))
            start_shift, end_shift = 1, 2
        else:
            motifs = ((0, 2, 2, 3), (0, 1, 1, 3))
            start_shift, end_shift = 3, 0

        pos_lists: list[list[Arr]] = [[], []]
        cid_lists: list[list[Arr]] = [[], []]
        end_lists: list[list[Arr]] = [[], []]

        for contig_index, name in enumerate(self.names):
            bases = self.codes[name]
            if len(bases) < 3:
                continue
            offset = self._global_offset(name)
            left_bases, right_bases = bases[:-1], bases[1:]
            for strand_idx, (s0, s1, e0, e1) in enumerate(motifs):
                starts = (
                    np.nonzero((left_bases == s0) & (right_bases == s1))[0]
                    + start_shift
                ).astype(np.int32)
                starts = starts[starts <= len(bases)]
                pos_lists[strand_idx].append(starts)
                cid_lists[strand_idx].append(
                    np.full(len(starts), contig_index, dtype=np.int32)
                )
                ends = np.nonzero((left_bases == e0) & (right_bases == e1))[0].astype(
                    np.int64
                )
                end_lists[strand_idx].append(ends + end_shift + offset)

        candidates = [
            (
                np.concatenate(pos_lists[i])
                if pos_lists[i]
                else np.empty(0, dtype=np.int32),
                np.concatenate(cid_lists[i])
                if cid_lists[i]
                else np.empty(0, dtype=np.int32),
            )
            for i in range(2)
        ]
        ends = [
            np.concatenate(end_lists[i])
            if end_lists[i]
            else np.empty(0, dtype=np.int64)
            for i in range(2)
        ]
        if all(candidate[0].size == 0 for candidate in candidates):
            motif_name = "GT/AG" if gtag else "AG/GT-flanked"
            raise ValueError(f"No {motif_name} sites available in the provided FASTA")
        self._motif_cache[gtag] = (candidates, ends)
        return self._motif_cache[gtag]

    def sample_controls(
        self,
        seed: int,
        aggt: bool = False,
        length_offset: int = 0,
        repeat_free: bool = False,
        attempts: int = 200,
        gtag: bool = False,
    ) -> list[Interval]:
        use_motifs = aggt or gtag
        candidates, end_sites = self._motif_tables(gtag) if use_motifs else ([], [])
        end_margin = 0 if gtag else 2
        excluded_starts, excluded_ends = self._excl_spans[
            repeat_free and self.has_repeats, gtag
        ]
        genome_weights = np.cumsum(self.c_lens, dtype=np.float64)
        rng = np.random.default_rng(seed)
        feature_type = "introns" if gtag else "exons"
        required_lengths = np.array(
            [
                end - start + 1 + length_offset
                for _, start, end, _ in self.exon_sets[feature_type]
            ],
            dtype=np.int64,
        )

        result_contigs = np.full(len(required_lengths), -1, dtype=np.int32)
        result_starts = np.empty_like(required_lengths)
        result_ends = np.empty_like(required_lengths)
        result_strands = np.empty(len(required_lengths), dtype=np.int8)
        remaining = np.arange(len(required_lengths), dtype=np.int64)

        for _ in range(attempts):
            if not len(remaining):
                break
            sampled_strands = (rng.random(len(remaining)) >= 0.5).astype(np.int8)
            if use_motifs:
                batches = []
                for strand_idx, (positions, cids) in enumerate(candidates):
                    selected = remaining[sampled_strands == strand_idx]
                    if not len(positions) or not len(selected):
                        continue
                    picks = rng.integers(0, len(positions), size=len(selected))
                    batch_cids = cids[picks]
                    starts = positions[picks].astype(np.int64)
                    ends = starts + required_lengths[selected] - 1
                    end_positions = end_sites[strand_idx]
                    global_ends = self.c_offs[batch_cids] + ends
                    end_indices = np.minimum(
                        np.searchsorted(end_positions, global_ends),
                        max(0, len(end_positions) - 1),
                    )
                    end_matches = (
                        end_positions[end_indices] == global_ends
                        if len(end_positions)
                        else False
                    )
                    valid = (
                        (ends <= self.c_lens[batch_cids] - end_margin)
                        & (len(end_positions) > 0)
                        & end_matches
                    )
                    batches.append(
                        (selected, batch_cids, starts, ends, strand_idx, valid)
                    )
            else:
                batch_cids = np.minimum(
                    np.searchsorted(
                        genome_weights,
                        rng.random(len(remaining)) * genome_weights[-1],
                        side="right",
                    ),
                    len(self.names) - 1,
                )
                contig_lengths = self.c_lens[batch_cids]
                lengths = required_lengths[remaining]
                starts = (
                    np.floor(
                        rng.random(len(remaining))
                        * np.maximum(1, contig_lengths - lengths + 1)
                    ).astype(np.int64)
                    + 1
                )
                batches = [
                    (
                        remaining,
                        batch_cids,
                        starts,
                        starts + lengths - 1,
                        sampled_strands,
                        contig_lengths >= lengths,
                    )
                ]

            for selected, batch_cids, starts, ends, strands, valid in batches:
                global_starts = self.c_offs[batch_cids] + starts
                global_ends = self.c_offs[batch_cids] + ends
                excl_idx = (
                    np.searchsorted(excluded_starts, global_ends, side="right") - 1
                )
                outside = (excl_idx < 0) | (
                    excluded_ends[np.maximum(excl_idx, 0)] < global_starts
                )
                accepted = valid & outside
                hits = selected[accepted]
                result_contigs[hits] = batch_cids[accepted]
                result_starts[hits] = starts[accepted]
                result_ends[hits] = ends[accepted]
                result_strands[hits] = (
                    strands if isinstance(strands, int) else strands[accepted]
                )

            remaining = remaining[result_contigs[remaining] < 0]

        valid_indices = np.flatnonzero(result_contigs >= 0)
        if not len(valid_indices):
            feature_name = (
                "GT/AG non-genic"
                if gtag
                else "AG/GT-flanked non-exon"
                if aggt
                else "non-exon"
            )
            raise ValueError(
                f"Could not place any {feature_name} control at the requested lengths"
            )

        return [
            (
                self.names[result_contigs[index]],
                int(result_starts[index]),
                int(result_ends[index]),
                "+" if result_strands[index] == 0 else "-",
            )
            for index in valid_indices
        ]

    def mutate_codes(self, seed: int) -> dict[str, NDArray[np.uint8]]:
        if not self.splice_sites:
            raise ValueError("No splice sites found")
        rng = np.random.default_rng(seed)
        mutated: dict[str, NDArray[np.uint8]] = {}
        for name in self.names:
            arr = self.codes[name].copy()
            for index in self.splice_sites.get(name, ()):
                current = int(arr[index])
                if current < 4:
                    pick = int(rng.integers(3))
                    arr[index] = pick + (pick >= current)
                else:
                    arr[index] = int(rng.integers(4))
            mutated[name] = arr
        return mutated


def resample_mean(values: Arr, bins: int) -> Arr:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or not len(array) or bins < 1:
        raise ValueError(
            "Resampling requires nonempty position-by-scale values and positive bins"
        )
    edges = np.linspace(0.0, len(array), bins + 1)
    cumulative = np.concatenate(
        (np.zeros((1, array.shape[1])), np.cumsum(array, axis=0)), axis=0
    )
    lower = np.floor(edges).astype(np.int64)
    interpolated = cumulative[lower] + (
        (edges - lower)[:, None] * array[np.minimum(lower, len(array) - 1)]
    )
    return np.diff(interpolated, axis=0) / (len(array) / bins)


def _render_abs(
    boundary: str,
    image_values: Arr,
    profile: Arr,
    widths: list[float],
    interval_count: int,
    radius: int,
    dpi: int,
    output: Path,
) -> None:
    positions = np.arange(-radius, radius + 1)
    extent = (-radius - 0.5, radius + 0.5, 0, interval_count)
    figure, axes = plt.subplots(
        2,
        len(widths),
        figsize=(4.1 * len(widths), 6),
        gridspec_kw={"height_ratios": (4, 1.2)},
        layout="constrained",
        squeeze=False,
    )
    for scale_index in range(len(widths)):
        image_axis, energy_axis = axes[:, scale_index]
        panel = image_values[:, scale_index]
        finite = panel[np.isfinite(panel)]
        maximum = max(float(np.quantile(finite, 0.995)), 1e-6) if finite.size else 1e-6
        image = image_axis.imshow(
            panel,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            extent=extent,
            cmap="viridis",
            vmin=0,
            vmax=maximum,
        )
        figure.colorbar(image, ax=image_axis, pad=0.01)
        image_axis.set(
            title="Surf CWT energy",
            ylabel="Interval rank" if scale_index == 0 else "",
            ylim=extent[2:],
        )
        energy_axis.plot(
            positions, profile[scale_index], color="#256c87", linewidth=1.1
        )
        energy_axis.set_ylabel("Mean energy" if scale_index == 0 else "")
        energy_axis.set_xlabel(f"Position from {boundary} boundary (bp)")
        energy_axis.grid(axis="y", color="#888888", alpha=0.2, linewidth=0.6)
        for axis in (image_axis, energy_axis):
            axis.set_xticks(
                (-radius, 0, radius),
                (f"-{radius}", "0", f"+{radius}"),
                fontsize=8,
            )
            axis.set_xlim(extent[:2])

    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{boundary}.png", dpi=dpi)
    plt.close(figure)


def _render_roi(
    interval: Interval,
    panel: Arr,
    widths: list[float],
    upstream_flank: int,
    downstream_flank: int,
    body_end: int,
    view_span: int,
    matching_exons: list[list[tuple[int, int]]],
    dpi: int,
    output: Path,
) -> None:
    name, start, end, strand = interval
    if matching_exons:
        figure, (axis, gene_axis) = plt.subplots(
            2,
            1,
            figsize=(13, 4.8),
            sharex=True,
            gridspec_kw={"height_ratios": [5, 1]},
            layout="constrained",
        )
    else:
        figure, axis = plt.subplots(figsize=(13, 4), layout="constrained")
        gene_axis = None

    maximum = max(float(np.nanmax(panel)), 1e-6)
    image = axis.imshow(
        panel,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=(0, view_span, -0.5, len(widths) - 0.5),
        cmap="viridis",
        vmin=0,
        vmax=maximum,
    )
    figure.colorbar(image, ax=axis, pad=0.01)
    axis.set_yticks(range(len(widths)), [f"{width:g} bp" for width in widths])

    if gene_axis is not None:
        for row_index, exon_spans in enumerate(matching_exons):
            gene_axis.plot(
                (exon_spans[0][0], exon_spans[-1][1]),
                (row_index, row_index),
                color="#163a4d",
                linewidth=1.2,
                zorder=1,
            )
            for x0, x1 in exon_spans:
                gene_axis.add_patch(
                    Rectangle(
                        (x0, row_index - 0.3),
                        x1 - x0,
                        0.6,
                        facecolor="#245b78",
                        edgecolor="#163a4d",
                        linewidth=0.8,
                        zorder=2,
                    )
                )
        gene_axis.set_yticks([])
        gene_axis.set_ylim(-0.6, len(matching_exons) - 0.4)
        gene_axis.set_xlim(0, view_span)
        for side in ("top", "left", "right"):
            gene_axis.spines[side].set_visible(False)

    bottom_axis = gene_axis if gene_axis is not None else axis
    left_label, right_label = (
        (("start", start), ("end", end))
        if strand == "+"
        else (("end", end), ("start", start))
    )
    ticks: list[tuple[int, str, Literal["left", "right"]]] = []
    if upstream_flank:
        ticks.append((0, f"5' flank\n{upstream_flank} bp", "left"))
    ticks.extend(
        (
            (upstream_flank, f"{left_label[0]}\n{left_label[1]:,}", "right"),
            (body_end, f"{right_label[0]}\n{right_label[1]:,}", "left"),
        )
    )
    if downstream_flank:
        ticks.append((view_span, f"3' flank\n{downstream_flank} bp", "right"))
    bottom_axis.set_xticks([pos for pos, _, _ in ticks], [lbl for _, lbl, _ in ticks])
    for label, (_, _, alignment) in zip(
        bottom_axis.get_xticklabels(), ticks, strict=True
    ):
        label.set_horizontalalignment(alignment)
    bottom_axis.tick_params(axis="x", labelsize=8, pad=6)
    figure.suptitle(f"{name}:{start:,}-{end:,} ({strand}) | Surf CWT")
    strand_name = "plus" if strand == "+" else "minus"
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{name}_{start:06d}_{end:06d}_{strand_name}.png", dpi=dpi)
    plt.close(figure)


def prepare_roi_tasks(
    intervals: Sequence[Interval],
    cwt: CwtMatrix,
    output: Path,
    flank: int,
    pixels: int,
    dpi: int,
    transcripts: Sequence[TranscriptFeatures] | None,
) -> list[RenderTask]:
    tasks: list[RenderTask] = []
    for interval in intervals:
        name, start, end, strand = interval
        contig = cwt.contigs[name]
        first, last = contig.bounds(start, end, strand)
        upstream_flank = min(flank, first)
        downstream_flank = min(flank, contig.length - last)
        start_index = contig.offset(strand) + first - upstream_flank
        end_index = contig.offset(strand) + last + downstream_flank
        values = cwt.matrix[start_index:end_index]
        if len(values) > 100000:
            raise ValueError("Use a region of at most 100,000 bp (including flanks)")

        panel = np.log1p(resample_mean(values, min(pixels, len(values)))).T
        view_origin = first - upstream_flank
        view_span = len(values)
        matching_exons: list[list[tuple[int, int]]] = []
        for exons, _ in transcripts or ():
            projected: list[tuple[int, int]] = []
            for exon_name, exon_start, exon_end, exon_strand in exons:
                if exon_name != name or exon_strand != strand:
                    continue
                exon_first, exon_last = contig.bounds(exon_start, exon_end, strand)
                x0 = max(0, exon_first - view_origin)
                x1 = min(view_span, exon_last - view_origin)
                if x1 > x0:
                    projected.append((x0, x1))
            if projected:
                matching_exons.append(sorted(set(projected)))

        tasks.append(
            (
                _render_roi,
                (
                    interval,
                    panel,
                    cwt.widths,
                    upstream_flank,
                    downstream_flank,
                    upstream_flank + last - first,
                    view_span,
                    matching_exons,
                    dpi,
                    output,
                ),
            )
        )
    return tasks


def _render_details(
    window_x: NDArray[np.float64],
    values: NDArray[np.float64],
    mean_values: NDArray[np.float64],
    output: Path,
) -> None:
    landmark_labels = ("Start", "IS", "IE", "Stop")
    window_count = len(landmark_labels)
    figure, axes = plt.subplots(
        2, 1, figsize=(19, 6), sharex=True, layout="constrained"
    )
    row_labels = (
        "Mean CWT energy power",
        "Derivative of mean power (per bp)",
    )
    for row, axis in enumerate(axes):
        gene_lines = LineCollection(
            [
                np.column_stack((window_x[window], profile[window]))
                for profile in values[:, row, :]
                for window in range(window_count)
            ],
            colors="#b8b8b8",
            linewidths=0.65,
            alpha=0.35,
            zorder=1,
        )
        axis.add_collection(gene_lines)
        for window in range(window_count):
            axis.plot(
                window_x[window],
                mean_values[row, window],
                color="#245b78",
                linewidth=2.0,
                marker="o",
                markersize=2.5,
                label="Mean" if window == 0 else None,
                zorder=3,
            )
        axis.set_ylabel(row_labels[row])
        axis.grid(axis="y", color="#888888", alpha=0.2, linewidth=0.6)
        axis.set_xlim(window_x[0, 0] - 2, window_x[-1, -1] + 2)
        for window in range(window_count - 1):
            break_pos = (window_x[window, -1] + window_x[window + 1, 0]) / 2
            for offset in (-0.035, 0.035):
                axis.plot(
                    (break_pos + offset - 0.035, break_pos + offset + 0.035),
                    (-0.025, 0.025),
                    transform=axis.get_xaxis_transform(),
                    color="#333333",
                    linewidth=0.9,
                    clip_on=False,
                )

    axes[0].legend(frameon=False, loc="best")
    ticks = np.concatenate([window[[0, WINDOW_RADIUS, -1]] for window in window_x])
    tick_labels = [
        label
        for landmark in landmark_labels
        for label in (f"{-WINDOW_RADIUS}", f"{landmark}\n0", f"+{WINDOW_RADIUS}")
    ]
    axes[-1].set_xticks(ticks, tick_labels)
    axes[-1].set_xlabel("Position relative to landmark (bp)")
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "details.png", dpi=180)
    plt.close(figure)


def prepare_details_task(
    transcripts: Sequence[TranscriptFeatures], cwt: CwtMatrix, output: Path
) -> RenderTask:
    window_offsets = np.arange(-WINDOW_RADIUS, WINDOW_RADIUS + 1)
    window_size = len(window_offsets)
    window_count = 4
    window_gap = 8
    window_x = np.array(
        [
            window_offsets + index * (window_size + window_gap)
            for index in range(window_count)
        ],
        dtype=np.float64,
    )
    profiles: list[NDArray[np.float64]] = []

    for exons, cds in transcripts:
        if not exons:
            continue
        name, _, _, strand = exons[0]
        contig = cwt.contigs[name]
        exon_bounds = sorted(contig.bounds(s, e, st) for _, s, e, st in set(exons))
        landmarks: list[int | None] = [None] * window_count
        if len(exon_bounds) > 1:
            if exon_bounds[0][1] < exon_bounds[1][0]:
                landmarks[1] = exon_bounds[0][1]
            if exon_bounds[-2][1] <= exon_bounds[-1][0] - 1:
                landmarks[2] = exon_bounds[-1][0] - 1
        if cds:
            cds_bounds = sorted(contig.bounds(s, e, st) for _, s, e, st in set(cds))
            landmarks[0] = cds_bounds[0][0]
            landmarks[3] = cds_bounds[-1][1] - 1

        profile = np.full((2, window_count, window_size), np.nan, dtype=np.float64)
        offset = contig.offset(strand)
        for window_index, landmark in enumerate(landmarks):
            if landmark is None:
                continue
            positions = landmark + window_offsets
            valid = (positions >= 0) & (positions < contig.length)
            valid_pos = positions[valid]
            power = cwt.matrix[offset + valid_pos].mean(axis=1).astype(np.float64)
            if contig.length == 1:
                derivative = np.zeros_like(power)
            else:
                left = np.maximum(valid_pos - 1, 0)
                right = np.minimum(valid_pos + 1, contig.length - 1)
                derivative = (
                    cwt.matrix[offset + right].mean(axis=1)
                    - cwt.matrix[offset + left].mean(axis=1)
                ) / (right - left)
            profile[0, window_index, valid] = power
            profile[1, window_index, valid] = derivative
        profiles.append(profile)

    if not profiles:
        raise ValueError("No transcript features found for details plot")

    values = np.stack(profiles)
    valid_counts = np.isfinite(values).sum(axis=0)
    mean_values = np.divide(
        np.nansum(values, axis=0),
        valid_counts,
        out=np.full(values.shape[1:], np.nan, dtype=np.float64),
        where=valid_counts > 0,
    )
    return (_render_details, (window_x, values, mean_values, output))


def queue_plots(
    names: list[str],
    cwt: CwtMatrix,
    genome: GenomeData | None,
    region_intervals: Sequence[Interval] | None,
    args: argparse.Namespace,
) -> list[RenderTask]:
    repeat_free_names = [name for name in names if "no-repeat" in name]
    if repeat_free_names and (genome is None or not genome.has_repeats):
        print(
            "Skipping repeat-free plots: no repeat annotations on selected contigs",
            file=sys.stderr,
            flush=True,
        )
        names = [name for name in names if name not in repeat_free_names]

    tasks: list[RenderTask] = []

    def add_abs(
        aggregate: ArrayPair,
        interval_count: int,
        output: Path,
        boundary_indices: Sequence[int] = range(len(BOUNDARIES)),
    ) -> None:
        log_image = np.log1p(aggregate[0])
        for index in boundary_indices:
            tasks.append(
                (
                    _render_abs,
                    (
                        BOUNDARIES[index],
                        np.ascontiguousarray(log_image[:, index]),
                        np.ascontiguousarray(aggregate[1][index]),
                        cwt.widths,
                        interval_count,
                        args.radius,
                        args.dpi,
                        output,
                    ),
                )
            )

    for plot_name in names:
        output = args.out / plot_name
        if plot_name == "regions":
            assert region_intervals is not None
            tasks.extend(
                prepare_roi_tasks(
                    region_intervals,
                    cwt,
                    output,
                    args.flank,
                    args.pixels,
                    args.dpi,
                    genome.transcript_features if genome else None,
                )
            )
            continue

        assert genome is not None
        if plot_name == "details":
            tasks.append(prepare_details_task(genome.transcript_features, cwt, output))
            continue

        if plot_name == "first-last-exons":
            first_exons = genome.exon_sets["first-last-start"]
            last_exons = genome.exon_sets["first-last-end"]
            if not first_exons or not last_exons:
                raise ValueError("No multi-exon features found for first-last-exons")
            add_abs(
                cwt.aggregate_boundaries(first_exons, args.rows, args.radius),
                len(first_exons),
                output,
                (0,),
            )
            add_abs(
                cwt.aggregate_boundaries(last_exons, args.rows, args.radius),
                len(last_exons),
                output,
                (1,),
            )
            continue

        group = plot_name.removesuffix("-mutated")
        base_group = group.removesuffix("-no-repeat")
        repeat_free = group.endswith("-no-repeat")
        is_aggt = plot_name.startswith("control-aggt")
        is_gtag = plot_name.startswith("control-gtag")
        replicates = range(1, CONTROL_REPLICATES + 1) if is_aggt or is_gtag else (0,)

        for replicate in replicates:
            rep_output = (
                output / f"replicate-{replicate}" if is_aggt or is_gtag else output
            )
            length_offset = int(base_group.endswith("-p1"))
            if is_gtag:
                selected = genome.sample_controls(
                    args.seed + replicate - 1, gtag=True, repeat_free=repeat_free
                )
            elif is_aggt:
                selected = genome.sample_controls(
                    args.seed + length_offset * CONTROL_REPLICATES + replicate - 1,
                    aggt=True,
                    length_offset=length_offset,
                    repeat_free=repeat_free,
                )
            elif base_group == "control":
                selected = genome.sample_controls(args.seed, repeat_free=repeat_free)
            else:
                selected = genome.exon_sets[group]

            if not selected:
                raise ValueError(f"No {group} features found")
            if repeat_free or is_gtag:
                total = len(genome.exon_sets["introns" if is_gtag else "exons"])
                print(
                    f"Sampled {len(selected):,}/{total:,} {group} "
                    f"{rep_output.name}; unmatched lengths skipped after 200 attempts",
                    file=sys.stderr,
                    flush=True,
                )
            add_abs(
                cwt.aggregate_boundaries(selected, args.rows, args.radius),
                len(selected),
                rep_output,
            )

    return tasks


def _run_task(task: RenderTask) -> None:
    fn, fn_args = task
    fn(*fn_args)


def run(args: argparse.Namespace) -> None:
    requested = set(args.plots)
    if "regions" in requested and not args.regions:
        raise ValueError("regions plot requires -r/--region")
    selected = (
        [name for name in PLOT_NAMES if name != "regions" or args.regions]
        if "all" in requested
        else [name for name in PLOT_NAMES if name in requested]
    )
    if any(name != "regions" for name in selected) and not args.gff:
        raise ValueError("-P/--plots requires -g/--gff")

    codes = read_fasta(args.fasta)
    contigs = build_contigs(codes)
    region_intervals = (
        parse_regions(args.regions, contigs) if "regions" in selected else None
    )
    genome = GenomeData(args.gff, contigs, codes) if args.gff else None
    periods = tuple(args.periods)
    base = MAPPINGS[args.mapping]

    original_plots = [name for name in selected if not name.endswith("-mutated")]
    mutated_plots = [name for name in selected if name.endswith("-mutated")]
    tasks: list[RenderTask] = []

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".cwt-work-", dir=args.out, ignore_cleanup_errors=True
    ) as tmpdir:
        work = Path(tmpdir)
        for plot_group, plot_codes, target_dir in (
            (original_plots, codes, args.cwt or (work / "original")),
            (
                mutated_plots,
                genome.mutate_codes(args.seed) if mutated_plots and genome else None,
                work / "mutated",
            ),
        ):
            if not plot_group:
                continue
            assert plot_codes is not None
            print(f"Plotting {', '.join(plot_group)}", file=sys.stderr, flush=True)
            cwt = CwtMatrix.compute(
                plot_codes, contigs, periods, base, target_dir, args.chunk, args.threads
            )
            try:
                tasks.extend(
                    queue_plots(plot_group, cwt, genome, region_intervals, args)
                )
            finally:
                cwt.close()

    worker_count = min(len(tasks), args.threads)
    if worker_count > 1:
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            list(pool.map(_run_task, tasks))
    else:
        for task in tasks:
            _run_task(task)


def int_min(minimum: int, label: str) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"Expected a {label} integer")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    positive_int = int_min(1, "positive")
    nonnegative_int = int_min(0, "nonnegative")

    parser.add_argument("fasta", type=Path)
    parser.add_argument(
        "-P",
        "--plots",
        nargs="+",
        choices=PLOT_CHOICES,
        metavar="PLOT",
        required=True,
    )
    parser.add_argument(
        "-r",
        "--region",
        dest="regions",
        nargs="+",
        action="extend",
        metavar="REGION",
    )
    parser.add_argument("-g", "--gff", type=Path)
    parser.add_argument("-o", "--out", type=Path, default=Path("plots"))
    parser.add_argument("-c", "--cwt", type=Path)
    parser.add_argument("--chunk", type=positive_int, default=65536)
    parser.add_argument(
        "-p",
        "--threads",
        type=positive_int,
        default=max(1, os.cpu_count() or 1),
    )
    parser.add_argument("-n", "--rows", type=positive_int, default=1500)
    parser.add_argument("--radius", type=positive_int, default=ABS_RADIUS)
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument("-f", "--flank", type=nonnegative_int, default=10)
    parser.add_argument("--pixels", type=positive_int, default=1600)
    parser.add_argument("--periods", nargs="+", type=float, default=PERIODS)
    parser.add_argument("--dpi", type=positive_int, default=160)
    parser.add_argument(
        "--mapping",
        choices=tuple(MAPPINGS),
        default="low-intron",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
