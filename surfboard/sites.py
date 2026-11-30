from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numba import njit
from sklearn.cluster import KMeans

from surfboard.cwt import CwtFeatureBank
from surfboard.gff3 import Transcript
from surfboard.seq import codon_positions, to_genomic_interval, to_tx_interval, tx_codes

DONOR = 0
ACCEPTOR = 1
ATG = (0, 3, 2)
STOPS = ((3, 0, 0), (3, 0, 2), (3, 2, 0))


@dataclass
class SeedSite:
    seqid: str
    tx_start: int
    strand: int
    role: int
    motif: int


@dataclass
class OccurrenceGroup:
    seqid: str
    positions: np.ndarray
    plus_starts: np.ndarray
    seed_positive: np.ndarray


@dataclass
class Candidate:
    seqid: str
    tx_start: int
    plus_start: int
    strand: int
    role: int
    motif: int
    score: float
    seed: bool


@dataclass
class CodonSite:
    seqid: str
    tx_start: int
    plus_start: int
    strand: int
    seed: bool


def extract_seed_sites(
    transcripts: list[Transcript], genome: dict[str, np.ndarray]
) -> tuple[
    list[SeedSite],
    set[tuple[str, int, int, int, int]],
    list[Transcript],
    dict[tuple[str, int, int, int], Transcript],
]:
    seed_sites: list[SeedSite] = []
    seed_site_set: set[tuple[str, int, int, int, int]] = set()
    single_exon: list[Transcript] = []
    models: dict[tuple[str, int, int, int], Transcript] = {}
    for transcript in transcripts:
        strand = 0 if transcript.strand == "+" else 1
        length = len(genome[transcript.seqid])
        codes = tx_codes(genome, transcript.seqid, strand)
        exons = transcript.spans.get("exon", [])
        if len(exons) == 1:
            single_exon.append(transcript)
        if len(exons) >= 2:
            tx_exons = sorted(
                to_tx_interval(start, end - start + 1, strand, length)
                for start, end in exons
            )
            for (_, left_end), (right_start, _) in pairwise(tx_exons):
                intron_start = left_end + 1
                intron_end = right_start - 1
                if intron_start > intron_end:
                    continue
                donor_start = intron_start
                acceptor_start = intron_end - 1
                if acceptor_start < donor_start:
                    continue
                donor_motif = int(codes[donor_start - 1]) * 4 + int(codes[donor_start])
                acceptor_motif = int(codes[acceptor_start - 1]) * 4 + int(
                    codes[acceptor_start]
                )
                if donor_motif >= 16 or acceptor_motif >= 16:
                    continue
                for role, tx_start, motif in (
                    (DONOR, donor_start, donor_motif),
                    (ACCEPTOR, acceptor_start, acceptor_motif),
                ):
                    seed_sites.append(
                        SeedSite(
                            transcript.seqid,
                            tx_start,
                            strand,
                            role,
                            motif,
                        )
                    )
                    seed_site_set.add((transcript.seqid, tx_start, strand, role, motif))
        cds = transcript.spans.get("CDS", [])
        if cds:
            tx_cds = sorted(
                to_tx_interval(start, end - start + 1, strand, length)
                for start, end in cds
            )
            start_tx = tx_cds[0][0]
            stop_tx = tx_cds[-1][1] - 2
            models[(transcript.seqid, strand, start_tx, stop_tx)] = transcript
    return seed_sites, seed_site_set, single_exon, models


@njit(cache=True)
def scan_dinucleotides(
    codes: np.ndarray, lookup: np.ndarray, n_keys: int
) -> tuple[np.ndarray, np.ndarray]:
    n = codes.shape[0]
    counts = np.zeros(n_keys, np.int64)
    for index in range(n - 1):
        first = codes[index]
        second = codes[index + 1]
        if first < 4 and second < 4:
            code = first * 4 + second
            key = lookup[code, 0]
            if key >= 0:
                counts[key] += 1
            key = lookup[code, 1]
            if key >= 0:
                counts[key] += 1
    offsets = np.zeros(n_keys + 1, np.int64)
    for key in range(n_keys):
        offsets[key + 1] = offsets[key] + counts[key]
    positions = np.empty(offsets[n_keys], np.int64)
    cursors = offsets[:n_keys].copy()
    for index in range(n - 1):
        first = codes[index]
        second = codes[index + 1]
        if first < 4 and second < 4:
            code = first * 4 + second
            key = lookup[code, 0]
            if key >= 0:
                positions[cursors[key]] = index + 1
                cursors[key] += 1
            key = lookup[code, 1]
            if key >= 0:
                positions[cursors[key]] = index + 1
                cursors[key] += 1
    return positions, offsets


def seed_position_index(
    seed_sites: list[SeedSite],
) -> dict[tuple[str, int, int, int], np.ndarray]:
    grouped: dict[tuple[str, int, int, int], list[int]] = {}
    for site in seed_sites:
        grouped.setdefault((site.seqid, site.strand, site.role, site.motif), []).append(
            site.tx_start
        )
    return {
        key: np.sort(np.asarray(values, np.int64)) for key, values in grouped.items()
    }


def seed_window_masks(
    seed_sites: list[SeedSite],
    genome: dict[str, np.ndarray],
    ss_radius: int,
) -> dict[tuple[str, int], np.ndarray]:
    masks: dict[tuple[str, int], np.ndarray] = {}
    for site in seed_sites:
        key = (site.seqid, site.strand)
        mask = masks.get(key)
        if mask is None:
            mask = np.zeros(len(genome[site.seqid]), np.bool_)
            masks[key] = mask
        start = max(0, site.tx_start - ss_radius - 1)
        end = min(len(mask), site.tx_start + ss_radius + 1)
        mask[start:end] = True
    return masks


def stop_positions_by_mod(
    genome: dict[str, np.ndarray],
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    result = {}
    for seqid in genome:
        for strand in (0, 1):
            oriented = tx_codes(genome, seqid, strand)
            positions = (
                np.concatenate([codon_positions(oriented, codon) for codon in STOPS])
                - 1
            )
            result[(seqid, strand)] = tuple(
                np.sort(positions[positions % 3 == mod]) for mod in range(3)
            )
    return result


def collect_occurrences(
    genome: dict[str, np.ndarray],
    motif_keys: set[tuple[int, int, int]],
    seed_sites: list[SeedSite],
    ss_radius: int,
) -> dict[tuple[int, int, int], list[OccurrenceGroup]]:
    index = seed_position_index(seed_sites)
    masks = seed_window_masks(seed_sites, genome, ss_radius)
    occurrences: dict[tuple[int, int, int], list[OccurrenceGroup]] = {}
    for seqid, codes in genome.items():
        length = len(codes)
        for strand in (0, 1):
            local_keys = sorted(key for key in motif_keys if key[1] == strand)
            mask = masks.get((seqid, strand))
            if not local_keys or mask is None:
                continue
            lookup = np.full((16, 2), -1, np.int32)
            for local_index, (motif, _, role) in enumerate(local_keys):
                lookup[motif, role] = local_index
            oriented = tx_codes(genome, seqid, strand)
            positions, offsets = scan_dinucleotides(oriented, lookup, len(local_keys))
            for local_index, key in enumerate(local_keys):
                found = positions[offsets[local_index] : offsets[local_index + 1]]
                if not len(found):
                    continue
                found = found[mask[found - 1]]
                if not len(found):
                    continue
                plus_starts = found if strand == 0 else length - found
                seed_positions = index.get(
                    (seqid, strand, key[2], key[0]), np.empty(0, np.int64)
                )
                if len(seed_positions):
                    insertion = np.searchsorted(seed_positions, found)
                    clipped = np.minimum(insertion, len(seed_positions) - 1)
                    positive = (insertion < len(seed_positions)) & (
                        seed_positions[clipped] == found
                    )
                else:
                    positive = np.zeros(len(found), np.bool_)
                occurrences.setdefault(key, []).append(
                    OccurrenceGroup(seqid, found, plus_starts, positive)
                )
    return occurrences


def forward_positions(positions: np.ndarray, strand: int, length: int) -> np.ndarray:
    return positions - 1 if strand == 0 else length - positions


def cluster_key(
    features: np.ndarray,
    positive: np.ndarray,
    k: int,
    k_cov: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1.0
    normalized = (features - mean) / scale
    k_eff = min(k, len(normalized), len(np.unique(normalized, axis=0)))
    model = KMeans(n_clusters=k_eff, random_state=random_seed, n_init="auto")
    labels = model.fit_predict(normalized)
    sizes = np.bincount(labels, minlength=k_eff)
    positives = np.bincount(labels, weights=positive, minlength=k_eff)
    fractions = positives / np.maximum(sizes, 1)
    return labels, fractions, fractions >= k_cov


def build_candidates(
    occurrences: dict[tuple[int, int, int], list[OccurrenceGroup]],
    banks: dict[str, CwtFeatureBank],
    min_ss_motif: int,
    k: int,
    k_cov: float,
    random_seed: int,
) -> list[Candidate]:
    candidates: dict[tuple[str, int, int, int], Candidate] = {}
    for (motif, strand, role), groups in occurrences.items():
        positions = np.concatenate([group.positions for group in groups])
        plus_starts = np.concatenate([group.plus_starts for group in groups])
        positive = np.concatenate([group.seed_positive for group in groups])
        seqids = [group.seqid for group in groups]
        if len(positions) > min_ss_motif:
            features = np.concatenate(
                [
                    banks[group.seqid].gather(
                        forward_positions(
                            group.positions, strand, len(banks[group.seqid].codes)
                        ),
                        np.full(len(group.positions), strand, np.int8),
                    )
                    for group in groups
                ]
            )
            labels, fractions, positive_clusters = cluster_key(
                features, positive, k, k_cov, random_seed
            )
            scores = fractions[labels]
            selected = positive_clusters[labels] | positive
        else:
            scores = np.ones(len(positions), np.float64)
            selected = positive
        offset = 0
        for seqid, group in zip(seqids, groups):
            size = len(group.positions)
            for local in np.flatnonzero(selected[offset : offset + size]):
                index = offset + local
                key = (seqid, int(positions[index]), strand, role)
                candidate = Candidate(
                    seqid,
                    int(positions[index]),
                    int(plus_starts[index]),
                    strand,
                    role,
                    motif,
                    float(scores[index]),
                    bool(positive[index]),
                )
                previous = candidates.get(key)
                if previous is None or candidate.score > previous.score:
                    candidates[key] = candidate
            offset += size
    return list(candidates.values())


def scan_start_stop(
    genome: dict[str, np.ndarray],
    candidates: list[Candidate],
    st_radius: int,
    seed_models: dict[tuple[str, int, int, int], Transcript],
) -> tuple[list[CodonSite], list[CodonSite]]:
    seed_starts = {(seqid, strand, start) for seqid, strand, start, _ in seed_models}
    seed_stops = {(seqid, strand, stop) for seqid, strand, _, stop in seed_models}
    starts: dict[tuple[str, int, int, int], CodonSite] = {}
    stops: dict[tuple[str, int, int, int], CodonSite] = {}
    by_seqid: dict[str, list[Candidate]] = {}
    for candidate in candidates:
        by_seqid.setdefault(candidate.seqid, []).append(candidate)
    for seqid, seq_candidates in by_seqid.items():
        length = len(genome[seqid])
        for strand in (0, 1):
            oriented = tx_codes(genome, seqid, strand)
            atg = codon_positions(oriented, ATG)
            stop_lists = [codon_positions(oriented, codon) for codon in STOPS]
            stop_positions = np.concatenate(stop_lists)
            stop_codons = np.concatenate(
                [
                    np.full(len(positions), index, np.int8)
                    for index, positions in enumerate(stop_lists)
                ]
            )
            order = np.argsort(stop_positions, kind="stable")
            stop_positions, stop_codons = stop_positions[order], stop_codons[order]
            for candidate in seq_candidates:
                if candidate.strand != strand:
                    continue
                if candidate.role == DONOR:
                    lo = np.searchsorted(atg, candidate.tx_start - st_radius)
                    hi = np.searchsorted(atg, candidate.tx_start - 1, side="right")
                    for position in atg[lo:hi]:
                        key = (seqid, int(position), strand, 0)
                        starts.setdefault(
                            key,
                            CodonSite(
                                seqid,
                                int(position),
                                to_genomic_interval(
                                    int(position), int(position) + 2, strand, length
                                )[0],
                                strand,
                                (seqid, strand, int(position)) in seed_starts,
                            ),
                        )
                else:
                    lo = np.searchsorted(stop_positions, candidate.tx_start + 2)
                    hi = np.searchsorted(
                        stop_positions, candidate.tx_start + 1 + st_radius, side="right"
                    )
                    for position, codon in zip(
                        stop_positions[lo:hi], stop_codons[lo:hi]
                    ):
                        key = (seqid, int(position), strand, int(codon))
                        stops.setdefault(
                            key,
                            CodonSite(
                                seqid,
                                int(position),
                                to_genomic_interval(
                                    int(position), int(position) + 2, strand, length
                                )[0],
                                strand,
                                (seqid, strand, int(position)) in seed_stops,
                            ),
                        )
    return list(starts.values()), list(stops.values())
