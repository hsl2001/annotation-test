from __future__ import annotations

from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit

from surfboard.gff3 import Transcript
from surfboard.sites import ACCEPTOR, DONOR, Candidate, CodonSite

CANONICAL = np.zeros((16, 16), np.bool_)
for _donor, _acceptor in ((11, 2), (9, 2), (3, 1)):
    CANONICAL[_donor, _acceptor] = True


@dataclass
class Locus:
    seqid: str
    strand: int
    start: int
    end: int
    seed_genes: tuple[str, ...]
    seed_intervals: tuple[tuple[int, int], ...] = ()


@dataclass
class Chain:
    seqid: str
    strand: int
    start: CodonSite
    stop: CodonSite
    donors: list[Candidate]
    acceptors: list[Candidate]
    seed_count: int
    seed_genes: tuple[str, ...] = ()


@njit(cache=True, nogil=True, inline="always")
def _better(
    score,
    canonical,
    seed_count,
    best_score,
    best_canonical,
    best_seed_count,
):
    if score > best_score:
        return True
    if score < best_score:
        return False
    if canonical > best_canonical:
        return True
    if canonical < best_canonical:
        return False
    return seed_count > best_seed_count


@njit(cache=True, nogil=True)
def _dp_locus(
    s_tx_start: np.ndarray,
    s_seed: np.ndarray,
    d_tx_start: np.ndarray,
    d_score: np.ndarray,
    d_seed: np.ndarray,
    d_motif: np.ndarray,
    a_tx_start: np.ndarray,
    a_score: np.ndarray,
    a_seed: np.ndarray,
    a_motif: np.ndarray,
    t_tx_start: np.ndarray,
    t_seed: np.ndarray,
    canonical: np.ndarray,
    min_intron_length: int,
):
    n_s = len(s_tx_start)
    n_d = len(d_tx_start)
    n_a = len(a_tx_start)
    n_t = len(t_tx_start)
    required_donor_gap = max(2, min_intron_length - 2)
    d_score_dp = np.full((n_d, 3), -np.inf)
    d_canonical = np.zeros((n_d, 3), np.int32)
    d_seed_count = np.zeros((n_d, 3), np.int32)
    d_pred_type = np.full((n_d, 3), -1, np.int8)
    d_pred_idx = np.full((n_d, 3), -1, np.int64)
    d_pred_phase = np.full((n_d, 3), -1, np.int8)
    a_score_dp = np.full((n_a, 3), -np.inf)
    a_canonical = np.zeros((n_a, 3), np.int32)
    a_seed_count = np.zeros((n_a, 3), np.int32)
    a_pred = np.full((n_a, 3), -1, np.int64)
    t_score = np.full(n_t, -np.inf)
    t_canonical = np.zeros(n_t, np.int32)
    t_seed_count = np.zeros(n_t, np.int32)
    t_pred = np.full(n_t, -1, np.int64)
    t_pred_phase = np.full(n_t, -1, np.int8)

    best_start_score = np.full(3, -np.inf)
    best_start_idx = np.full(3, -1, np.int64)
    best_start_seed = np.zeros(3, np.int32)
    best_a_score = np.full(3, -np.inf)
    best_a_idx = np.full(3, -1, np.int64)
    best_a_canonical = np.zeros(3, np.int32)
    best_a_seed = np.zeros(3, np.int32)
    best_d_score = np.full((3, 16), -np.inf)
    best_d_idx = np.full((3, 16), -1, np.int64)
    best_d_canonical = np.zeros((3, 16), np.int32)
    best_d_seed = np.zeros((3, 16), np.int32)

    n_nodes = n_d + n_a
    node_tx = np.empty(n_nodes, np.int64)
    node_type = np.empty(n_nodes, np.int8)
    node_idx = np.empty(n_nodes, np.int64)
    i = j = k = 0
    while i < n_d or j < n_a:
        if j >= n_a or (i < n_d and d_tx_start[i] <= a_tx_start[j]):
            node_tx[k] = d_tx_start[i]
            node_type[k] = 0
            node_idx[k] = i
            i += 1
        else:
            node_tx[k] = a_tx_start[j]
            node_type[k] = 1
            node_idx[k] = j
            j += 1
        k += 1

    s_ptr = 0
    a_act_ptr = 0
    d_act_ptr = 0
    for node in range(n_nodes):
        tx = node_tx[node]
        while s_ptr < n_s and s_tx_start[s_ptr] + 2 < tx:
            s_mod = s_tx_start[s_ptr] % 3
            if best_start_idx[s_mod] < 0 or s_seed[s_ptr] > best_start_seed[s_mod]:
                best_start_score[s_mod] = 0.0
                best_start_idx[s_mod] = s_ptr
                best_start_seed[s_mod] = s_seed[s_ptr]
            s_ptr += 1
        while a_act_ptr < n_a and a_tx_start[a_act_ptr] + 2 < tx:
            for phase in range(3):
                score = a_score_dp[a_act_ptr, phase]
                if _better(
                    score,
                    a_canonical[a_act_ptr, phase],
                    a_seed_count[a_act_ptr, phase],
                    best_a_score[phase],
                    best_a_canonical[phase],
                    best_a_seed[phase],
                ):
                    best_a_score[phase] = score
                    best_a_idx[phase] = a_act_ptr
                    best_a_canonical[phase] = a_canonical[a_act_ptr, phase]
                    best_a_seed[phase] = a_seed_count[a_act_ptr, phase]
            a_act_ptr += 1
        while d_act_ptr < n_d and d_tx_start[d_act_ptr] + required_donor_gap <= tx:
            for phase in range(3):
                score = d_score_dp[d_act_ptr, phase]
                motif = d_motif[d_act_ptr]
                if _better(
                    score,
                    d_canonical[d_act_ptr, phase],
                    d_seed_count[d_act_ptr, phase],
                    best_d_score[phase, motif],
                    best_d_canonical[phase, motif],
                    best_d_seed[phase, motif],
                ):
                    best_d_score[phase, motif] = score
                    best_d_idx[phase, motif] = d_act_ptr
                    best_d_canonical[phase, motif] = d_canonical[d_act_ptr, phase]
                    best_d_seed[phase, motif] = d_seed_count[d_act_ptr, phase]
            d_act_ptr += 1
        if node_type[node] == 0:
            donor = node_idx[node]
            for s_mod in range(3):
                if best_start_idx[s_mod] < 0:
                    continue
                phase = (tx - s_mod) % 3
                score = best_start_score[s_mod] + d_score[donor]
                canonical_count = 0
                seed_count = best_start_seed[s_mod] + d_seed[donor]
                if _better(
                    score,
                    canonical_count,
                    seed_count,
                    d_score_dp[donor, phase],
                    d_canonical[donor, phase],
                    d_seed_count[donor, phase],
                ):
                    d_score_dp[donor, phase] = score
                    d_canonical[donor, phase] = canonical_count
                    d_seed_count[donor, phase] = seed_count
                    d_pred_type[donor, phase] = 0
                    d_pred_idx[donor, phase] = best_start_idx[s_mod]
                    d_pred_phase[donor, phase] = -1
            for phase in range(3):
                if best_a_idx[phase] < 0:
                    continue
                middle = tx - a_tx_start[best_a_idx[phase]] - 2
                new_phase = (phase + middle) % 3
                score = best_a_score[phase] + d_score[donor]
                canonical_count = best_a_canonical[phase] + 1
                seed_count = best_a_seed[phase] + d_seed[donor]
                if _better(
                    score,
                    canonical_count,
                    seed_count,
                    d_score_dp[donor, new_phase],
                    d_canonical[donor, new_phase],
                    d_seed_count[donor, new_phase],
                ):
                    d_score_dp[donor, new_phase] = score
                    d_canonical[donor, new_phase] = canonical_count
                    d_seed_count[donor, new_phase] = seed_count
                    d_pred_type[donor, new_phase] = 1
                    d_pred_idx[donor, new_phase] = best_a_idx[phase]
                    d_pred_phase[donor, new_phase] = phase
        else:
            acceptor = node_idx[node]
            acceptor_motif = a_motif[acceptor]
            for phase in range(3):
                best_score = -np.inf
                best_canonical = 0
                best_seed_count = 0
                best_idx = -1
                for donor_motif in range(16):
                    if not canonical[donor_motif, acceptor_motif]:
                        continue
                    score = best_d_score[phase, donor_motif]
                    if score == -np.inf:
                        continue
                    canonical_count = best_d_canonical[phase, donor_motif] + 1
                    seed_count = best_d_seed[phase, donor_motif] + a_seed[acceptor]
                    if _better(
                        score,
                        canonical_count,
                        seed_count,
                        best_score,
                        best_canonical,
                        best_seed_count,
                    ):
                        best_score = score
                        best_canonical = canonical_count
                        best_seed_count = seed_count
                        best_idx = best_d_idx[phase, donor_motif]
                if best_idx >= 0:
                    score = best_score + a_score[acceptor]
                    if _better(
                        score,
                        best_canonical,
                        best_seed_count,
                        a_score_dp[acceptor, phase],
                        a_canonical[acceptor, phase],
                        a_seed_count[acceptor, phase],
                    ):
                        a_score_dp[acceptor, phase] = score
                        a_canonical[acceptor, phase] = best_canonical
                        a_seed_count[acceptor, phase] = best_seed_count
                        a_pred[acceptor, phase] = best_idx

    best_stop_score = np.full((3, 3), -np.inf)
    best_stop_idx = np.full((3, 3), -1, np.int64)
    best_stop_canonical = np.zeros((3, 3), np.int32)
    best_stop_seed = np.zeros((3, 3), np.int32)
    a_ptr = 0
    for stop in range(n_t):
        tx = t_tx_start[stop]
        while a_ptr < n_a and a_tx_start[a_ptr] + 1 < tx:
            a_mod = a_tx_start[a_ptr] % 3
            for phase in range(3):
                score = a_score_dp[a_ptr, phase]
                if _better(
                    score,
                    a_canonical[a_ptr, phase],
                    a_seed_count[a_ptr, phase],
                    best_stop_score[phase, a_mod],
                    best_stop_canonical[phase, a_mod],
                    best_stop_seed[phase, a_mod],
                ):
                    best_stop_score[phase, a_mod] = score
                    best_stop_idx[phase, a_mod] = a_ptr
                    best_stop_canonical[phase, a_mod] = a_canonical[a_ptr, phase]
                    best_stop_seed[phase, a_mod] = a_seed_count[a_ptr, phase]
            a_ptr += 1
        for a_mod in range(3):
            last_mod = (tx - a_mod + 1) % 3
            required_phase = (-last_mod) % 3
            score = best_stop_score[required_phase, a_mod]
            if score == -np.inf:
                continue
            canonical_count = best_stop_canonical[required_phase, a_mod]
            seed_count = best_stop_seed[required_phase, a_mod] + t_seed[stop]
            if _better(
                score,
                canonical_count,
                seed_count,
                t_score[stop],
                t_canonical[stop],
                t_seed_count[stop],
            ):
                t_score[stop] = score
                t_canonical[stop] = canonical_count
                t_seed_count[stop] = seed_count
                t_pred[stop] = best_stop_idx[required_phase, a_mod]
                t_pred_phase[stop] = required_phase

    return (
        d_pred_type,
        d_pred_idx,
        d_pred_phase,
        a_pred,
        t_score,
        t_seed_count,
        t_pred,
        t_pred_phase,
    )


def _site_arrays(sites: list) -> tuple[np.ndarray, np.ndarray]:
    tx_start = np.asarray([site.tx_start for site in sites], np.int64)
    seed = np.asarray([site.seed for site in sites], np.bool_)
    return tx_start, seed


def _scored_arrays(
    sites: list,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tx_start, seed = _site_arrays(sites)
    scores = np.asarray([site.score for site in sites], np.float64)
    motifs = np.asarray([site.motif for site in sites], np.int64)
    return tx_start, scores, seed, motifs


def _has_stop_between(
    positions: tuple[np.ndarray, np.ndarray, np.ndarray],
    start: int,
    end: int,
    phase: int,
) -> bool:
    first = start - 1
    last = end - 3
    first_codon = first + (3 - phase % 3) % 3
    if first_codon > last:
        return False
    array = positions[first_codon % 3]
    index = np.searchsorted(array, first_codon, side="left")
    return bool(index < len(array) and array[index] <= last)


def _has_inframe_stop(
    chain_start: CodonSite,
    chain_stop: CodonSite,
    donors: list[Candidate],
    acceptors: list[Candidate],
    positions: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> bool:
    cumulative = donors[0].tx_start - chain_start.tx_start
    if _has_stop_between(positions, chain_start.tx_start, donors[0].tx_start - 1, 0):
        return True
    for index in range(len(donors) - 1):
        exon_start = acceptors[index].tx_start + 2
        exon_end = donors[index + 1].tx_start - 1
        if _has_stop_between(positions, exon_start, exon_end, cumulative % 3):
            return True
        cumulative += donors[index + 1].tx_start - acceptors[index].tx_start - 2
    exon_start = acceptors[-1].tx_start + 2
    exon_end = chain_stop.tx_start - 1
    return _has_stop_between(positions, exon_start, exon_end, cumulative % 3)


def _window_chains(
    locus: Locus,
    donors: list[Candidate],
    acceptors: list[Candidate],
    starts: list[CodonSite],
    stops: list[CodonSite],
    max_gene_size: int,
    min_intron_length: int,
    stop_positions: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> list[Chain]:
    if not donors or not acceptors or not starts or not stops:
        return []
    d_tx_start, d_score, d_seed, d_motif = _scored_arrays(donors)
    a_tx_start, a_score, a_seed, a_motif = _scored_arrays(acceptors)
    t_tx_start, t_seed = _site_arrays(stops)
    chains = []
    for start in starts:
        s_tx_start = np.array([start.tx_start], np.int64)
        s_seed = np.array([start.seed], np.bool_)
        (
            d_pred_type,
            d_pred_idx,
            d_pred_phase,
            a_pred,
            t_score,
            t_seed_count,
            t_pred,
            t_pred_phase,
        ) = _dp_locus(
            s_tx_start,
            s_seed,
            d_tx_start,
            d_score,
            d_seed,
            d_motif,
            a_tx_start,
            a_score,
            a_seed,
            a_motif,
            t_tx_start,
            t_seed,
            CANONICAL,
            min_intron_length,
        )
        for stop_index in np.flatnonzero(t_score > -np.inf):
            stop = stops[stop_index]
            acceptor_index = int(t_pred[stop_index])
            phase = int(t_pred_phase[stop_index])
            chain_donors = []
            chain_acceptors = [acceptors[acceptor_index]]
            previous_tx = stop.tx_start
            valid = True
            while True:
                if phase < 0 or phase > 2:
                    valid = False
                    break
                donor_index = int(a_pred[acceptor_index, phase])
                if donor_index < 0:
                    valid = False
                    break
                donor = donors[donor_index]
                if donor.tx_start >= previous_tx:
                    valid = False
                    break
                chain_donors.append(donor)
                previous_tx = donor.tx_start
                predecessor_type = int(d_pred_type[donor_index, phase])
                if predecessor_type == 0:
                    if start.tx_start >= previous_tx:
                        valid = False
                    break
                predecessor_index = int(d_pred_idx[donor_index, phase])
                phase = int(d_pred_phase[donor_index, phase])
                acceptor_index = predecessor_index
                if acceptor_index < 0:
                    valid = False
                    break
                acceptor = acceptors[acceptor_index]
                if acceptor.tx_start >= previous_tx:
                    valid = False
                    break
                chain_acceptors.append(acceptor)
                previous_tx = acceptor.tx_start
            if not valid:
                continue
            chain_donors.reverse()
            chain_acceptors.reverse()
            if stop.tx_start + 2 - start.tx_start + 1 > max_gene_size:
                continue
            if _has_inframe_stop(
                start, stop, chain_donors, chain_acceptors, stop_positions
            ):
                continue
            chains.append(
                Chain(
                    locus.seqid,
                    locus.strand,
                    start,
                    stop,
                    chain_donors,
                    chain_acceptors,
                    int(t_seed_count[stop_index]),
                    locus.seed_genes,
                )
            )
    return chains


def _in_seed_span(
    site: Candidate | CodonSite, intervals: tuple[tuple[int, int], ...]
) -> bool:
    return any(start <= site.plus_start <= end for start, end in intervals)


def build_locus_chains(
    locus: Locus,
    candidates: list[Candidate],
    starts: list[CodonSite],
    stops: list[CodonSite],
    max_gene_size: int,
    min_seed_overlap: float,
    min_intron_length: int,
    stop_codon_positions: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> list[Chain]:
    if locus.seed_intervals:
        candidates = [
            site for site in candidates if _in_seed_span(site, locus.seed_intervals)
        ]
        starts = [site for site in starts if _in_seed_span(site, locus.seed_intervals)]
        stops = [site for site in stops if _in_seed_span(site, locus.seed_intervals)]
    elif min_seed_overlap > 0:
        return []
    donors = sorted(
        (site for site in candidates if site.role == DONOR),
        key=lambda site: site.tx_start,
    )
    acceptors = sorted(
        (site for site in candidates if site.role == ACCEPTOR),
        key=lambda site: site.tx_start,
    )
    starts = sorted(starts, key=lambda site: site.tx_start)
    stops = sorted(stops, key=lambda site: site.tx_start)
    if not donors or not acceptors or not starts or not stops:
        return []
    min_tx = min(
        starts[0].tx_start, donors[0].tx_start, acceptors[0].tx_start, stops[0].tx_start
    )
    max_tx = (
        max(
            starts[-1].tx_start,
            donors[-1].tx_start,
            acceptors[-1].tx_start,
            stops[-1].tx_start,
        )
        + 2
    )
    if max_tx - min_tx + 1 <= max_gene_size:
        return _window_chains(
            locus,
            donors,
            acceptors,
            starts,
            stops,
            max_gene_size,
            min_intron_length,
            stop_codon_positions,
        )
    step = max(1, max_gene_size // 2)
    donor_positions = [site.tx_start for site in donors]
    acceptor_positions = [site.tx_start for site in acceptors]
    start_positions = [site.tx_start for site in starts]
    stop_tx_positions = [site.tx_start for site in stops]
    chains = []
    seen = set()
    window_start = min_tx
    while window_start <= max_tx:
        window_end = window_start + max_gene_size
        donor_lo = bisect_left(donor_positions, window_start)
        donor_hi = bisect_right(donor_positions, window_end)
        acceptor_lo = bisect_left(acceptor_positions, window_start)
        acceptor_hi = bisect_right(acceptor_positions, window_end)
        start_lo = bisect_left(start_positions, window_start)
        start_hi = bisect_right(start_positions, window_end)
        stop_lo = bisect_left(stop_tx_positions, window_start)
        stop_hi = bisect_right(stop_tx_positions, window_end)
        for chain in _window_chains(
            locus,
            donors[donor_lo:donor_hi],
            acceptors[acceptor_lo:acceptor_hi],
            starts[start_lo:start_hi],
            stops[stop_lo:stop_hi],
            max_gene_size,
            min_intron_length,
            stop_codon_positions,
        ):
            key = (
                chain.start.tx_start,
                chain.stop.tx_start,
                tuple(site.tx_start for site in chain.donors),
                tuple(site.tx_start for site in chain.acceptors),
            )
            if key not in seen:
                seen.add(key)
                chains.append(chain)
        window_start += step
    return chains


def _gene_interval(
    transcripts: list[Transcript],
) -> dict[str, tuple[str, int, int, str]]:
    genes: dict[str, tuple[str, int, int, str]] = {}
    for transcript in transcripts:
        exons = transcript.spans.get("exon") or transcript.spans.get("CDS")
        if not exons:
            continue
        start = min(span[0] for span in exons)
        end = max(span[1] for span in exons)
        previous = genes.get(transcript.gid)
        if previous is None:
            genes[transcript.gid] = (transcript.seqid, start, end, transcript.strand)
        else:
            genes[transcript.gid] = (
                previous[0],
                min(previous[1], start),
                max(previous[2], end),
                previous[3],
            )
    return genes


def _merge_intervals(
    intervals: list[tuple[int, int, tuple[str, ...], tuple[tuple[int, int], ...]]],
) -> list[tuple[int, int, tuple[str, ...], tuple[tuple[int, int], ...]]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int, tuple[str, ...], tuple[tuple[int, int], ...]]] = []
    for start, end, genes, originals in ordered:
        if merged and start <= merged[-1][1] + 1:
            previous_start, previous_end, previous_genes, previous_originals = merged[
                -1
            ]
            merged[-1] = (
                previous_start,
                max(previous_end, end),
                tuple(sorted(set(previous_genes) | set(genes))),
                previous_originals + originals,
            )
        else:
            merged.append((start, end, genes, originals))
    return merged


def build_loci(
    transcripts: list[Transcript],
    candidates: list[Candidate],
    st_radius: int,
    max_gene_size: int,
) -> list[Locus]:
    genes = _gene_interval(transcripts)
    seed_by_loc: dict[
        tuple[str, int],
        list[tuple[int, int, tuple[str, ...], tuple[tuple[int, int], ...]]],
    ] = {}
    for gid, (seqid, start, end, strand) in genes.items():
        strand_value = 0 if strand == "+" else 1
        seed_by_loc.setdefault((seqid, strand_value), []).append(
            (start - st_radius, end + st_radius, (gid,), ((start, end),))
        )
    loci: list[Locus] = []
    seed_intervals: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for (seqid, strand), intervals in seed_by_loc.items():
        merged = _merge_intervals(intervals)
        seed_intervals[(seqid, strand)] = [(start, end) for start, end, _, _ in merged]
        loci.extend(
            Locus(seqid, strand, start, end, genes, originals)
            for start, end, genes, originals in merged
        )
    by_loc: dict[tuple[str, int], list[Candidate]] = {}
    for candidate in candidates:
        by_loc.setdefault((candidate.seqid, candidate.strand), []).append(candidate)
    for (seqid, strand), loc_candidates in by_loc.items():
        protected = seed_intervals.get((seqid, strand), [])
        free = [
            candidate
            for candidate in loc_candidates
            if not any(start <= candidate.plus_start <= end for start, end in protected)
        ]
        free.sort(key=lambda candidate: candidate.plus_start)
        if not free:
            continue
        component_start = free[0].plus_start
        previous = free[0].plus_start
        for candidate in free[1:]:
            if candidate.plus_start - previous > max_gene_size:
                loci.append(
                    Locus(
                        seqid,
                        strand,
                        component_start - st_radius,
                        previous + st_radius,
                        (),
                    )
                )
                component_start = candidate.plus_start
            previous = candidate.plus_start
        loci.append(
            Locus(
                seqid,
                strand,
                component_start - st_radius,
                previous + st_radius,
                (),
            )
        )
    return loci


def assign_sites(
    loci: list[Locus],
    candidates: list[Candidate],
    starts: list[CodonSite],
    stops: list[CodonSite],
) -> tuple[
    dict[int, list[Candidate]], dict[int, list[CodonSite]], dict[int, list[CodonSite]]
]:
    index = _build_index(loci)
    loc_candidates: dict[int, list[Candidate]] = {}
    loc_starts: dict[int, list[CodonSite]] = {}
    loc_stops: dict[int, list[CodonSite]] = {}
    for candidate in candidates:
        locus_index = _locate(index, candidate)
        if locus_index is not None:
            loc_candidates.setdefault(locus_index, []).append(candidate)
    for site in starts:
        locus_index = _locate(index, site)
        if locus_index is not None:
            loc_starts.setdefault(locus_index, []).append(site)
    for site in stops:
        locus_index = _locate(index, site)
        if locus_index is not None:
            loc_stops.setdefault(locus_index, []).append(site)
    return loc_candidates, loc_starts, loc_stops


LocusEntry = tuple[int, int, int, tuple[tuple[int, int], ...]]
LocusIndex = dict[tuple[str, int], tuple[list[int], list[int], list[LocusEntry]]]


def _build_index(loci: list[Locus]) -> LocusIndex:
    by_loc: dict[tuple[str, int], list[LocusEntry]] = {}
    for locus_index, locus in enumerate(loci):
        by_loc.setdefault((locus.seqid, locus.strand), []).append(
            (locus.start, locus.end, locus_index, locus.seed_intervals)
        )
    result: LocusIndex = {}
    for key, values in by_loc.items():
        values.sort()
        max_ends: list[int] = []
        current = -1
        for start, end, _, _ in values:
            current = max(current, end)
            max_ends.append(current)
        result[key] = ([value[0] for value in values], max_ends, values)
    return result


def _seed_overlap(start: int, end: int, intervals: tuple[tuple[int, int], ...]) -> int:
    return sum(
        max(0, min(end, interval_end) - max(start, interval_start) + 1)
        for interval_start, interval_end in intervals
    )


def _locate(index: LocusIndex, site: Candidate | CodonSite) -> int | None:
    entry = index.get((site.seqid, site.strand))
    if entry is None:
        return None
    starts, max_ends, intervals = entry
    site_end = site.plus_start + (2 if isinstance(site, CodonSite) else 1)
    position = bisect_right(starts, site.plus_start) - 1
    best = None
    best_overlap = -1
    while position >= 0 and max_ends[position] >= site.plus_start:
        locus_start, locus_end, locus_index, seed_intervals = intervals[position]
        if locus_start <= site.plus_start <= locus_end:
            value = _seed_overlap(site.plus_start, site_end, seed_intervals)
            if value > best_overlap or (
                value == best_overlap and (best is None or locus_index < best)
            ):
                best_overlap = value
                best = locus_index
        position -= 1
    return best


def build_chains(
    loci: list[Locus],
    candidates: list[Candidate],
    starts: list[CodonSite],
    stops: list[CodonSite],
    max_gene_size: int,
    min_seed_overlap: float,
    min_intron_length: int,
    stop_codon_positions: dict[
        tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    workers: int,
) -> list[Chain]:
    loc_candidates, loc_starts, loc_stops = assign_sites(
        loci, candidates, starts, stops
    )
    tasks = [
        (
            locus,
            loc_candidates.get(index, []),
            loc_starts.get(index, []),
            loc_stops.get(index, []),
            stop_codon_positions[(locus.seqid, locus.strand)],
        )
        for index, locus in enumerate(loci)
    ]
    if workers <= 1:
        results = [
            build_locus_chains(
                locus,
                cands,
                starts_,
                stops_,
                max_gene_size,
                min_seed_overlap,
                min_intron_length,
                positions,
            )
            for locus, cands, starts_, stops_, positions in tasks
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(
                    lambda task: build_locus_chains(
                        task[0],
                        task[1],
                        task[2],
                        task[3],
                        max_gene_size,
                        min_seed_overlap,
                        min_intron_length,
                        task[4],
                    ),
                    tasks,
                )
            )
    seen = set()
    chains = []
    for chain in (chain for result in results for chain in result):
        key = (
            chain.seqid,
            chain.strand,
            chain.start.tx_start,
            chain.stop.tx_start,
            tuple(site.tx_start for site in chain.donors),
            tuple(site.tx_start for site in chain.acceptors),
        )
        if key not in seen:
            seen.add(key)
            chains.append(chain)
    return chains
