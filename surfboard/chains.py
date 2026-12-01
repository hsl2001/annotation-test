from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from surfboard.gff3 import Span
from surfboard.seq import STOP_CODONS
from surfboard.sites import CandidateSite, SeedLocus

STOP_TRIPLETS = set(STOP_CODONS)


@dataclass(frozen=True, slots=True)
class AltChain:
    seqid: str
    strand: int
    gene_id: str
    tx_spans: tuple[Span, ...]
    score: float
    utr5: list[Span]
    utr3: list[Span]


def _has_internal_stop(
    stops_mod: tuple[np.ndarray, np.ndarray, np.ndarray],
    exon_start: int,
    exon_end: int,
    phase: int,
    exclude_last_codon: bool,
) -> bool:
    first_codon = exon_start + ((3 - phase) % 3)
    last_start = (exon_end - 5) if exclude_last_codon else (exon_end - 2)
    if first_codon > last_start:
        return False
    arr = stops_mod[first_codon % 3]
    idx = int(np.searchsorted(arr, first_codon, side="left"))
    return idx < len(arr) and int(arr[idx]) <= last_start


def _is_split_stop(
    tx: np.ndarray,
    prev_exon_end: int,
    next_exon_start: int,
    phase: int,
) -> bool:
    if phase == 0:
        return False
    n = len(tx)
    if phase == 1:
        if prev_exon_end < 1 or next_exon_start + 1 > n:
            return False
        b0 = int(tx[prev_exon_end - 1])
        b1 = int(tx[next_exon_start - 1])
        b2 = int(tx[next_exon_start])
        return (b0, b1, b2) in STOP_TRIPLETS
    if prev_exon_end < 2 or next_exon_start > n:
        return False
    b0 = int(tx[prev_exon_end - 2])
    b1 = int(tx[prev_exon_end - 1])
    b2 = int(tx[next_exon_start - 1])
    return (b0, b1, b2) in STOP_TRIPLETS


def _solve_locus(
    locus: SeedLocus,
    donors: list[CandidateSite],
    acceptors: list[CandidateSite],
    valid_pairs: set[tuple[str, str]],
    min_intron_len: int,
    tx: np.ndarray,
    stops_mod: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> list[AltChain]:
    if not donors or not acceptors or not locus.starts or not locus.stops:
        return []
    novel_present = any(not d.is_seed for d in donors) or any(
        not a.is_seed for a in acceptors
    )
    if not novel_present:
        return []

    nd = len(donors)
    na = len(acceptors)
    neg_inf = -1e18

    d_pos = [d.tx_start for d in donors]
    a_pos = [a.tx_start for a in acceptors]
    d_sc = [d.score for d in donors]
    a_sc = [a.score for a in acceptors]

    d_to_a: list[list[int]] = [[] for _ in range(nd)]
    a_from_d: list[list[int]] = [[] for _ in range(na)]
    for di, d in enumerate(donors):
        d_end = d.tx_start + 1
        for ai, a in enumerate(acceptors):
            if a.tx_start <= d_end:
                continue
            if a.tx_start - d.tx_start + 2 < min_intron_len:
                continue
            if (d.motif, a.motif) not in valid_pairs:
                continue
            d_to_a[di].append(ai)
            a_from_d[ai].append(di)

    a_to_d: list[list[tuple[int, int, int]]] = [[] for _ in range(na)]
    d_from_a: list[list[tuple[int, int, int]]] = [[] for _ in range(nd)]
    for ai in range(na):
        ex_start = a_pos[ai] + 2
        for di in range(nd):
            ex_end = d_pos[di] - 1
            if ex_end < ex_start:
                continue
            ex_len = ex_end - ex_start + 1
            for p in (0, 1, 2):
                if not _has_internal_stop(stops_mod, ex_start, ex_end, p, False):
                    np_ = (p + ex_len) % 3
                    a_to_d[ai].append((di, p, np_))
                    d_from_a[di].append((ai, p, np_))

    fwd_d = [[neg_inf] * 3 for _ in range(nd)]
    fwd_d_prev: list[list[tuple[int, int, int] | None]] = [
        [None] * 3 for _ in range(nd)
    ]
    fwd_a = [[neg_inf] * 3 for _ in range(na)]
    fwd_a_prev: list[list[tuple[int, int] | None]] = [[None] * 3 for _ in range(na)]

    for s_idx, s_pos in enumerate(locus.starts):
        for di in range(nd):
            ex_end = d_pos[di] - 1
            if ex_end < s_pos + 2:
                continue
            if _has_internal_stop(stops_mod, s_pos, ex_end, 0, False):
                continue
            p = (ex_end - s_pos + 1) % 3
            if d_sc[di] > fwd_d[di][p]:
                fwd_d[di][p] = d_sc[di]
                fwd_d_prev[di][p] = (-1, s_idx, 0)

    events = sorted(
        [(d_pos[i], 0, i) for i in range(nd)] + [(a_pos[i], 1, i) for i in range(na)]
    )
    for _, kind, idx in events:
        if kind == 0:
            di = idx
            for ai, p, np_ in d_from_a[di]:
                base = fwd_a[ai][p]
                if base <= neg_inf / 2:
                    continue
                cand = base + d_sc[di]
                if cand > fwd_d[di][np_]:
                    fwd_d[di][np_] = cand
                    fwd_d_prev[di][np_] = (1, ai, p)
        else:
            ai = idx
            for di in a_from_d[ai]:
                for p in (0, 1, 2):
                    base = fwd_d[di][p]
                    if base <= neg_inf / 2:
                        continue
                    if _is_split_stop(tx, d_pos[di] - 1, a_pos[ai] + 2, p):
                        continue
                    cand = base + a_sc[ai]
                    if cand > fwd_a[ai][p]:
                        fwd_a[ai][p] = cand
                        fwd_a_prev[ai][p] = (di, p)

    bwd_a = [[neg_inf] * 3 for _ in range(na)]
    bwd_a_next: list[list[tuple[int, int, int] | None]] = [
        [None] * 3 for _ in range(na)
    ]
    bwd_d = [[neg_inf] * 3 for _ in range(nd)]
    bwd_d_next: list[list[tuple[int, int] | None]] = [[None] * 3 for _ in range(nd)]

    for t_idx, t_end in enumerate(locus.stops):
        for ai in range(na):
            ex_start = a_pos[ai] + 2
            if t_end < ex_start + 2:
                continue
            ex_len = t_end - ex_start + 1
            req_p = (3 - (ex_len % 3)) % 3
            if _has_internal_stop(stops_mod, ex_start, t_end, req_p, True):
                continue
            if 0.0 > bwd_a[ai][req_p]:
                bwd_a[ai][req_p] = 0.0
                bwd_a_next[ai][req_p] = (-1, t_idx, 0)

    for _, kind, idx in reversed(events):
        if kind == 0:
            di = idx
            for ai in d_to_a[di]:
                for p in (0, 1, 2):
                    suf = bwd_a[ai][p]
                    if suf <= neg_inf / 2:
                        continue
                    if _is_split_stop(tx, d_pos[di] - 1, a_pos[ai] + 2, p):
                        continue
                    cand = a_sc[ai] + suf
                    if cand > bwd_d[di][p]:
                        bwd_d[di][p] = cand
                        bwd_d_next[di][p] = (ai, p)
        else:
            ai = idx
            for di, p, np_ in a_to_d[ai]:
                suf = bwd_d[di][np_]
                if suf <= neg_inf / 2:
                    continue
                cand = d_sc[di] + suf
                if cand > bwd_a[ai][p]:
                    bwd_a[ai][p] = cand
                    bwd_a_next[ai][p] = (0, di, np_)

    d_map = {d.tx_start: d.score for d in donors}
    a_map = {a.tx_start: a.score for a in acceptors}
    seed_means: list[float] = []
    for chain in locus.seed_chains:
        if len(chain) < 2:
            continue
        site_vals = [
            val
            for idx_e in range(len(chain) - 1)
            for val in (
                d_map.get(chain[idx_e][1] + 1),
                a_map.get(chain[idx_e + 1][0] - 2),
            )
            if val is not None
        ]
        if site_vals:
            seed_means.append(sum(site_vals) / len(site_vals))
    baseline_mean = min(seed_means) if seed_means else 0.0

    def reconstruct_from_d(di: int, p: int) -> tuple[tuple[Span, ...], float] | None:
        if fwd_d[di][p] <= neg_inf / 2 or bwd_d[di][p] <= neg_inf / 2:
            return None
        prefix_introns: list[tuple[int, int]] = []
        cur_kind, cur_idx, cur_p = 0, di, p
        start_pos = -1
        while True:
            if cur_kind == 0:
                prev = fwd_d_prev[cur_idx][cur_p]
                if prev is None:
                    return None
                if prev[0] == -1:
                    start_pos = locus.starts[prev[1]]
                    break
                cur_kind, cur_idx, cur_p = 1, prev[1], prev[2]
            else:
                prev_a = fwd_a_prev[cur_idx][cur_p]
                if prev_a is None:
                    return None
                prefix_introns.append((d_pos[prev_a[0]], a_pos[cur_idx] + 1))
                cur_kind, cur_idx, cur_p = 0, prev_a[0], prev_a[1]
        prefix_introns.reverse()

        suffix_introns: list[tuple[int, int]] = []
        cur_kind, cur_idx, cur_p = 0, di, p
        stop_pos = -1
        while True:
            if cur_kind == 0:
                nxt = bwd_d_next[cur_idx][cur_p]
                if nxt is None:
                    return None
                suffix_introns.append((d_pos[cur_idx], a_pos[nxt[0]] + 1))
                cur_kind, cur_idx, cur_p = 1, nxt[0], nxt[1]
            else:
                nxt_a = bwd_a_next[cur_idx][cur_p]
                if nxt_a is None:
                    return None
                if nxt_a[0] == -1:
                    stop_pos = locus.stops[nxt_a[1]]
                    break
                cur_kind, cur_idx, cur_p = 0, nxt_a[1], nxt_a[2]

        all_introns = prefix_introns + suffix_introns
        exons: list[Span] = []
        cur_start = start_pos
        for i_s, i_e in all_introns:
            exons.append((cur_start, i_s - 1))
            cur_start = i_e + 1
        exons.append((cur_start, stop_pos))
        total_sc = fwd_d[di][p] + bwd_d[di][p]
        mean_sc = total_sc / (2 * len(all_introns))
        return tuple(exons), mean_sc

    def reconstruct_from_a(ai: int, p: int) -> tuple[tuple[Span, ...], float] | None:
        prev_a = fwd_a_prev[ai][p]
        if prev_a is None:
            return None
        return reconstruct_from_d(prev_a[0], prev_a[1])

    found: dict[tuple[Span, ...], float] = {}
    for di, d in enumerate(donors):
        if d.is_seed:
            continue
        best_p = max((0, 1, 2), key=lambda p: fwd_d[di][p] + bwd_d[di][p])
        res = reconstruct_from_d(di, best_p)
        if res is not None:
            chain, mean_sc = res
            if chain not in locus.seed_chains and mean_sc >= baseline_mean:
                found[chain] = max(found.get(chain, neg_inf), mean_sc)

    for ai, a in enumerate(acceptors):
        if a.is_seed:
            continue
        best_p = max((0, 1, 2), key=lambda p: fwd_a[ai][p] + bwd_a[ai][p])
        res = reconstruct_from_a(ai, best_p)
        if res is not None:
            chain, mean_sc = res
            if chain not in locus.seed_chains and mean_sc >= baseline_mean:
                found[chain] = max(found.get(chain, neg_inf), mean_sc)

    out: list[AltChain] = []
    for chain, sc in sorted(found.items(), key=lambda x: (-x[1], x[0])):
        u5, u3 = locus.utrs.get((chain[0][0], chain[-1][1]), ([], []))
        out.append(
            AltChain(locus.seqid, locus.strand, locus.gene_id, chain, sc, u5, u3)
        )
    return out


def build_alt_chains(
    loci: list[SeedLocus],
    candidates: list[CandidateSite],
    valid_pairs: set[tuple[str, str]],
    min_intron_len: int,
    tx_seqs: dict[tuple[str, int], np.ndarray],
    stops_map: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    workers: int,
) -> list[AltChain]:
    donors_by_ss: dict[tuple[str, int], list[CandidateSite]] = defaultdict(list)
    acceptors_by_ss: dict[tuple[str, int], list[CandidateSite]] = defaultdict(list)
    for site in candidates:
        (donors_by_ss if site.role == "donor" else acceptors_by_ss)[
            site.seqid, site.strand
        ].append(site)

    d_starts_by_ss = {
        k: np.array([s.tx_start for s in v], dtype=np.int64)
        for k, v in donors_by_ss.items()
    }
    a_starts_by_ss = {
        k: np.array([s.tx_start for s in v], dtype=np.int64)
        for k, v in acceptors_by_ss.items()
    }

    def run_locus(loc: SeedLocus) -> list[AltChain]:
        key = (loc.seqid, loc.strand)
        d_list = donors_by_ss.get(key)
        a_list = acceptors_by_ss.get(key)
        if not d_list or not a_list:
            return []
        d_arr = d_starts_by_ss[key]
        a_arr = a_starts_by_ss[key]
        d0 = int(np.searchsorted(d_arr, loc.tx_start, side="left"))
        d1 = int(np.searchsorted(d_arr, loc.tx_end, side="right"))
        a0 = int(np.searchsorted(a_arr, loc.tx_start, side="left"))
        a1 = int(np.searchsorted(a_arr, loc.tx_end, side="right"))
        return _solve_locus(
            loc,
            d_list[d0:d1],
            a_list[a0:a1],
            valid_pairs,
            min_intron_len,
            tx_seqs[key],
            stops_map[key],
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [item for group in pool.map(run_locus, loci) for item in group]
