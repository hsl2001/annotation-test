from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from surfboard.gff3 import Span
from surfboard.seq import STOP_TRIPLETS
from surfboard.sites import CandidateSite, SeedLocus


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
) -> bool:
    first_codon = exon_start + ((3 - phase) % 3)
    last_start = exon_end - 2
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


def _intron_len_ll(length: int, log_mean: float, log_std: float) -> float:
    if log_std == 0.0:
        return 0.0
    z = (math.log(length) - log_mean) / log_std
    return -0.5 * z * z


def _solve_locus(
    locus: SeedLocus,
    donors: list[CandidateSite],
    acceptors: list[CandidateSite],
    valid_pairs: set[tuple[str, str]],
    min_intron_len: int,
    log_mean: float,
    log_std: float,
    tx: np.ndarray,
    stops_mod: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> list[AltChain]:
    if not donors or not acceptors or not locus.starts:
        return []
    d_by_pos = {d.tx_start: d for d in donors}
    a_by_pos = {a.tx_start: a for a in acceptors}

    def intron_score(left: int, right: int, strict: bool = True) -> float | None:
        ilen = right - left - 1
        d = d_by_pos.get(left + 1)
        a = a_by_pos.get(right - 2)
        if strict:
            if (
                ilen < min_intron_len
                or d is None
                or a is None
                or d.score <= 0.0
                or a.score <= 0.0
                or (d.motif, a.motif) not in valid_pairs
            ):
                return None
            return d.score + a.score + _intron_len_ll(ilen, log_mean, log_std)
        return (
            (d.score if d is not None else 0.0)
            + (a.score if a is not None else 0.0)
            + _intron_len_ll(max(1, ilen), log_mean, log_std)
        )

    def score_chain(chain: tuple[Span, ...], strict: bool = True) -> float | None:
        if len(chain) < 2:
            return None
        vals: list[float] = []
        for (_, left), (right, _) in pairwise(chain):
            sc = intron_score(left, right, strict=strict)
            if sc is None:
                return None
            vals.append(sc)
        return sum(vals) / len(vals)

    seed_means = [
        sc
        for chain in locus.seed_chains
        if (sc := score_chain(chain, strict=False)) is not None
    ]
    baseline_mean = max(0.0, max(seed_means, default=0.0))

    nd = len(donors)
    na = len(acceptors)
    neg_inf = -math.inf

    d_pos = [d.tx_start for d in donors]
    a_pos = [a.tx_start for a in acceptors]
    d_sc = [d.score for d in donors]
    a_sc = [a.score for a in acceptors]

    d_to_a: list[list[tuple[int, float]]] = [[] for _ in range(nd)]
    a_from_d: list[list[tuple[int, float]]] = [[] for _ in range(na)]
    for di, d in enumerate(donors):
        d_end = d.tx_start + 1
        for ai, a in enumerate(acceptors):
            intron_len = a.tx_start - d.tx_start + 2
            if (
                a.tx_start > d_end
                and intron_len >= min_intron_len
                and (d.motif, a.motif) in valid_pairs
            ):
                ll = _intron_len_ll(intron_len, log_mean, log_std)
                d_to_a[di].append((ai, ll))
                a_from_d[ai].append((di, ll))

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
                if not _has_internal_stop(stops_mod, ex_start, ex_end, p):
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
            if ex_end < s_pos + 2 or _has_internal_stop(stops_mod, s_pos, ex_end, 0):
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
            for ai, p, np_ in d_from_a[idx]:
                base = fwd_a[ai][p]
                if math.isinf(base):
                    continue
                cand = base + d_sc[idx]
                if cand > fwd_d[idx][np_]:
                    fwd_d[idx][np_] = cand
                    fwd_d_prev[idx][np_] = (1, ai, p)
        else:
            for di, ll in a_from_d[idx]:
                for p in (0, 1, 2):
                    base = fwd_d[di][p]
                    if math.isinf(base) or _is_split_stop(
                        tx, d_pos[di] - 1, a_pos[idx] + 2, p
                    ):
                        continue
                    cand = base + a_sc[idx] + ll
                    if cand > fwd_a[idx][p]:
                        fwd_a[idx][p] = cand
                        fwd_a_prev[idx][p] = (di, p)

    bwd_a = [[neg_inf] * 3 for _ in range(na)]
    bwd_a_next: list[list[tuple[int, int, int] | None]] = [
        [None] * 3 for _ in range(na)
    ]
    bwd_d = [[neg_inf] * 3 for _ in range(nd)]
    bwd_d_next: list[list[tuple[int, int] | None]] = [[None] * 3 for _ in range(nd)]

    for ai in range(na):
        ex_start = a_pos[ai] + 2
        for p in (0, 1, 2):
            first_codon = ex_start + ((3 - p) % 3)
            arr = stops_mod[first_codon % 3]
            idx = int(np.searchsorted(arr, first_codon, side="left"))
            if idx < len(arr):
                bwd_a[ai][p] = 0.0
                bwd_a_next[ai][p] = (-1, int(arr[idx]) + 2, 0)

    for _, kind, idx in reversed(events):
        if kind == 0:
            for ai, ll in d_to_a[idx]:
                for p in (0, 1, 2):
                    suf = bwd_a[ai][p]
                    if math.isinf(suf) or _is_split_stop(
                        tx, d_pos[idx] - 1, a_pos[ai] + 2, p
                    ):
                        continue
                    cand = a_sc[ai] + ll + suf
                    if cand > bwd_d[idx][p]:
                        bwd_d[idx][p] = cand
                        bwd_d_next[idx][p] = (ai, p)
        else:
            for di, p, np_ in a_to_d[idx]:
                suf = bwd_d[di][np_]
                if math.isinf(suf):
                    continue
                cand = d_sc[di] + suf
                if cand > bwd_a[idx][p]:
                    bwd_a[idx][p] = cand
                    bwd_a_next[idx][p] = (0, di, np_)

    def reconstruct(
        kind: int, idx: int, p: int
    ) -> tuple[tuple[Span, ...], float] | None:
        fwd_sc = fwd_d[idx][p] if kind == 0 else fwd_a[idx][p]
        bwd_sc = bwd_d[idx][p] if kind == 0 else bwd_a[idx][p]
        if math.isinf(fwd_sc) or math.isinf(bwd_sc):
            return None
        prefix_introns: list[tuple[int, int]] = []
        cur_kind, cur_idx, cur_p = kind, idx, p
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
        cur_kind, cur_idx, cur_p = kind, idx, p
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
                    stop_pos = nxt_a[1]
                    break
                cur_kind, cur_idx, cur_p = 0, nxt_a[1], nxt_a[2]

        all_introns = prefix_introns + suffix_introns
        if any(
            d_by_pos[i_s].score <= 0.0 or a_by_pos[i_e - 1].score <= 0.0
            for i_s, i_e in all_introns
        ):
            return None
        exons: list[Span] = []
        cur_start = start_pos
        for i_s, i_e in all_introns:
            exons.append((cur_start, i_s - 1))
            cur_start = i_e + 1
        exons.append((cur_start, stop_pos))
        return tuple(exons), (fwd_sc + bwd_sc) / len(all_introns)

    def beats_replaced(chain: tuple[Span, ...]) -> bool:
        c_introns = {(left, right) for (_, left), (right, _) in pairwise(chain)}
        for seed_chain in locus.seed_chains:
            s_introns = {
                (left, right) for (_, left), (right, _) in pairwise(seed_chain)
            }
            new_i = c_introns - s_introns
            old_i = s_introns - c_introns
            if not new_i or not old_i:
                continue
            new_mean = sum(
                intron_score(l_, r_, strict=False) for l_, r_ in new_i
            ) / len(new_i)
            old_mean = sum(
                intron_score(l_, r_, strict=False) for l_, r_ in old_i
            ) / len(old_i)
            if new_mean > old_mean:
                return True
        return False

    found: dict[tuple[Span, ...], float] = {}
    for kind, sites, fwd, bwd in (
        (0, donors, fwd_d, bwd_d),
        (1, acceptors, fwd_a, bwd_a),
    ):
        for idx, site in enumerate(sites):
            if site.is_seed:
                continue
            best_p = max((0, 1, 2), key=lambda p: fwd[idx][p] + bwd[idx][p])
            res = reconstruct(kind, idx, best_p)
            if res is None:
                continue
            chain, mean_sc = res
            if (
                chain not in locus.seed_chains
                and mean_sc > baseline_mean
                and beats_replaced(chain)
            ):
                found[chain] = max(found.get(chain, neg_inf), mean_sc)

    for seed_chain in locus.seed_chains:
        if len(seed_chain) >= 3:
            cum = 0
            for idx in range(1, len(seed_chain) - 1):
                cum += seed_chain[idx - 1][1] - seed_chain[idx - 1][0] + 1
                ex_a, ex_b = seed_chain[idx]
                if (ex_b - ex_a + 1) % 3 != 0:
                    continue
                prev_end = seed_chain[idx - 1][1]
                next_start = seed_chain[idx + 1][0]
                if _is_split_stop(tx, prev_end, next_start, cum % 3):
                    continue
                new_sc = intron_score(prev_end, next_start)
                if new_sc is None:
                    continue
                old_sc = max(
                    intron_score(prev_end, ex_a, strict=False),
                    intron_score(ex_b, next_start, strict=False),
                )
                if new_sc <= old_sc:
                    continue
                skipped = seed_chain[:idx] + seed_chain[idx + 1 :]
                if skipped in locus.seed_chains:
                    continue
                sc = score_chain(skipped)
                if sc is not None and sc > baseline_mean:
                    found[skipped] = max(found.get(skipped, neg_inf), sc)

        if len(seed_chain) >= 2:
            cum = 0
            for idx in range(len(seed_chain) - 1):
                ex_a, ex_b = seed_chain[idx]
                nx_a, nx_b = seed_chain[idx + 1]
                start_phase = cum % 3
                cum += ex_b - ex_a + 1
                ilen = nx_a - ex_b - 1
                d_s = d_by_pos[ex_b + 1].score if ex_b + 1 in d_by_pos else 0.0
                a_s = a_by_pos[nx_a - 2].score if nx_a - 2 in a_by_pos else 0.0
                if (
                    ilen <= 0
                    or ilen % 3 != 0
                    or d_s > 0.0
                    or a_s > 0.0
                    or _has_internal_stop(stops_mod, ex_a, nx_b, start_phase)
                ):
                    continue
                retained = seed_chain[:idx] + ((ex_a, nx_b),) + seed_chain[idx + 2 :]
                if retained in locus.seed_chains:
                    continue
                sc = (
                    score_chain(retained) if len(retained) >= 2 else baseline_mean + 1.0
                )
                if sc is not None and sc > baseline_mean:
                    found[retained] = max(found.get(retained, neg_inf), sc)

    return [
        AltChain(
            locus.seqid,
            locus.strand,
            locus.gene_id,
            chain,
            sc,
            *locus.utrs.get((chain[0][0], chain[-1][1]), ([], [])),
        )
        for chain, sc in sorted(found.items(), key=lambda x: (-x[1], x[0]))
    ]


def build_alt_chains(
    loci: list[SeedLocus],
    candidates: list[CandidateSite],
    valid_pairs: set[tuple[str, str]],
    intron_lens: list[int],
    tx_seqs: dict[tuple[str, int], np.ndarray],
    stops_map: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    workers: int,
) -> list[AltChain]:
    min_intron_len = min(intron_lens, default=4)
    if len(intron_lens) >= 2:
        log_lens = np.log(np.asarray(intron_lens, dtype=np.float64))
        log_mean = float(log_lens.mean())
        log_std = float(log_lens.std())
    else:
        log_mean = 0.0
        log_std = 0.0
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
            log_mean,
            log_std,
            tx_seqs[key],
            stops_map[key],
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [item for group in pool.map(run_locus, loci) for item in group]
