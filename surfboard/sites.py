from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numba import njit
from sklearn.linear_model import LogisticRegression

from surfboard.cwt import CwtFeatureBank
from surfboard.gff3 import Span, Transcript, merge
from surfboard.seq import LUT, to_tx_interval

BASES = "ACGTN"


@dataclass(frozen=True, slots=True)
class CandidateSite:
    seqid: str
    strand: int
    tx_start: int
    role: str
    motif: str
    score: float
    is_seed: bool


def _decode_motif(codes: np.ndarray, start_1based: int, length: int = 2) -> str:
    idx = start_1based - 1
    if idx < 0 or idx + length > len(codes):
        return ""
    return "".join(BASES[int(c)] for c in codes[idx : idx + length])


@njit(nogil=True, cache=True)
def _scan_motif_in_spans(
    codes: np.ndarray,
    spans_start: np.ndarray,
    spans_end: np.ndarray,
    b0: int,
    b1: int,
) -> np.ndarray:
    n = codes.shape[0]
    total = 0
    for s_idx in range(spans_start.shape[0]):
        lo = max(0, spans_start[s_idx] - 1)
        hi = min(n - 1, spans_end[s_idx] - 1)
        for pos in range(lo, hi):
            if codes[pos] == b0 and codes[pos + 1] == b1:
                total += 1
    out = np.empty(total, dtype=np.int64)
    k = 0
    for s_idx in range(spans_start.shape[0]):
        lo = max(0, spans_start[s_idx] - 1)
        hi = min(n - 1, spans_end[s_idx] - 1)
        for pos in range(lo, hi):
            if codes[pos] == b0 and codes[pos + 1] == b1:
                out[k] = pos + 1
                k += 1
    return out


def extract_seed_info(
    transcripts: list[Transcript],
    tx_seqs: dict[tuple[str, int], np.ndarray],
) -> tuple[
    set[tuple[str, int, int, str, str]],
    set[tuple[str, str]],
    dict[tuple[str, int], list[Span]],
]:
    seed_sites: set[tuple[str, int, int, str, str]] = set()
    valid_pairs: set[tuple[str, str]] = set()
    spans_by_ss: dict[tuple[str, int], list[Span]] = defaultdict(list)

    for tr in transcripts:
        if tr.strand not in {"+", "-"}:
            continue
        strand = 0 if tr.strand == "+" else 1
        tx = tx_seqs[tr.seqid, strand]
        cds = tr.spans.get("CDS") or tr.spans.get("exon")
        if not cds:
            continue
        tx_spans = sorted(to_tx_interval(a, b - a + 1, strand, len(tx)) for a, b in cds)
        spans_by_ss[tr.seqid, strand].append((tx_spans[0][0], tx_spans[-1][1]))
        for (_, left), (right, _) in pairwise(tx_spans):
            if left + 1 >= right:
                continue
            d_pos, a_pos = left + 1, right - 2
            d_motif = _decode_motif(tx, d_pos, 2)
            a_motif = _decode_motif(tx, a_pos, 2)
            if len(d_motif) == 2 and len(a_motif) == 2 and "N" not in d_motif + a_motif:
                seed_sites.add((tr.seqid, strand, d_pos, "donor", d_motif))
                seed_sites.add((tr.seqid, strand, a_pos, "acceptor", a_motif))
                valid_pairs.add((d_motif, a_motif))

    merged_by_ss = {k: merge(v) for k, v in spans_by_ss.items()}
    return seed_sites, valid_pairs, merged_by_ss


def _slice_cwt_with_energy(
    needed: np.ndarray,
    raw_all: np.ndarray,
    energy_all: np.ndarray,
    g_pos: np.ndarray,
    step: int,
    width: int,
) -> np.ndarray:
    offs = np.arange(-1, width + 1, dtype=np.int64) * step
    idx = np.searchsorted(needed, g_pos[:, None] + offs[None, :])
    n = len(g_pos)
    base = raw_all[idx[:, 1 : width + 1]].reshape(n, -1)
    e_blk = energy_all[idx]
    energy = e_blk[:, 1 : width + 1, :].reshape(n, -1)
    d_energy = ((e_blk[:, 2:, :] - e_blk[:, :-2, :]) / 2.0).reshape(n, -1)
    return np.hstack((base, energy, d_energy))


def _fit_and_score(
    features: np.ndarray,
    is_seed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_pos = int(is_seed.sum())
    n_neg = len(is_seed) - n_pos
    if n_pos < 2 or n_neg < 2:
        return is_seed.copy(), np.zeros(len(is_seed), dtype=np.float64)
    x = features.astype(np.float64)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0.0] = 1.0
    z = (x - mu) / sd
    clf = LogisticRegression(solver="newton-cholesky")
    clf.fit(z, is_seed)
    post = clf.decision_function(z)
    llr = post - math.log(float(n_pos) / float(n_neg))
    scores = np.where(is_seed, llr, post)
    return is_seed | (post > 0.0), scores


def build_candidates(
    genome: dict[str, np.ndarray],
    tx_seqs: dict[tuple[str, int], np.ndarray],
    seed_sites: set[tuple[str, int, int, str, str]],
    merged_by_ss: dict[tuple[str, int], list[Span]],
    workers: int,
) -> list[CandidateSite]:
    role_motifs = sorted({(role, motif) for _, _, _, role, motif in seed_sites})
    if not role_motifs:
        return []
    motifs_by_role: dict[str, list[str]] = defaultdict(list)
    for role, motif in role_motifs:
        motifs_by_role[role].append(motif)

    def extract_seq(
        seqid: str,
    ) -> dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]]:
        codes = genome[seqid]
        seq_len = len(codes)
        bank = CwtFeatureBank(codes, radius=None)
        out: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]] = {}
        n_kernels = len(bank.kernel_ffts)
        n_maps = bank.channels // (2 * n_kernels)
        for strand in (0, 1):
            spans = merged_by_ss.get((seqid, strand))
            if not spans:
                continue
            tx = tx_seqs[seqid, strand]
            step = 1 if strand == 0 else -1
            s_arr = np.array([a for a, _ in spans], dtype=np.int64)
            e_arr = np.array([b for _, b in spans], dtype=np.int64)
            pending: list[tuple[str, str, np.ndarray, np.ndarray]] = []
            need_parts: list[np.ndarray] = []
            for role, motifs in motifs_by_role.items():
                for motif in motifs:
                    tx_pos = _scan_motif_in_spans(
                        tx,
                        s_arr,
                        e_arr,
                        int(LUT[ord(motif[0])]),
                        int(LUT[ord(motif[1])]),
                    )
                    if not len(tx_pos):
                        continue
                    g_pos = tx_pos - 1 if strand == 0 else (seq_len - tx_pos)
                    pending.append((role, motif, tx_pos, g_pos))
                    offs = np.arange(-1, len(motif) + 1, dtype=np.int64) * step
                    need_parts.append((g_pos[:, None] + offs[None, :]).ravel())
            if not pending:
                continue
            needed = np.unique(np.concatenate(need_parts))
            raw_all = bank.gather(needed, np.full(len(needed), strand, dtype=np.int8))
            rs = raw_all.reshape(len(needed), n_kernels, 2, n_maps)
            energy_all = (rs[:, :, 0, :] ** 2 + rs[:, :, 1, :] ** 2).reshape(
                len(needed), n_kernels * n_maps
            )
            for role, motif, tx_pos, g_pos in pending:
                out[strand, role, motif] = (
                    tx_pos,
                    _slice_cwt_with_energy(
                        needed, raw_all, energy_all, g_pos, step, len(motif)
                    ),
                )
        return out

    seqids = list(genome)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        per_seq = dict(zip(seqids, pool.map(extract_seq, seqids), strict=True))

    def process_role_motif(rm: tuple[str, str]) -> list[CandidateSite]:
        role, motif = rm
        rows: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for seqid in seqids:
            seq_map = per_seq[seqid]
            for strand in (0, 1):
                entry = seq_map.get((strand, role, motif))
                if entry is None:
                    continue
                tx_pos, feats = entry
                is_sd = np.fromiter(
                    (
                        (seqid, strand, int(p), role, motif) in seed_sites
                        for p in tx_pos
                    ),
                    dtype=bool,
                    count=len(tx_pos),
                )
                rows.append((seqid, strand, tx_pos, feats, is_sd))

        if not rows:
            return []
        keep, scores = _fit_and_score(
            np.concatenate([x[3] for x in rows]),
            np.concatenate([x[4] for x in rows]),
        )
        result: list[CandidateSite] = []
        offset = 0
        for seqid, strand, tx_pos, _, is_sd in rows:
            size = len(tx_pos)
            k_sub = keep[offset : offset + size]
            s_sub = scores[offset : offset + size]
            for idx in np.flatnonzero(k_sub):
                result.append(
                    CandidateSite(
                        seqid,
                        strand,
                        int(tx_pos[idx]),
                        role,
                        motif,
                        float(s_sub[idx]),
                        bool(is_sd[idx]),
                    )
                )
            offset += size
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        grouped = list(pool.map(process_role_motif, role_motifs))

    return sorted(
        (site for sites in grouped for site in sites),
        key=lambda s: (s.seqid, s.strand, s.tx_start, s.role),
    )
