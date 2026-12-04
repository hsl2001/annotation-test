from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numba import njit
from sklearn.svm import LinearSVC

from surfboard.cwt import CwtFeatureBank
from surfboard.gff3 import Span, Transcript, merge
from surfboard.seq import LUT, STOP_CODONS, to_tx_interval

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


@dataclass(frozen=True, slots=True)
class SeedLocus:
    seqid: str
    strand: int
    tx_start: int
    tx_end: int
    gene_id: str
    starts: tuple[int, ...]
    seed_chains: frozenset[tuple[Span, ...]]
    utrs: dict[tuple[int, int], tuple[list[Span], list[Span]]]


def _decode_motif(codes: np.ndarray, start_1based: int, length: int = 2) -> str:
    idx = start_1based - 1
    if idx < 0 or idx + length > len(codes):
        return ""
    return "".join(BASES[int(c)] for c in codes[idx : idx + length])


@njit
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
    list[int],
    list[SeedLocus],
]:
    seed_sites: set[tuple[str, int, int, str, str]] = set()
    valid_pairs: set[tuple[str, str]] = set()
    intron_lens: list[int] = []
    raw_items: dict[
        tuple[str, int],
        list[tuple[int, int, str, tuple[Span, ...], list[Span], list[Span]]],
    ] = defaultdict(list)

    for tr in transcripts:
        if tr.strand not in {"+", "-"}:
            continue
        strand = 0 if tr.strand == "+" else 1
        tx = tx_seqs[tr.seqid, strand]
        cds = tr.spans.get("CDS") or tr.spans.get("exon")
        if not cds:
            continue
        tx_spans = sorted(to_tx_interval(a, b - a + 1, strand, len(tx)) for a, b in cds)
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
                intron_lens.append(right - left - 1)
        raw_items[tr.seqid, strand].append(
            (
                tx_spans[0][0],
                tx_spans[-1][1],
                tr.gid,
                tuple(tx_spans),
                tr.spans.get("five_prime_UTR", []),
                tr.spans.get("three_prime_UTR", []),
            )
        )

    loci: list[SeedLocus] = []
    for (seqid, strand), items in sorted(raw_items.items()):
        items.sort(key=lambda x: (x[0], x[1]))
        groups: list[list] = []
        cur_end = -1
        for item in items:
            if not groups or item[0] > cur_end:
                groups.append([item])
                cur_end = item[1]
            else:
                groups[-1].append(item)
                cur_end = max(cur_end, item[1])
        for group in groups:
            utrs: dict[tuple[int, int], tuple[list[Span], list[Span]]] = {}
            for s, e, _, _, u5, u3 in group:
                if u5 or u3:
                    utrs.setdefault((s, e), (u5, u3))
            loci.append(
                SeedLocus(
                    seqid,
                    strand,
                    min(x[0] for x in group),
                    max(x[1] for x in group),
                    group[0][2],
                    tuple(sorted({x[0] for x in group})),
                    frozenset(x[3] for x in group),
                    utrs,
                )
            )
    return seed_sites, valid_pairs, intron_lens, loci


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


def _score_sites(
    features: np.ndarray, is_seed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = len(is_seed)
    scores = np.zeros(n, dtype=np.float64)
    n_pos = int(is_seed.sum())
    if n_pos < 2 or n - n_pos < 2:
        return is_seed.copy(), scores

    x = features.astype(np.float64)
    std = x.std(axis=0)
    std[std == 0.0] = 1.0
    x = (x - x.mean(axis=0)) / std

    clf_bal = LinearSVC(class_weight="balanced", random_state=0)
    clf_bal.fit(x, is_seed)
    bal_scores = clf_bal.decision_function(x)

    clf_unbal = LinearSVC(random_state=0)
    clf_unbal.fit(x, is_seed)
    unbal_scores = clf_unbal.decision_function(x)

    scores = np.where(is_seed, bal_scores, unbal_scores)
    return is_seed | (unbal_scores > 0.0), scores


def build_candidates(
    genome: dict[str, np.ndarray],
    tx_seqs: dict[tuple[str, int], np.ndarray],
    seed_sites: set[tuple[str, int, int, str, str]],
    loci: list[SeedLocus],
    workers: int,
) -> list[CandidateSite]:
    role_motifs = sorted({(role, motif) for _, _, _, role, motif in seed_sites})
    if not role_motifs:
        return []
    motifs_by_role: dict[str, list[str]] = defaultdict(list)
    for role, motif in role_motifs:
        motifs_by_role[role].append(motif)

    loci_by_ss: dict[tuple[str, int], list[Span]] = defaultdict(list)
    for loc in loci:
        loci_by_ss[loc.seqid, loc.strand].append((loc.tx_start, loc.tx_end))
    merged_by_ss = {key: merge(v) for key, v in loci_by_ss.items()}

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
            raw_all = bank.gather(
                needed, np.full(len(needed), strand, dtype=np.int8), width=1
            )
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
        per_seq = dict(zip(seqids, pool.map(extract_seq, seqids)))

    def process_role_motif(rm: tuple[str, str]) -> list[CandidateSite]:
        role, motif = rm
        meta: list[tuple[str, int, np.ndarray]] = []
        feat_chunks: list[np.ndarray] = []
        seed_chunks: list[np.ndarray] = []
        for seqid in seqids:
            seq_map = per_seq[seqid]
            for strand in (0, 1):
                entry = seq_map.get((strand, role, motif))
                if entry is None:
                    continue
                tx_pos, feats = entry
                meta.append((seqid, strand, tx_pos))
                feat_chunks.append(feats)
                seed_chunks.append(
                    np.fromiter(
                        (
                            (seqid, strand, int(p), role, motif) in seed_sites
                            for p in tx_pos
                        ),
                        dtype=bool,
                        count=len(tx_pos),
                    )
                )
        if not feat_chunks:
            return []
        keep, scores = _score_sites(
            np.concatenate(feat_chunks), all_seed := np.concatenate(seed_chunks)
        )
        result: list[CandidateSite] = []
        offset = 0
        for seqid, strand, tx_pos in meta:
            size = len(tx_pos)
            k_sub = keep[offset : offset + size]
            s_sub = scores[offset : offset + size]
            sd_sub = all_seed[offset : offset + size]
            suspect_pos = tx_pos[sd_sub & (s_sub <= 0.0)]
            if len(suspect_pos):
                spans = merged_by_ss.get((seqid, strand), [])
                in_suspect = np.zeros(size, dtype=bool)
                for a, b in spans:
                    lo = int(np.searchsorted(suspect_pos, a, side="left"))
                    if lo < len(suspect_pos) and suspect_pos[lo] <= b:
                        in_suspect |= (tx_pos >= a) & (tx_pos <= b)
                k_sub = sd_sub | (k_sub & in_suspect)
            else:
                k_sub = sd_sub
            for idx in np.flatnonzero(k_sub):
                result.append(
                    CandidateSite(
                        seqid,
                        strand,
                        int(tx_pos[idx]),
                        role,
                        motif,
                        float(s_sub[idx]),
                        bool(sd_sub[idx]),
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


def prune_false_seed(
    transcripts: list[Transcript],
    tx_seqs: dict[tuple[str, int], np.ndarray],
    candidates: list[CandidateSite],
) -> list[Transcript]:
    score_map = {
        (c.seqid, c.strand, c.tx_start, c.role): c.score
        for c in candidates
        if c.is_seed
    }
    kept: list[Transcript] = []
    for tr in transcripts:
        cds = tr.spans.get("CDS")
        if not cds or len(cds) < 2 or tr.strand not in {"+", "-"}:
            kept.append(tr)
            continue
        strand = 0 if tr.strand == "+" else 1
        seq_len = len(tx_seqs[tr.seqid, strand])
        tx_spans = sorted(to_tx_interval(a, b - a + 1, strand, seq_len) for a, b in cds)
        vals = [
            score_map.get((tr.seqid, strand, left + 1, "donor"), 0.0)
            + score_map.get((tr.seqid, strand, right - 2, "acceptor"), 0.0)
            for (_, left), (right, _) in pairwise(tx_spans)
        ]
        if sum(vals) > 0.0:
            kept.append(tr)
    return kept or transcripts


def stop_positions_by_mod(
    tx_seqs: dict[tuple[str, int], np.ndarray],
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    result: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, tx in tx_seqs.items():
        if len(tx) < 3:
            empty = np.empty(0, dtype=np.int64)
            result[key] = (empty, empty, empty)
            continue
        mask = np.zeros(len(tx) - 2, dtype=bool)
        for c0, c1, c2 in STOP_CODONS:
            mask |= (tx[:-2] == c0) & (tx[1:-1] == c1) & (tx[2:] == c2)
        pos = np.flatnonzero(mask).astype(np.int64) + 1
        result[key] = (pos[pos % 3 == 0], pos[pos % 3 == 1], pos[pos % 3 == 2])
    return result
