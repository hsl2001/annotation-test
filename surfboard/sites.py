from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numba import njit
from sklearn.cluster import KMeans

from surfboard.cwt import CwtFeatureBank
from surfboard.gff3 import Span, Transcript, merge
from surfboard.seq import LUT, STOP_CODONS, revcomp, to_tx_interval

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
    stops: tuple[int, ...]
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
    transcripts: list[Transcript], genome: dict[str, np.ndarray]
) -> tuple[
    set[tuple[str, int, int, str, str]],
    set[tuple[str, str]],
    int,
    list[SeedLocus],
]:
    tx_seqs = {
        (sid, st): (codes if st == 0 else revcomp(codes))
        for sid, codes in genome.items()
        for st in (0, 1)
    }
    seed_sites: set[tuple[str, int, int, str, str]] = set()
    valid_pairs: set[tuple[str, str]] = set()
    intron_lens: list[int] = []

    raw_items: dict[
        tuple[str, int],
        list[
            tuple[
                int,
                int,
                str,
                int,
                int,
                tuple[Span, ...],
                list[Span],
                list[Span],
            ]
        ],
    ] = defaultdict(list)

    for tr in transcripts:
        if tr.strand not in {"+", "-"}:
            continue
        strand = 0 if tr.strand == "+" else 1
        seq_len = len(genome[tr.seqid])
        tx = tx_seqs[tr.seqid, strand]
        cds = tr.spans.get("CDS") or tr.spans.get("exon")
        if not cds:
            continue
        tx_spans = sorted(to_tx_interval(a, b - a + 1, strand, seq_len) for a, b in cds)
        tx_start, tx_end = tx_spans[0][0], tx_spans[-1][1]
        for (_, left), (right, _) in pairwise(tx_spans):
            if left + 1 >= right:
                continue
            i_start, i_end = left + 1, right - 1
            d_pos, a_pos = i_start, i_end - 1
            d_motif = _decode_motif(tx, d_pos, 2)
            a_motif = _decode_motif(tx, a_pos, 2)
            if len(d_motif) == 2 and len(a_motif) == 2 and "N" not in d_motif + a_motif:
                seed_sites.add((tr.seqid, strand, d_pos, "donor", d_motif))
                seed_sites.add((tr.seqid, strand, a_pos, "acceptor", a_motif))
                valid_pairs.add((d_motif, a_motif))
                intron_lens.append(i_end - i_start + 1)
        utr5 = tr.spans.get("five_prime_UTR", [])
        utr3 = tr.spans.get("three_prime_UTR", [])
        raw_items[tr.seqid, strand].append(
            (tx_start, tx_end, tr.gid, tx_start, tx_end, tuple(tx_spans), utr5, utr3)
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
            loc_start = min(x[0] for x in group)
            loc_end = max(x[1] for x in group)
            gene_id = group[0][2]
            starts = tuple(sorted({x[3] for x in group}))
            stops = tuple(sorted({x[4] for x in group}))
            chains = frozenset(x[5] for x in group)
            utrs: dict[tuple[int, int], tuple[list[Span], list[Span]]] = {}
            for x in group:
                if x[6] or x[7]:
                    utrs.setdefault((x[3], x[4]), (x[6], x[7]))
            loci.append(
                SeedLocus(
                    seqid,
                    strand,
                    loc_start,
                    loc_end,
                    gene_id,
                    starts,
                    stops,
                    chains,
                    utrs,
                )
            )
    min_intron_len = min(intron_lens) if intron_lens else 4
    return seed_sites, valid_pairs, min_intron_len, loci


def _deterministic_init(x: np.ndarray, pc1_order: np.ndarray, k: int) -> np.ndarray:
    splits = np.array_split(pc1_order, k)
    return np.vstack([x[idx].mean(axis=0) for idx in splits if len(idx)])


def _cluster_and_score(
    features: np.ndarray, is_seed: np.ndarray, k: int, k_cov: float
) -> tuple[np.ndarray, np.ndarray]:
    n = len(is_seed)
    scores = np.zeros(n, dtype=np.float64)
    keep = is_seed.copy()
    n_pos = int(is_seed.sum())
    n_neg = n - n_pos
    if n_pos < 2 or n_neg < 2:
        return keep, scores

    x = features.astype(np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0.0] = 1.0
    x = (x - mean) / std

    _, _, vt = np.linalg.svd(x, full_matrices=False)
    pc1 = x @ vt[0]
    pc1_order = np.argsort(pc1, kind="stable")

    k_eff = min(k, n)
    init_centers = _deterministic_init(x, pc1_order, k_eff)
    if len(init_centers) < 2:
        return keep, scores
    km = KMeans(n_clusters=len(init_centers), init=init_centers, n_init=1)
    labels = km.fit_predict(x)

    base_rate = n_pos / n
    base_lo = math.log(base_rate / (1.0 - base_rate))
    for cid in range(len(init_centers)):
        mask = labels == cid
        size = int(mask.sum())
        if size == 0:
            continue
        pos_mask = mask & is_seed
        neg_mask = mask & ~is_seed
        c_pos = int(pos_mask.sum())
        c_neg = size - c_pos
        pos_frac = c_pos / size
        smoothed_p = (c_pos + 1.0) / (size + 2.0)
        cluster_lo = math.log(smoothed_p / (1.0 - smoothed_p)) - base_lo
        if c_pos > 0 and c_neg > 0:
            mu_p = x[pos_mask].mean(axis=0)
            mu_n = x[neg_mask].mean(axis=0)
            dp2 = np.sum((x[mask] - mu_p) ** 2, axis=1)
            dn2 = np.sum((x[mask] - mu_n) ** 2, axis=1)
            var = max(float(np.var(x[mask])), np.finfo(np.float64).eps)
            local_lo = 0.5 * (dn2 - dp2) / (var * x.shape[1])
            scores[mask] = cluster_lo + local_lo
        else:
            scores[mask] = cluster_lo
        if pos_frac >= k_cov:
            keep[mask] = True
    return keep, scores


def build_candidates(
    genome: dict[str, np.ndarray],
    seed_sites: set[tuple[str, int, int, str, str]],
    ss_radius: int,
    k: int,
    k_cov: float,
    workers: int,
) -> list[CandidateSite]:
    role_motifs = sorted({(role, motif) for _, _, _, role, motif in seed_sites})
    if not role_motifs:
        return []
    unique_motifs = sorted({motif for _, motif in role_motifs})

    win_by_ss: dict[tuple[str, int], list[Span]] = defaultdict(list)
    for seqid, strand, tx_start, _, _ in seed_sites:
        seq_len = len(genome[seqid])
        win_by_ss[seqid, strand].append(
            (max(1, tx_start - ss_radius), min(seq_len, tx_start + ss_radius))
        )
    merged_by_ss = {key: merge(v) for key, v in win_by_ss.items()}

    def extract_seq(
        seqid: str,
    ) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
        codes = genome[seqid]
        seq_len = len(codes)
        bank = CwtFeatureBank(codes, radius=ss_radius)
        out: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        for strand in (0, 1):
            spans = merged_by_ss.get((seqid, strand), [])
            if not spans:
                continue
            tx = codes if strand == 0 else revcomp(codes)
            s_arr = np.array([a for a, _ in spans], dtype=np.int64)
            e_arr = np.array([b for _, b in spans], dtype=np.int64)
            for motif in unique_motifs:
                b0 = int(LUT[ord(motif[0])])
                b1 = int(LUT[ord(motif[1])])
                tx_pos = _scan_motif_in_spans(tx, s_arr, e_arr, b0, b1)
                if not len(tx_pos):
                    continue
                g_pos = tx_pos - 1 if strand == 0 else (seq_len - tx_pos)
                st_arr = np.full(len(tx_pos), strand, dtype=np.int8)
                feats = bank.gather(g_pos, st_arr, width=len(motif))
                out[strand, motif] = (tx_pos, feats)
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
                entry = seq_map.get((strand, motif))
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
        all_feats = np.concatenate(feat_chunks)
        all_seed = np.concatenate(seed_chunks)
        keep, scores = _cluster_and_score(all_feats, all_seed, k, k_cov)
        result: list[CandidateSite] = []
        offset = 0
        for seqid, strand, tx_pos in meta:
            size = len(tx_pos)
            k_sub = keep[offset : offset + size]
            s_sub = scores[offset : offset + size]
            sd_sub = all_seed[offset : offset + size]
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

    dedup: dict[tuple[str, int, int, str], CandidateSite] = {}
    for sites in grouped:
        for site in sites:
            key = (site.seqid, site.strand, site.tx_start, site.role)
            prev = dedup.get(key)
            if (
                prev is None
                or (site.is_seed and not prev.is_seed)
                or (site.is_seed == prev.is_seed and site.score > prev.score)
            ):
                dedup[key] = site
    return sorted(
        dedup.values(),
        key=lambda s: (s.seqid, s.strand, s.tx_start, s.role),
    )


def stop_positions_by_mod(
    genome: dict[str, np.ndarray],
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    result: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for seqid, codes in genome.items():
        for strand in (0, 1):
            tx = codes if strand == 0 else revcomp(codes)
            if len(tx) < 3:
                empty = np.empty(0, dtype=np.int64)
                result[seqid, strand] = (empty, empty, empty)
                continue
            mask = np.zeros(len(tx) - 2, dtype=bool)
            for c0, c1, c2 in STOP_CODONS:
                mask |= (tx[:-2] == c0) & (tx[1:-1] == c1) & (tx[2:] == c2)
            pos = np.flatnonzero(mask).astype(np.int64) + 1
            result[seqid, strand] = (
                pos[pos % 3 == 0],
                pos[pos % 3 == 1],
                pos[pos % 3 == 2],
            )
    return result
