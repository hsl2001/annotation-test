from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from surfboard.gff3 import Span, Transcript, merge
from surfboard.seq import STOP_TRIPLETS, to_genomic_interval, to_tx_interval
from surfboard.sites import CandidateSite


def _valid_orf(tx_spans: list[Span], tx: np.ndarray) -> bool:
    spliced = np.concatenate([tx[a - 1 : b] for a, b in tx_spans])
    n = len(spliced)
    if n < 6 or n % 3 != 0:
        return False
    return not any(
        (int(spliced[p]), int(spliced[p + 1]), int(spliced[p + 2])) in STOP_TRIPLETS
        for p in range(0, n - 3, 3)
    )


def correct_transcripts(
    transcripts: list[Transcript],
    candidates: list[CandidateSite],
    valid_pairs: set[tuple[str, str]],
    intron_lens: list[int],
    tx_seqs: dict[tuple[str, int], np.ndarray],
    workers: int,
) -> list[Transcript]:
    min_intron = min(intron_lens, default=4)
    donors_by_ss: dict[tuple[str, int], list[CandidateSite]] = defaultdict(list)
    accs_by_ss: dict[tuple[str, int], list[CandidateSite]] = defaultdict(list)
    seed_score: dict[tuple[str, int, int, str], float] = {}

    for site in candidates:
        (donors_by_ss if site.role == "donor" else accs_by_ss)[
            site.seqid, site.strand
        ].append(site)
        if site.is_seed:
            seed_score[site.seqid, site.strand, site.tx_start, site.role] = site.score

    d_pos_by_ss = {
        k: np.array([s.tx_start for s in v], dtype=np.int64)
        for k, v in donors_by_ss.items()
    }
    a_pos_by_ss = {
        k: np.array([s.tx_start for s in v], dtype=np.int64)
        for k, v in accs_by_ss.items()
    }

    def correct_one(tr: Transcript) -> Transcript | None:
        cds = tr.spans.get("CDS")
        if not cds or len(cds) < 2 or tr.strand not in {"+", "-"}:
            return tr
        strand = 0 if tr.strand == "+" else 1
        key = (tr.seqid, strand)
        tx = tx_seqs[key]
        seq_len = len(tx)
        spans = sorted(to_tx_interval(a, b - a + 1, strand, seq_len) for a, b in cds)

        d_list = donors_by_ss.get(key, [])
        a_list = accs_by_ss.get(key, [])
        d_arr = d_pos_by_ss.get(key)
        a_arr = a_pos_by_ss.get(key)
        modified = False
        intron_scores: list[float] = []

        for idx in range(len(spans) - 1):
            a1, b1 = spans[idx]
            a2, b2 = spans[idx + 1]
            d_sc = seed_score.get((tr.seqid, strand, b1 + 1, "donor"), 0.0)
            a_sc = seed_score.get((tr.seqid, strand, a2 - 2, "acceptor"), 0.0)
            best_sc = d_sc + a_sc
            if (d_sc <= 0.0 or a_sc <= 0.0) and d_arr is not None and a_arr is not None:
                d0 = int(np.searchsorted(d_arr, a1 + 1, side="left"))
                d1 = int(np.searchsorted(d_arr, b2 - 2, side="right"))
                a0 = int(np.searchsorted(a_arr, a1 + 2, side="left"))
                a1_i = int(np.searchsorted(a_arr, b2 - 2, side="right"))
                best_pair: tuple[int, int] | None = None
                for d in d_list[d0:d1]:
                    if d.score <= 0.0:
                        continue
                    nb1 = d.tx_start - 1
                    for a in a_list[a0:a1_i]:
                        if a.score <= 0.0:
                            continue
                        na2 = a.tx_start + 2
                        ilen = na2 - nb1 - 1
                        if (
                            ilen < min_intron
                            or (d.motif, a.motif) not in valid_pairs
                            or ((nb1 - b1) - (na2 - a2)) % 3 != 0
                        ):
                            continue
                        sc = d.score + a.score
                        if sc <= best_sc:
                            continue
                        trial = list(spans)
                        trial[idx] = (a1, nb1)
                        trial[idx + 1] = (na2, b2)
                        if _valid_orf(trial, tx):
                            best_sc = sc
                            best_pair = (nb1, na2)
                if best_pair is not None:
                    spans[idx] = (a1, best_pair[0])
                    spans[idx + 1] = (best_pair[1], b2)
                    modified = True
            intron_scores.append(best_sc)

        if sum(intron_scores) <= 0.0:
            return None
        if not modified:
            return tr

        cds_g = sorted(to_genomic_interval(a, b, strand, seq_len) for a, b in spans)
        u5 = list(tr.spans.get("five_prime_UTR", []))
        u3 = list(tr.spans.get("three_prime_UTR", []))
        new_spans: dict[str, list[Span]] = {
            "CDS": cds_g,
            "exon": merge(cds_g + u5 + u3),
        }
        if u5:
            new_spans["five_prime_UTR"] = u5
        if u3:
            new_spans["three_prime_UTR"] = u3
        return Transcript(tr.seqid, tr.strand, tr.gid, tr.tid, new_spans)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        kept = [tr for tr in pool.map(correct_one, transcripts) if tr is not None]
    return kept or transcripts
