from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from sc.gff3 import Transcript
from sc.student import MIN_INTRON, chain_score, coding_span, valid_orf

_SHARED = {}


def polish_all(seqid, codes, transcripts, parameters, critic, lengths):
    global _SHARED
    minimum = min((t.score for t in transcripts), default=0.0)
    limit = max(
        (len(t.spans["exon"]) for t in transcripts if t.score > minimum), default=0
    )
    transcripts = [t for t in transcripts if len(t.spans["exon"]) <= limit]
    _SHARED = {
        "seqid": seqid,
        "codes": codes,
        "parameters": parameters,
        "critic": critic,
        "lengths": lengths,
    }
    workers = os.cpu_count() or 1
    size = max(1, len(transcripts) // workers)
    blocks = [transcripts[i : i + size] for i in range(0, len(transcripts), size)]
    if len(blocks) <= 1:
        return _block(transcripts)
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        results = pool.map(_block, blocks)
    return [transcript for block in results for transcript in block]


def _block(transcripts):
    shared = _SHARED
    return [
        transcript for seed in transcripts for transcript in _polish(seed, **shared)
    ]


def _polish(seed, seqid, codes, parameters, critic, lengths):
    length = len(codes)
    orientation = 0 if seed.strand == "+" else 1
    chain = tuple(
        sorted(coding_span(span, seed.strand, length) for span in seed.spans["exon"])
    )
    base = chain_score(parameters, codes, chain, lengths)
    results = _variants(chain, codes, parameters, lengths, critic, orientation)
    chosen = [chain]
    if results and results[0][0] > base:
        chosen.append(results[0][1])
    return [
        _transcript(seqid, orientation, length, spans, seed.gid) for spans in chosen
    ]


def _variants(chain, codes, parameters, lengths, critic, orientation):
    results = []
    for index in range(len(chain) - 1):
        left, right = chain[index][1], chain[index + 1][0]
        donors = _candidates(critic, orientation, "donor", chain[index][0] + 1, right)
        acceptors = _candidates(
            critic, orientation, "acceptor", left + 2, chain[index + 1][1] + 1
        )
        for donor in donors:
            if donor == left + 1 or right - donor < MIN_INTRON:
                continue
            modified = list(chain)
            modified[index] = (chain[index][0], int(donor) - 1)
            _add(results, modified, codes, parameters, lengths)
        for acceptor in acceptors:
            if acceptor == right - 1 or acceptor - left < MIN_INTRON:
                continue
            modified = list(chain)
            modified[index + 1] = (int(acceptor) + 1, chain[index + 1][1])
            _add(results, modified, codes, parameters, lengths)
    for index in range(1, len(chain) - 1):
        modified = chain[:index] + chain[index + 1 :]
        if modified[index][0] - modified[index - 1][1] - 1 < MIN_INTRON:
            continue
        _add(results, list(modified), codes, parameters, lengths)
    for index in range(len(chain) - 1):
        modified = list(chain)
        modified[index] = (chain[index][0], chain[index + 1][1])
        del modified[index + 1]
        _add(results, modified, codes, parameters, lengths)
    results.sort(reverse=True)
    return results


def _add(results, spans, codes, parameters, lengths):
    if valid_orf(codes, spans):
        results.append((chain_score(parameters, codes, spans, lengths), tuple(spans)))


def _candidates(critic, orientation, role, lo, hi):
    evidence = critic.evidence[orientation, role]
    positions = np.flatnonzero(evidence.candidate[lo:hi]) + lo
    if positions.size <= 1:
        return positions
    scores = evidence.score[positions]
    keep = max(1, int(np.sqrt(positions.size)))
    return positions[np.argsort(-scores)[:keep]]


def _transcript(seqid, orientation, length, chain, gid):
    if orientation == 0:
        spans = [(a + 1, b + 1) for a, b in chain]
        strand = "+"
    else:
        spans = [(length - b, length - a) for a, b in chain]
        strand = "-"
    spans.sort()
    return Transcript("", gid, seqid, strand, {"exon": spans, "CDS": spans})
