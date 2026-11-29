from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numba import njit

from sc.cwt_features import COMPLEMENT
from sc.gff3 import Transcript

N_BASES = 5
MARKOV_ORDER = 6
MARKOV_CONTEXTS = 5**MARKOV_ORDER
SPLICE_ROLES = ("donor", "acceptor")
DONOR_CONTEXT = 3
DONOR_SPAN = 4
ACCEPTOR_SPAN = 20
CODON_SPAN = 3
MIN_INTRON = DONOR_SPAN + ACCEPTOR_SPAN

FLANK = 0
START_CHAIN = (1, 2, 3)
STOP_CHAIN = (4, 5, 6)
INITIAL = (7, 8, 9)
EXON = (10, 11, 12)
TERMINAL = (13, 14, 15)
SINGLE = (16, 17, 18)
DONOR_CHAIN = tuple(range(19, 40))
ACCEPTOR_CHAIN = tuple(range(40, 109))
INTRON = (109, 110, 111)
N_STATES = 112

_INTRONIC = np.zeros(N_STATES, bool)
_INTRONIC[list(INTRON)] = True
for _phase in range(3):
    _INTRONIC[list(DONOR_CHAIN[_phase * 7 + DONOR_CONTEXT : (_phase + 1) * 7])] = True
    _INTRONIC[list(ACCEPTOR_CHAIN[_phase * 23 : _phase * 23 + ACCEPTOR_SPAN])] = True

_DONOR_PHASE = np.full(N_STATES, -1, np.int32)
_ACCEPTOR_PHASE = np.full(N_STATES, -1, np.int32)
for _phase in range(3):
    _DONOR_PHASE[list(DONOR_CHAIN[_phase * 7 : (_phase + 1) * 7])] = _phase
    _ACCEPTOR_PHASE[list(ACCEPTOR_CHAIN[_phase * 23 : (_phase + 1) * 23])] = _phase

_ALLOWED = np.zeros((N_STATES, N_STATES), bool)
_ALLOWED[FLANK, FLANK] = True
_ALLOWED[FLANK, START_CHAIN[0]] = True
for _a, _b in pairwise(START_CHAIN):
    _ALLOWED[_a, _b] = True
_ALLOWED[START_CHAIN[-1], INITIAL[0]] = True
_ALLOWED[START_CHAIN[-1], SINGLE[0]] = True
for _phase in range(3):
    _next = (_phase + 1) % 3
    _ALLOWED[INITIAL[_phase], INITIAL[_next]] = True
    _ALLOWED[INITIAL[_phase], DONOR_CHAIN[_phase * 7]] = True
    _ALLOWED[EXON[_phase], EXON[_next]] = True
    _ALLOWED[EXON[_phase], DONOR_CHAIN[_phase * 7]] = True
    _ALLOWED[TERMINAL[_phase], TERMINAL[_next]] = True
    _ALLOWED[SINGLE[_phase], SINGLE[_next]] = True
    for _offset in range(6):
        _ALLOWED[
            DONOR_CHAIN[_phase * 7 + _offset], DONOR_CHAIN[_phase * 7 + _offset + 1]
        ] = True
    _ALLOWED[DONOR_CHAIN[_phase * 7 + 6], INTRON[_next]] = True
    _ALLOWED[INTRON[_phase], INTRON[_phase]] = True
    _ALLOWED[INTRON[_phase], ACCEPTOR_CHAIN[_phase * 23]] = True
    for _offset in range(22):
        _ALLOWED[
            ACCEPTOR_CHAIN[_phase * 23 + _offset],
            ACCEPTOR_CHAIN[_phase * 23 + _offset + 1],
        ] = True
    _ALLOWED[ACCEPTOR_CHAIN[_phase * 23 + 22], EXON[_phase]] = True
    _ALLOWED[ACCEPTOR_CHAIN[_phase * 23 + 22], TERMINAL[_phase]] = True
_ALLOWED[TERMINAL[2], STOP_CHAIN[0]] = True
_ALLOWED[SINGLE[2], STOP_CHAIN[0]] = True
for _a, _b in pairwise(STOP_CHAIN):
    _ALLOWED[_a, _b] = True
_ALLOWED[STOP_CHAIN[-1], FLANK] = True

_SIGNAL_STATES = np.zeros(N_STATES, bool)
_SIGNAL_STATES[list(START_CHAIN)] = True
_SIGNAL_STATES[list(STOP_CHAIN)] = True
_SIGNAL_STATES[list(DONOR_CHAIN)] = True
_SIGNAL_STATES[list(ACCEPTOR_CHAIN)] = True

CODON_TABLE = {
    "TTT": "F",
    "TTC": "F",
    "TTA": "L",
    "TTG": "L",
    "CTT": "L",
    "CTC": "L",
    "CTA": "L",
    "CTG": "L",
    "ATT": "I",
    "ATC": "I",
    "ATA": "I",
    "ATG": "M",
    "GTT": "V",
    "GTC": "V",
    "GTA": "V",
    "GTG": "V",
    "TCT": "S",
    "TCC": "S",
    "TCA": "S",
    "TCG": "S",
    "CCT": "P",
    "CCC": "P",
    "CCA": "P",
    "CCG": "P",
    "ACT": "T",
    "ACC": "T",
    "ACA": "T",
    "ACG": "T",
    "GCT": "A",
    "GCC": "A",
    "GCA": "A",
    "GCG": "A",
    "TAT": "Y",
    "TAC": "Y",
    "TAA": "*",
    "TAG": "*",
    "CAT": "H",
    "CAC": "H",
    "CAA": "Q",
    "CAG": "Q",
    "AAT": "N",
    "AAC": "N",
    "AAA": "K",
    "AAG": "K",
    "GAT": "D",
    "GAC": "D",
    "GAA": "E",
    "GAG": "E",
    "TGT": "C",
    "TGC": "C",
    "TGA": "*",
    "TGG": "W",
    "CGT": "R",
    "CGC": "R",
    "CGA": "R",
    "CGG": "R",
    "AGT": "S",
    "AGC": "S",
    "AGA": "R",
    "AGG": "R",
    "GGT": "G",
    "GGC": "G",
    "GGA": "G",
    "GGG": "G",
}
CODON_INDEX = np.full(N_BASES**3, -1, np.int8)
for _codon, _amino in CODON_TABLE.items():
    _code = 0
    for _base in _codon:
        _code = _code * N_BASES + "ACGT".index(_base)
    CODON_INDEX[_code] = ord(_amino)
METHIONINE = ord("M")
STOP = ord("*")


@dataclass(slots=True)
class Parameters:
    transitions: np.ndarray
    markov: np.ndarray
    signals: np.ndarray


def views(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return codes, COMPLEMENT[codes[::-1]]


def coding_span(span: tuple[int, int], strand: str, length: int) -> tuple[int, int]:
    start, end = span[0] - 1, span[1] - 1
    return (start, end) if strand == "+" else (length - 1 - end, length - 1 - start)


def intron_spans(blocks: list[tuple[int, int]]):
    for (_, left), (right, _) in pairwise(blocks):
        if right - left > 1:
            yield left + 1, right - 1


def splice_sites(transcripts: list[Transcript], length: int) -> dict:
    sites = {(o, r): set() for o in (0, 1) for r in SPLICE_ROLES}
    for transcript in transcripts:
        if not transcript.spans["exon"]:
            continue
        orientation = 0 if transcript.strand == "+" else 1
        blocks = sorted(
            coding_span(span, transcript.strand, length)
            for span in transcript.spans["exon"]
        )
        for a, b in intron_spans(blocks):
            sites[orientation, "donor"].add(a)
            sites[orientation, "acceptor"].add(b)
    return sites


def fit(transcripts_by_seqid, records) -> Parameters:
    transition_counts = np.zeros((N_STATES, N_STATES), np.int64)
    markov_counts = np.zeros((N_STATES, MARKOV_CONTEXTS, N_BASES), np.int64)
    signal_counts = np.zeros((N_STATES, N_BASES), np.int64)
    for seqid, codes in records.items():
        length = len(codes)
        transcripts = transcripts_by_seqid.get(seqid, [])
        for view in views(codes):
            labels = _labels(transcripts, length)
            _count(transition_counts, markov_counts, signal_counts, labels, view)
    return Parameters(
        _log_rows(transition_counts), _smooth(markov_counts), _smooth(signal_counts)
    )


def _smooth(counts: np.ndarray) -> np.ndarray:
    totals = counts[..., : N_BASES - 1].sum(axis=-1, keepdims=True)
    probabilities = (counts[..., : N_BASES - 1] + 1) / (totals + N_BASES - 1)
    emissions = np.concatenate(
        (probabilities, np.full((*counts.shape[:-1], 1), 1.0 / N_BASES)), axis=-1
    )
    with np.errstate(divide="ignore"):
        return np.log(emissions)


def _labels(transcripts, length: int) -> np.ndarray:
    exon = np.zeros(length, bool)
    intron = np.zeros(length, bool)
    coded = []
    for transcript in transcripts:
        if not transcript.spans["exon"]:
            continue
        blocks = sorted(
            coding_span(span, transcript.strand, length)
            for span in transcript.spans["exon"]
        )
        coded.append(blocks)
        for a, b in blocks:
            exon[a : b + 1] = True
        for a, b in intron_spans(blocks):
            intron[a : b + 1] = True
    labels = np.where(exon, EXON[0], np.where(intron, INTRON[0], FLANK)).astype(
        np.uint8
    )
    for blocks in coded:
        _paint_composition(labels, blocks)
    for blocks in coded:
        _paint_codons(labels, blocks)
    for blocks in coded:
        _paint_splice(labels, blocks)
    return labels


def _phases(blocks: list[tuple[int, int]]) -> list[int]:
    phases = []
    phase = 0
    for a, b in blocks:
        phases.append(phase)
        phase = (phase + b - a + 1) % 3
    return phases


def _paint_composition(labels: np.ndarray, blocks: list[tuple[int, int]]) -> None:
    single = len(blocks) == 1
    phase = 0
    for index, (a, b) in enumerate(blocks):
        if single:
            states = SINGLE
        elif index == 0:
            states = INITIAL
        elif index == len(blocks) - 1:
            states = TERMINAL
        else:
            states = EXON
        for offset in range(b - a + 1):
            labels[a + offset] = states[(phase + offset) % 3]
        phase = (phase + b - a + 1) % 3


def _paint_codons(labels: np.ndarray, blocks: list[tuple[int, int]]) -> None:
    first, last = blocks[0], blocks[-1]
    for state, position in zip(
        START_CHAIN, range(first[0], min(first[0] + CODON_SPAN, first[1] + 1))
    ):
        labels[position] = state
    for state, position in zip(
        STOP_CHAIN, range(max(last[1] + 1 - CODON_SPAN, last[0]), last[1] + 1)
    ):
        labels[position] = state


def _paint_splice(labels: np.ndarray, blocks: list[tuple[int, int]]) -> None:
    phases = _phases(blocks)
    introns = list(intron_spans(blocks))
    for index, (a, b) in enumerate(introns):
        phase = phases[index + 1]
        for position in range(a, b + 1):
            labels[position] = INTRON[phase]
    for index, (a, b) in enumerate(introns):
        if b - a + 1 >= MIN_INTRON:
            phase = (phases[index] + blocks[index][1] - blocks[index][0]) % 3
            _paint_donor(labels, blocks[index][0], a, b, phase)
    for index, (a, b) in enumerate(introns):
        if b - a + 1 >= MIN_INTRON:
            _paint_acceptor(labels, blocks[index + 1][1], a, b, phases[index + 1])


def _paint_donor(
    labels: np.ndarray, block_start: int, a: int, b: int, phase: int
) -> None:
    states = DONOR_CHAIN[phase * 7 : (phase + 1) * 7]
    for offset, state in enumerate(states):
        position = a - DONOR_CONTEXT + offset
        if block_start <= position <= b:
            labels[position] = state


def _paint_acceptor(
    labels: np.ndarray, block_end: int, a: int, b: int, phase: int
) -> None:
    states = ACCEPTOR_CHAIN[phase * 23 : (phase + 1) * 23]
    for offset, state in enumerate(states):
        position = b - ACCEPTOR_SPAN + 1 + offset
        if a <= position <= block_end:
            labels[position] = state


@njit
def _count(transition_counts, markov_counts, signal_counts, labels, codes):
    transition_counts[FLANK, labels[0]] += 1
    markov_counts[labels[0], _context(codes, 0), codes[0]] += 1
    signal_counts[labels[0], codes[0]] += 1
    for i in range(labels.shape[0] - 1):
        transition_counts[labels[i], labels[i + 1]] += 1
        markov_counts[labels[i + 1], _context(codes, i + 1), codes[i + 1]] += 1
        signal_counts[labels[i + 1], codes[i + 1]] += 1


@njit
def _context(codes, i):
    ctx = 0
    for j in range(MARKOV_ORDER):
        position = i - 1 - j
        code = codes[position] if position >= 0 else N_BASES - 1
        ctx = ctx * N_BASES + code
    return ctx


def _log_rows(counts: np.ndarray) -> np.ndarray:
    counts = np.where(_ALLOWED, counts, 0)
    totals = counts.sum(axis=1, keepdims=True)
    uniform = np.where(_ALLOWED, 1.0 / _ALLOWED.sum(axis=1, keepdims=True), 0.0)
    filled = np.divide(counts, totals, out=uniform, where=totals > 0, casting="unsafe")
    with np.errstate(divide="ignore"):
        return np.log(filled)


def chain_states(spans: list[tuple[int, int]]) -> np.ndarray:
    base = spans[0][0]
    states = np.full(spans[-1][1] - base + 1, FLANK, np.uint8)
    phases = _phases(spans)
    for index, (a, b) in enumerate(spans):
        if len(spans) == 1:
            composition = SINGLE
        elif index == 0:
            composition = INITIAL
        elif index == len(spans) - 1:
            composition = TERMINAL
        else:
            composition = EXON
        offsets = np.arange(b - a + 1)
        states[a - base : b - base + 1] = np.asarray(composition)[
            (phases[index] + offsets) % 3
        ]
    for index in range(len(spans) - 1):
        states[spans[index][1] + 1 - base : spans[index + 1][0] - base] = INTRON[
            phases[index + 1]
        ]
    first, last = spans[0], spans[-1]
    for state, position in zip(
        START_CHAIN, range(first[0], min(first[0] + CODON_SPAN, first[1] + 1))
    ):
        states[position - base] = state
    for state, position in zip(
        STOP_CHAIN, range(max(last[1] + 1 - CODON_SPAN, last[0]), last[1] + 1)
    ):
        states[position - base] = state
    introns = list(intron_spans(spans))
    for index, (a, b) in enumerate(introns):
        if b - a + 1 >= MIN_INTRON:
            phase = (phases[index] + spans[index][1] - spans[index][0]) % 3
            for offset, state in enumerate(DONOR_CHAIN[phase * 7 : (phase + 1) * 7]):
                position = a - DONOR_CONTEXT + offset
                if spans[index][0] <= position <= b:
                    states[position - base] = state
    for index, (a, b) in enumerate(introns):
        if b - a + 1 >= MIN_INTRON:
            phase = phases[index + 1]
            for offset, state in enumerate(
                ACCEPTOR_CHAIN[phase * 23 : (phase + 1) * 23]
            ):
                position = b - ACCEPTOR_SPAN + 1 + offset
                if a <= position <= spans[index + 1][1]:
                    states[position - base] = state
    return states


def _contexts(codes: np.ndarray, positions: np.ndarray) -> np.ndarray:
    context = np.zeros(positions.size, np.int64)
    for offset in range(MARKOV_ORDER):
        previous = positions - 1 - offset
        code = np.where(previous >= 0, codes[np.maximum(previous, 0)], N_BASES - 1)
        context = context * N_BASES + code
    return context


def chain_score(parameters, codes, spans, lengths) -> float:
    states = chain_states(spans)
    base = spans[0][0]
    positions = np.arange(base, base + states.size)
    previous = np.empty_like(states)
    previous[0] = FLANK
    previous[1:] = states[:-1]
    context = _contexts(codes, positions)
    emissions = np.where(
        _SIGNAL_STATES[states],
        parameters.signals[states, codes[positions]],
        parameters.markov[states, context, codes[positions]],
    )
    total = parameters.transitions[previous, states].sum() + emissions.sum()
    total += parameters.transitions[states[-1], FLANK]
    exon_logp, intron_logp = lengths
    for a, b in spans:
        total += exon_logp[min(b - a + 1, exon_logp.size - 1)]
    for (_, left), (right, _) in pairwise(spans):
        length = right - left - 1
        if length >= 1:
            total += intron_logp[min(length, intron_logp.size - 1)]
    return float(total)


def length_model(transcripts):
    exon_counts = np.zeros(1, np.int64)
    intron_counts = np.zeros(1, np.int64)
    for transcript in transcripts:
        spans = transcript.spans.get("CDS") or transcript.spans["exon"]
        for a, b in spans:
            length = b - a + 1
            if length >= exon_counts.size:
                exon_counts = np.pad(exon_counts, (0, length + 1 - exon_counts.size))
            exon_counts[length] += 1
        for (_, left), (right, _) in pairwise(spans):
            length = right - left - 1
            if length < 1:
                continue
            if length >= intron_counts.size:
                intron_counts = np.pad(
                    intron_counts, (0, length + 1 - intron_counts.size)
                )
            intron_counts[length] += 1
    return _length_logp(exon_counts), _length_logp(intron_counts)


def _length_logp(counts: np.ndarray) -> np.ndarray:
    smoothed = counts.astype(np.float64) + 1.0
    return np.log(smoothed / smoothed.sum())


def valid_orf(codes: np.ndarray, spans: list[tuple[int, int]]) -> bool:
    coding = np.concatenate([codes[a : b + 1] for a, b in spans])
    if coding.size < 2 * CODON_SPAN or coding.size % CODON_SPAN:
        return False
    codons = coding[0::3] * N_BASES**2 + coding[1::3] * N_BASES + coding[2::3]
    protein = CODON_INDEX[codons]
    return (
        protein[0] == METHIONINE
        and protein[-1] == STOP
        and not np.any(protein[1:-1] == STOP)
    )
