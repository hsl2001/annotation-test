from __future__ import annotations

import numpy as np
from numba import njit

from surfboard.cwt import (
    MAPPINGS,
    MORLET_LIMIT,
    NODES,
    PERIODS,
    ROOTS,
    W0,
    WEIGHTS,
    CwtFeatureBank,
    build_kernel,
    morlet_integral,
)
from surfboard.seq import COMPLEMENT, LUT, open_text, read_fasta


@njit
def _motif_mask(sequence: np.ndarray, motifs: np.ndarray, lengths: np.ndarray):
    n = sequence.shape[0]
    mask = np.zeros(n, dtype=np.bool_)
    for row in range(motifs.shape[0]):
        k = lengths[row]
        for start in range(n - k + 1):
            hit = True
            for offset in range(k):
                if sequence[start + offset] != motifs[row, offset]:
                    hit = False
                    break
            if hit:
                mask[start] = True
    return mask


def cwt_features(
    bank: CwtFeatureBank,
    positions: np.ndarray,
    strands: np.ndarray,
    width: int = 1,
) -> np.ndarray:
    positions = np.asarray(positions, np.int64)
    strands = np.asarray(strands)
    if width > 1:
        step = np.where(strands == 0, 1, -1)
        return np.hstack(
            [bank.gather(positions + offset * step, strands) for offset in range(width)]
        )
    return bank.gather(positions, strands)


__all__ = [
    "COMPLEMENT",
    "LUT",
    "MAPPINGS",
    "MORLET_LIMIT",
    "NODES",
    "PERIODS",
    "ROOTS",
    "W0",
    "WEIGHTS",
    "CwtFeatureBank",
    "_motif_mask",
    "build_kernel",
    "cwt_features",
    "morlet_integral",
    "open_text",
    "read_fasta",
]
