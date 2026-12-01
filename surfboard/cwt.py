from __future__ import annotations

import math
from itertools import permutations

import numpy as np
from numba import njit
from scipy.fft import fft, ifft, next_fast_len

from surfboard.seq import LUT, open_text, read_fasta, revcomp

PERIODS = (2, 3)
W0 = 6.0
MORLET_LIMIT = 8.0
NODES = np.array(
    [
        0.09501250983763744,
        0.2816035507792589,
        0.4580167776572274,
        0.6178762444026438,
        0.7554044083550030,
        0.8656312023878318,
        0.9445750230732324,
        0.9894009349916499,
    ]
)
WEIGHTS = np.array(
    [
        0.1894506104550685,
        0.1826034150449236,
        0.1691565193950025,
        0.1495959888165767,
        0.1246289712555339,
        0.0951585116824928,
        0.0622535239386479,
        0.0271524594117541,
    ]
)
ROOTS = np.array([1.0, 1.0j, -1.0, -1.0j], np.complex128)
MAPPINGS = np.zeros((5, 6), np.complex128)
for _column, _permutation in enumerate(permutations((1, 2, 3))):
    MAPPINGS[0, _column] = ROOTS[0]
    MAPPINGS[1, _column] = ROOTS[_permutation[0]]
    MAPPINGS[2, _column] = ROOTS[_permutation[1]]
    MAPPINGS[3, _column] = ROOTS[_permutation[2]]


def morlet_integral(lower: float, upper: float, w0: float = W0) -> complex:
    lower, upper = max(lower, -MORLET_LIMIT), min(upper, MORLET_LIMIT)
    if lower >= upper:
        return 0.0
    squared = w0 * w0
    norm_squared = -math.expm1(-squared) + 2.0 * math.exp(-0.75 * squared) * math.expm1(
        -0.25 * squared
    )
    norm = 1.0 / math.sqrt(math.sqrt(math.pi) * norm_squared)
    correction = math.exp(-0.5 * squared)
    segments = math.ceil((upper - lower) * 2.0)
    step = (upper - lower) / segments
    integral = 0.0
    for segment in range(segments):
        middle = lower + (segment + 0.5) * step
        left = middle - NODES * step / 2.0
        right = middle + NODES * step / 2.0
        integral += (
            WEIGHTS
            * (step / 2.0)
            * (
                np.exp(-0.5 * left**2) * (np.exp(-1j * w0 * left) - correction)
                + np.exp(-0.5 * right**2) * (np.exp(-1j * w0 * right) - correction)
            )
        ).sum()
    return norm * integral


def build_kernel(
    period: float, w0: float = W0, radius: int | None = None
) -> np.ndarray:
    dilation = period * w0 / (2 * math.pi)
    natural = math.ceil(MORLET_LIMIT * dilation + 0.5)
    if radius is not None:
        natural = min(natural, radius)
    kernel = np.zeros(2 * natural + 1, np.complex128)
    for tap in range(len(kernel)):
        displacement = tap - natural
        kernel[tap] = math.sqrt(dilation) * morlet_integral(
            (displacement - 0.5) / dilation, (displacement + 0.5) / dilation, w0
        )
    return kernel


class CwtFeatureBank:
    def __init__(
        self,
        sequence: np.ndarray,
        periods: tuple[float, ...] = PERIODS,
        w0: float = W0,
        radius: int | None = None,
        chunk: int = 100_000,
    ):
        self.codes = sequence
        self.length = len(sequence)
        self.reverse_codes = revcomp(sequence)
        self.chunk = chunk
        kernels = [
            (len(kernel) // 2, kernel)
            for period in periods
            for kernel in [build_kernel(period, w0, radius)]
        ]
        self.max_radius = max(radius for radius, _ in kernels)
        self.channels = 12 * len(kernels)
        self.n_fft = next_fast_len(chunk + 4 * self.max_radius)
        self.kernel_ffts = [
            (radius, np.asarray(fft(kernel, n=self.n_fft), np.complex128))
            for radius, kernel in kernels
        ]

    def _gather_groups(
        self, codes: np.ndarray, groups: list[np.ndarray]
    ) -> list[np.ndarray]:
        sizes = [len(group) for group in groups]
        all_positions = np.concatenate(groups) if groups else np.empty(0, np.int64)
        features = np.empty((len(all_positions), self.channels), np.float32)
        if not len(all_positions):
            return [features[:0] for _ in groups]
        order = np.argsort(all_positions, kind="stable")
        sorted_positions = all_positions[order]
        length, chunk, max_radius, n_fft = (
            self.length,
            self.chunk,
            self.max_radius,
            self.n_fft,
        )
        first = (int(sorted_positions[0]) // chunk) * chunk
        last = (int(sorted_positions[-1]) // chunk) * chunk
        for start in range(first, last + 1, chunk):
            end = start + chunk
            lo = np.searchsorted(sorted_positions, start, side="left")
            hi = np.searchsorted(sorted_positions, end, side="left")
            if lo == hi:
                continue
            chunk_positions, rows = sorted_positions[lo:hi], order[lo:hi]
            seg_start = start - max_radius
            segment = np.full(end - start + 2 * max_radius, 4, np.uint8)
            valid_start, valid_end = max(seg_start, 0), min(end + max_radius, length)
            if valid_start < valid_end:
                segment[valid_start - seg_start : valid_end - seg_start] = codes[
                    valid_start:valid_end
                ]
            signal_fft = np.asarray(
                fft(MAPPINGS[segment], n=n_fft, axis=0, workers=-1), np.complex128
            )
            for kernel_index, (radius, kernel_fft) in enumerate(self.kernel_ffts):
                conv = np.asarray(
                    ifft(signal_fft * kernel_fft[:, None], axis=0, workers=-1),
                    np.complex128,
                )
                responses = conv[(chunk_positions - seg_start) + radius]
                features[rows, kernel_index * 12 : (kernel_index + 1) * 12] = np.hstack(
                    (responses.real, responses.imag)
                ).astype(np.float32)
        result = []
        offset = 0
        for size in sizes:
            result.append(features[offset : offset + size])
            offset += size
        return result

    def gather(
        self, positions: np.ndarray, strands: np.ndarray, width: int = 1
    ) -> np.ndarray:
        positions = np.asarray(positions, np.int64)
        strands = np.asarray(strands)
        if width > 1:
            step = np.where(strands == 0, 1, -1)
            return np.hstack(
                [
                    self.gather(positions + offset * step, strands)
                    for offset in range(width)
                ]
            )
        if width > 1:
            step = np.where(strands == 0, 1, -1)
            return np.hstack(
                [
                    self.gather(positions + offset * step, strands)
                    for offset in range(width)
                ]
            )
        features = np.zeros((len(positions), self.channels), np.float32)
        overlaps = (positions >= -self.max_radius) & (
            positions < self.length + self.max_radius
        )
        for value, codes in ((0, self.codes), (1, self.reverse_codes)):
            mask = (strands == value) & overlaps
            if mask.any():
                oriented = positions[mask]
                if value == 1:
                    oriented = self.length - 1 - oriented
                features[mask] = self._gather_groups(codes, [oriented])[0]
        return features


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
    return bank.gather(positions, strands, width=width)


__all__ = [
    "LUT",
    "MORLET_LIMIT",
    "PERIODS",
    "W0",
    "CwtFeatureBank",
    "_motif_mask",
    "build_kernel",
    "cwt_features",
    "morlet_integral",
    "open_text",
    "read_fasta",
]
