"""From reads to window features (Sections 2.3-2.4 of the paper)."""

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from .pat import ChromReads
from .reference import ChromCpGs

WINDOW_SIZE = 50
FEATURE_NAMES = ["methylation_fraction", "entropy", "local_cpg_corr", "num_cpg"]

_C, _T, _DOT = ord("C"), ord("T"), ord(".")
_MAX_COVERAGE = 255


# --------------------------------------------------------------------------- #
# Per-CpG counts
# --------------------------------------------------------------------------- #
def cpg_counts(reads: ChromReads, cpgs: ChromCpGs, chunk_size=2_000_000):
    """Methylated ('C') and covered ('C' or 'T') read counts of every CpG."""
    n_cpg = len(cpgs.positions)
    meth = np.zeros(n_cpg, dtype=np.int64)
    cov = np.zeros(n_cpg, dtype=np.int64)
    n_rows = len(reads.patterns)

    for lo in range(0, n_rows, chunk_size):
        hi = min(lo + chunk_size, n_rows)
        patterns = reads.patterns[lo:hi]
        lengths = np.fromiter(map(len, patterns), dtype=np.int64, count=hi - lo)
        chars = np.frombuffer("".join(patterns).encode("ascii"), dtype=np.uint8)

        unknown = (chars != _C) & (chars != _T) & (chars != _DOT)
        if unknown.any():
            raise ValueError(f"{reads.chrom}: unexpected character "
                             f"'{chr(chars[unknown][0])}' in a methylation pattern")

        row = np.repeat(np.arange(hi - lo), lengths)
        offset = np.arange(len(chars)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        cpg = reads.starts[lo:hi][row] + offset - cpgs.first_index
        if len(cpg) and (cpg.min() < 0 or cpg.max() >= n_cpg):
            raise ValueError(f"{reads.chrom}: CpG indices do not match the hg19 CpG "
                             "reference of wgbstools")
        weight = reads.counts[lo:hi][row]

        called = chars != _DOT
        cov += np.bincount(cpg[called], weights=weight[called],
                           minlength=n_cpg).astype(np.int64)
        methylated = chars == _C
        meth += np.bincount(cpg[methylated], weights=weight[methylated],
                            minlength=n_cpg).astype(np.int64)
    return meth, cov


def limit_coverage(meth, cov):
    """Scale CpGs with coverage above 255 to coverage 255.

    This is the 8-bit limit of wgbstools beta files (``trim_to_uint8``), which the
    published segmentation used: methylated = trunc(methylated / coverage * 255).
    """
    meth, cov = meth.copy(), cov.copy()
    high = cov > _MAX_COVERAGE
    meth[high] = (meth[high] / cov[high] * _MAX_COVERAGE).astype(np.int64)
    cov[high] = _MAX_COVERAGE
    return meth, cov


# --------------------------------------------------------------------------- #
# Windows
# --------------------------------------------------------------------------- #
@dataclass
class Windows:
    chrom: str
    start: np.ndarray        # 0-based start
    end: np.ndarray          # inclusive end (start + 49)
    methylated: np.ndarray
    coverage: np.ndarray
    cpg_first: np.ndarray    # index of the first covered CpG in the window
    cpg_last: np.ndarray     # index of the last covered CpG in the window

    def __len__(self):
        return len(self.start)

    def subset(self, keep):
        return Windows(self.chrom, self.start[keep], self.end[keep],
                       self.methylated[keep], self.coverage[keep],
                       self.cpg_first[keep], self.cpg_last[keep])


def make_windows(meth, cov, cpgs: ChromCpGs, grid_start: int) -> Windows:
    """Group covered CpGs into 50-bp windows; keep windows with >= 2 covered CpGs.

    A CpG belongs to the window that contains its 0-based start.
    """
    covered = np.flatnonzero(cov > 0)
    window_no = (cpgs.positions[covered] - 1 - grid_start) // WINDOW_SIZE + 1
    inside = window_no > 0
    covered, window_no = covered[inside], window_no[inside]

    first = np.flatnonzero(np.r_[True, window_no[1:] != window_no[:-1]])
    last = np.r_[first[1:], len(window_no)] - 1
    start = grid_start + (window_no[first] - 1) * WINDOW_SIZE
    if len(first):
        methylated = np.add.reduceat(meth[covered], first)
        coverage = np.add.reduceat(cov[covered], first)
    else:
        methylated = coverage = first
    windows = Windows(cpgs.chrom, start, start + WINDOW_SIZE - 1, methylated, coverage,
                      covered[first] + cpgs.first_index, covered[last] + cpgs.first_index)
    return windows.subset(windows.cpg_first != windows.cpg_last)


# --------------------------------------------------------------------------- #
# Read-level features
# --------------------------------------------------------------------------- #
def _entropy(pattern_counts: dict) -> float:
    """Shannon entropy (bits) of the distribution of distinct patterns."""
    counts = list(pattern_counts.values())
    p = np.array(counts) / sum(counts)
    return -np.sum(p * np.log2(p))


def read_features(reads: ChromReads, windows: Windows):
    """Read-pattern entropy and local CpG correlation of every window.

    Each read is cut to the window's covered CpGs (cpg_first ... cpg_last). '.'
    calls remain part of the cut pattern: they define pattern classes for the
    entropy and are compared like any other character for the correlation.
    The correlation is the fraction of adjacent positions with equal characters,
    over all reads with >= 2 positions in the window.

    Returns (entropy, correlation); NaN where a window has no reads (entropy) or no
    read with >= 2 positions (correlation).
    """
    n = len(windows)
    first, last = windows.cpg_first.tolist(), windows.cpg_last.tolist()
    classes = [None] * n
    same = [0] * n
    pairs = [0] * n

    for start, pattern, count in zip(reads.starts.tolist(), reads.patterns,
                                     reads.counts.tolist()):
        end = start + len(pattern) - 1
        i = bisect_left(last, start)
        while i < n and first[i] <= end:
            piece = pattern[max(start, first[i]) - start: min(end, last[i]) - start + 1]
            if piece:
                d = classes[i]
                if d is None:
                    d = classes[i] = {}
                d[piece] = d.get(piece, 0) + count
                if len(piece) >= 2:
                    same[i] += count * sum(a == b for a, b in zip(piece, piece[1:]))
                    pairs[i] += count * (len(piece) - 1)
            i += 1

    entropy = np.full(n, np.nan)
    corr = np.full(n, np.nan)
    for i in range(n):
        if classes[i] is not None:
            entropy[i] = _entropy(classes[i])
            if pairs[i]:
                corr[i] = same[i] / pairs[i]
    return entropy, corr


# --------------------------------------------------------------------------- #
def window_features(reads: ChromReads, cpgs: ChromCpGs, grid_start: int):
    """Windows of one chromosome and their features X (n_windows x 4, float64,
    columns in the order of FEATURE_NAMES). Only windows with all four features
    are returned."""
    meth, cov = limit_coverage(*cpg_counts(reads, cpgs))
    windows = make_windows(meth, cov, cpgs, grid_start)
    entropy, corr = read_features(reads, windows)

    keep = ~np.isnan(corr)
    windows = windows.subset(keep)
    X = np.column_stack([
        windows.methylated / windows.coverage,
        entropy[keep],
        corr[keep],
        (windows.cpg_last - windows.cpg_first + 1).astype(np.float64),
    ])
    return windows, X
