"""Merging decoded windows into segments (Section 2.6 of the paper).

Coordinates: 0-based start, inclusive end. A single window starting at 0-based
position s is written as (s, s + 49); segment length = end - start + 1.
"""

import numpy as np

from .hmm import STATES

MAX_GAP = 1000  # largest gap (bp) between consecutive windows of one segment


def merge_windows(start, end, states, max_gap=MAX_GAP):
    """Merge consecutive windows that share a state and are <= max_gap bp apart."""
    if len(start) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=int)
    gap = start[1:] - end[:-1] - 1
    new = np.r_[True, (states[1:] != states[:-1]) | (gap > max_gap)]
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(start)] - 1
    return start[first], end[last], states[first]


def write_segments(fh, chrom, seg_start, seg_end, seg_state, sample):
    names = np.asarray(STATES)[seg_state].tolist()
    for s, e, n in zip(seg_start.tolist(), seg_end.tolist(), names):
        fh.write(f"{chrom}\t{s}\t{e}\t{n}\t{sample}\n")
