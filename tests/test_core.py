"""Hand-checked tests of the core steps (no data files needed)."""

import numpy as np

from segmentometools.features import cpg_counts, limit_coverage, make_windows, read_features
from segmentometools.pat import ChromReads
from segmentometools.reference import ChromCpGs, decode, encode
from segmentometools.segments import merge_windows


def toy():
    # 5 CpGs, indices 101-105, at 1-based positions 11, 21, 31, 71, 81
    cpgs = ChromCpGs("chr1", 101, np.array([11, 21, 31, 71, 81]))
    reads = ChromReads("chr1", starts=np.array([101, 101, 102, 104]),
                       patterns=["CCT", "TT", "C.C", "CC"], counts=np.array([2, 1, 3, 4]))
    return cpgs, reads


def test_cpg_counts_skip_no_calls():
    cpgs, reads = toy()
    meth, cov = cpg_counts(reads, cpgs)
    assert meth.tolist() == [2, 5, 0, 7, 4]
    assert cov.tolist() == [3, 6, 2, 7, 4]


def test_coverage_limit():
    meth, cov = limit_coverage(np.array([12, 78, 5]), np.array([528, 289, 200]))
    assert meth.tolist() == [5, 68, 5]
    assert cov.tolist() == [255, 255, 200]


def test_windows_and_read_features():
    cpgs, reads = toy()
    windows = make_windows(*cpg_counts(reads, cpgs), cpgs, grid_start=10)
    assert windows.start.tolist() == [10, 60] and windows.end.tolist() == [59, 109]
    assert windows.cpg_first.tolist() == [101, 104]
    assert windows.cpg_last.tolist() == [103, 105]

    entropy, corr = read_features(reads, windows)
    # window 1 (CpGs 101-103): "CCT" x2, "TT" x1, "C." x3
    p = np.array([2, 1, 3]) / 6
    assert entropy[0] == -np.sum(p * np.log2(p))
    assert corr[0] == (1 * 2 + 1 * 1 + 0 * 3) / (2 * 2 + 1 * 1 + 1 * 3)
    # window 2 (CpGs 104-105): "C" x3 (no pair) and "CC" x4
    assert corr[1] == 1.0


def test_merge_gap():
    start = np.array([0, 50, 1100, 1150])
    s, e, st = merge_windows(start, start + 49, np.array([2, 2, 2, 1]))
    assert s.tolist() == [0, 1150] and e.tolist() == [1149, 1199] and st.tolist() == [2, 1]
    start = np.array([0, 50, 1101])
    s, _, _ = merge_windows(start, start + 49, np.array([2, 2, 2]))
    assert s.tolist() == [0, 1101]          # gap of 1,001 bp starts a new segment


def test_reference_round_trip():
    pos = np.array([10469, 10471, 10471 + 70000, 10471 + 70000 + 65535, 10471 + 200000])
    data = encode({"chr1": ChromCpGs("chr1", 1, pos)})
    back = decode(data)["chr1"]
    assert back.first_index == 1 and np.array_equal(back.positions, pos)
