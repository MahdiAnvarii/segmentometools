#!/usr/bin/env python3
"""
Build the bundled hg19 CpG reference (src/segmentometools/data/hg19/cpg_positions.npz.xz)
from the wgbstools hg19 CpG.bed.gz (columns: chrom, 1-based position, CpG index).

Only chr1-chr22 are kept. The file is checked by decoding it again and comparing every
position and index with the input.

Usage:
    python3 dev/build_reference.py wgbs_tools/references/hg19/CpG.bed.gz
"""

import gzip
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from segmentometools.reference import (AUTOSOMES, GRID_START, REFERENCE_FILE,  # noqa: E402
                                       ChromCpGs, decode, encode)

OUT = REPO / "src" / "segmentometools" / "data" / "hg19" / REFERENCE_FILE


def read_cpg_bed(path):
    positions = {c: [] for c in AUTOSOMES}
    first_index = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            chrom, pos, idx = line.split("\t")[:3]
            if chrom in positions:
                if chrom not in first_index:
                    first_index[chrom] = int(idx)
                elif int(idx) != first_index[chrom] + len(positions[chrom]):
                    sys.exit(f"{path}: CpG indices of {chrom} are not consecutive")
                positions[chrom].append(int(pos))
    missing = [c for c in AUTOSOMES if not positions[c]]
    if missing:
        sys.exit(f"{path}: no CpGs for {', '.join(missing)}")
    return {c: ChromCpGs(c, first_index[c], np.array(positions[c], dtype=np.int64))
            for c in AUTOSOMES}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cpgs = read_cpg_bed(sys.argv[1])
    for chrom, c in cpgs.items():
        if int(c.positions[0]) - 1 != GRID_START[chrom]:
            sys.exit(f"{chrom}: first CpG at 0-based {c.positions[0] - 1}, the models "
                     f"expect {GRID_START[chrom]}. Is this the hg19 reference?")

    data = encode(cpgs)
    check = decode(data)
    for chrom, c in cpgs.items():
        d = check[chrom]
        if d.first_index != c.first_index or not np.array_equal(d.positions, c.positions):
            sys.exit(f"{chrom}: decoded reference differs from the input")

    OUT.write_bytes(data)
    n = sum(len(c.positions) for c in cpgs.values())
    print(f"{n:,} CpGs on chr1-chr22 -> {OUT} ({len(data) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
