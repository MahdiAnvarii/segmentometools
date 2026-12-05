#!/usr/bin/env python3
"""
Compare a segmentometools output with segments of the original analysis
(Segments_*.bed: chrom, start, end, original state name; one file per chromosome).

Original state names are translated:
    hypomethylated stable -> unmethylated, transition boundary -> transition,
    hypermethylated stable -> methylated.
Only chromosomes present in the original files are compared.

Usage:
    python3 dev/verify_segments.py SAMPLE.segmentome.tsv chr*/Segments_SAMPLE.bed
Exit code 0 = identical.
"""

import sys

RENAME = {"hypomethylated stable": "unmethylated",
          "transition boundary": "transition",
          "hypermethylated stable": "methylated"}


def read(path, original):
    rows = set()
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            state = RENAME[f[3]] if original else f[3]
            rows.add((f[0], int(f[1]), int(f[2]), state))
    return rows


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    old = set().union(*(read(p, True) for p in sys.argv[2:]))
    chroms = {r[0] for r in old}
    new = {r for r in read(sys.argv[1], False) if r[0] in chroms}

    print(f"chromosomes: {len(chroms)}   segments original / new: {len(old):,} / {len(new):,}")
    if old == new:
        print("IDENTICAL")
        sys.exit(0)
    only_old, only_new = sorted(old - new), sorted(new - old)
    print(f"DIFFERENT: {len(only_old):,} only in original, {len(only_new):,} only in new")
    for label, rows in (("original", only_old), ("new", only_new)):
        for r in rows[:10]:
            print(f"  only in {label}:", *r, sep="\t")
    sys.exit(1)


if __name__ == "__main__":
    main()
