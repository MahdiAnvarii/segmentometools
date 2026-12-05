"""PAT file -> segmentome profile."""

import sys
import time

from .features import window_features
from .hmm import decode, load_models
from .pat import read_pat
from .reference import AUTOSOMES, GRID_START, load_reference
from .segments import merge_windows, write_segments

HEADER = "#chrom\tstart\tend\tstate\tsample\n"


def segment_sample(pat_path, out_path, sample, reference=None, models=None,
                   chroms=AUTOSOMES, log=sys.stderr):
    """Segment one PAT file and write its segmentome profile to ``out_path``.

    ``reference`` and ``models`` can be passed to reuse them across samples.
    Returns the number of segments per chromosome.
    """
    reference = reference or load_reference(chroms)
    models = models or load_models(chroms)
    summary = {}
    with open(out_path, "w") as out:
        out.write(HEADER)
        for reads in read_pat(pat_path, chroms):
            t0 = time.time()
            chrom = reads.chrom
            windows, X = window_features(reads, reference[chrom], GRID_START[chrom])
            states = decode(models[chrom], X)
            segments = merge_windows(windows.start, windows.end, states)
            write_segments(out, chrom, *segments, sample)
            summary[chrom] = len(segments[0])
            if log:
                print(f"  {chrom:>5}: {len(windows):>9,} windows  {len(segments[0]):>8,} "
                      f"segments  ({time.time() - t0:.0f} s)", file=log, flush=True)
    return summary
