"""Reading wgbstools PAT files.

Each line: chromosome, index of the first CpG, methylation pattern, read count.
Pattern characters: 'C' methylated, 'T' unmethylated, '.' no call.
"""

import gzip
from dataclasses import dataclass

import numpy as np


@dataclass
class ChromReads:
    chrom: str
    starts: np.ndarray    # CpG index of the first character of each pattern
    patterns: list        # patterns, in file order
    counts: np.ndarray    # number of reads with this start and pattern


def read_pat(path, chroms):
    """Yield one ChromReads per chromosome in ``chroms``, in file order.

    The file must be grouped by chromosome, as wgbstools writes it.
    """
    wanted = set(chroms)
    opener = gzip.open if str(path).endswith(".gz") else open
    seen = set()
    current, starts, patterns, counts = None, [], [], []

    def chunk():
        return ChromReads(current, np.asarray(starts, dtype=np.int64), patterns,
                          np.asarray(counts, dtype=np.int64))

    with opener(path, "rt") as fh:
        for line_no, line in enumerate(fh, 1):
            fields = line.split("\t")
            if len(fields) < 4:
                if line.strip():
                    raise ValueError(f"{path}, line {line_no}: not a PAT line")
                continue
            chrom = fields[0]
            if chrom != current:
                if current in wanted:
                    yield chunk()
                if chrom in seen:
                    raise ValueError(f"{path}: lines of {chrom} are not grouped together")
                seen.add(chrom)
                current, starts, patterns, counts = chrom, [], [], []
            if chrom in wanted:
                starts.append(int(fields[1]))
                patterns.append(fields[2])
                counts.append(int(fields[3]))
    if current in wanted:
        yield chunk()
