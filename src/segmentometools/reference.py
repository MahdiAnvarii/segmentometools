"""hg19 CpG reference bundled with the package.

PAT files identify CpGs by their index in the wgbstools hg19 CpG reference, not by
genomic position. The bundled file ``data/hg19/cpg_positions.npz.xz`` holds the
position of every autosomal CpG, so no reference file has to be supplied by the user.

Positions are stored 1-based (position of the C), as in wgbstools ``CpG.bed.gz``.
A CpG's 0-based start is ``position - 1``.
"""

import io
import lzma
from dataclasses import dataclass
from importlib import resources

import numpy as np

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]

# 0-based start of the 50-bp window grid of each chromosome: the 0-based start of
# its first CpG. The pretrained models were fitted on this grid.
GRID_START = {
    "chr1": 10468, "chr2": 10000, "chr3": 60155, "chr4": 10163, "chr5": 11822,
    "chr6": 60469, "chr7": 10300, "chr8": 10406, "chr9": 10366, "chr10": 60024,
    "chr11": 60076, "chr12": 60217, "chr13": 19020629, "chr14": 19000059,
    "chr15": 20000036, "chr16": 60034, "chr17": 90, "chr18": 10689, "chr19": 60118,
    "chr20": 60178, "chr21": 9411551, "chr22": 16050096,
}

_ESCAPE = np.iinfo(np.uint16).max   # gaps >= 65535 bp are stored separately
REFERENCE_FILE = "cpg_positions.npz.xz"


@dataclass
class ChromCpGs:
    chrom: str
    first_index: int          # wgbstools index of the chromosome's first CpG
    positions: np.ndarray     # 1-based positions; positions[i] has index first_index + i


# --------------------------------------------------------------------------- #
# Compact storage: per chromosome the first index, the first position and the
# gaps between consecutive CpGs (uint16, with larger gaps in a separate array).
# --------------------------------------------------------------------------- #
def encode(chroms: dict) -> bytes:
    """{chrom: ChromCpGs} -> lzma-compressed bytes."""
    arrays = {}
    for chrom, c in chroms.items():
        gaps = np.diff(c.positions).astype(np.int64)
        if (gaps <= 0).any():
            raise ValueError(f"{chrom}: CpG positions are not increasing")
        small = np.where(gaps >= _ESCAPE, _ESCAPE, gaps).astype(np.uint16)
        arrays[f"{chrom}.first"] = np.array([c.first_index, c.positions[0]], dtype=np.int64)
        arrays[f"{chrom}.gaps"] = small
        arrays[f"{chrom}.big_gaps"] = gaps[gaps >= _ESCAPE].astype(np.uint32)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return lzma.compress(buf.getvalue(), preset=9)


def decode(data: bytes, chroms=None) -> dict:
    """lzma-compressed bytes -> {chrom: ChromCpGs}."""
    npz = np.load(io.BytesIO(lzma.decompress(data)))
    names = sorted({k.split(".")[0] for k in npz.files}, key=lambda c: AUTOSOMES.index(c))
    result = {}
    for chrom in names:
        if chroms is not None and chrom not in chroms:
            continue
        first_index, first_pos = npz[f"{chrom}.first"].tolist()
        gaps = npz[f"{chrom}.gaps"].astype(np.int64)
        gaps[gaps == _ESCAPE] = npz[f"{chrom}.big_gaps"]
        positions = first_pos + np.concatenate(([0], np.cumsum(gaps)))
        result[chrom] = ChromCpGs(chrom, first_index, positions)
    return result


def load_reference(chroms=None) -> dict:
    """Load the bundled hg19 CpG positions."""
    path = resources.files("segmentometools") / "data" / "hg19" / REFERENCE_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"The hg19 CpG reference is missing from the installation ({path}).")
    result = decode(path.read_bytes(), chroms)
    for chrom, c in result.items():
        if int(c.positions[0]) - 1 != GRID_START[chrom]:
            raise ValueError(f"Bundled CpG reference does not match the models for {chrom}")
    return result
