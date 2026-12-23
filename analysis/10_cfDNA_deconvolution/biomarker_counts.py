from pathlib import Path
import pandas as pd
import numpy as np
import re

# ============================================================
# PATHS
# ============================================================

segmentome_dir = Path(
    "cfDNA"
)

biomarker_dir = segmentome_dir.parent / "biomarker"

output_raw = segmentome_dir / "cfDNA_biomarker_counts.csv"
output_normalized = segmentome_dir / "cfDNA_biomarker_counts_normalized.csv"

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_chromosome(chrom):
    """
    Standardize chromosome labels for matching.
    Examples: 'chr1' -> '1', '1' -> '1'.
    Genomic coordinates remain unchanged.
    """
    chrom = str(chrom).strip()
    chrom = re.sub(r"^chr", "", chrom, flags=re.IGNORECASE)
    return chrom


def read_bed_coordinates(filepath):
    """
    Read a segmentome BED file and return its unique
    (chrom, start, end) coordinate tuples.

    BED files have no header and may contain additional
    columns describing the methylation state.
    """
    df = pd.read_csv(
        filepath,
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        dtype={0: str, 1: "Int64", 2: "Int64"},
        comment="#"
    )

    df.columns = ["chrom", "start", "end"]

    df = df.dropna(subset=["chrom", "start", "end"])

    df["chrom"] = df["chrom"].map(normalize_chromosome)
    df["start"] = df["start"].astype("int64")
    df["end"] = df["end"].astype("int64")

    return set(
        df[["chrom", "start", "end"]]
        .itertuples(index=False, name=None)
    )


def read_biomarker_coordinates(filepath):
    """
    Read a biomarker CSV using its actual column headers.

    Expected coordinate columns:
        chrom, start, end

    Other columns, such as prevalence values, are ignored.
    Returns a set of unique biomarker coordinate tuples.
    """
    df = pd.read_csv(filepath, low_memory=False)

    # Handle accidental whitespace in column names.
    df.columns = df.columns.str.strip()

    required_columns = {"chrom", "start", "end"}
    missing = required_columns.difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing coordinate columns {missing} in {filepath.name}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df[["chrom", "start", "end"]].copy()

    df = df.dropna(subset=["chrom", "start", "end"])

    df["chrom"] = df["chrom"].map(normalize_chromosome)
    df["start"] = pd.to_numeric(df["start"], errors="coerce")
    df["end"] = pd.to_numeric(df["end"], errors="coerce")

    df = df.dropna(subset=["start", "end"])

    df["start"] = df["start"].astype("int64")
    df["end"] = df["end"].astype("int64")

    return set(
        df[["chrom", "start", "end"]]
        .itertuples(index=False, name=None)
    )


# ============================================================
# DISCOVER FILES
# ============================================================

segmentome_files = sorted(segmentome_dir.glob("Segments_*.bed"))
biomarker_files = sorted(biomarker_dir.glob("*_biomarkers.csv"))

if not segmentome_files:
    raise FileNotFoundError(
        f"No Segments_*.bed files found in {segmentome_dir}"
    )

if not biomarker_files:
    raise FileNotFoundError(
        f"No *_biomarkers.csv files found in {biomarker_dir}"
    )

print(f"Segmentome files found: {len(segmentome_files)}")
print(f"Biomarker files found: {len(biomarker_files)}")

# ============================================================
# LOAD BIOMARKERS
# ============================================================

biomarker_sets = {}
biomarker_totals = {}

for filepath in biomarker_files:

    # The cell-type name is derived from the filename.
    # Example: Adipocytes_biomarkers.csv -> Adipocytes
    cell_type = filepath.name.removesuffix("_biomarkers.csv")

    try:
        coordinates = read_biomarker_coordinates(filepath)

        biomarker_sets[cell_type] = coordinates
        biomarker_totals[cell_type] = len(coordinates)

        print(
            f"Loaded {cell_type}: "
            f"{len(coordinates):,} unique biomarkers"
        )

    except Exception as exc:
        print(
            f"ERROR loading {filepath.name}: {exc}\n"
            "Skipping this biomarker file."
        )

if not biomarker_sets:
    raise RuntimeError("No biomarker files could be loaded successfully.")

cell_types = list(biomarker_sets.keys())

# ============================================================
# COUNT EXACT BIOMARKER MATCHES IN EACH SEGMENTOME
# ============================================================

raw_counts = pd.DataFrame(
    0,
    index=[f.name for f in segmentome_files],
    columns=cell_types,
    dtype=np.int64
)

for i, filepath in enumerate(segmentome_files, start=1):

    try:
        segmentome_coordinates = read_bed_coordinates(filepath)

        print(
            f"[{i}/{len(segmentome_files)}] "
            f"{filepath.name}: "
            f"{len(segmentome_coordinates):,} unique segments"
        )

        for cell_type in cell_types:

            # Exact match of chromosome, start, and end.
            # No interval overlap is calculated.
            count = len(
                segmentome_coordinates.intersection(
                    biomarker_sets[cell_type]
                )
            )

            raw_counts.loc[filepath.name, cell_type] = count

    except Exception as exc:
        print(
            f"ERROR processing {filepath.name}: {exc}\n"
            "Leaving this sample's counts as zero."
        )

# ============================================================
# SAVE RAW COUNTS
# ============================================================

raw_counts.index.name = "Sample"

raw_counts.to_csv(output_raw)

print(f"\nRaw count matrix saved to:\n{output_raw}")

# ============================================================
# NORMALIZE BY TOTAL NUMBER OF BIOMARKERS PER CELL TYPE
# ============================================================

# Each value is:
# Number of matching biomarkers in the sample
# ------------------------------------------------
# Total unique biomarkers in that cell type
#
# Result: fraction of each cell type's biomarker set detected.
# Values range from 0 to 1.

denominators = pd.Series(
    biomarker_totals,
    dtype="float64"
).reindex(cell_types)

normalized_counts = raw_counts.div(
    denominators.replace(0, np.nan),
    axis="columns"
)

# Replace undefined values for cell types with zero biomarkers.
normalized_counts = normalized_counts.fillna(0.0)

normalized_counts.index.name = "Sample"

normalized_counts.to_csv(output_normalized, float_format="%.10g")

print(f"Normalized matrix saved to:\n{output_normalized}")

# ============================================================
# SUMMARY
# ============================================================

print("\n========== SUMMARY ==========")
print(f"Samples: {len(segmentome_files)}")
print(f"Cell types loaded: {len(cell_types)}")
print(f"Raw matrix shape: {raw_counts.shape}")
print(f"Normalized matrix shape: {normalized_counts.shape}")

print("\nRaw counts (first 5 samples):")
print(raw_counts.head())

print("\nNormalized counts (first 5 samples):")
print(normalized_counts.head())

print("\nTotal biomarkers per cell type:")
print(denominators.astype("int64"))

print("\nFinished.")
