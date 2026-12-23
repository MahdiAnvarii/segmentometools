#!/usr/bin/env python3

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import os

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(
    "/mnt/hdd1/nazer/home/data/loyfer_wgbs/pat file/biomarker/random"
)

BED_DIR = Path(
    "/mnt/hdd1/nazer/home/data/loyfer_wgbs/beta_files/bed_files"
)

METADATA_FILE = BASE_DIR / "samplesMetadata.csv"

CHUNK_SIZE = 1_000_000
MAX_WORKERS = 40

TARGET_COLUMN = "Target beta"
BACKGROUND_COLUMN = "Background beta"

# If True, save a backup of each original CSV before overwriting it.
CREATE_BACKUPS = False


# ============================================================
# GLOBAL DATA USED BY WORKER PROCESSES
# ============================================================

INTERVALS_BY_CHROM = {}
N_INTERVALS = 0


# ============================================================
# LOAD AND MATCH METADATA AND BED FILES
# ============================================================

metadata = pd.read_csv(
    METADATA_FILE,
    header=None,
    names=["sample_id", "cell_type", "broad_class", "sample_name"]
)

metadata["sample_id"] = pd.to_numeric(
    metadata["sample_id"], errors="raise"
).astype(int)

metadata["GSM"] = (
    5652000 + metadata["sample_id"]
).map(lambda x: f"GSM{x}")

metadata["sample_name"] = (
    metadata["sample_name"].astype(str).str.strip()
)

metadata["cell_type"] = (
    metadata["cell_type"].astype(str).str.strip()
)

bed_by_gsm = {
    path.name.split("_", 1)[0]: path
    for path in BED_DIR.glob("*_wgbstools.bed")
}

samples = []

for _, row in metadata.iterrows():

    gsm = row["GSM"]

    if gsm in bed_by_gsm:
        samples.append({
            "gsm": gsm,
            "path": bed_by_gsm[gsm],
            "cell_type": row["cell_type"],
            "sample_name": row["sample_name"]
        })

print(f"Metadata samples: {len(metadata)}")
print(f"BED files discovered: {len(bed_by_gsm)}")
print(f"Matching BED files: {len(samples)}")

if not samples:
    raise RuntimeError("No matching BED files found.")

if len(samples) != len(metadata):
    print("WARNING: Some metadata samples have no matching BED file.")


# ============================================================
# LOAD BIOMARKER CSV FILES
# ============================================================

biomarker_files = sorted(
    path
    for path in BASE_DIR.glob("*_biomarkers.csv")
    if path.is_file()
)

print(f"Biomarker CSV files: {len(biomarker_files)}")

if not biomarker_files:
    raise RuntimeError("No biomarker CSV files found.")


# ============================================================
# LOAD ALL BIOMARKER INTERVALS INTO ONE INDEX
# ============================================================

print("\nLoading biomarker intervals...")

biomarker_data = {}
all_intervals = []
interval_offset = 0

for biomarker_file in biomarker_files:

    target_cell_type = biomarker_file.name.removesuffix(
        "_biomarkers.csv"
    ).removesuffix("_random")

    df = pd.read_csv(biomarker_file)

    required_columns = {"chrom", "start", "end"}

    if not required_columns.issubset(df.columns):
        print(
            f"WARNING: Skipping {biomarker_file.name}; "
            "missing chrom/start/end."
        )
        continue

    df["chrom"] = (
        df["chrom"].astype(str)
        .str.replace(r"^chr", "", regex=True)
    )

    df["start"] = pd.to_numeric(
        df["start"], errors="raise"
    ).astype(np.int64)

    df["end"] = pd.to_numeric(
        df["end"], errors="raise"
    ).astype(np.int64)

    if (df["end"] <= df["start"]).any():
        raise ValueError(
            f"Invalid interval coordinates in {biomarker_file.name}"
        )

    n = len(df)

    biomarker_data[biomarker_file] = {
        "df": df,
        "target_cell_type": target_cell_type,
        "start_index": interval_offset,
        "end_index": interval_offset + n
    }

    for row_idx, row in enumerate(
        df[["chrom", "start", "end"]].itertuples(
            index=False, name=None
        )
    ):
        chrom, start, end = row

        all_intervals.append((
            chrom,
            int(start),
            int(end),
            interval_offset + row_idx
        ))

    interval_offset += n

N_INTERVALS = interval_offset

if N_INTERVALS == 0:
    raise RuntimeError("No biomarker intervals were loaded.")

print(f"Total biomarker intervals: {N_INTERVALS:,}")


# ============================================================
# BUILD CHROMOSOME-SPECIFIC INTERVAL INDEXES
# ============================================================

print("Building interval indexes...")

interval_df = pd.DataFrame(
    all_intervals,
    columns=["chrom", "start", "end", "idx"]
)

for chrom, group in interval_df.groupby("chrom", sort=False):

    group = group.sort_values("start", kind="stable")

    starts = group["start"].to_numpy(dtype=np.int64)
    ends = group["end"].to_numpy(dtype=np.int64)
    indices = group["idx"].to_numpy(dtype=np.int64)

    # Prefix maximum end allows us to skip intervals that
    # definitely end before a given genomic position.
    prefix_max_end = np.maximum.accumulate(ends)

    INTERVALS_BY_CHROM[chrom] = (
        starts,
        ends,
        indices,
        prefix_max_end
    )

del interval_df
del all_intervals

print(f"Chromosome indexes built: {len(INTERVALS_BY_CHROM)}")


# ============================================================
# WORKER: PROCESS ONE BED SAMPLE
# ============================================================

def process_sample(sample):
    """
    Process one BED file and calculate one beta value per
    biomarker interval.

    Beta for an interval in a sample:
        sum(methylated reads) / sum(total reads)

    Only CpGs overlapping an interval are included.
    Intervals use half-open coordinates: [start, end).

    Returns:
        GSM, cell_type, sample_name, beta_array
    """

    bed_file = sample["path"]

    methylated_sums = np.zeros(N_INTERVALS, dtype=np.int64)
    total_sums = np.zeros(N_INTERVALS, dtype=np.int64)

    for chunk in pd.read_csv(
        bed_file,
        sep="\t",
        header=None,
        usecols=[0, 1, 2, 3, 4],
        names=["chrom", "start", "end", "methylated", "total"],
        chunksize=CHUNK_SIZE
    ):

        # Normalize chromosome names.
        chunk["chrom"] = (
            chunk["chrom"].astype(str)
            .str.replace(r"^chr", "", regex=True)
        )

        # Process each chromosome represented in this chunk.
        for chrom, cpgs in chunk.groupby("chrom", sort=False):

            if chrom not in INTERVALS_BY_CHROM:
                continue

            starts, ends, indices, prefix_max_end = (
                INTERVALS_BY_CHROM[chrom]
            )

            cpg_starts = cpgs["start"].to_numpy(dtype=np.int64)
            cpg_ends = cpgs["end"].to_numpy(dtype=np.int64)

            cpg_methylated = cpgs["methylated"].to_numpy(
                dtype=np.int64
            )

            cpg_total = cpgs["total"].to_numpy(
                dtype=np.int64
            )

            if len(cpg_starts) == 0:
                continue

            # searchsorted requires genomic coordinates to be sorted.
            # BED files are normally sorted; handle unsorted chunks too.
            if (
                np.any(cpg_starts[1:] < cpg_starts[:-1])
                or np.any(cpg_ends[1:] < cpg_ends[:-1])
            ):
                order = np.argsort(cpg_starts, kind="stable")

                cpg_starts = cpg_starts[order]
                cpg_ends = cpg_ends[order]
                cpg_methylated = cpg_methylated[order]
                cpg_total = cpg_total[order]

            min_cpg_start = cpg_starts[0]
            max_cpg_end = cpg_ends[-1]

            # Candidate intervals must start before the final
            # CpG end in this chunk.
            right = np.searchsorted(
                starts,
                max_cpg_end,
                side="left"
            )

            # Skip intervals whose end is no greater than the
            # first CpG start in this chunk.
            left = np.searchsorted(
                prefix_max_end,
                min_cpg_start,
                side="right"
            )

            if left >= right:
                continue

            candidate_starts = starts[left:right]
            candidate_ends = ends[left:right]
            candidate_indices = indices[left:right]

            # Loop over candidate intervals, rather than every CpG.
            for j in range(len(candidate_indices)):

                interval_start = candidate_starts[j]
                interval_end = candidate_ends[j]
                interval_idx = candidate_indices[j]

                # Find CpGs overlapping [interval_start, interval_end).
                cpg_left = np.searchsorted(
                    cpg_ends,
                    interval_start,
                    side="right"
                )

                cpg_right = np.searchsorted(
                    cpg_starts,
                    interval_end,
                    side="left"
                )

                if cpg_left >= cpg_right:
                    continue

                methylated_sums[interval_idx] += np.sum(
                    cpg_methylated[cpg_left:cpg_right],
                    dtype=np.int64
                )

                total_sums[interval_idx] += np.sum(
                    cpg_total[cpg_left:cpg_right],
                    dtype=np.int64
                )

    # Calculate sample-level beta values.
    beta = np.full(N_INTERVALS, np.nan, dtype=np.float32)

    covered = total_sums > 0

    beta[covered] = (
        methylated_sums[covered] / total_sums[covered]
    ).astype(np.float32)

    return (
        sample["gsm"],
        sample["cell_type"],
        sample["sample_name"],
        beta
    )


# ============================================================
# PROCESS ALL SAMPLES IN PARALLEL
# ============================================================

print(f"\nStarting parallel processing with {MAX_WORKERS} workers.")
print(f"BED chunk size: {CHUNK_SIZE:,} rows")
print(f"Samples to process: {len(samples)}")
print("Each worker processes one sample at a time.\n")

# Store one row per sample and one column per biomarker interval.
beta_matrix = np.full(
    (len(samples), N_INTERVALS),
    np.nan,
    dtype=np.float32
)

sample_cell_types = []
sample_names = []
sample_gsms = []

completed = 0

# Explicitly use fork on Linux so workers inherit the read-only
# interval indexes without rebuilding them independently.
with ProcessPoolExecutor(
    max_workers=MAX_WORKERS,
    mp_context=get_context("fork")
) as executor:

    future_to_sample = {
        executor.submit(process_sample, sample): sample
        for sample in samples
    }

    sample_index = {
        sample["gsm"]: i
        for i, sample in enumerate(samples)
    }

    for future in as_completed(future_to_sample):

        sample = future_to_sample[future]

        try:
            gsm, cell_type, sample_name, beta = future.result()

        except Exception as exc:
            raise RuntimeError(
                f"Failed while processing "
                f"{sample['path'].name}"
            ) from exc

        row_idx = sample_index[gsm]
        beta_matrix[row_idx, :] = beta

        sample_cell_types.append((row_idx, cell_type))
        sample_names.append((row_idx, sample_name))
        sample_gsms.append((row_idx, gsm))

        completed += 1

        print(
            f"[{completed}/{len(samples)}] "
            f"Finished {gsm} ({cell_type}): "
            f"{np.count_nonzero(~np.isnan(beta)):,} "
            f"intervals with beta values",
            flush=True
        )


# Restore metadata ordering explicitly.
cell_type_by_row = [None] * len(samples)
sample_name_by_row = [None] * len(samples)
gsm_by_row = [None] * len(samples)

for i, cell_type in sample_cell_types:
    cell_type_by_row[i] = cell_type

for i, sample_name in sample_names:
    sample_name_by_row[i] = sample_name

for i, gsm in sample_gsms:
    gsm_by_row[i] = gsm

cell_type_array = np.asarray(cell_type_by_row, dtype=object)


# ============================================================
# CALCULATE TARGET AND BACKGROUND BETA VALUES
# ============================================================

print("\nCalculating target and background beta values...")

for biomarker_file, info in biomarker_data.items():

    df = info["df"]
    target_cell_type = info["target_cell_type"]

    start_idx = info["start_index"]
    end_idx = info["end_index"]

    # Samples belonging to the biomarker's target cell type.
    target_mask = cell_type_array == target_cell_type

    # All other available samples form the background.
    background_mask = cell_type_array != target_cell_type

    target_matrix = beta_matrix[target_mask, start_idx:end_idx]
    background_matrix = beta_matrix[
        background_mask, start_idx:end_idx
    ]

    if target_matrix.shape[0] == 0:
        target_beta = np.full(len(df), np.nan, dtype=np.float32)
        print(
            f"WARNING: No samples for target cell type "
            f"'{target_cell_type}'."
        )
    else:
        with np.errstate(invalid="ignore"):
            target_beta = np.nanmean(target_matrix, axis=0)

        # nanmean emits NaN for intervals with no available values.
        target_beta = np.asarray(target_beta, dtype=np.float32)

    if background_matrix.shape[0] == 0:
        background_beta = np.full(
            len(df), np.nan, dtype=np.float32
        )
    else:
        with np.errstate(invalid="ignore"):
            background_beta = np.nanmean(
                background_matrix,
                axis=0
            )

        background_beta = np.asarray(
            background_beta, dtype=np.float32
        )

    df[TARGET_COLUMN] = target_beta
    df[BACKGROUND_COLUMN] = background_beta

    # Optional backup before overwriting the original.
    if CREATE_BACKUPS:
        backup_file = biomarker_file.with_suffix(".csv.bak")

        if not backup_file.exists():
            pd.read_csv(biomarker_file).to_csv(
                backup_file,
                index=False
            )

    # Write a temporary file first, then atomically replace the original.
    temp_file = biomarker_file.with_name(
        biomarker_file.name + ".tmp"
    )

    df.to_csv(temp_file, index=False)
    os.replace(temp_file, biomarker_file)

    print(
        f"Saved {biomarker_file.name}: "
        f"target={np.count_nonzero(~np.isnan(target_beta)):,}/"
        f"{len(df):,}, "
        f"background={np.count_nonzero(~np.isnan(background_beta)):,}/"
        f"{len(df):,}"
    )


# ============================================================
# FINISHED
# ============================================================

print("\nAll biomarker files processed successfully.")
