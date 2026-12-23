
#!/usr/bin/env python3

import os
import re
import gc
import glob
import sqlite3
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "../segmentome_samples/samples"

OVERLAP_THRESHOLD = 0.90

CHUNK_SIZE = 200_000

# Output files are saved in the current working directory.
UNION_FILE = "combinedSegmentomeSets.npy"
PAIRS_FILE = "representingPairs.npy"
PRESENCE_FILE = "presence_matrix.npy"
CORRECTED_FILE = "corrected_presence_matrix.npy"

# Temporary on-disk database used to construct the unique union.
DB_FILE = "segmentome_union.sqlite"

# Temporary on-disk array of interval-index pairs for correction.
PAIR_INDICES_FILE = "representingPairIndices.npy"

# Only autosomes chr1-chr22 are retained.
VALID_CHROMS = {str(i) for i in range(1, 23)}


# ============================================================
# FIND INPUT FILES
# ============================================================

files = glob.glob(
    os.path.join(DATA_DIR, "Segments_GSM*.bed")
)


def gsm_number(path):
    match = re.search(r"GSM(\d+)", os.path.basename(path))
    return int(match.group(1)) if match else -1


files = sorted(files, key=lambda path: (gsm_number(path), path))

if not files:
    raise FileNotFoundError(
        f"No Segments_GSM*.bed files found in: {DATA_DIR}"
    )

print(f"Number of input files: {len(files)}", flush=True)

if any(gsm_number(path) < 0 for path in files):
    raise ValueError("At least one filename does not contain a valid GSM ID.")


# ============================================================
# HELPERS
# ============================================================

KEY_DTYPE = np.dtype([
    ("chrom", "<i4"),
    ("start", "<i4"),
    ("end", "<i4"),
])

PAIR_DTYPE = np.dtype([
    ("chrom_id", "<i4"),
    ("start_A", "<i4"),
    ("end_A", "<i4"),
    ("start_B", "<i4"),
    ("end_B", "<i4"),
    ("overlap_ratio", "<f4"),
])


def read_bed_chunks(path):
    """
    Read BED files in chunks and return only valid chr1-chr22
    intervals.

    Each yielded array has columns:
        chromosome ID, start, end

    Chromosome IDs are integers 1-22.
    """

    reader = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "state"],
        usecols=[0, 1, 2],
        chunksize=CHUNK_SIZE,
        low_memory=True,
    )

    for df in reader:

        chrom = (
            df["chrom"]
            .astype(str)
            .str.replace(r"^chr", "", regex=True)
        )

        mask = chrom.isin(VALID_CHROMS)

        if not mask.any():
            del df, chrom, mask
            continue

        chrom_ids = chrom.loc[mask].astype(np.int32).to_numpy()

        coordinates = df.loc[
            mask, ["start", "end"]
        ].to_numpy(dtype=np.int32, copy=True)

        result = np.empty(
            (len(chrom_ids), 3),
            dtype=np.int32,
        )

        result[:, 0] = chrom_ids
        result[:, 1:] = coordinates

        del df, chrom, mask, chrom_ids, coordinates

        yield result


def make_keys(intervals):
    """
    Convert an (N, 3) int32 array into a structured array
    suitable for NumPy searchsorted.
    """

    keys = np.empty(len(intervals), dtype=KEY_DTYPE)

    keys["chrom"] = intervals[:, 0]
    keys["start"] = intervals[:, 1]
    keys["end"] = intervals[:, 2]

    return keys


def make_pair_endpoint_keys(pairs, endpoint):
    """
    Convert one endpoint of a chunk of representingPairs
    into structured interval keys.

    endpoint must be "A" or "B".
    """

    keys = np.empty(len(pairs), dtype=KEY_DTYPE)

    keys["chrom"] = pairs["chrom_id"]
    keys["start"] = pairs[f"start_{endpoint}"]
    keys["end"] = pairs[f"end_{endpoint}"]

    return keys


# ============================================================
# STEP 1: BUILD THE UNIQUE INTERVAL UNION ON DISK
# ============================================================

print("\nSTEP 1: Building unique interval union...", flush=True)

# Remove a previous temporary database so we start clean.
if os.path.exists(DB_FILE):
    os.remove(DB_FILE)

conn = sqlite3.connect(DB_FILE)

# Keep SQLite's memory use relatively low.
conn.execute("PRAGMA journal_mode = OFF")
conn.execute("PRAGMA synchronous = OFF")
conn.execute("PRAGMA temp_store = FILE")
conn.execute("PRAGMA cache_size = -20000")

conn.execute("""
    CREATE TABLE segments (
        chrom_id INTEGER NOT NULL,
        start INTEGER NOT NULL,
        end INTEGER NOT NULL,
        PRIMARY KEY (chrom_id, start, end)
    ) WITHOUT ROWID
""")

insert_sql = """
    INSERT OR IGNORE INTO segments
    (chrom_id, start, end)
    VALUES (?, ?, ?)
"""

for file_number, path in enumerate(files, start=1):

    print(
        f"[Union {file_number}/{len(files)}] "
        f"{os.path.basename(path)}",
        flush=True,
    )

    for intervals in read_bed_chunks(path):

        rows = (
            (int(chrom), int(start), int(end))
            for chrom, start, end in intervals
        )

        conn.executemany(insert_sql, rows)
        conn.commit()

        del intervals, rows

    gc.collect()


n_segments = conn.execute(
    "SELECT COUNT(*) FROM segments"
).fetchone()[0]

print(f"\nUnique intervals: {n_segments:,}", flush=True)

# Allocate the output directly on disk.
union_array = np.lib.format.open_memmap(
    UNION_FILE,
    mode="w+",
    dtype=np.int32,
    shape=(n_segments, 3),
)

cursor = conn.execute("""
    SELECT chrom_id, start, end
    FROM segments
    ORDER BY chrom_id, start, end
""")

position = 0

while True:

    rows = cursor.fetchmany(CHUNK_SIZE)

    if not rows:
        break

    block = np.asarray(rows, dtype=np.int32)

    next_position = position + len(block)

    union_array[position:next_position] = block

    position = next_position

    del rows, block

union_array.flush()

del union_array
conn.close()

# The compact .npy file now contains the union.
# Remove the temporary SQLite database.
if os.path.exists(DB_FILE):
    os.remove(DB_FILE)

gc.collect()

print(f"Saved union: {UNION_FILE}", flush=True)


# ============================================================
# STEP 2: LOAD THE UNION AS A MEMORY-MAPPED ARRAY
# ============================================================

print("\nSTEP 2: Loading union using memory mapping...", flush=True)

union = np.load(
    UNION_FILE,
    mmap_mode="r",
)

n_segments = union.shape[0]

# The union is sorted by chromosome ID, start, and end.
# This view shares memory with the underlying mapped array.
union_keys = union.view(KEY_DTYPE).reshape(-1)

chroms = union[:, 0]
starts = union[:, 1]
ends = union[:, 2]

print(f"Union shape: {union.shape}", flush=True)


# ============================================================
# STEP 3: FIND THE NUMBER OF QUALIFYING OVERLAP PAIRS
# ============================================================

print(
    "\nSTEP 3: Counting qualifying overlap pairs...",
    flush=True,
)


def iterate_qualifying_pairs():

    """
    Yield (i, j, overlap_ratio) for each qualifying pair.

    The intervals are already sorted by chromosome and start.
    Only currently overlapping candidates are examined.

    overlap_ratio = overlap / max(length_A, length_B)
    """

    active = []
    current_chrom = -1

    for i in range(n_segments):

        chrom = int(chroms[i])
        start_i = int(starts[i])
        end_i = int(ends[i])

        if chrom != current_chrom:
            active = []
            current_chrom = chrom

        else:
            # Keep only intervals that extend beyond start_i.
            active = [
                j for j in active
                if ends[j] > start_i
            ]

        length_i = end_i - start_i

        for j in active:

            start_j = int(starts[j])
            end_j = int(ends[j])

            overlap = min(end_i, end_j) - max(
                start_i, start_j
            )

            if overlap <= 0:
                continue

            length_j = end_j - start_j

            denominator = max(length_i, length_j)

            if denominator <= 0:
                continue

            ratio = overlap / denominator

            if ratio >= OVERLAP_THRESHOLD:
                yield i, j, ratio

        active.append(i)


pair_count = 0

for i, j, ratio in iterate_qualifying_pairs():
    pair_count += 1

print(
    f"Qualifying overlap pairs: {pair_count:,}",
    flush=True,
)


# ============================================================
# STEP 4: SAVE OVERLAP PAIRS 
# ============================================================

print(
    "\nSTEP 5: Saving overlap pairs...",
    flush=True,
)

pairs_array = np.lib.format.open_memmap(
    PAIRS_FILE,
    mode="w+",
    dtype=PAIR_DTYPE,
    shape=(pair_count,),
)

pair_position = 0

for i, j, ratio in iterate_qualifying_pairs():

    pairs_array[pair_position] = (
        int(chroms[i]),
        int(starts[i]),
        int(ends[i]),
        int(starts[j]),
        int(ends[j]),
        ratio,
    )

    pair_position += 1


    if pair_position % 1_000_000 == 0:

        print(
            f"Processed {pair_position:,}/{pair_count:,} pairs",
            flush=True,
        )

pairs_array.flush()

del pairs_array

gc.collect()

print(f"Saved overlap pairs: {PAIRS_FILE}", flush=True)


# ============================================================
# STEP 5: BUILD THE PRESENCE MATRIX ON DISK
# ============================================================

print(
    "\nSTEP 7: Building the presence matrix...",
    flush=True,
)

presence_matrix = np.lib.format.open_memmap(
    PRESENCE_FILE,
    mode="w+",
    dtype=np.uint8,
    shape=(len(files), n_segments),
)

for sample_index, path in enumerate(files):

    print(
        f"[Presence {sample_index + 1}/{len(files)}] "
        f"{os.path.basename(path)}",
        flush=True,
    )

    row = presence_matrix[sample_index]

    # Ensure the entire row is initialized.
    row[:] = 0

    for intervals in read_bed_chunks(path):

        sample_keys = make_keys(intervals)

        # Map intervals to columns without a huge Python dictionary.
        indices = np.searchsorted(union_keys, sample_keys)

        # Verify that every input interval exists in the union.
        if np.any(indices >= n_segments):

            raise RuntimeError(
                f"An interval was not found in the union: {path}"
            )

        if not np.all(union_keys[indices] == sample_keys):

            raise RuntimeError(
                f"Interval-to-column mapping failed for {path}"
            )

        row[indices] = 1

        del intervals, sample_keys, indices

    presence_matrix.flush()

    gc.collect()


del presence_matrix

gc.collect()

print(f"Saved presence matrix: {PRESENCE_FILE}", flush=True)


# ============================================================
# STEP 6: CREATE THE CORRECTED PRESENCE MATRIX
#         WITHOUT TRANSITIVE PROPAGATION
# ============================================================

print(
    "\nSTEP 8: Preparing direct representing-pair indices...",
    flush=True,
)

# Map the coordinates in representingPairs.npy to the corresponding
# columns in the union. Save the resulting indices on disk so this
# mapping is done only once, not once per sample.
#
# This temporary array has shape (pair_count, 2) and dtype int32.
# It is memory-mapped to avoid holding the entire array in RAM.

pairs = np.load(
    PAIRS_FILE,
    mmap_mode="r",
)

pair_indices = np.lib.format.open_memmap(
    PAIR_INDICES_FILE,
    mode="w+",
    dtype=np.int32,
    shape=(pair_count, 2),
)

for chunk_start in range(0, pair_count, CHUNK_SIZE):

    chunk_end = min(
        chunk_start + CHUNK_SIZE,
        pair_count,
    )

    pair_chunk = pairs[chunk_start:chunk_end]

    # Map endpoint A to the union index.
    keys_A = make_pair_endpoint_keys(pair_chunk, "A")
    indices_A = np.searchsorted(union_keys, keys_A)

    if np.any(indices_A >= n_segments):
        raise RuntimeError(
            "A representing-pair endpoint was not found in the union."
        )

    if not np.all(union_keys[indices_A] == keys_A):
        raise RuntimeError(
            "Representing-pair endpoint A mapping failed."
        )

    # Map endpoint B to the union index.
    keys_B = make_pair_endpoint_keys(pair_chunk, "B")
    indices_B = np.searchsorted(union_keys, keys_B)

    if np.any(indices_B >= n_segments):
        raise RuntimeError(
            "A representing-pair endpoint was not found in the union."
        )

    if not np.all(union_keys[indices_B] == keys_B):
        raise RuntimeError(
            "Representing-pair endpoint B mapping failed."
        )

    pair_indices[chunk_start:chunk_end, 0] = indices_A
    pair_indices[chunk_start:chunk_end, 1] = indices_B

    if chunk_end % 1_000_000 < CHUNK_SIZE:
        print(
            f"Mapped {chunk_end:,}/{pair_count:,} pairs",
            flush=True,
        )

    del (
        pair_chunk,
        keys_A,
        keys_B,
        indices_A,
        indices_B,
    )

pair_indices.flush()

del pairs
gc.collect()

print(
    f"Saved temporary pair indices: {PAIR_INDICES_FILE}",
    flush=True,
)


print(
    "\nSTEP 8: Creating corrected presence matrix...",
    flush=True,
)

presence_matrix = np.load(
    PRESENCE_FILE,
    mmap_mode="r",
)

pair_indices = np.load(
    PAIR_INDICES_FILE,
    mmap_mode="r",
)

corrected_matrix = np.lib.format.open_memmap(
    CORRECTED_FILE,
    mode="w+",
    dtype=np.uint8,
    shape=presence_matrix.shape,
)

for sample_index, path in enumerate(files):

    print(
        f"[Correction {sample_index + 1}/{len(files)}] "
        f"{os.path.basename(path)}",
        flush=True,
    )

    # This row is the immutable source of evidence for correction.
    original_row = presence_matrix[sample_index]

    # Start with the original binary presence values.
    corrected_row = corrected_matrix[sample_index]
    corrected_row[:] = original_row

    # Process each direct qualifying pair independently.
    for chunk_start in range(0, pair_count, CHUNK_SIZE):

        chunk_end = min(
            chunk_start + CHUNK_SIZE,
            pair_count,
        )

        pair_chunk = pair_indices[chunk_start:chunk_end]

        indices_A = pair_chunk[:, 0]
        indices_B = pair_chunk[:, 1]

        # IMPORTANT:
        # Determine pair presence exclusively from the ORIGINAL row.
        # Corrected values never become evidence for another correction.
        pair_present = (
            (original_row[indices_A] == 1)
            | (original_row[indices_B] == 1)
        )

        # If either endpoint was originally present, both endpoints
        # are present in the corrected matrix.
        #
        # This is a direct one-hop correction. No connected-component
        # roots or transitive propagation are used here.
        corrected_row[indices_A[pair_present]] = 1
        corrected_row[indices_B[pair_present]] = 1

        del (
            pair_chunk,
            indices_A,
            indices_B,
            pair_present,
        )

    # Count the number of newly added presences.
    corrected_cells = np.count_nonzero(
        (original_row == 0) & (corrected_row == 1)
    )

    print(
        f"    Newly added presences: {corrected_cells:,}",
        flush=True,
    )

    corrected_matrix.flush()

    del original_row, corrected_row

    gc.collect()


del presence_matrix, corrected_matrix, pair_indices
gc.collect()

# Remove the temporary index array after correction is complete.
if os.path.exists(PAIR_INDICES_FILE):
    os.remove(PAIR_INDICES_FILE)

gc.collect()


# ============================================================
# STEP 7: SUMMARY
# ============================================================

print("\n" + "=" * 60, flush=True)
print("SEGMENTOME CORRECTION COMPLETED", flush=True)
print("=" * 60, flush=True)

print(f"Input samples:       {len(files):,}", flush=True)
print(f"Unique intervals:    {n_segments:,}", flush=True)
print(f"Qualifying pairs:    {pair_count:,}", flush=True)
print(f"Overlap threshold:   {OVERLAP_THRESHOLD}", flush=True)

print("\nCorrection method:", flush=True)
print("  Direct qualifying pairs only", flush=True)
print("  Original presence values used as evidence", flush=True)
print("  No transitive propagation", flush=True)

print("\nOutput files:", flush=True)
print(f"  {UNION_FILE}", flush=True)
print(f"  {PAIRS_FILE}", flush=True)
print(f"  {PRESENCE_FILE}", flush=True)
print(f"  {CORRECTED_FILE}", flush=True)

print("\nAll outputs are saved in the current directory.", flush=True)
