import os
import glob
import numpy as np
import pandas as pd

# Load the sample-level corrected presence matrix
matrix = np.load(
    "corrected_presence_matrix.npy",
    mmap_mode="r"
)

# Load the original segment order
segments = np.load(
    "combinedSegmentomeSets.npy",
    mmap_mode="r"
)

assert matrix.shape[1] == len(segments), (
    f"Matrix has {matrix.shape[1]:,} columns, "
    f"but segments has {len(segments):,} entries."
)

# Read all top-100 biomarker CSVs
csv_files = glob.glob(
    os.path.join("biomarker", "top25", "*_biomarkers.csv")
)

# Map each genomic segment to its column index
segment_to_index = {
    (str(chrom), int(start), int(end)): i
    for i, (chrom, start, end) in enumerate(segments)
}

# Collect unique biomarker segments
biomarker_indices = set()

for file in csv_files:
    df = pd.read_csv(file)

    for chrom, start, end in zip(
        df["chrom"], df["start"], df["end"]
    ):
        key = (str(chrom), int(start), int(end))

        if key not in segment_to_index:
            raise ValueError(
                f"Segment not found in combinedSegmentomeSets.npy: {key}"
            )

        biomarker_indices.add(segment_to_index[key])

# Preserve the original segment order
biomarker_indices = np.array(
    sorted(biomarker_indices),
    dtype=np.int64
)

# Create readable column names: chrom:start-end
biomarker_names = [
    f"{segments[i][0]}:{segments[i][1]}-{segments[i][2]}"
    for i in biomarker_indices
]

print(f"Number of biomarker CSV files: {len(csv_files)}")
print(f"Unique biomarker segments: {len(biomarker_indices):,}")

# Extract sample-level binary presence values
biomarker_presence_matrix = np.asarray(
    matrix[:, biomarker_indices],
    dtype=np.uint8
)

# Save the matrix as NPY
np.save(
    "biomarker_presence_matrix.npy",
    biomarker_presence_matrix
)

# Save corresponding column names separately
np.save(
    "biomarker_presence_matrix_columns.npy",
    np.array(biomarker_names, dtype=str)
)

print("\nFinished.")
print("Output: biomarker_presence_matrix.npy")
print("Column names: biomarker_presence_matrix_columns.npy")
print("Matrix shape:", biomarker_presence_matrix.shape)
print("Data type:", biomarker_presence_matrix.dtype)
print("Number of samples:", biomarker_presence_matrix.shape[0])
print("Number of biomarkers:", biomarker_presence_matrix.shape[1])
