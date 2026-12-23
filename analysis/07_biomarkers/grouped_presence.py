import numpy as np
import pandas as pd

# Load the original matrix without loading it entirely into RAM
presence_matrix = np.load("corrected_presence_matrix.npy", mmap_mode="r")

# Load metadata: column 2 (index 1) contains sample groups
metadata = pd.read_csv("../samplesMetadata.csv", header=None)
groups = metadata.iloc[:, 1].to_numpy()

# Preserve the original group order
unique_groups = pd.unique(groups)
n_groups = len(unique_groups)
n_samples, n_segments = presence_matrix.shape

print(f"Samples: {n_samples}")
print(f"Groups: {n_groups}")
print(f"Segments: {n_segments}")

assert len(groups) == n_samples, "Metadata and matrix row counts do not match."
assert n_groups == 39, f"Expected 39 groups, found {n_groups}."

# Create output matrix on disk as float32 to save memory and storage
grouped_presence_matrix = np.lib.format.open_memmap(
    "corrected_grouped_presence_matrix.npy",
    mode="w+",
    dtype=np.float32,
    shape=(n_groups, n_segments)
)

# Process a manageable number of columns at a time
chunk_size = 100_000

for start in range(0, n_segments, chunk_size):
    end = min(start + chunk_size, n_segments)
    chunk = presence_matrix[:, start:end]

    for i, group in enumerate(unique_groups):
        sample_indices = np.flatnonzero(groups == group)
        grouped_presence_matrix[i, start:end] = (
            chunk[sample_indices].mean(axis=0)
        )

    print(f"Processed {end:,} / {n_segments:,} segments")

grouped_presence_matrix.flush()

print("\nSaved: grouped_presence_matrix.npy")
print("Output shape:", grouped_presence_matrix.shape)
print("Output dtype:", grouped_presence_matrix.dtype)
print("Group order:", unique_groups)
