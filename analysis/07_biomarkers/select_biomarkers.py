import os
import numpy as np
import pandas as pd

matrix = np.load("corrected_grouped_presence_matrix.npy", mmap_mode="r")
segments = np.load("combinedSegmentomeSets.npy", mmap_mode="r")
metadata = pd.read_csv("../samplesMetadata.csv", header=None)

groups = metadata.iloc[:, 1].to_numpy()
unique_groups = pd.unique(groups)

assert matrix.shape[0] == len(unique_groups)
assert matrix.shape[1] == len(segments)

output_dir = "biomarker"
os.makedirs(output_dir, exist_ok=True)

# Clear old CSVs so incorrect results cannot remain
for filename in os.listdir(output_dir):
    if filename.endswith(".csv"):
        os.remove(os.path.join(output_dir, filename))

# Create one output file per group
for group in unique_groups:
    pd.DataFrame(
        columns=[
            "chrom",
            "start",
            "end",
            "Target prevalence",
            "Background prevalence",
            "Maximum other-group prevalence"
        ]
    ).to_csv(
        os.path.join(output_dir, f"{group}_biomarkers.csv"),
        index=False
    )

counts = {group: 0 for group in unique_groups}
chunk_size = 100_000
n_groups, n_segments = matrix.shape

for start in range(0, n_segments, chunk_size):
    end = min(start + chunk_size, n_segments)
    chunk = matrix[:, start:end]

    # Evaluate each group as the target group
    for i, group in enumerate(unique_groups):
        target_prevalence = chunk[i]

        # Condition 1: target prevalence >= 70%
        target_present = target_prevalence >= 0.70

        # Condition 2: pooled background prevalence <= 2%
        other_group_rows = np.arange(n_groups) != i
        background_prevalence = chunk[other_group_rows].mean(axis=0)
        background_rare = background_prevalence <= 0.02

        # Condition 3: maximum individual other-group prevalence <= 20%
        max_other_prevalence = chunk[other_group_rows].max(axis=0)
        other_groups_limited = max_other_prevalence <= 0.20

        # All three conditions must be satisfied
        selected = (
            target_present
            & background_rare
            & other_groups_limited
        )

        indices = np.flatnonzero(selected) + start

        if len(indices):
            selected_segments = np.asarray(segments[indices])

            output_df = pd.DataFrame(
                selected_segments,
                columns=["chrom", "start", "end"]
            )

            output_df["Target prevalence"] = target_prevalence[selected]
            output_df["Background prevalence"] = background_prevalence[selected]
            output_df["Maximum other-group prevalence"] = max_other_prevalence[selected]

            path = os.path.join(
                output_dir, f"{group}_biomarkers.csv"
            )

            output_df.to_csv(
                path,
                mode="a",
                header=False,
                index=False
            )

            counts[group] += len(indices)

    print(f"Processed {end:,}/{n_segments:,}")

print("\nFinished. Biomarker counts:")
for group, count in counts.items():
    print(f"{group}: {count:,}")
