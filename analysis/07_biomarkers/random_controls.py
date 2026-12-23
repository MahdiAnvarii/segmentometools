
import numpy as np
import pandas as pd
import argparse
import subprocess
import os


def create_random_segmentation(
    segments_bed,
    callable_bed,
    output_bed,
    seed=42
):

    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------
    # Read segmentation
    # ---------------------------------------------------------

    segments = pd.read_csv(
    segments_bed,
    sep=",",
    header=0,
    usecols=["chrom", "start", "end"],
    dtype={
        "chrom": str,
        "start": np.int64,
        "end": np.int64
        }
    )

    segments.columns = [
        "chrom",
        "start",
        "end"
    ]

    segments["chrom"] = segments["chrom"].apply(
        lambda x: x if x.startswith("chr") else "chr" + x
    )

    segments["length"] = (
        segments["end"] -
        segments["start"]
    )

    # ---------------------------------------------------------
    # Read callable space
    # ---------------------------------------------------------

    callable_space = pd.read_csv(
        callable_bed,
        sep="\t",
        header=None,
        usecols=[0, 1, 2]
    )

    callable_space.columns = [
        "chrom",
        "start",
        "end"
    ]

    callable_dict = {
        row.chrom: (int(row.start), int(row.end))
        for row in callable_space.itertuples()
    }

    # ---------------------------------------------------------
    # Generate chromosome by chromosome
    # ---------------------------------------------------------

    random_parts = []

    for chrom, group in segments.groupby(
        "chrom",
        sort=False
    ):

        lengths = group["length"].to_numpy(
            dtype=np.int64,
            copy=True
        )

        n = len(lengths)

        callable_start, callable_end = (
            callable_dict[chrom]
        )

        callable_length = (
            callable_end - callable_start
        )

        total_segment_length = lengths.sum()

        free_space = (
            callable_length -
            total_segment_length
        )

        if free_space < 0:
            raise ValueError(
                f"{chrom}: segments occupy "
                f"{total_segment_length:,} bp but "
                f"callable space is only "
                f"{callable_length:,} bp"
            )

        # -----------------------------------------------------
        # Randomize segment order
        # -----------------------------------------------------

        rng.shuffle(lengths)

        # -----------------------------------------------------
        # Randomly distribute free space into N gaps
        # -----------------------------------------------------

        # N random integers summing exactly to free_space
        #
        # We generate N-1 random cut points from:
        #
        #     0 ... free_space
        #
        # and use their sorted values to define the gaps.

        cuts = rng.integers(
            0,
            free_space + 1,
            size=n - 1
        )

        cuts = np.sort(cuts)

        gap_sizes = np.diff(
            np.concatenate(
                ([0], cuts, [free_space])
            )
        )

        # -----------------------------------------------------
        # Construct segments
        # -----------------------------------------------------

        starts = np.empty(
            n,
            dtype=np.int64
        )

        ends = np.empty(
            n,
            dtype=np.int64
        )

        current = callable_start

        for i in range(n):

            current += gap_sizes[i]

            starts[i] = current

            ends[i] = current + lengths[i]

            current = ends[i]

        # -----------------------------------------------------
        # Save
        # -----------------------------------------------------

        chrom_df = pd.DataFrame({
            "chrom": chrom,
            "start": starts,
            "end": ends
        })

        random_parts.append(chrom_df)

        print(
            f"{chrom}: "
            f"{n:,} segments generated"
        )

    # ---------------------------------------------------------
    # Combine
    # ---------------------------------------------------------

    random_segments = pd.concat(
        random_parts,
        ignore_index=True
    )

    # Sort
    random_segments = random_segments.sort_values(
        ["chrom", "start", "end"]
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # Final sanity checks
    # ---------------------------------------------------------

    print("Checking output...")

    # Number
    assert len(random_segments) == len(segments)

    # Length multiset
    real_lengths = np.sort(
        segments["length"].to_numpy()
    )

    random_lengths = np.sort(
        random_segments["end"].to_numpy()
        - random_segments["start"].to_numpy()
    )

    assert np.array_equal(
        real_lengths,
        random_lengths
    )

    # Chromosome counts
    real_counts = (
        segments["chrom"]
        .value_counts()
        .sort_index()
    )

    random_counts = (
        random_segments["chrom"]
        .value_counts()
        .sort_index()
    )

    assert real_counts.equals(
        random_counts
    )

    # Check no overlaps
    for chrom, group in random_segments.groupby(
        "chrom",
        sort=False
    ):

        starts = group["start"].to_numpy()
        ends = group["end"].to_numpy()

        assert np.all(
            starts[1:] >= ends[:-1]
        )

    # Check callable boundaries
    for chrom, group in random_segments.groupby(
        "chrom",
        sort=False
    ):

        callable_start, callable_end = (
            callable_dict[chrom]
        )

        assert group["start"].min() >= callable_start
        assert group["end"].max() <= callable_end

    # ---------------------------------------------------------
    # Write
    # ---------------------------------------------------------

    random_segments.to_csv(
        output_bed,
        index=False
    )

    print("SUCCESS")
    print(
        f"Segments: {len(random_segments):,}"
    )

    print(
        f"Output: {output_bed}"
    )

    return random_segments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "segments_bed"
    )
    parser.add_argument(
        "callable_bed"
    )
    parser.add_argument(
        "-o",
        "--output",
        default="Randomization_result.csv"
    )
    parser.add_argument(
        "-n",
        type=int,
        default=1
    )
    args = parser.parse_args()

    for i in range(args.n):
        print(
            f"\nRandom Segmentation: {i+1}"
        )

        create_random_segmentation(
            segments_bed=args.segments_bed,
            callable_bed=args.callable_bed,
            output_bed=args.output,
            seed=i+42
        )

if __name__ == "__main__":
    main()
