import numpy as np
import pandas as pd
import argparse
import subprocess
import os

# Total length (bp) of the autosomal (chr1-22) annotations used as
# denominators of the overlap metrics. Computed in
# analysis/03_randomization_overlap/annotation_summary.ipynb from
# cpgIslandExt.txt (UCSC, hg19) and cCRE.hg19.bed (ENCODE SCREEN Registry V4).

CPG_TOTAL_BP = 20304026
PLS_TOTAL_BP = 12995150
PELS_TOTAL_BP = 61922425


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
        sep="\t",
        header=None,
        usecols=[0, 1, 2, 3]
    )

    segments.columns = [
        "chrom",
        "start",
        "end",
        "state"
    ]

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
        sep="\t",
        header=False,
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


def run_bedtools(SEGMENTS):
    with open("Overlap_CpG_Randomized.bed", "w") as f:
        subprocess.run(
            [
                "bedtools", "intersect",
                "-b", SEGMENTS,
                "-a", "cpgIslandInter.bed",
                "-wao"
            ],
            stdout=f,
            check=True
        )

    with open("Overlap_cCRE_Randomized.bed", "w") as f:
        subprocess.run(
            [
                "bedtools", "intersect",
                "-b", SEGMENTS,
                "-a", "cCRE.hg19.bed",
                "-wao"
            ],
            stdout=f,
            check=True
        )
    return

def remove_temporary_files(SEGMENTS):
    print("Removing temporary files...")
    for file in [
        SEGMENTS,
        "Overlap_CpG_Randomized.bed",
        "Overlap_cCRE_Randomized.bed"
    ]:
        if os.path.exists(file):
            os.remove(file)

def extract_statistics(random_bed):
    run_bedtools(random_bed)
    print("Analyzing the Output...")
    chromosomes = ["chr"+str(i) for i in range(1,23)]
    results = []

    overlap_cpg_random = pd.read_csv("Overlap_CpG_Randomized.bed", sep="\t", names=range(1,8))
    overlap_cpg_random = overlap_cpg_random[overlap_cpg_random[1].isin(chromosomes)]
    best_overlap_cpg_random = overlap_cpg_random.loc[overlap_cpg_random.groupby([1, 2, 3])[7].idxmax()].reset_index(drop=True)
    results.append(best_overlap_cpg_random[7].sum() / CPG_TOTAL_BP)
    results.append(best_overlap_cpg_random[7].sum()/((best_overlap_cpg_random[6]-best_overlap_cpg_random[5]).sum()+
         (best_overlap_cpg_random[3]-best_overlap_cpg_random[2]).sum()-best_overlap_cpg_random[7].sum()))
    results.append(best_overlap_cpg_random[best_overlap_cpg_random[7]!=0].shape[0]/best_overlap_cpg_random[7].shape[0])
    best_overlap_cpg_random[8] = best_overlap_cpg_random[7] / (best_overlap_cpg_random[3] - best_overlap_cpg_random[2])
    best_overlap_cpg_random[9] = best_overlap_cpg_random[7] / (best_overlap_cpg_random[6] - best_overlap_cpg_random[5])
    best_overlap_cpg_random[10] = (best_overlap_cpg_random[6] - best_overlap_cpg_random[5]) / (best_overlap_cpg_random[3] - best_overlap_cpg_random[2])
    best_overlap_cpg_random["annotation_len"] = best_overlap_cpg_random[3] - best_overlap_cpg_random[2]
    best_overlap_cpg_random["segment_len"] = best_overlap_cpg_random[6] - best_overlap_cpg_random[5]
    best_overlap_cpg_random["jaccard"] = (
        best_overlap_cpg_random[7] /
        (best_overlap_cpg_random["annotation_len"] + best_overlap_cpg_random["segment_len"] - best_overlap_cpg_random[7])
    )
    results.append(best_overlap_cpg_random[8].mean())
    results.append(best_overlap_cpg_random[9].mean())
    results.append(best_overlap_cpg_random["jaccard"].mean())

    overlap_cre_random = pd.read_csv("Overlap_cCRE_Randomized.bed", sep="\t", names=range(1,11))
    overlap_cre_random = overlap_cre_random[overlap_cre_random[1].isin(chromosomes)]
    overlap_pls_random = overlap_cre_random[overlap_cre_random[6]=="PLS"]
    best_overlap_pls_random = overlap_pls_random.loc[overlap_pls_random.groupby([1, 2, 3])[10].idxmax()].reset_index(drop=True)
    results.append(best_overlap_pls_random[10].sum() / PLS_TOTAL_BP)
    results.append(best_overlap_pls_random[10].sum()/((best_overlap_pls_random[9]-best_overlap_pls_random[8]).sum()+
         (best_overlap_pls_random[3]-best_overlap_pls_random[2]).sum()-best_overlap_pls_random[10].sum()))
    results.append(best_overlap_pls_random[best_overlap_pls_random[10]!=0].shape[0]/best_overlap_pls_random[10].shape[0])
    best_overlap_pls_random[11] = best_overlap_pls_random[10] / (best_overlap_pls_random[3] - best_overlap_pls_random[2])
    best_overlap_pls_random[12] = best_overlap_pls_random[10] / (best_overlap_pls_random[9] - best_overlap_pls_random[8])
    best_overlap_pls_random[13] = (best_overlap_pls_random[9]-best_overlap_pls_random[8]) / (best_overlap_pls_random[3]-best_overlap_pls_random[2])
    best_overlap_pls_random["annotation_len"] = best_overlap_pls_random[3] - best_overlap_pls_random[2]
    best_overlap_pls_random["segment_len"] = best_overlap_pls_random[9] - best_overlap_pls_random[8]
    best_overlap_pls_random["jaccard"] = (
        best_overlap_pls_random[10] /
        (best_overlap_pls_random["annotation_len"] + best_overlap_pls_random["segment_len"] - best_overlap_pls_random[10])
    )
    results.append(best_overlap_pls_random[11].mean())
    results.append(best_overlap_pls_random[12].mean())
    results.append(best_overlap_pls_random["jaccard"].mean())

    overlap_pels_random = overlap_cre_random[overlap_cre_random[6]=="pELS"]
    best_overlap_pels_random = overlap_pels_random.loc[overlap_pels_random.groupby([1, 2, 3])[10].idxmax()].reset_index(drop=True)
    results.append(best_overlap_pels_random[10].sum() / PELS_TOTAL_BP)
    results.append(best_overlap_pels_random[10].sum()/((best_overlap_pels_random[9]-best_overlap_pels_random[8]).sum()+
         (best_overlap_pels_random[3]-best_overlap_pels_random[2]).sum()-best_overlap_pels_random[10].sum()))
    results.append(best_overlap_pels_random[best_overlap_pels_random[10]!=0].shape[0]/best_overlap_pels_random[10].shape[0])
    best_overlap_pels_random[11] = best_overlap_pels_random[10] / (best_overlap_pels_random[3] - best_overlap_pels_random[2])
    best_overlap_pels_random[12] = best_overlap_pels_random[10] / (best_overlap_pels_random[9] - best_overlap_pels_random[8])
    best_overlap_pels_random[13] = (best_overlap_pels_random[9]-best_overlap_pels_random[8]) / (best_overlap_pels_random[3]-best_overlap_pels_random[2])
    best_overlap_pels_random["annotation_len"] = best_overlap_pels_random[3] - best_overlap_pels_random[2]
    best_overlap_pels_random["segment_len"] = best_overlap_pels_random[9] - best_overlap_pels_random[8]
    best_overlap_pels_random["jaccard"] = (
        best_overlap_pels_random[10] /
        (best_overlap_pels_random["annotation_len"] + best_overlap_pels_random["segment_len"] - best_overlap_pels_random[10])
    )
    results.append(best_overlap_pels_random[11].mean())
    results.append(best_overlap_pels_random[12].mean())
    results.append(best_overlap_pels_random["jaccard"].mean())

    return results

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

    metrics = [
        "CpG Island Global Coverage",
        "CpG Island Global Jaccard",
        "CpG Island Feature Recall",
        "CpG Island Mean Coverage",
        "CpG Island Mean Precision",
        "CpG Island Mean Jaccard",
        "Promoter Global Coverage",
        "Promoter Global Jaccard",
        "Promoter Feature Recall",
        "Promoter Mean Coverage",
        "Promoter Mean Precision",
        "Promoter Mean Jaccard",
        "Enhancer Global Coverage",
        "Enhancer Global Jaccard",
        "Enhancer Feature recall",
        "Enhancer Mean Coverage",
        "Enhancer Mean Precision",
        "Enhancer Mean Jaccard"
    ]
    df = pd.DataFrame(columns=metrics)

    for i in range(args.n):
        print(
            f"\nRandom Segmentation: {i+1}"
        )

        create_random_segmentation(
            segments_bed=args.segments_bed,
            callable_bed=args.callable_bed,
            output_bed="Segments_random_"+str(i+1)+".bed",
            seed=i+42
        )
        results = extract_statistics("Segments_random_"+str(i+1)+".bed")
        df.loc[len(df)] = results

        remove_temporary_files("Segments_random_"+str(i+1)+".bed")

    df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
