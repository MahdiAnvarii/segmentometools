# Analysis code of the Segmentome paper

This folder contains the code behind the results, figures and tables of

> Anvari M, Torki N, Mehrmohamadi M. *The Segmentome: a novel representation of the DNA
> methylome identified by a Bayesian HMM framework.* bioRxiv, 2026.
> doi:10.64898/2026.11.01.763464

The code is provided as it was run for the paper. To segment new samples, use the
`segmentometools` package in the root of this repository: `segmentometools segment`
reproduces the segmentome profiles of the paper exactly, and `segmentometools train`
trains models with the same procedure. The analysis code here is not needed for that.

## Contents

| Folder | Paper | Figures and tables |
|---|---|---|
| [`01_model_training`](01_model_training) | 2.3–2.6 | Figure 1B–D |
| [`02_window_state_statistics`](02_window_state_statistics) | 3.1 | Figure 2B, Supplementary Figures S1–S3, Supplementary Table S1 |
| [`03_randomization_overlap`](03_randomization_overlap) | 2.7–2.8 | Figure 2C–D, Supplementary Table S2 |
| [`04_replicates`](04_replicates) | 2.9 | Figure 2E–F, Supplementary Figures S4–S5, Supplementary Table S3 |
| [`05_presence_matrix`](05_presence_matrix) | 2.10 | Supplementary Figure S6 |
| [`06_clustering`](06_clustering) | 2.11 | Figure 3 |
| [`07_biomarkers`](07_biomarkers) | 2.12 | Figure 4 |
| [`08_annotation`](08_annotation) | 2.13.1–2.13.2 | Figure 5A, Supplementary Figure S7, Supplementary Table S4 |
| [`09_example_loci`](09_example_loci) | 2.13.3–2.13.4 | Figure 5B–E |
| [`10_cfDNA_deconvolution`](10_cfDNA_deconvolution) | 2.14 | Figure 6 |

The folders follow the order of the analysis: each one uses outputs of the folders
before it.

### 01_model_training — segmentation (Sections 2.3–2.6)

| File | |
|---|---|
| `callable_region.ipynb` | WGBS-callable region of each autosome (first to last CpG of the wgbstools hg19 CpG index) → `callable_wgbs.bed` |
| `train_hmm_chr22.ipynb` | Training of one chromosome (chr22) on GSM5652222, with all intermediate results: windows, features, MAP-EM, Viterbi decoding, segments |
| `train_hmm_whole_genome.py` | The same training for chr1–chr22 → `chrN/Model_3.pkl`, `chrN/Segments_3.bed`, `chrN/Data_3.csv` |
| `decode_hmm.py` | Segmentation of any sample with the 22 trained models: `python3 decode_hmm.py SAMPLE.csv` → `chrN/Segments_SAMPLE.bed` |

Both scripts are run from a folder that contains `callable_wgbs.bed` and one folder per
chromosome, `chr1/ … chr22/`. Each chromosome folder holds, for each sample, the PAT
data of that chromosome in three forms:

* `SAMPLE.csv`: the PAT file as CSV (`chrom,cpg_index,methylation_pattern,count`);
* `SAMPLE.bed`: methylated and total read counts per covered CpG (`chrom, cpg_index, methylated, coverage`, with a header line);
* `SAMPLE_wgbstools.bed`: the same CpGs from `wgbstools pat2beta` and `wgbstools beta2bed` (hg19), whose counts are capped at 255.

All samples were decoded with the models trained on GSM5652222. Segment coordinates are
0-based starts and inclusive ends (length = end − start + 1).

### 02_window_state_statistics — windows and states (Section 3.1)

| File | |
|---|---|
| `window_state_statistics.ipynb` | Window features and their distributions per state (Supplementary Figures S2–S3, Supplementary Table S1) |
| `segment_coverage.ipynb` | Chromosome sizes, callable regions and the part covered by segments (Supplementary Figure S1) |

### 03_randomization_overlap — overlap with annotations (Sections 2.7–2.8)

| File | |
|---|---|
| `intersect_annotation.sh` | `bedtools intersect` of a segmentation with CpG islands and ENCODE cCREs: `bash intersect_annotation.sh SEGMENTS.bed CPG.bed CCRE.bed SUFFIX` |
| `observed_overlap.ipynb` | Overlap metrics of the GSM5652222 segments; Kolmogorov–Smirnov and Mann–Whitney tests against one randomized segmentation (Figure 2C) |
| `random_segmentation.py` | 1,000 randomized segmentations (seeds 42 + i) and their overlap metrics → `Randomization_result.csv`. Run with `-n 1000` |
| `one_random_segmentation.py` | The first of these randomized segmentations (seed 42), kept as a file for the tests above |
| `emperical_statistics.ipynb` | Fold changes and empirical P values, P = (1 + Σ)/1,001 (Figure 2D, Supplementary Table S2) |
| `annotation_summary.ipynb` | Numbers and total lengths of the autosomal CpG islands, PLS and pELS (the denominators of the overlap metrics) |
| `Randomization_result.csv` | Metrics of the 1,000 randomized segmentations |

### 04_replicates — biological replicates (Section 2.9)

| File | |
|---|---|
| `window_concordance.ipynb` | Windows shared by the four oligodendrocyte samples (Figure 2E, Supplementary Figure S4) |
| `segment_concordance.ipynb` | Base pairs of the GSM5652222 segments covered by segments of the same, an adjacent or the opposite state in each replicate (Supplementary Figure S5) |
| `replicate_metrics.ipynb` | Overlap metrics of the four samples (Figure 2F, Supplementary Table S3); reads `results.csv` |

### 05_presence_matrix — segmentome atlas (Section 2.10)

| File | |
|---|---|
| `build_presence_matrix.py` | Union of the segments of the 207 samples, pairs of segments with overlap ≥ 0.9 of the longer one, and the binary and corrected presence matrices |
| `representation_stats.py` | Lengths of the paired segments and the groups they form |
| `cumulative_segments.ipynb` | Number of distinct segments as samples are added (Supplementary Figure S6) |

### 06_clustering — cell-type clustering (Section 2.11)

| File | |
|---|---|
| `distance_all_features.py` | Euclidean distances between samples on all segments of the corrected presence matrix |
| `Clustering.ipynb` | The 28,003 most variable segments, UMAP, hierarchical clustering (complete linkage) and its agreement with the cell types: ARI 0.55, AMI 0.72, purity 0.80 (Figure 3) |

### 07_biomarkers — biomarker discovery (Section 2.12)

Run in this order:

| File | |
|---|---|
| `grouped_presence.py` | Prevalence of each segment in each of the 39 cell types |
| `select_biomarkers.py` | Candidate biomarkers: target prevalence ≥ 70%, background prevalence (mean over the other 38 cell types) ≤ 2%, prevalence ≤ 20% in every other cell type |
| `rank_top_n.py` | Top 25 and top 250 candidates per cell type |
| `biomarker_presence.py` | Presence matrix of the top-25 biomarkers (used in Figure 3) |
| `random_controls.py`, `run_all_random_biomarkers.sh` | Randomized control segments of the same lengths, one set per cell type |
| `beta_values.py` | Mean β-values of the biomarkers and the controls in target and background samples |
| `fold_change_comparison.ipynb` | Comparison with the controls and with the biomarkers of Loyfer et al. (Figure 4) |

### 08_annotation — genomic annotation (Sections 2.13.1–2.13.2)

Run in this order:

| File | |
|---|---|
| `build_reference.sh` | GENCODE v19 classes: promoters (TSS −1,500/+500 bp, strand-aware), 5′ and 3′ UTRs, CDS, other exons, introns, intergenic regions |
| `biomarker_methylation_state.ipynb` | State of each top-250 biomarker in every sample that carries it; lists per state |
| `annotate_genic.sh` | Class covering the most bases of each biomarker, and the nearest gene |
| `build_intergenic_features.sh` | Intergenic features: cCRE classes, orphan CpG islands, repeat classes, phastCons elements |
| `annotate_intergenic.sh` | Feature covering the most bases of each intergenic biomarker |
| `annotation_report.ipynb` | Counts and percentages per class and cell type (Figure 5A, Supplementary Figure S7, Supplementary Table S4) |

### 09_example_loci — example loci (Sections 2.13.3–2.13.4)

| File | |
|---|---|
| `segment_visualization.ipynb` | NFKBID (hepatocytes) and MYLK3 (cardiomyocytes): segmentome profiles in 50-bp bins, the hepatocyte-specific edge, CpG counts, ChIP-seq peaks, JASPAR motif scan, HPA single-cell expression and GTEx transcript use (Figure 5B–E) |

The two loci were chosen by inspecting the ranked biomarker lists of `08_annotation`.

### 10_cfDNA_deconvolution — cell-free DNA (Section 2.14)

| File | |
|---|---|
| `biomarker_counts.py` | Number of biomarkers of each cell type found in each cfDNA and WBC segmentome profile |
| `signature_matrix.ipynb` | Normalized signature matrix of the 23 cfDNA and 23 WBC samples (Figure 6) |

## Data

The analysis uses public data only:

| Data | Source |
|---|---|
| WGBS atlas, 207 samples (PAT files, hg19) | GEO GSE186458 (Loyfer et al., 2023) |
| cfDNA and WBC samples | GEO GSE186458, GSM6810003–GSM6810025 (cfDNA) and GSM6810026–GSM6810048 (WBC) |
| hg19 CpG index | wgbstools (`init_genome hg19`) |
| CpG islands, RepeatMasker, phastCons 46-way elements | UCSC Genome Browser, hg19 |
| Candidate cis-regulatory elements | ENCODE SCREEN Registry V4, hg19 |
| Gene annotation | GENCODE v19 |
| ChIP-seq peaks | ReMap 2022, ENCODE TFBS clusters; GEO GSE85628 |
| Motifs | JASPAR 2024 |
| Single-cell expression | Human Protein Atlas v26.0 |
| Transcript expression | GTEx v8 |

The segmentome profiles of the 207 atlas samples and of the cfDNA and WBC samples, the
presence matrices and the biomarker lists are archived at Zenodo (doi: XXXX).

Paths to input files are set at the top of each script and notebook; change them to
the locations of your copies.

## Samples

| File | |
|---|---|
| [`samples/atlas_samples.tsv`](samples/atlas_samples.tsv) | The 207 atlas samples: GEO accession and title, sample name, cell type (39) and group |
| [`samples/cfdna_wbc_samples.tsv`](samples/cfdna_wbc_samples.tsv) | The 23 cfDNA and 23 WBC samples, with the donor of each |

## Requirements

Python 3.11 or newer with the packages in [`requirements.txt`](requirements.txt), and
[bedtools](https://bedtools.readthedocs.io) and [wgbstools](https://github.com/nloyfer/wgbs_tools)
for the shell scripts.

## License

MIT, as the rest of the repository.
