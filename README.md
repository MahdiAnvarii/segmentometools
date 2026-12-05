# segmentometools

**segmentometools** computes the *segmentome profile* of a whole-genome bisulfite
sequencing (WGBS) sample: its methylome divided into **unmethylated**, **transition** and
**methylated** segments, as described in

> Anvari M, Torki N, Mehrmohamadi M. *The Segmentome: a novel representation of the DNA
> methylome identified by a Bayesian HMM framework.* bioRxiv, 2026.

All samples are segmented with the same pretrained models, so segmentome profiles of
different samples can be compared directly.

## Installation

```bash
pip install git+https://github.com/MahdiAnvarii/segmentometools.git
```

Python 3.9 or newer. The pretrained models and the hg19 CpG reference are included.

## Usage

```bash
segmentometools sample.pat.gz
```

This writes `sample.segmentome.tsv` to the current folder. Several samples can be given at
once:

```bash
segmentometools *.pat.gz -o segmentomes/
```

| Option | |
|---|---|
| `-o`, `--outdir` | output folder (default: current folder) |
| `-n`, `--name` | sample name, if different from the file name (single input only) |

### Input

A PAT file of one sample, as produced by
[wgbstools](https://github.com/nloyfer/wgbs_tools) for the **hg19** genome (`.pat` or
`.pat.gz`). PAT files of many tissues and cell types are available, for example, from the
human methylome atlas (GEO: GSE186458).

### Output

A tab-separated table with one line per segment:

```
#chrom  start     end       state         sample
chr21   9411701   9411750   transition    sample
chr21   9411951   9417650   methylated    sample
```

| Column | |
|---|---|
| `chrom` | chr1-chr22 |
| `start` | first base of the segment, 0-based |
| `end` | last base of the segment, **inclusive** (segment length = end - start + 1) |
| `state` | `unmethylated`, `transition` or `methylated` |
| `sample` | sample name |

These are the coordinates used throughout the paper. Tools that expect standard BED
intervals (end not included) need `end + 1`.

## Method

For every autosome:

1. Methylated and unmethylated calls are counted per CpG from the read patterns. CpGs with
   coverage above 255 are scaled to 255, as in wgbstools beta files.
2. The chromosome is divided into consecutive 50-bp windows, starting at its first CpG.
   Windows with at least two covered CpGs are kept.
3. Four features are computed per window: methylation fraction, read-pattern entropy,
   local CpG correlation, and number of CpGs. A window needs at least one read covering two
   or more of its CpGs.
4. Windows are assigned to the most probable state sequence (Viterbi) of the chromosome's
   hidden Markov model. The 22 models were trained on the oligodendrocyte methylome
   GSM5652222 (Section 2.5 of the paper).
5. Adjacent windows in the same state, at most 1,000 bp apart, are merged into segments.

## Reproducibility

segmentometools implements the models and procedure that produced the segmentome
profiles of the paper. How the bundled model and reference files were derived, and how
the output was checked against the original analysis, is documented in
[`dev/`](dev/README.md).

## Citation

If you use segmentometools, please cite the paper above (see also `CITATION.cff`).

## License

MIT
