# segmentometools

**segmentometools** computes the *segmentome profile* of a whole-genome bisulfite
sequencing (WGBS) sample: its methylome divided into **unmethylated**, **transition** and
**methylated** segments, as described in

> Anvari M, Torki N, Mehrmohamadi M. *The Segmentome: a novel representation of the DNA
> methylome identified by a Bayesian HMM framework.* bioRxiv, 2026.
> doi:10.64898/2026.11.01.763464

By default all samples are segmented with the same published models, so segmentome
profiles of different samples can be compared directly. You can also train your own
models on your own data with the same procedure.

## Installation

```bash
pip install git+https://github.com/MahdiAnvarii/segmentometools.git
```

Python 3.9 or newer. The published models and the hg19 CpG reference are included.

## Segmenting samples

```bash
segmentometools segment sample.pat.gz
```

This writes `sample.segmentome.tsv` to the current folder. Several samples can be given at
once:

```bash
segmentometools segment *.pat.gz -o segmentomes/
```

| Option | |
|---|---|
| `-o`, `--outdir` | output folder (default: current folder) |
| `-n`, `--name` | sample name, if different from the file name (single input only) |
| `--model` | a model folder made with `segmentometools train` (default: the published models) |
| `--chroms` | chromosomes to segment, e.g. `chr21,chr22` (default: all chromosomes of the model) |

`segmentometools sample.pat.gz`, without `segment`, does the same, as in version 1.0.

### Input

A PAT file of one sample, as produced by
[wgbstools](https://github.com/nloyfer/wgbs_tools) for the **hg19** genome (`.pat` or
`.pat.gz`). PAT files of many tissues and cell types are available, for example, from the
human methylome atlas (GEO: GSE186458).

### Output

A tab-separated table with one line per segment:

```
#model: published hg19 models (trained on GSM5652222)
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
intervals (end not included) need `end + 1`. Lines starting with `#` describe the file:
the models used and, if any, the chromosomes the models do not cover.

## Training your own models

```bash
segmentometools train mysample.pat.gz
segmentometools segment other.pat.gz --model mysample.segmentome_model/
```

`train` fits the chromosome models to one PAT file with the procedure of the published
models (Section 2.5 of the paper). It creates a new folder, `mysample.segmentome_model/`
(numbered `_2`, `_3`, ... if that name exists), containing

* `chr1.json` ... `chr22.json`: the models, in the format of the published ones
* `training_log.txt`: the log-likelihood and parameters of every iteration
* `model_info.json`: input, settings, software versions and a summary per chromosome

| Option | |
|---|---|
| `-o`, `--outdir` | name of the new model folder |
| `-n`, `--name` | sample name, if different from the file name |
| `--chroms` | chromosomes to train, e.g. `chr21,chr22` (default: chr1-chr22) |
| `--max-iter` | maximum number of EM iterations (default: 50) |
| `--seed` | random seed of the initialisation (default: 42) |
| `--threads` | number of chromosomes trained in parallel (default: 1) |
| `--verbose` | also print the per-iteration log |

Training a whole genome takes several hours on one core (about half an hour for chr1);
`--threads` shortens this. Chromosomes with fewer than 100 modelled windows are skipped.

Segments obtained with your own models are not comparable with those of the published
models, or with the segmentome atlas and biomarkers of the paper.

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
   hidden Markov model. The published models were trained on the oligodendrocyte
   methylome GSM5652222.
5. Adjacent windows in the same state, at most 1,000 bp apart, are merged into segments.

The models are trained by maximum a posteriori expectation-maximisation: k-means
initialisation, zero-and-one-inflated Beta emissions for methylation fraction and local
CpG correlation, a zero-inflated Gamma for entropy and a Poisson for the number of CpGs,
a Dirichlet prior favouring self-transitions, and convergence when the log-likelihood
improves by less than 10<sup>-6</sup> (relative) between iterations.

## Reproducibility

segmentometools implements the models and procedure that produced the segmentome
profiles of the paper. How the bundled model and reference files were derived, and how
segmentation and training were checked against the original analysis, is documented in
[`dev/`](dev/README.md).

## Citation

If you use segmentometools, please cite the paper above (see also `CITATION.cff`).
The software is archived at Zenodo, doi:10.5281/zenodo.24860476 (version 1.0.0).

## License

MIT
