# Maintainer notes

Files in this folder are not needed to use segmentometools. They document how the
bundled data were made and how the software was checked against the original analysis.

## Bundled data

| File | Made with | Source |
|---|---|---|
| `src/segmentometools/data/hg19/models/chr1.json` ... `chr22.json` | `export_models.py` | the 22 trained HMM objects of the original analysis (`chr*/Model_3.pkl`, trained on GSM5652222) |
| `src/segmentometools/data/hg19/cpg_positions.npz.xz` | `build_reference.py` | hg19 `CpG.bed.gz` of wgbstools |

```bash
python3 dev/export_models.py --models-dir <folder with chr1/ ... chr22/> --out-dir exported
cp exported/models/hg19/chr*.json src/segmentometools/data/hg19/models/
python3 dev/build_reference.py <wgbs_tools>/references/hg19/CpG.bed.gz
```

`export_models.py` checks that every exported number is bit-identical to the model object.
`build_reference.py` checks that the stored positions decode to the input exactly.

## Checks against the original analysis

```bash
# features and states of the training sample, per window
python3 dev/verify_features.py GSM5652222_Oligodendrocytes-Z0000042N.pat.gz exported/reference

# segments of any atlas sample
segmentometools segment SAMPLE.pat.gz
python3 dev/verify_segments.py SAMPLE.segmentome.tsv chr*/Segments_SAMPLE.bed

# training: retrain on GSM5652222 and compare with the published models
segmentometools train GSM5652222_Oligodendrocytes-Z0000042N.pat.gz -o retrained --threads 4
python3 dev/verify_training.py retrained
```

Results:

* Segmentation (version 1.0.0, unchanged since): features and Viterbi states identical for
  all 22 chromosomes of GSM5652222; segments identical for GSM5652222 (1,873,564) and
  GSM5652176 (1,984,045).
* Training (version 1.1.0): `segmentometools train` and the original training code
  (`Model_3.py`) were run on the same synthetic data in the same software environment.
  Every parameter, every log-likelihood value and the per-iteration log were identical,
  both for runs that converged and for runs that reached the iteration limit. The
  published models record the log-likelihood history of the original training, which
  `verify_training.py` compares with a retraining on GSM5652222. k-means and the
  optimiser can differ slightly between scikit-learn and scipy versions, so a retraining
  in another software environment may differ in the last digits.

## Unit tests

```bash
pytest tests
```
