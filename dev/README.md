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
segmentometools SAMPLE.pat.gz
python3 dev/verify_segments.py SAMPLE.segmentome.tsv chr*/Segments_SAMPLE.bed
```

## Unit tests

```bash
pytest tests
```
