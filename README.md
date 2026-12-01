*A Bayesian HMM framework for DNA methylome segmentation and segment-level analysis.*

**Research software · Private development**

## Overview

Segmentome is a computational framework for characterizing the spatial organization of DNA methylation from whole-genome bisulfite sequencing (WGBS) data.

Using an unsupervised Bayesian Hidden Markov Model (HMM), the framework identifies three methylation states across the genome: **unmethylated**, **transition**, and **methylated** regions. These states are inferred by integrating four complementary features: methylation fraction, read-pattern entropy, local CpG correlation, and CpG count.

The resulting segment-level representation, termed the *segmentome*, provides a framework for comparative methylome analysis, cell-type characterization, biomarker discovery, and downstream genomic applications.

## Key features

- **Bayesian HMM-based segmentation** of DNA methylation patterns.
- **Read-pattern entropy analysis** to characterize methylation heterogeneity.
- **Genome-wide segmentome construction** for comparative methylome analysis.
- **Cell-type-specific biomarker discovery** based on segment representation.
- **Genomic annotation and validation** of identified methylation segments.
- **cfDNA/WBC biomarker profiling** using cell-type-specific segment markers.
