#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <segments.bed> <cpg_islands.bed> <ccre_hg19.bed> <suffix>"
    exit 1
fi

SEGMENTS="$1"
CPG="$2"
CCRE="$3"
SUFFIX="$4"

bedtools intersect -b "$SEGMENTS" -a "$CPG" -wao > "Overlap_CpG${SUFFIX}.bed"
bedtools intersect -b "$SEGMENTS" -a "$CCRE" -wao > "Overlap_cCRE${SUFFIX}.bed"