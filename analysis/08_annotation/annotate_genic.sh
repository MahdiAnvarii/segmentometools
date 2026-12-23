#!/bin/bash
# Annotate every biomarker segment with (a) the genomic class it overlaps the most (no priority order)
# and (b) the nearest gene and its type, then sort the result by biomarker quality.
# Run from the folder that contains top250_biomarkers_with_methylation_states.csv, ref/, work/ and out/.
#
# Needs in ref/ (merged, sorted, 0-based BED):
#   promoter.bed utr5.bed utr3.bed CDS.bed other_exon.bed intron.bed intergenic.bed
# Plus for the nearest gene:
#   genes.bed   at least 5 columns: chrom, start, end, gene_name, gene_type   (one row per gene, NOT merged)
#   Extra columns after the 5th are ignored.

set -e
ORDER="promoter utr5 utr3 CDS other_exon intron intergenic"   # column order only, NOT a priority
CSV=top250_biomarkers_with_methylation_states.csv
BED=top250_biomarkers_with_methylation_states.bed
mkdir -p work out

for cls in $ORDER; do
  [ -s ref/$cls.bed ] || { echo "missing or empty: ref/$cls.bed"; exit 1; }
done
[ -s ref/gene.bed ] || { echo "missing or empty: ref/gene.bed"; exit 1; }
awk -F'\t' 'NF < 5 { bad = 1 } END { exit bad }' ref/gene.bed \
  || { echo "ref/gene.bed needs at least 5 tab-separated columns (chrom, start, end, gene_name, gene_type)"; exit 1; }

# ------------------------------------------------------------------ #
# STEP 1. CSV -> BED, keeping all columns and adding fold_change and log2FC
# CSV columns : 1 Type, 2 chrom, 3 start, 4 end, 5 Target prevalence, 6 Background prevalence,
#               7 Maximum other-group prevalence, 8 _random, 9 Target beta, 10 Background beta,
#               11 samples_containing_segment, 12 unique_methylation_states, 13 sample_state_pairs,
#               14 n_samples, 15 length
# BED columns : 1 chrom, 2 start, 3 end, 4 Type, 5-10 = CSV columns 5-10 unchanged,
#               11 fold_change, 12 log2FC, 13-17 = CSV columns 11-15
# fold_change = Target beta / Background beta ; "NA" if Background beta is 0 or either is missing
# log2FC      = log2(fold_change)             ; "NA" if either beta is 0 or missing
# Rows stay in CSV order. No header line (bedtools needs that).
# Python's csv module is used so commas/quotes inside fields (e.g. sample_state_pairs) are handled.
# ------------------------------------------------------------------ #
python3 - "$CSV" "$BED" <<'PY'
import csv, math, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, newline='') as fh, open(dst, 'w') as out:
    rd = csv.reader(fh)
    next(rd)                                   # header
    for r in rd:
        if not r or all(x.strip() == '' for x in r):
            continue
        r = [x.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ').strip() for x in r]
        if len(r) != 15:
            sys.exit(f"expected 15 columns, got {len(r)} in row: {r[:4]}")
        c = r[1]
        if not c.startswith('chr'): c = 'chr' + c
        if c == 'chrMT': c = 'chrM'
        try:
            tb, bb = float(r[8]), float(r[9])
            fc = f"{tb / bb:.4f}" if bb > 0 else "NA"
            l2 = f"{math.log2(tb / bb):.4f}" if tb > 0 and bb > 0 else "NA"
        except ValueError:
            fc, l2 = "NA", "NA"
        out.write('\t'.join([c, r[2], r[3], r[0], *r[4:10], fc, l2, *r[10:15]]) + '\n')
PY

echo "segments in CSV : $(python3 -c "import csv; print(sum(1 for r in csv.reader(open('$CSV', newline=''))) - 1)")"
echo "segments in BED : $(wc -l < $BED)"
echo "fold_change = NA: $(awk -F'\t' '$11 == "NA"' $BED | wc -l)"
echo "log2FC = NA     : $(awk -F'\t' '$12 == "NA"' $BED | wc -l)"

# ------------------------------------------------------------------ #
# STEP 2. Bases of each segment covered by each class (classes are NOT made exclusive)
# bedtools coverage keeps the order of the segments, so the per-class files line up row by row.
# ------------------------------------------------------------------ #
cut -f1-4 $BED > work/segments.bed

files=""
for cls in $ORDER; do
  bedtools coverage -a work/segments.bed -b ref/$cls.bed | cut -f6 > work/bp_$cls.txt
  files="$files work/bp_$cls.txt"
done

# ------------------------------------------------------------------ #
# STEP 3. Nearest gene + gene type (bedtools closest needs sorted input, so: number the rows,
# sort, run closest, then restore the original CSV order).
#   -d      : report distance in bp (0 = segment overlaps the gene)
#   -t first: if several genes are equally close, report only the first (keeps one row per segment)
# Segments on a chromosome with no gene get gene "NA", type "NA" and distance "NA".
# closest output columns: 1-5 segment (5 = row index), 6-10 gene (9 = gene name, 10 = gene type),
#                         11 distance
# ------------------------------------------------------------------ #
awk -F'\t' -v OFS='\t' '{ print $1, $2, $3, $4, NR }' $BED \
| LC_ALL=C sort -k1,1 -k2,2n > work/segments_idx_sorted.bed

# keep the first 5 columns of genes.bed (chrom, start, end, gene_name, gene_type)
cut -f1-5 ref/gene.bed | LC_ALL=C sort -k1,1 -k2,2n > work/genes_sorted.bed

bedtools closest -a work/segments_idx_sorted.bed -b work/genes_sorted.bed -d -t first \
| sort -k5,5n \
| awk -F'\t' -v OFS='\t' '{
    g = ($9  == "." || $9  == "") ? "NA" : $9
    t = ($10 == "." || $10 == "") ? "NA" : $10
    d = ($11 < 0) ? "NA" : $11
    print g, t, d
  }' > work/nearest_gene.txt

[ "$(wc -l < work/nearest_gene.txt)" -eq "$(wc -l < $BED)" ] \
  || { echo "nearest_gene.txt row count differs from the BED"; exit 1; }

# ------------------------------------------------------------------ #
# STEP 4. Label = class with the largest overlap in bases.
# If two or more classes have exactly the same largest overlap, all of them are reported,
# joined with "/" (for example promoter/intron). No class is favoured.
# paste layout: 1-17 BED, 18-24 class bp (7 classes), 25 nearest gene, 26 gene type, 27 distance
# Output is still in CSV order here (unsorted).
# ------------------------------------------------------------------ #
HEADER="cell_type\tchrom\tstart\tend\tannotation\t$(echo $ORDER | tr ' ' '\t')\tnearest_gene\tgene_type\tdistance_to_gene_bp\ttarget_prevalence\tbackground_prevalence\tmax_other_group_prevalence\t_random\ttarget_beta\tbackground_beta\tfold_change\tlog2FC\tsamples_containing_segment\tunique_methylation_states\tsample_state_pairs\tn_samples\tlength"

paste $BED $files work/nearest_gene.txt \
| awk -F'\t' -v OFS='\t' -v order="$ORDER" '
  BEGIN { n = split(order, cls, " ") }
  {
    len = $3 - $2; max = 0
    for (i = 1; i <= n; i++) { v = $(17 + i) + 0; if (v > max) max = v }
    lab = "unassigned"
    if (max > 0) {
      lab = ""
      for (i = 1; i <= n; i++) if (($(17 + i) + 0) == max) lab = (lab == "" ? cls[i] : lab "/" cls[i])
    }
    row = ""
    for (i = 1; i <= n; i++) row = row OFS sprintf("%.3f", len > 0 ? ($(17 + i) + 0) / len : 0)
    gene = $(17 + n + 1); gtype = $(17 + n + 2); dist = $(17 + n + 3)
    print $4, $1, $2, $3, lab row, gene, gtype, dist, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17
  }' > work/segments_annotated_unsorted.tsv

# ------------------------------------------------------------------ #
# STEP 5. Sort by priority:
#   1. target prevalence            : higher first
#   2. background prevalence        : lower first
#   3. max other-group prevalence   : lower first
#   4. fold_change closest to 1     : smaller |fold_change - 1| first (NA goes last)
# Table columns: 16 target_prevalence, 17 background_prevalence, 18 max_other_group_prevalence,
#                22 fold_change. A helper key (|fc-1|) is put in front (column 1), which shifts
#                every table column by one, then it is removed.
# ------------------------------------------------------------------ #
{
printf "$HEADER\n"
awk -F'\t' -v OFS='\t' '{
    d = ($22 == "NA" || $22 == "") ? 1e12 : ($22 > 1 ? $22 - 1 : 1 - $22)
    print d, $0
  }' work/segments_annotated_unsorted.tsv \
| LC_ALL=C sort -s -t "$(printf '\t')" -k17,17gr -k18,18g -k19,19g -k1,1g \
| cut -f2-
} > out/segments_annotated.tsv

# Sorted 4-column BED (same order as the table) for downstream tools
awk -F'\t' -v OFS='\t' 'NR > 1 { print $2, $3, $4, $1 }' out/segments_annotated.tsv > out/segments_sorted.bed

echo
head -4 out/segments_annotated.tsv | cut -f1-5,13-22
echo
wc -l $BED out/segments_annotated.tsv        # second = first + 1
echo "segments with tied labels (contain '/') : $(awk -F'\t' 'NR > 1 && $5 ~ /\//' out/segments_annotated.tsv | wc -l)"
echo "segments overlapping no class           : $(awk -F'\t' '$5 == "unassigned"' out/segments_annotated.tsv | wc -l)"
echo "segments with no nearest gene (NA)      : $(awk -F'\t' 'NR > 1 && $13 == "NA"' out/segments_annotated.tsv | wc -l)"
echo "segments overlapping a gene (dist = 0)  : $(awk -F'\t' 'NR > 1 && $15 == 0' out/segments_annotated.tsv | wc -l)"
echo
echo "nearest gene type (count):"
awk -F'\t' 'NR > 1 { c[$14]++ } END { for (k in c) print c[k], k }' out/segments_annotated.tsv | sort -k1,1nr
