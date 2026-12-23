#!/bin/bash
# ------------------------------------------------------------------ #
# Reannotate intergenic biomarkers with 10 intergenic features (hg19)
# ------------------------------------------------------------------ #
set -euo pipefail

REF=${REF:-./ref}
FEAT=$REF/intergenic_features
CCRE_COL=${CCRE_COL:-6}

# ---- source files in ./ref (edit a name here if yours differs) ----
CCRE=${CCRE:-$REF/cCRE.hg19.bed}                  # ENCODE cCRE V4, hg19 liftover
RMSK=$REF/rmsk.txt.gz                             # UCSC RepeatMasker, hg19
CGI=$REF/cpgIslandExt.txt.gz                      # UCSC CpG islands, hg19
PHAST=$REF/phastConsElements46way.txt.gz          # UCSC phastCons 46-way elements, hg19

# a file saved without .gz (e.g. unzipped by the browser) is used if the .gz is absent
pick() { if [ -s "$1" ]; then echo "$1"; elif [ -s "${1%.gz}" ]; then echo "${1%.gz}"; else echo "$1"; fi; }
RMSK=$(pick "$RMSK"); CGI=$(pick "$CGI"); PHAST=$(pick "$PHAST")
# the cCRE file may also have been saved under the name used earlier in our chat
[ -s "$CCRE" ] || { [ -s "$REF/ccre_v4_hg19.bed" ] && CCRE=$REF/ccre_v4_hg19.bed; } || true

# feature names; this order is also the priority order for the single label
FEATURES=(dELS CA-CTCF CA-H3K4me3 orphan_CGI LTR LINE SINE Satellite conserved)

missing=0
for f in "$REF/intergenic.bed" "$REF/promoter.bed" "$REF/gene_body_main.bed" \
         "$CCRE" "$RMSK" "$CGI" "$PHAST"; do
  [ -s "$f" ] || { echo "ERROR: missing or empty file: $f"; missing=1; }
done
[ $missing -eq 0 ] || { echo "Fix the file names in the 'source files' block at the top of the script."; exit 1; }
mkdir -p "$FEAT"

# rd: print a file whether it is gzipped or plain text
rd() { if gzip -t "$1" 2>/dev/null; then zcat "$1"; else cat "$1"; fi; }

# ================================================================== #
# PART 1: build the 10 intergenic feature references
# ================================================================== #

# 1.0 strict intergenic space = intergenic minus promoters
#     (promoters reach 1,500 bp upstream of the TSS, outside gene bodies)
bedtools subtract -a "$REF/intergenic.bed" -b "$REF/promoter.bed" \
  | sort -k1,1 -k2,2n | bedtools merge -i - > "$FEAT/intergenic_strict.bed"

# all previously defined genic classes in one file (for the orphan-CGI rule and the final check)
cat "$REF/gene_body_main.bed" "$REF/promoter.bed" | cut -f1-3 \
  | sort -k1,1 -k2,2n | bedtools merge -i - > "$FEAT/genic_all.bed"

# clip: read chr/start/end on stdin, keep only the part inside the strict
# intergenic space, merge, write $FEAT/<name>.bed
clip() {
  sort -k1,1 -k2,2n | bedtools merge -i - \
    | bedtools intersect -a - -b "$FEAT/intergenic_strict.bed" \
    | sort -k1,1 -k2,2n | bedtools merge -i - > "$FEAT/$1.bed"
}

# 1.2 ENCODE cCRE V4: dELS, CA-CTCF, CA-H3K4me3
echo "cCRE classes found in column $CCRE_COL of $CCRE (check these look right):"
rd "$CCRE" | awk -v c="$CCRE_COL" '{print $c}' | sort | uniq -c
rd "$CCRE" | awk -v c="$CCRE_COL" 'BEGIN{OFS="\t"} $c ~ /^dELS/       {print $1,$2,$3}' | clip dELS
rd "$CCRE" | awk -v c="$CCRE_COL" 'BEGIN{OFS="\t"} $c ~ /^CA-CTCF/    {print $1,$2,$3}' | clip CA-CTCF
rd "$CCRE" | awk -v c="$CCRE_COL" 'BEGIN{OFS="\t"} $c ~ /^CA-H3K4me3/ {print $1,$2,$3}' | clip CA-H3K4me3

# 1.3 orphan CpG islands = CGIs with no overlap at all with any gene body or
#     promoter (whole islands removed, not clipped, so no promoter-CGI fragments)
rd "$CGI" | awk 'BEGIN{OFS="\t"} {print $2,$3,$4}' \
  | sort -k1,1 -k2,2n | bedtools intersect -v -a - -b "$FEAT/genic_all.bed" | clip orphan_CGI

# 1.4 RepeatMasker classes (rmsk columns: 6 chr, 7 start, 8 end, 12 repClass).
#     Exact class match, so uncertain calls such as "LINE?" are excluded.
rm -f "$FEAT"/rmsk_*.tmp
rd "$RMSK" | awk -F'\t' -v d="$FEAT" 'BEGIN{OFS="\t"}
  $12=="LTR" || $12=="LINE" || $12=="SINE" || $12=="Satellite" {
    print $6,$7,$8 > (d "/rmsk_" $12 ".tmp") }'
for c in LTR LINE SINE Satellite; do
  clip "$c" < "$FEAT/rmsk_$c.tmp"
done
rm -f "$FEAT"/rmsk_*.tmp

# 1.5 conserved non-coding elements (phastCons 46-way vertebrate elements)
rd "$PHAST" | awk 'BEGIN{OFS="\t"} {print $2,$3,$4}' | clip conserved


# 1.7 checks: every feature non-empty and zero overlap with the genic classes
echo
echo "feature references (strict intergenic):"
printf "%-12s %10s %15s %8s\n" feature intervals bp overlap_genic
for f in "${FEATURES[@]}"; do
  n=$(wc -l < "$FEAT/$f.bed")
  bp=$(awk '{s+=$3-$2} END{print s+0}' "$FEAT/$f.bed")
  ov=$(bedtools intersect -u -a "$FEAT/$f.bed" -b "$FEAT/genic_all.bed" | wc -l)
  printf "%-12s %10s %15s %8s\n" "$f" "$n" "$bp" "$ov"
  [ "$n" -gt 0 ]  || { echo "ERROR: $f is empty (check the source file / class labels above)"; exit 1; }
  [ "$ov" -eq 0 ] || { echo "ERROR: $f overlaps genic classes"; exit 1; }
done
echo "feature references OK"