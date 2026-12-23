#!/bin/bash
# ------------------------------------------------------------------ #
# Reannotate the intergenic biomarkers by LARGEST OVERLAP (hg19)
#
# Same rule as the genic annotation (annot_with_met_state.sh):
#   - for each biomarker, count the bases covered by each of the 9
#     intergenic features (features can overlap, so a base can count
#     for more than one feature)
#   - label = the feature covering the most bases
#   - ties: all tied features are reported (column tied_labels); for
#     counting, the first of them in the priority order below is used
#   - no base covered by any feature -> unassigned_intergenic
#   - labels given to < MERGE_PCT % of the biomarkers, and unassigned,
#     are combined into "Others" (column label_merged)
#
# Uses the feature references already built by annot_intergenic_features.sh
# in ./ref/intergenic_features/ (nothing is rebuilt or downloaded).
#
# Run from the parent folder:
#   bash annot_intergenic_maxoverlap.sh intergenic_biomarkers.bed [out_dir]
#
# Optional settings (environment variables):
#   MERGE_PCT=2          threshold (%) for merging small labels into "Others"
#
# PMDs are not used: these domains span hundreds of kb and would cover almost
# every biomarker completely, masking the smaller elements under this rule.
# ------------------------------------------------------------------ #
set -euo pipefail

BM=${1:?usage: bash annot_intergenic_maxoverlap.sh <intergenic_biomarkers.bed> [out_dir]}
OUT=${2:-out_intergenic_maxoverlap}
FEAT=${FEAT:-./ref/intergenic_features}
MERGE_PCT=${MERGE_PCT:-2}

# priority order (used only to break ties)
FEATURES=(dELS CA-CTCF CA-H3K4me3 orphan_CGI LTR LINE SINE Satellite conserved)

[ -s "$BM" ] || { echo "ERROR: missing or empty file: $BM"; exit 1; }
for f in "${FEATURES[@]}"; do
  [ -s "$FEAT/$f.bed" ] || { echo "ERROR: missing $FEAT/$f.bed (run annot_intergenic_features.sh first)"; exit 1; }
done
mkdir -p "$OUT"

# ---- input: data lines only, row id added ----
awk -F'\t' '$2 ~ /^[0-9]+$/' "$BM" > "$OUT/bm.input.tsv"
awk -F'\t' 'BEGIN{OFS="\t"} {print $1,$2,$3,"bm"NR}' "$OUT/bm.input.tsv" > "$OUT/bm.bed"
nbm=$(wc -l < "$OUT/bm.bed")
ncol=$(awk -F'\t' '{print NF; exit}' "$OUT/bm.input.tsv")

# ---- bases covered by each feature (feature files are merged, so no double counting
#      within a feature); -wao reports every biomarker, with 0 when nothing overlaps ----
for f in "${FEATURES[@]}"; do
  bedtools intersect -wao -a "$OUT/bm.bed" -b "$FEAT/$f.bed" \
    | awk -F'\t' 'NR==FNR { bp[$4] += $NF; next } { print bp[$4] + 0 }' - "$OUT/bm.bed" \
    > "$OUT/bp_$f.tmp"
done
bpfiles=(); for f in "${FEATURES[@]}"; do bpfiles+=("$OUT/bp_$f.tmp"); done
paste "${bpfiles[@]}" > "$OUT/bp.tmp"

# ---- label by largest overlap; ties reported, first in priority order used ----
awk -F'\t' -v names="${FEATURES[*]}" 'BEGIN{OFS="\t"
    n = split(names, nm, " ") }
  { mx = 0
    for (i = 1; i <= n; i++) if ($i > mx) mx = $i
    if (mx == 0) { print "unassigned_intergenic", "unassigned_intergenic"; next }
    ties = ""; first = ""
    for (i = 1; i <= n; i++) if ($i == mx) {
      ties = ties (ties == "" ? "" : ",") nm[i]; if (first == "") first = nm[i] }
    print ties, first }' "$OUT/bp.tmp" > "$OUT/label.tmp"

# ---- merge labels below MERGE_PCT % (and unassigned) into "Others" ----
awk -F'\t' -v n="$nbm" -v t="$MERGE_PCT" '
  NR==FNR { c[$2]++; next }
  { lab = $2
    if (lab == "unassigned_intergenic" || 100 * c[lab] / n < t) lab = "Others"
    print lab }' "$OUT/label.tmp" "$OUT/label.tmp" > "$OUT/label_merged.tmp"

# ---- final table ----
# input column names: the 9-column file made from segments_annotated.tsv gets real
# names; any other input gets in_col4, in_col5, ...
if [ "$ncol" -eq 9 ]; then
  innames="chr\tstart\tend\tcell_type\tnearest_gene\tgene_type\tdistance_to_gene_bp\tunique_methylation_states\tlength"
else
  innames="chr\tstart\tend"; for ((i=4; i<=ncol; i++)); do innames="$innames\tin_col$i"; done
fi
TABLE="$OUT/intergenic_features_maxoverlap.tsv"
{
  printf "%b\tbm_id" "$innames"
  for f in "${FEATURES[@]}"; do printf "\tbp_%s" "$f"; done
  printf "\ttied_labels\tlabel\tlabel_merged\n"
  paste "$OUT/bm.input.tsv" <(cut -f4 "$OUT/bm.bed") "$OUT/bp.tmp" "$OUT/label.tmp" "$OUT/label_merged.tmp"
} > "$TABLE"
rm -f "$OUT"/bp_*.tmp "$OUT/bp.tmp" "$OUT/label.tmp" "$OUT/label_merged.tmp"

# ---- summaries (rows in priority order, then unassigned / Others) ----
summ() {  # $1 = column number from the end (0 = last), $2 = output file, $3.. = row order
  local back=$1 out=$2; shift 2
  tail -n +2 "$TABLE" | awk -F'\t' -v b="$back" -v n="$nbm" -v order="$*" 'BEGIN{OFS="\t"}
    { c[$(NF-b)]++ }
    END { print "label", "n_biomarkers", "percent"
          k = split(order, o, " ")
          for (i = 1; i <= k; i++) if (o[i] in c) printf "%s\t%d\t%.2f\n", o[i], c[o[i]], 100*c[o[i]]/n }' > "$out"
}
summ 1 "$OUT/summary_label.tsv"        "${FEATURES[@]}" unassigned_intergenic
summ 0 "$OUT/summary_label_merged.tsv" "${FEATURES[@]}" Others

ntie=$(tail -n +2 "$TABLE" | awk -F'\t' '$(NF-2) ~ /,/' | wc -l)
echo "biomarkers annotated: $nbm   (ties between features: $ntie)"
show() { if command -v column >/dev/null; then column -t -s $'\t' "$1"; else cat "$1"; fi; }
echo; show "$OUT/summary_label.tsv"
echo; show "$OUT/summary_label_merged.tsv"
echo; echo "outputs in $OUT/: intergenic_features_maxoverlap.tsv, summary_label.tsv, summary_label_merged.tsv"