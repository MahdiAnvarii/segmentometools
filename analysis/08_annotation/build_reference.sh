#!/bin/bash
cd ./ref

GTF=gencode.v19.annotation.gtf.gz

# promoters: TSS -1500 / +500 bp relative to transcription direction, strand-aware
zcat $GTF | awk -F'\t' 'BEGIN{OFS="\t"} $3=="transcript" {
    if ($7=="+") { tss=$4-1; s=tss-1500; e=tss+500 }
    else         { tss=$5;   s=tss-500;  e=tss+1500 }
    if (s<0) s=0
    print $1,s,e}' \
  | sort -k1,1 -k2,2n | bedtools merge -i - > promoter.bed

# exons, CDS, UTR
# exons and CDS (UTR handled separately below)
for ft in exon CDS; do
  zcat $GTF | awk -F'\t' -v ft=$ft 'BEGIN{OFS="\t"} $3==ft {print $1,$2=$4-1,$5}' \
    | sort -k1,1 -k2,2n | bedtools merge -i - > $ft.bed
done

# 5' and 3' UTR (two passes over the GTF: CDS extents first, then classify UTRs)
rm -f utr5.tmp utr3.tmp
awk -F'\t' 'BEGIN{OFS="\t"}
function tid(s){ match(s,/transcript_id "[^"]+"/); return substr(s,RSTART+15,RLENGTH-16) }
NR==FNR {
  if ($3=="CDS") { id=tid($9)
    if (!(id in mn) || $4-1 < mn[id]) mn[id]=$4-1
    if (!(id in mx) || $5   > mx[id]) mx[id]=$5 }
  next
}
$3=="UTR" { id=tid($9); if (!(id in mn)) next
  left = ($5 <= mn[id])                  # UTR lies left of the CDS
  if (($7=="+" && left) || ($7=="-" && !left)) print $1,$4-1,$5 > "utr5.tmp"
  else                                         print $1,$4-1,$5 > "utr3.tmp"
}' <(zcat $GTF) <(zcat $GTF)

sort -k1,1 -k2,2n utr5.tmp | bedtools merge -i - > utr5.bed
sort -k1,1 -k2,2n utr3.tmp | bedtools merge -i - > utr3.bed
rm utr5.tmp utr3.tmp

# genes with name and biotype (for nearest gene and introns)
zcat $GTF | awk -F'\t' 'BEGIN{OFS="\t"} $3=="gene" {
    match($9,/gene_name "[^"]+"/); n=substr($9,RSTART+11,RLENGTH-12);
    match($9,/gene_type "[^"]+"/); t=substr($9,RSTART+11,RLENGTH-12);
    print $1,$4-1,$5,n,t}' \
  | sort -k1,1 -k2,2n > gene.bed

# introns = gene bodies minus exons
bedtools subtract -a <(cut -f1-3 gene.bed | bedtools merge -i -) -b exon.bed > intron.bed

# exons that are neither CDS nor UTR (mostly non-coding RNA exons)
cat CDS.bed utr5.bed utr3.bed | sort -k1,1 -k2,2n | bedtools merge -i - > coding_parts.bed
bedtools subtract -a exon.bed -b coding_parts.bed > other_exon.bed

# intergenic = main chromosomes minus gene bodies
# GENCODE v19 also has genes on chrM, which is not in main.chrom.sizes. bedtools complement
# stops when it meets a chromosome missing from the genome file, and chrM sorts right after
# chr9, so the output was cut off in chr9 and chrX/chrY were missing (biomarkers on chr9
# came out "unassigned"). Gene bodies are therefore restricted to the main chromosomes first.
grep -E '^chr([0-9]+|X|Y)\s' hg19.chrom.sizes | sort -k1,1 > main.chrom.sizes
cut -f1-3 gene.bed | bedtools merge -i - > gene_body.bed
awk 'NR==FNR { keep[$1]; next } ($1 in keep)' main.chrom.sizes gene_body.bed > gene_body_main.bed
bedtools complement -i gene_body_main.bed -g main.chrom.sizes > intergenic.bed

# one combined, labelled annotation file
for ft in promoter utr5 utr3 CDS other_exon intron intergenic; do
  awk -v OFS='\t' -v l=$ft '{print $1,$2,$3,l}' $ft.bed
done | sort -k1,1 -k2,2n > annotation.bed

cut -f4 annotation.bed | sort | uniq -c

# ------------------------------------------------------------------ #
# Checks on the intergenic file
# 1. every main chromosome is present (the last lines should end with chrX and chrY)
# 2. intergenic + gene bodies = the whole of the main chromosomes (the two sums must match)
# ------------------------------------------------------------------ #
echo "intergenic intervals on the last chromosomes:"
cut -f1 intergenic.bed | uniq -c | tail -4
ig=$(awk '{s+=$3-$2} END{print s}' intergenic.bed)
gb=$(awk '{s+=$3-$2} END{print s}' gene_body_main.bed)
gs=$(awk '{s+=$2} END{print s}' main.chrom.sizes)
echo "intergenic bp: $ig   gene-body bp: $gb   sum: $((ig + gb))   main chromosomes bp: $gs"
[ $((ig + gb)) -eq "$gs" ] || { echo "ERROR: intergenic + gene bodies do not cover the main chromosomes"; exit 1; }
[ "$(cut -f1 intergenic.bed | sort -u | wc -l)" -eq "$(wc -l < main.chrom.sizes)" ] \
  || { echo "ERROR: some main chromosomes have no intergenic intervals"; exit 1; }
echo "reference OK"

