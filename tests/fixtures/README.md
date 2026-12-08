# Test fixtures

Tiny **synthetic** files shaped like the real downloads (same column names, made-up IDs and
values). They are not real data. Most were written during VERITUM's preliminary development, whose test
setup turned them into an on-disk layout of raw downloads (gzip, xlsx and tar.gz files under a
temporary `raw/`); VERITUM's tests read them directly.

## liftover/

- `synthetic.over.chain`: a made-up UCSC chain (GRCh37 `chr1`–`chr3` to `chr11`–`chr16`).
  chr1 0–300 is forward with an unmapped 50-base gap (source 100–150) and a 10-base insertion
  in the target after source 200; chr1 500–600 maps to the minus strand of chr12; chr2 0–100 and
  100–200 map to different chromosomes (an indel across 100 is `split`); chr3 0–100 maps twice
  (`multiple`); chr4 0–100 maps to the alt contig `chr7_KI270803v1_alt` (`non_primary`).
- `alphamissense.tsv`: AlphaMissense-format rows (same 3 comment lines and header) at a few of
  the lifted positions, one with a different reference allele.

## knowledge/gencode.gtf

A GENCODE-style GTF: GENEA on chr1 `+` (exons 1000–1200, 2000–2100, 4800–5000; UTRs
1000–1050 and 4900–5000; TSS 1000), GENEB on chr1 `-` (exons 29500–30000 and 20000–20500;
UTR 20000–20200; TSS 30000), single-exon GENEC on chr2, and one gene on a `_random` contig that
the parser drops. Intron-adjacent exon boundaries: chr1 1200, 2000, 2100, 4800, 20500, 29500.

## s5_planted/

The planted-error set of the summarizer and verifier development (`veritum.summary.planted`): `planted.jsonl` (hand-written summary
sentences) and `contexts.json` (the evidence lines of eight dev reports, open-tier and public
sources). The lines are real VERITUM lines except the **AlphaGenome and AVI lines, whose numbers
are synthetic** (2026-11-29, under the AlphaGenome output terms): every score, quantile, Phred value,
percentile, top-% value and AVI likelihood ratio was replaced by a made-up value of the same
form (Phred 1.4 lower, with percentile and top % recomputed from it; scores and likelihood
ratios scaled; quantiles moved), so no AlphaGenome output ships with the code. Categorical
fields (direction, strength) are kept. Items E03, C25, C28 and C31 quote the synthetic numbers;
the rule-check results are the same as before (checked on 2026-11-29). The original contexts
are in the data deposit (docs/deposit.md) with the AlphaGenome output notice.
