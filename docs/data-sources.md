# Data sources

Every source VERITUM reads, with its version, where it comes from and its terms. The download
registry is `src/veritum/ingest/sources.py` (`veritum data sources` lists it); pinned file
versions, sizes and sha256 are in `configs/data_pins.yaml` (`veritum data setup` fetches them).
Release dates per source (used by the time-freeze) are in `src/veritum/tools/releases.yaml`.
How the data folder is laid out and rebuilt: docs/data.md; what the public data deposit holds:
docs/deposit.md. Genome build GRCh38 everywhere; GRCh37 inputs are lifted with the UCSC chain
before use.

## Sources

| Source | Version / release | URL | License / terms | Used for |
| --- | --- | --- | --- | --- |
| TCGA MC3 public MAF | v0.2.8 (germline-masked, GRCh37, lifted to GRCh38) | https://api.gdc.cancer.gov/data/1c8cfe5f-e52d-41ba-94da-f15ea1337efc | NIH open access (GDC PanCanAtlas); TCGA Research Network acknowledgment | Evaluation-set pool, tumor context, selection backgrounds (`veritum data build-cohorts`) |
| TCGA-CDR (Liu et al., Cell 2018) | Supplemental Table S1 | https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81 | NIH open access (GDC) | Cancer types and clinical fields of TCGA samples (`build-cohorts`) |
| TCGA EB++ expression | PanCanAtlas batch-corrected RNA-seq | https://api.gdc.cancer.gov/data/3586c0da-64d0-4b74-a449-5ff4d9136611 | NIH open access (GDC) | Which TCGA samples have expression (sample table; `build-cohorts`) |
| TCGA MSI calls and molecular subtypes | TCGAbiolinks 2.40.0: `TCGAquery_subtype` (COAD/READ, ESCA, STAD, UCEC marker-paper tables) and `PanCancerAtlas_subtypes` (Synapse syn8402849) | https://bioconductor.org/packages/TCGAbiolinks/ | TCGA open data; package Artistic-2.0; cite the marker and PanCanAtlas papers | Validating the MSI call; tumor context (`Rscript scripts/r/export_tcga_msi.R`, then `veritum data build-tcga-msi`) |
| PCAWG open tier (ICGC donors only) | Consensus SNV/MNV/indel MAF (GRCh37); clinical and histology v9 (August 2016); release May 2016 v1.4; consensus copy number (segments 2017-01-19, purity/ploidy 2017-02-17, gene level 2017-02-14) | https://object.genomeinformatics.org/icgc25k-open/PCAWG/ | PCAWG open tier; cite the PCAWG Consortium, Nature 2020 (doi:10.1038/s41586-020-1969-6) | Evaluation-set noncoding/splice pool, tumor context, copy number (`veritum data build-cn`) |
| PCAWG RNA-seq (open tier) | Gene expression (FPKM-UQ), allele-specific expression, expression outliers, alternative splicing (PSI), QC lists, metadata | same bucket, `transcriptome/` | as PCAWG | Measured lines (`measured_rna`; `veritum data build-t2`) |
| GTEx normal-tissue expression | The summary file shipped with the PCAWG RNA data (`GTEx.tophat2.gene.fpkm.tsv.gz`) | same bucket, `transcriptome/gene_expression/` | as PCAWG; cite GTEx Consortium, Nat Genet 2013 (doi:10.1038/ng.2653) | Normal-tissue reference in the T2 tables |
| CIViC | nightly-2026-11-07 (pinned); nightly-2026-11-19 and nightly-2026-11-21 for the time-held-out labels only | https://civicdb.org/downloads/ | CC0 | Known, germline and therapy lines; evaluation references |
| ClinVar | GRCh38 VCF 20261101 (pinned); 20261115 for the time-held-out labels only | https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/archive_2.0/ | Public domain | Known and germline lines; evaluation references |
| Cancer Hotspots | v2 (file re-issued 2018-12-14) | https://www.cancerhotspots.org/files/hotspots_v2.xls | No data license stated; cite Chang et al. 2016 and 2018 | Known lines |
| IntOGen driver compendium | 2024.09.20 | https://www.intogen.org/download | CC0 | Gene-level known lines (no variant label) |
| MaveDB | API, release 2026.3.2 pinned (`tools/snapshots.yaml`) | https://api.mavedb.org/api/v1/ | Per score set: CC0, CC BY 4.0 or CC BY-SA 4.0 (docs/mavedb-licenses.md); cite the set and its publication | Measured lines |
| AlphaMissense | Precomputed hg38 scores (Zenodo 10813168 v3) | https://storage.googleapis.com/dm_alphamissense/AlphaMissense_hg38.tsv.gz | CC BY 4.0 (the file header's CC BY-NC-SA 4.0 line is outdated) | Predicted lines (calibrated) |
| AlphaGenome | API (`alphagenome` client 0.11.0 or later; key `ALPHAGENOME_API_KEY`) and the released model and weights (`alphagenome_research` v0.0.1, local GPU) | https://github.com/google-deepmind/alphagenome | AlphaGenome terms; outputs under the AlphaGenome Output Terms (docs/ALPHAGENOME_OUTPUT_NOTICE.txt): non-commercial research use, never used to train models | Predicted lines (noncoding and near-splice variants) |
| AlphaGenome Atlas AVI scores | AVI score release of 2026-09-08 (same API key; SNVs only) | AlphaGenome Atlas via the `alphagenome` client | as AlphaGenome; cite Cheng et al., medRxiv 2026 | Predicted lines (calibrated), selection backgrounds |
| GENCODE | v46 basic annotation (GRCh38) | https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/ | Freely available, no restrictions | Genes, transcripts, exons, TSS, consequences |
| UCSC liftOver chain | hg19ToHg38 | https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz | UCSC Genome Browser, freely usable | GRCh37 to GRCh38 liftover |
| UCSC hg38 genome | hg38.fa.gz (GRCh38, Dec. 2013) | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz | UCSC Genome Browser, freely usable | Reference bases, mutational territories |
| gnomAD | v4.1 exomes, allele-frequency fields only (no bundled annotations such as SpliceAI) | https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/vcf/exomes/ | CC0; cite Chen et al. 2024; no reidentification | Population lines; calibration negatives (`veritum data gnomad-extract`, range reads) |
| LitVar2, PubMed (NCBI E-utilities, incl. the PMC ID Converter) | live APIs; records filtered by date in evaluation mode | https://www.ncbi.nlm.nih.gov/research/litvar2/, https://eutils.ncbi.nlm.nih.gov/entrez/eutils/ | NCBI website and data usage policies; optional `NCBI_API_KEY` | Literature lines (verified quotes) |
| Europe PMC REST API | live API | https://www.ebi.ac.uk/europepmc/webservices/rest/ | Full text only for articles with a text-mining license | Literature lines |
| bioRxiv / medRxiv API | live API | https://api.biorxiv.org/ | Open preprints, each under its own license | Literature lines |
| openFDA drug labels | Bulk export of 2026-11-20 (downloaded 2026-11-22) | https://open.fda.gov/apis/downloads/ | CC0 1.0 (below) | Therapy section's FDA label lines |
| MSK-CHORD | cBioPortal study `msk_chord_2024` | https://datahub.assets.cbioportal.org/msk_chord_2024.tar.gz | CC BY-NC-ND 4.0; cite Jee J et al., Nature 2024, 636:728–736 (doi:10.1038/s41586-024-08167-5) | Fitting the MSI thresholds only (below); never in reports, not shipped |
| CIViC-Fact | build v2026.06.09 | https://github.com/creisle/civicfact | Each pair inherits its article's license (below) | Evaluation only (verifier accuracy); never evidence lines |
| Horak et al. 2022 | Supplementary tables 1 and 3 (PMC9081216) | https://pmc.ncbi.nlm.nih.gov/articles/PMC9081216/ | Author manuscript, text mining and fair use (below) | Evaluation only (correctness set); never redistributed |

Literature is open access only: no paywalled full text, no publisher scraping and no Google
Scholar. VERITUM never uses controlled-access data (TCGA WGS, protected MAFs, PCAWG TCGA-donor
calls, dbGaP data), COSMIC, OncoKB, GENIE or Hartwig; the download registry accepts only the
open hosts it lists and refuses PCAWG TCGA-donor files.

## MSK-CHORD (MSI thresholds only)

`tools/msi.py` calls MSI from a sample's mutations: TMB and the share of coding indels that are
1-bp indels at a reference homopolymer. The two thresholds were chosen on MSK-CHORD (`msi_type`
Instable vs Stable, largest Youden J) and validated on the 808 TCGA samples with a published
call (TCGAbiolinks tables above); they are stored in `tools/selection.yaml`. MSK-CHORD data
are not shipped with VERITUM and never appear in a report. To refit, download `msk_chord_2024`
from cBioPortal (CC BY-NC-ND 4.0) and run `veritum context fit-msi`. Cite Jee J, et al.,
Nature 2024, 636:728–736, doi:10.1038/s41586-024-08167-5.

## Terms checks

Terms of the sources below were checked before download. Quotes are exact, copied from the
pages named, on the date given.

### openFDA drug labels (checked 2026-11-22)

Used for the therapy section's FDA label lines: the Indications and Usage section of
oncology labels (`tools/fda_labels.py`).

**Result: no restriction found.** The label data are public domain (CC0 1.0). Research use,
sending label text to an LLM API, and redistributing tables derived from them are all allowed;
attribution is requested but not required. Bulk download is offered and documented. The
openFDA pages for drug labels carry no "not in the public domain" warning (the marker the terms
say is used for works where CC0 does not apply). Nothing was downloaded before this check.

#### License and public-domain status

https://open.fda.gov/terms/ ("Data Rights and Usage"):

> "Unless otherwise noted, the content, data, documentation, code, and related materials on
> openFDA is public domain and made available with a Creative Commons CC0 1.0 Universal
> dedication. In short, FDA waives all rights to the work worldwide under copyright law,
> including all related and neighboring rights, to the extent allowed by law. You can copy,
> modify, distribute, and perform the work, even for commercial purposes, all without asking
> permission."

> "Some data on openFDA may not be public domain, such as copies of copyrightable works made
> available to the FDA by private entities. FDA may make these works available under the fair
> use provision of the Copyright Act or as a result of regulatory directives. Therefore, your
> rights to use those works may be similarly limited. Works where CC0 do not apply will be
> clearly marked by a warning in the relevant documentation (for example: “This data is not in
> the public domain. Third party copy rights may apply.”)."

Checked: the drug label pages (https://open.fda.gov/apis/drug/label/, its "How to use the API"
and "Searchable fields" pages) and https://open.fda.gov/license/ contain no such warning; the
phrase appears only on the terms page itself, as the example above. The GMDN license
paragraph on the terms and license pages concerns medical-device terms (GMDN Content), not drug
labels.

https://open.fda.gov/license/ ("Data Licensing", "Last modified: May 27, 2014"):

> "Under CC0, FDA has dedicated the work to the public domain by waiving all rights to the work
> worldwide under copyright law, including all related and neighboring rights, to the extent
> allowed by law. You can copy, modify, distribute and perform the work, even for commercial
> purposes, all without asking permission."

> "In no way are the patent or trademark rights of any person affected by CC0, nor are the
> rights that other persons may have in the work or in how the work is used, such as publicity
> or privacy rights."

> "When using or citing the work, you should not imply endorsement by the author or the
> affirmer."

The terms say the service is also subject to "any relevant sections of the FDA Website
Policies". https://www.fda.gov/about-fda/about-website/website-policies ("Linking to or
Copying Information on the FDA Website"):

> "Unless otherwise noted, the contents of the FDA website (www.fda.gov) — both text and
> graphics — are not copyrighted. They are in the public domain and may be republished,
> reprinted and otherwise used freely by anyone without the need to obtain permission from
> FDA. Credit to the U.S. Food and Drug Administration as the source is appreciated but not
> required."

> "If a person, nonetheless, decides to copy content or images, FDA strongly recommends that
> the copied item lists the date that the material was copied and provides a link back to its
> source on the FDA website."

VERITUM follows that recommendation: each FDA line carries the label's set ID, version and
effective date, and the download date is the release date in `tools/releases.yaml`.

#### Attribution

https://open.fda.gov/terms/ ("Attribution"):

> "While not required, when using content, data, documentation, code, and related materials
> from openFDA in your own work, we ask that proper credit be given. An example citation is
> provided below: Data provided by the U.S. Food and Drug Administration
> (https://open.fda.gov)"

VERITUM's FDA lines name the source as "FDA label (openFDA)"; reports and papers should carry
the citation above.

#### Rate limits and API keys

https://open.fda.gov/apis/authentication/:

> "An API key is required to make calls to the openFDA API. The key is free of charge."

> "With no API key: 240 requests per minute, per IP address. 1,000 requests per day, per IP
> address."

> "With an API key: 240 requests per minute, per key. 120,000 requests per day, per key."

> "Signing up for an API key means you agree to our terms of service."

(The page says a key is required and also gives limits without one.) VERITUM does not use the
query API for labels and has no openFDA key: it reads the bulk files (below), so the limits do
not apply. https://open.fda.gov/apis/query-parameters/: "the largest allowed value for the
limit parameter is 1000" and "the largest allowed value for the skip parameter is 25000".

https://open.fda.gov/terms/ ("Right to Limit"):

> "Your use of openFDA may be subject to certain limitations on access, calls, or use as set
> forth within this Agreement or otherwise provided by FDA. These limitations are designed to
> manage load on the system, promote equitable access, and prevent abuse."

#### Bulk download

https://open.fda.gov/apis/downloads/:

> "openFDA is designed primarily for real-time queries. However, some applications may require
> all the data served by an endpoint, or exceed the query limits in place to promote equitable
> access and manage load on the system."

> "You can also download the data for any openFDA endpoint, in exactly the same JSON format
> that query results follow, and build your own custom application that uses these JSON
> files."

> "Write code to download the data automatically. A json containing links to all downloadable
> files is available at here. The data files are hosted at https://download.open.fda.gov/."

> "To keep your downloaded data up to date, you need to re-download the data every time it is
> updated. Every time an endpoint is updated (which happens on a regular basis), it is possible
> that every record has changed, due to corrections or enhancements."

The index https://api.fda.gov/download.json (read 2026-11-22) lists the drug label export of
2026-11-20: 14 zipped JSON parts, 265,009 records, 1,789 MB. Its `meta` repeats the terms and
license URLs and the disclaimer below.

#### Caveats (not restrictions)

https://open.fda.gov/apis/drug/label/:

> "Do not rely on openFDA to make decisions regarding medical care."

> "The drug labeling and other information has been reformatted to make it easier to read but
> its content has neither been altered nor verified by FDA. The drug labeling provided in this
> API may not be the labeling on currently distributed products or identical to the labeling
> that is approved."

> "Frequency of API updates: Weekly"

Consequences for VERITUM: FDA lines quote the label as served by openFDA on the download date,
which may differ from the approved labeling; reports are research use only and never a
treatment recommendation. openFDA serves current labels only (no history), so in evaluation
mode FDA lines are flagged `released_after_cutoff` when `as_of` is before the download date.

### CIViC-Fact (checked 2026-11-22)

Used only to test the verifier on claim–evidence pairs it never wrote. Source:
Reisle et al., "Evaluating Language Models for Biomedical Fact-Checking: A Benchmark Dataset for
Cancer Variant Interpretation Verification" (bioRxiv 10.1101/2025.09.10.675443, PMC12458922);
data at https://github.com/creisle/civicfact, release tag `v2026.06.09` (commit
`1e7d58550fedf88eaf8884028cc7dbc703256037`, published 2026-11-09 per the GitHub API).

**Result: no restriction on this use.** The dataset adds no license of its own; each entry
inherits its source article's license. The most restrictive one is CC BY-NC-SA, which allows
non-commercial research use. VERITUM uses the pairs for non-commercial research, keeps them in
the gitignored `data/` folder and does not redistribute them. Two consequences: a commercial
use, or publishing derived pairs, would need the entries filtered by license; and 8,656 of
12,476 entries have no license value (empty, "None" or "none"), so the default verifier subset
keeps only the `test` entries that carry a CC license, and each pair's source article is
attributed.
No LICENSE file is in the repository (code license not stated); VERITUM does not use its code.

https://github.com/creisle/civicfact/blob/master/data_builder/README.md ("Data License"), read
from `https://raw.githubusercontent.com/creisle/civicfact/master/data_builder/README.md`:

> "The CIViC-Fact dataset does not introduce any new licensing terms. Instead, it inherits the
> license of the source article from which each claim/evidence pair is derived. Source articles
> come from PMC (Open Access subset, author-uploaded manuscripts, or the historical OCR subset)
> or from PubMed (when only abstracts are used). Each entry includes a "document.license" field,
> which specifies the applicable license so users can determine whether and how a document may
> be reused (e.g., commercial users must exclude entries with CC BY-NC or CC BY-NC-SA licenses).
> To use the dataset in full without filtering, users should assume the most restrictive license
> applies. For build v2026.06.09, this is CC BY-NC-SA."

The same README names the files: `data.jsonl.gz` "contains claim/evidence pairs for claim
verification, including original and generated examples with reference labels (`SUPPORTS`,
`REVISIONS`, or `NEI`)" and `retrieval.jsonl.gz` "contains structured CIViC claims paired with
manually annotated evidence spans". The paper's Data and Code Availability section (PMC page,
read through a fetch agent) says the versions "can be downloaded from github", and the preprint
itself is under "a Creative Commons Attribution 4.0 International License".

Downloaded with `uv run veritum data fetch civicfact` (registry `ingest/sources.py`, raw URLs
pinned to the release commit) into `data/raw/civicfact/civicfact-2026.06.09/`: `data.jsonl.gz`
(19.1 MB) and `retrieval.jsonl.gz` (1.2 MB), with manifest entries.

### Horak et al. 2022 supplementary tables (checked 2026-11-22)

Horak P et al., "Standards for the classification of pathogenicity of
somatic variants in cancer (oncogenicity): Joint recommendations of ClinGen, CGC, and VICC",
Genet Med 2022;24(5):986–998, PMID 35101336, PMC9081216 (NIH author manuscript NIHMS1781706).

**Terms: allowed; downloaded by hand on 2026-11-22 (see the end of this section).** The PMC record (read through
NCBI E-utilities, `efetch.fcgi?db=pmc&id=9081216`) carries the author-manuscript license:

> "This file is available for text mining. It may also be used consistent with the principles
> of fair use under the copyright law."

Reading 70 variant classifications from a supplementary table for a non-commercial evaluation,
kept in the gitignored data folder, is within these terms. The article text says
"Supplementary table 3 contains all variant coordinates used, oncogenicity SOP results
(predictions, points, and evidence codes)" for the "70 single nucleotide missense variants";
all 94 variants are "listed in Table 1 and in supplemental table 1".

PMC answers scripted requests for the supplementary files
(`https://pmc.ncbi.nlm.nih.gov/articles/instance/9081216/bin/NIHMS1781706-supplement-3.xlsx`)
with a reCAPTCHA page, and the Europe PMC supplementary-files endpoint answered with a server
error. VERITUM does not get around bot checks and does not scrape publisher sites. The two files are registered (`horak2022` in
`ingest/sources.py`) so that, once downloaded by hand in a browser into `data/raw/horak2022/`,
`uv run veritum bench register-local horak2022 NIHMS1781706-supplement-1.xlsx
NIHMS1781706-supplement-3.xlsx --note "downloaded by hand in a browser"` gives them manifest
entries.

**Downloaded 2026-11-22.** Both files were downloaded by hand in a browser and registered with
`register-local` (supplement-1 13,810 bytes, sha256 `94ac40d52885…`; supplement-3 78,928
bytes, sha256 `7276d7004efc…`). Use: evaluation only; cite the paper; never redistribute the
raw supplement (the files and the derived `horak.jsonl` stay in the
gitignored data folder). VERITUM reads only the identifiers, coordinates and SOP results
(class, points, codes); table 3's computational predictions and its OncoKB link column are
never read (OncoKB is a banned source).

### NCBI PMC ID Converter (2026-11-22)

One request to the PMC ID Converter API
(`https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/`, part of the NCBI E-utilities
family already allowed for PubMed) for the 74 CIViC PMIDs of the report set whose PMC status was
in no local source. The answer holds identifiers only (PMID,
PMC ID, DOI). The request names a generic tool (`tool=veritum`) and no e-mail address (no
personal data leaves the machine). The saved answer is `data/raw/pmc_idconv/` with a manifest
entry (`pmc_idconv` in `ingest/sources.py`, the 74 PMIDs pinned in `IDCONV_PMIDS`).
