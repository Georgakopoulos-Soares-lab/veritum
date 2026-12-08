# Export the published TCGA MSI calls and the PanCanAtlas molecular subtypes from TCGAbiolinks.
# A one-off export, not a project dependency (R 4.6.1, TCGAbiolinks 2.40.0,
# TCGAbiolinksGUI.data 1.32.0 were used for the released tables).
#
# Source: TCGAbiolinks::TCGAquery_subtype() only (the TCGA marker-paper subtype tables shipped
# with TCGAbiolinks). Its other route (GDCprepare colData) disagrees in places and is not used.
# Run from the repository root:
#
#     Rscript scripts/r/export_tcga_msi.R [data folder, default: data]
#
# Writes <data>/raw/tcga_msi/tcga_msi_subtype.tsv (one row per patient and source table) and
# <data>/raw/tcga_msi/export_info.tsv (package versions); build the per-sample table with
# `veritum data build-tcga-msi`. Also writes <data>/raw/tcga_subtypes/pancanatlas_subtypes.tsv
# (TCGAbiolinks::PanCancerAtlas_subtypes(): the curated PanCanAtlas table, Synapse syn8402849,
# one Subtype_Selected per sample) and its export_info.tsv.
suppressMessages(library(TCGAbiolinks))

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[[1]] else "data"

# Cancer types whose subtype table has an MSI column (checked with TCGAbiolinks 2.40.0).
# COAD and READ share one table (COADREAD); ESCA's table also holds gastric samples.
tables <- c("coad", "esca", "stad", "ucec")
msi_columns <- c("MSI_status", "MSI status", "MSI.status", "msi_status_7_marker_call")

out_dir <- file.path(data_dir, "raw", "tcga_msi")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
rows <- list()
for (t in tables) {
  x <- suppressMessages(TCGAquery_subtype(tumor = t))
  col <- intersect(msi_columns, names(x))
  if (length(col) != 1) stop(sprintf("table %s: expected one MSI column, found %d", t, length(col)))
  rows[[t]] <- data.frame(
    patient = as.character(x$patient),
    subtype_table = toupper(t),
    msi_column = col,
    msi_status_raw = as.character(x[[col]]),
    stringsAsFactors = FALSE
  )
}
msi <- do.call(rbind, rows)
write.table(msi, file.path(out_dir, "tcga_msi_subtype.tsv"), sep = "\t", quote = FALSE,
            row.names = FALSE, na = "")
info <- data.frame(
  key = c("function", "TCGAbiolinks", "TCGAbiolinksGUI.data", "R", "tables", "exported_at"),
  value = c("TCGAquery_subtype", as.character(packageVersion("TCGAbiolinks")),
            as.character(packageVersion("TCGAbiolinksGUI.data")), R.version.string,
            paste(toupper(tables), collapse = ","), format(Sys.time(), tz = "UTC", usetz = TRUE))
)
write.table(info, file.path(out_dir, "export_info.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat(sprintf("wrote %d rows from %d tables to %s\n", nrow(msi), length(tables), out_dir))

# --------------------------------------------------------------------------- PanCanAtlas subtypes
sub_dir <- file.path(data_dir, "raw", "tcga_subtypes")
dir.create(sub_dir, recursive = TRUE, showWarnings = FALSE)
subtypes <- as.data.frame(PanCancerAtlas_subtypes())
write.table(subtypes, file.path(sub_dir, "pancanatlas_subtypes.tsv"), sep = "\t", quote = FALSE,
            row.names = FALSE, na = "")
sub_info <- data.frame(
  key = c("function", "TCGAbiolinks", "TCGAbiolinksGUI.data", "R", "source", "exported_at"),
  value = c("PanCancerAtlas_subtypes", as.character(packageVersion("TCGAbiolinks")),
            as.character(packageVersion("TCGAbiolinksGUI.data")), R.version.string,
            "Synapse syn8402849 (PanCanAtlas curated subtypes)",
            format(Sys.time(), tz = "UTC", usetz = TRUE))
)
write.table(sub_info, file.path(sub_dir, "export_info.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat(sprintf("wrote %d subtype rows to %s\n", nrow(subtypes), sub_dir))
