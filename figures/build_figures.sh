#!/usr/bin/env bash
# Rebuild the data-based manuscript figures (Figures 3, 4 and 5) as 300 dpi PNG and TIFF plus
# PDF. Run from the repo root:
#
#     bash figures/build_figures.sh
#
# Needs: Python with matplotlib and Pillow (`uv sync` installs both), and Node 18+ with npm
# (packages pinned in figures/package.json; Playwright downloads its Chromium on first use).
# Saved run outputs (the deposit's runs archive) are read from runs/ or from VERITUM_RUNS_DIR.
# Without them, Figures 3 and 4 use the tables in figures/data/ as they are, and Figure 5 is
# skipped. No LLM calls, no new analysis.
set -euo pipefail
S=figures
RUNS=${VERITUM_RUNS_DIR:-runs}
export VERITUM_RUNS_DIR=$RUNS
# Output folder (gitignored) unless FIG_OUT is set.
D=${FIG_OUT:-figures/output}
mkdir -p "$D"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

PY=${PYTHON:-python}

# Values for Figures 3 and 4 that are not in the other CSV tables.
if [ -f "$RUNS/s13/part-e/s13-results.json" ]; then
  "$PY" "$S/extract_values.py"
else
  echo "Run outputs not found under $RUNS: using figures/data/figure_values.csv as it is." >&2
fi

# Figures 3 and 4 (matplotlib)
"$PY" "$S/fig_results.py" "$S/data" "$D"

# Figure 5 (the example report, from its saved report JSON)
REPORT=$RUNS/s9-test/arms/arm5/run1/TCGA_TCGA-D5-5538-01_chr12_25245350_C_A.json
if [ -f "$REPORT" ]; then
  (cd "$S" && npm install --no-audit --no-fund --silent && npx playwright install chromium >/dev/null)
  "$PY" "$S/report_fig.py" "$REPORT" "$TMP/fig5.html"
  node "$S/render_html_fig.js" "$TMP/fig5.html" "$TMP/fig5" 7.2
  "$PY" "$S/set_dpi.py" "$TMP/fig5.raw.png" "$D/fig5_example_report.png"
  cp "$TMP/fig5.pdf" "$D/fig5_example_report.pdf"
else
  echo "Figure 5 skipped: $REPORT not found (saved run outputs are in the data deposit)." >&2
fi
echo "Figures written to $D"
