"""VERITUM manuscript, Figures 3 and 4 (arms named as in the paper; repo arm IDs in the
keys: 1 LLM alone, 2 single agent, 3 VERITUM without verifier, 5 VERITUM full workflow,
6 multi-agent team).
VERITUM labels are bold.

Usage: python figures/fig_results.py figures/data <out dir>

Reads only the tables in figures/data/: fig2_completeness.csv, fig3_stability.csv,
fig4_resistance_catch.csv and s13_citation_support.csv (written by analysis/figures.py and
analysis/team_results.py), and figure_values.csv, which extract_values.py builds from the saved
run outputs (each row names its source). No value is typed in; no new analysis.
Output: 300 dpi PNG and TIFF plus vector PDF, 7.2 in wide, all text black, panels on a
fixed grid (axes positions in inches) so panels and panel letters line up.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

BLACK, GRID, LIGHT = "#000000", "#dddddd", "#bdbdbd"
C = {"1": "#257de0", "2": "#f47230", "6": "#8a5a00", "3": "#00b894", "5": "#6a4ce2"}
NAME = {
    "1": "LLM alone",
    "2": "Single agent",
    "6": "Multi-agent team",
    "3": "VERITUM, no verifier",
    "5": "VERITUM (full workflow)",
    "c": "VERITUM collector",
}
PRIMARY = {NAME["5"], NAME["c"]}  # our arm: labels drawn in bold


def bold_primary(texts):
    for t in texts:
        if t.get_text() in PRIMARY:
            t.set_fontweight("bold")


ARMS = ["1", "2", "6", "3", "5"]

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "axes.edgecolor": BLACK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "xtick.labelcolor": BLACK,
        "ytick.labelcolor": BLACK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 6,
        "axes.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }
)

W = 7.2  # figure width, inches
L = 1.7  # common left edge of every axes, inches
R = 6.95  # common right edge of full-width axes, inches
LETTER_X = 0.06  # panel letters of the left column, inches


def axes(fig, left, bottom, width, height):
    fw, fh = fig.get_size_inches()
    return fig.add_axes([left / fw, bottom / fh, width / fw, height / fh])


def panel(fig, ax, x_in, s, title):
    """Panel letter at x_in (inches) and the panel title at the axes' left edge, on one baseline
    0.14 in above the axes."""
    fw, fh = fig.get_size_inches()
    pos = ax.get_position()
    y = (pos.y1 * fh + 0.14) / fh
    fig.text(x_in / fw, y, s, fontsize=12, fontweight="bold", color=BLACK, va="baseline")
    fig.text(pos.x0, y, title, fontsize=9, fontweight="bold", color=BLACK, va="baseline")
    return y


def side_header(fig, ax, y, text):
    """Header of a right-hand annotation column, on the panel title's baseline."""
    pos = ax.get_position()
    fig.text(
        pos.x0 + 1.04 * pos.width,
        y,
        text,
        fontsize=8,
        fontweight="bold",
        color=BLACK,
        va="baseline",
    )


def rows(name):
    with open(SRC / name) as f:
        return list(csv.DictReader(f))


FV_PATH = SRC / "figure_values.csv"
with open(FV_PATH) as _f:
    FV = list(csv.DictReader(_f))


def fv(figure, panel, arm, measure):
    """One row of figure_values.csv."""
    hits = [
        r
        for r in FV
        if (r["figure"], r["panel"], r["arm"], r["measure"]) == (figure, panel, arm, measure)
    ]
    assert len(hits) == 1, (figure, panel, arm, measure)
    return hits[0]


def grid(ax, axis):
    getattr(ax, f"{axis}axis").grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, stem):
    from PIL import Image

    fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    fig.savefig(OUT / f"{stem}.png", dpi=300, facecolor="white")
    im = Image.open(OUT / f"{stem}.png").convert("RGB")
    im.save(OUT / f"{stem}.png", dpi=(300, 300), optimize=True)
    im.save(OUT / f"{stem}.tiff", dpi=(300, 300), compression="tiff_lzw")
    print(stem, im.size)


# =============================== Figure 3 ===============================
fig = plt.figure(figsize=(W, 8.15))
axA = axes(fig, L, 5.85, R - L, 1.85)
axB = axes(fig, L, 3.1, 1.95, 1.75)
axC = axes(fig, 4.75, 3.1, R - 4.75, 1.75)
axD = axes(fig, L, 0.6, R - L, 1.05)

# ---- A: completeness by source (report recall, 139 variants, pooled records) ----
comp = rows("fig2_completeness.csv")
order = ["Literature", "MaveDB", "CIViC", "FDA labels", "Hotspots", "ClinVar", "gnomAD"]
val = {(r["group"], r["arm"]): float(r["value"]) for r in comp}
nrec = {r["group"]: int(r["records"]) for r in comp}
for r in FV:
    if (r["figure"], r["panel"], r["arm"]) == ("3", "A", "6"):
        assert int(r["n"]) == nrec[r["measure"]], r["measure"]  # same reference records
        val[(r["measure"], "6")] = float(r["value"])
w = 0.2
for j, (arm, lab) in enumerate(
    [("1", NAME["1"]), ("2", NAME["2"]), ("6", NAME["6"]), ("5", NAME["c"])]
):
    for i, g in enumerate(order):
        v = val[(g, arm)]
        x = i + (j - 1.5) * (w + 0.015)
        axA.bar(x, v, width=w, color=C[arm], label=lab if i == 0 else None)
        if v < 0.05:
            axA.text(x, 1.5, "0", ha="center", va="bottom", fontsize=7, color=BLACK)
axA.set_xticks(range(len(order)))
axA.set_xticklabels([f"{g}\n(n = {nrec[g]:,})" for g in order], fontsize=7.5)
axA.set_xlim(-0.55, len(order) - 0.45)
axA.set_ylim(0, 105)
axA.set_ylabel("Reference records\nin the report (%)")
grid(axA, "y")
bold_primary(
    axA.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.27),
        ncol=4,
        handlelength=1,
        columnspacing=1.4,
        borderaxespad=0,
    ).get_texts()
)
panel(fig, axA, LETTER_X, "A", "Completeness by source (139 variants with reference records)")

# ---- B: citation support (Gemini, runs 1-3, all 310 variants) ----
cs = {
    r["arm"]: r
    for r in rows("s13_citation_support.csv")
    if r["group"].startswith("All 310: Gemini")
}
for i, a in enumerate(ARMS):
    v, lo, hi = (float(cs[a][k]) for k in ("value", "low", "high"))
    axB.barh(i, v, height=0.62, color=C[a])
    axB.errorbar(
        v, i, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=BLACK, elinewidth=0.7, capsize=1.8
    )
    axB.text(hi + 2, i, f"{v:.1f}", va="center", fontsize=7.5)
axB.set_yticks(range(len(ARMS)))
axB.set_yticklabels([NAME[a] for a in ARMS])
bold_primary(axB.get_yticklabels())
axB.invert_yaxis()
axB.set_xlim(0, 112)
axB.set_xticks([0, 25, 50, 75, 100])
axB.set_xlabel("Summary sentences supported\nby their citations (%)")
grid(axB, "x")
panel(fig, axB, LETTER_X, "B", "Citation support (Gemini judge)")

# ---- C: stability across three runs (all 310 variants) ----
sv = {
    (r["group"], r["arm"]): tuple(float(r[k]) for k in ("value", "low", "high"))
    for r in rows("fig3_stability.csv")
}
# Arm 6: figure_values.csv (from s13-results.json per_arm).
for r in FV:
    if (r["figure"], r["panel"], r["arm"]) == ("3", "C", "6"):
        sv[(r["measure"], "6")] = (float(r["value"]), float(r["low"]), float(r["high"]))
groups = ["Evidence records (Jaccard)", "Cited records (Jaccard)", "Cited in all 3 runs"]
w = 0.155
for j, a in enumerate(ARMS):
    for i, g in enumerate(groups):
        v, lo, hi = sv[(g, a)]
        x = i + (j - 2) * (w + 0.012)
        axC.bar(x, v, width=w, color=C[a])
        axC.errorbar(
            x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=BLACK, elinewidth=0.6, capsize=1.3
        )
axC.set_xticks(range(3))
axC.set_xticklabels(["Evidence\nrecords (J)", "Cited\nrecords (J)", "Cited in\nall 3 runs"])
axC.set_ylim(0, 105)
axC.set_ylabel("Across three runs (%)")
grid(axC, "y")
panel(fig, axC, 4.0, "C", "Stability")
# shared arm legend for B and C
hs = [plt.Rectangle((0, 0), 1, 1, color=C[a]) for a in ARMS]
bold_primary(
    fig.legend(
        hs,
        [NAME[a] for a in ARMS],
        loc="center",
        ncol=3,
        bbox_to_anchor=((L + R) / 2 / W, 2.2 / 8.15),
        handlelength=1,
        columnspacing=1.6,
    ).get_texts()
)
fig.text(R / W, 2.66 / 8.15, "J = mean pairwise Jaccard × 100", ha="right", fontsize=7.5)

# ---- D: resistance catch ----
rc = {r["arm"]: r for r in rows("fig4_resistance_catch.csv")}
rc["6"] = fv("3", "D", "6", "Resistance catch")
items = [("1", NAME["1"]), ("2", NAME["2"]), ("6", NAME["6"]), ("5", NAME["c"])]
for i, (a, _lab) in enumerate(items):
    v, lo, hi = (float(rc[a][k]) for k in ("value", "low", "high"))
    axD.barh(i, v, height=0.62, color=C[a])
    axD.errorbar(
        v, i, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=BLACK, elinewidth=0.7, capsize=1.8
    )
    axD.text(max(hi, v) + 1.2, i, f"{v:.1f}", va="center", fontsize=7.5)
axD.set_yticks(range(len(items)))
axD.set_yticklabels([lab for _, lab in items])
bold_primary(axD.get_yticklabels())
axD.invert_yaxis()
axD.set_xlim(0, 108)
axD.set_xticks([0, 25, 50, 75, 100])
axD.set_xlabel("Same-cancer resistance items caught (%); 111 items in 5 variants, 3 runs")
grid(axD, "x")
panel(fig, axD, LETTER_X, "D", "Resistance catch")
save(fig, "fig3_results")

# =============================== Figure 4 ===============================
fig = plt.figure(figsize=(W, 4.85))
RR = 5.35  # right edge of both panels; annotations sit to the right
axE = axes(fig, L, 2.6, RR - L, 1.75)
axF = axes(fig, L, 0.7, RR - L, 0.62)

# ---- A: two judges on the same summaries, run 1 (Gemini %, Opus %, agreement %) ----
judges = {
    a: (
        float(fv("4", "A", a, "support gemini run 1")["value"]),
        float(fv("4", "A", a, "support opus run 1")["value"]),
        float(fv("4", "A", a, "judges agree")["value"]),
    )
    for a in ARMS
}
opus1 = {
    r["arm"]: float(r["value"])
    for r in rows("s13_citation_support.csv")
    if r["group"].startswith("All 310: Opus")
}
for a in ARMS:
    assert abs(judges[a][1] - opus1[a]) < 0.01, a  # Opus run 1 matches the committed CSV
for i, a in enumerate(ARMS):
    g, o, agree = judges[a]
    axE.plot([g, o], [i, i], color=LIGHT, linewidth=2, zorder=1)
    axE.scatter([g], [i], s=24, marker="o", color=C[a], zorder=3, edgecolor="white", linewidth=0.5)
    axE.scatter(
        [o], [i], s=26, marker="D", facecolor="white", edgecolor=C[a], linewidth=1.1, zorder=3
    )
    axE.text(
        min(g, o) - 1.2, i, f"{g:.1f} / {o:.1f}", ha="right", va="center", fontsize=7.5
    ) if a != "1" else axE.text(
        max(g, o) + 1.2, i, f"{g:.1f} / {o:.1f}", ha="left", va="center", fontsize=7.5
    )
    axE.text(
        1.04, i, f"{agree:.1f}", transform=axE.get_yaxis_transform(), va="center", fontsize=7.5
    )
axE.set_yticks(range(len(ARMS)))
axE.set_yticklabels([NAME[a] for a in ARMS])
bold_primary(axE.get_yticklabels())
axE.set_xlim(20, 101)
axE.set_ylim(4.6, -0.6)
axE.set_xlabel("Sentences supported (%), run 1, 310 variants (labels: Gemini / Opus)")
grid(axE, "x")
hE = [
    axE.scatter([], [], s=24, marker="o", color=BLACK),
    axE.scatter([], [], s=26, marker="D", facecolor="white", edgecolor=BLACK),
]
axE.legend(
    hE,
    ["Gemini judge (gemini-4-carbon)", "Opus judge (Claude Opus 5.5)"],
    loc="upper left",
    bbox_to_anchor=(0, -0.3),
    ncol=2,
    handletextpad=0.3,
    columnspacing=1.6,
    borderaxespad=0,
)
side_header(
    fig, axE, panel(fig, axE, LETTER_X, "A", "Two judges on the same summaries"), "Judges agree (%)"
)


# ---- B: two summary models on the same evidence (robustness check, 50 variants, Opus judge) ----
def signed(x):
    return f"{x:+.1f}".replace("-", "−") if round(x, 1) != 0 else "0.0"


sm = []
for a in ("3", "5"):
    d = fv("4", "B", a, "gemini minus claude")
    sm.append(
        (
            a,
            float(fv("4", "B", a, "support claude")["value"]),
            float(fv("4", "B", a, "support gemini")["value"]),
            f"{signed(float(d['value']))} "
            f"({signed(float(d['low']))} to {signed(float(d['high']))})",
        )
    )
for i, (a, cl, ge, diff) in enumerate(sm):
    axF.plot([cl, ge], [i, i], color=LIGHT, linewidth=2, zorder=1)
    axF.scatter([cl], [i], s=26, marker="s", color=C[a], zorder=3, edgecolor="white", linewidth=0.5)
    axF.scatter(
        [ge], [i], s=28, marker="^", facecolor="white", edgecolor=C[a], linewidth=1.1, zorder=3
    )
    axF.text(1.04, i, diff, transform=axF.get_yaxis_transform(), va="center", fontsize=7.5)
axF.set_yticks(range(2))
axF.set_yticklabels([NAME["3"], NAME["5"]])
bold_primary(axF.get_yticklabels())
axF.set_ylim(1.6, -0.6)
axF.set_xlim(98, 100.2)
axF.set_xticks([98, 98.5, 99, 99.5, 100])
axF.set_xlabel("Sentences supported (%), Opus judge, 50 variants")
grid(axF, "x")
hF = [
    axF.scatter([], [], s=26, marker="s", color=BLACK),
    axF.scatter([], [], s=28, marker="^", facecolor="white", edgecolor=BLACK),
]
axF.legend(
    hF,
    ["Claude Sonnet 5.5", "Gemini (gemini-4-carbon)"],
    loc="upper left",
    bbox_to_anchor=(0, -0.62),
    ncol=2,
    handletextpad=0.3,
    columnspacing=1.6,
    borderaxespad=0,
)
side_header(
    fig,
    axF,
    panel(fig, axF, LETTER_X, "B", "Two summary models on the same evidence"),
    "Gemini − Claude (95% CI)",
)
save(fig, "fig4_cross_model")
