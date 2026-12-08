"""Collect every value that Figures 3 and 4 need beyond the CSV tables in figures/data/ into one
table, figures/data/figure_values.csv, with the source of each value.

Run from the repo root (needs the saved run outputs from the data deposit; no LLM calls, no new
analysis). The run outputs are read from runs/ or from the folder named by VERITUM_RUNS_DIR:

    python figures/extract_values.py

Sources (saved run outputs; the folder names are run labels):
- runs/s13/part-e/s13-results.json (multi-agent team results): per-source report recall of the
  team (view1 "presence"), stability and resistance per arm, and citation support per judge, run 1.
- runs/s9-test/scored-r1-both/scored.json (main comparison, both judges, run 1): judge agreement
  per arm, arms 1, 2, 3, 5.
- runs/s13-test/scored-{gemini,opus}-r1/judgments.jsonl (multi-agent team, run 1): judge
  agreement for arm 6, computed as for arms 1-5 (sentences that both judges judged; same verdict).
- runs/s10b/s10b.json (summary-model robustness check): citation support by summary model and
  the paired differences.
"""

import csv
import json
import os
from pathlib import Path

OUT = Path("figures/data/figure_values.csv")
RUNS = Path(os.environ.get("VERITUM_RUNS_DIR", "runs"))


class _Src:
    """A saved output: read from RUNS, but named by its deposit path ("runs/...") in the table,
    so the table does not depend on where the deposit was unpacked."""

    def __init__(self, rel: str) -> None:
        self.rel = rel

    def __str__(self) -> str:
        return f"runs/{self.rel}"

    def read_text(self) -> str:
        return (RUNS / self.rel).read_text()

    def format(self, **kw: str) -> "_Src":
        return _Src(self.rel.format(**kw))


S13 = _Src("s13/part-e/s13-results.json")
S9_BOTH = _Src("s9-test/scored-r1-both/scored.json")
S13_J = _Src("s13-test/scored-{judge}-r1/judgments.jsonl")
S10B = _Src("s10b/s10b.json")

SOURCE_NAME = {
    "civic": "CIViC",
    "clinvar": "ClinVar",
    "hotspots": "Hotspots",
    "mavedb": "MaveDB",
    "gnomad": "gnomAD",
    "fda": "FDA labels",
    "literature": "Literature",
}
STAB = {
    "evidence-record Jaccard": "Evidence records (Jaccard)",
    "cited-record Jaccard": "Cited records (Jaccard)",
    "cited in every run": "Cited in all 3 runs",
}

rows = []


def add(figure, panel, arm, measure, value, low="", high="", n="", source=""):
    rows.append(
        {
            "figure": figure,
            "panel": panel,
            "arm": arm,
            "measure": measure,
            "value": value,
            "low": low,
            "high": high,
            "n": n,
            "source": source,
        }
    )


s13 = json.loads(S13.read_text())
v1 = s13["view1_all_310"]

# Fig 3A: the team's per-source report recall (pooled records, 139 variants with reference records).
for r in v1["presence"]:
    if r["arm"] == 6 and r["source"] in SOURCE_NAME:
        add(
            "3",
            "A",
            6,
            SOURCE_NAME[r["source"]],
            round(100 * r["in_report"] / r["records"], 4),
            n=r["records"],
            source=f"{S13} view1_all_310.presence (in_report / records)",
        )

per_arm = {(r["measure"], str(r["arm"])): r for r in v1["per_arm"]}
pct = lambda x: round(100 * x, 4)  # noqa: E731

# Fig 3C: the team's stability; Fig 3D: the team's resistance catch rate.
for m, label in STAB.items():
    r = per_arm[(m, "6")]
    add(
        "3",
        "C",
        6,
        label,
        pct(r["value"]),
        pct(r["low"]),
        pct(r["high"]),
        r["variants"],
        f"{S13} per_arm '{m}'",
    )
r = per_arm[("resistance catch rate", "6")]
add(
    "3",
    "D",
    6,
    "Resistance catch",
    pct(r["value"]),
    pct(r["low"]),
    pct(r["high"]),
    r["variants"],
    f"{S13} per_arm 'resistance catch rate'",
)

# Fig 4A: citation support per judge, run 1, and judge agreement.
for arm in ("1", "2", "6", "3", "5"):
    for judge in ("gemini", "opus"):
        r = per_arm[(f"citation support ({judge}, run 1)", arm)]
        add(
            "4",
            "A",
            arm,
            f"support {judge} run 1",
            pct(r["value"]),
            pct(r["low"]),
            pct(r["high"]),
            r["variants"],
            f"{S13} per_arm 'citation support ({judge}, run 1)'",
        )

agree = json.loads(S9_BOTH.read_text())["agreement"]["by_arm"]
for arm in ("1", "2", "3", "5"):
    a = agree[arm]
    add(
        "4",
        "A",
        arm,
        "judges agree",
        a["agree_pct"],
        n=a.get("sentences", ""),
        source=f"{S9_BOTH} agreement.by_arm",
    )


def verdicts(judge):
    out = {}
    with open(RUNS / S13_J.format(judge=judge).rel) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("arm") != 6:
                continue
            for v in rec.get("verdicts") or []:
                if v.get("verdict"):
                    out[(rec["name"], v["sentence_id"])] = v["verdict"]
    return out


g, o = verdicts("gemini"), verdicts("opus")
both = set(g) & set(o)
same = sum(g[k] == o[k] for k in both)
add(
    "4",
    "A",
    6,
    "judges agree",
    round(100 * same / len(both), 4),
    n=len(both),
    source=f"{S13_J} (arm 6; sentences judged by both; same verdict)",
)

# Fig 4B: two summary models (robustness check, 50 variants, Opus judge).
s10b = json.loads(S10B.read_text())
for model in ("claude", "gemini"):
    for arm in ("3", "5"):
        r = s10b["per_model"][model][f"arm{arm}"]
        add(
            "4",
            "B",
            arm,
            f"support {model}",
            r["support_pct"],
            n=r["sentences_judged"],
            source=f"{S10B} per_model.{model}.arm{arm}.support_pct",
        )
for p in s10b["paired"]:
    for arm in ("3", "5"):
        if p["measure"] == f"Opus citation support, arm {arm}":
            add(
                "4",
                "B",
                arm,
                "gemini minus claude",
                p["diff"],
                p["ci95"][0],
                p["ci95"][1],
                p["variants"],
                f"{S10B} paired '{p['measure']}'",
            )

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{OUT}: {len(rows)} values")
