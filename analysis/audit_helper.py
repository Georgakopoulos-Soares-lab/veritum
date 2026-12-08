"""Hand-audit helper. Reads the auditor's filled audit sheets
(`audit_sentences.md`, `audit_literature.md` in `runs/s9-test/audit/`), and only after reading
the auditor's verdicts joins the key files (arm, run and the two judges' verdicts). Reports human vs
Gemini vs Opus agreement per arm and the precision of the extra literature lines.

    uv run python -m analysis.audit_helper runs/s9-test/audit [--out runs/s10/audit_report.md]
        [--sheets <folder with sheets saved from the audit page>]

A sheet entry counts when its line after "Verdict:" (or "Relevant:") names exactly one label,
e.g. "Verdict: unsupported   Note: dose not in the line". A line that still lists every option,
or names none, is counted as not filled. Nothing is sent to any model."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis.common import md_table, pct

VERDICTS = ("supported", "unsupported", "contradicted", "not_enough_information")
_HEAD = re.compile(r"^##\s+([AL]\d{3})\b")
_VERDICT = re.compile(r"^\s*Verdict:\s*(.*?)(?:\s+Note:.*)?$", re.I)
_RELEVANT = re.compile(r"^\s*Relevant:\s*(.*?)(?:\s+Note:.*)?$", re.I)
_LABEL = re.compile(r"\b(supported|unsupported|contradicted|not_enough_information)\b", re.I)
_YESNO = re.compile(r"\b(yes|no)\b", re.I)


def _parse(text: str, field: re.Pattern[str], label: re.Pattern[str]) -> dict[str, str | None]:
    """sheet_id -> the one label given, or None when not filled (no label or several)."""
    out: dict[str, str | None] = {}
    current: str | None = None
    for line in text.splitlines():
        head = _HEAD.match(line)
        if head:
            current = head.group(1)
            out.setdefault(current, None)
            continue
        m = field.match(line)
        if m and current is not None:
            found = {x.lower() for x in label.findall(m.group(1))}
            out[current] = found.pop() if len(found) == 1 else None
    return out


def parse_sentence_sheet(text: str) -> dict[str, str | None]:
    return _parse(text, _VERDICT, _LABEL)


def parse_literature_sheet(text: str) -> dict[str, str | None]:
    return _parse(text, _RELEVANT, _YESNO)


def read_key(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _supported(v: str | None) -> bool | None:
    return None if v is None else v == "supported"


def sentence_report(
    human: Mapping[str, str | None], key: Sequence[Mapping[str, str]]
) -> dict[str, Any]:
    """Agreement per arm: human-Gemini, human-Opus, Gemini-Opus (exact label and supported vs
    not), human supported share, and the human x Gemini confusion table."""
    judges = sorted(
        k.removeprefix("verdict_") for k in (key[0] if key else {}) if k.startswith("verdict_")
    )
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for k in key:
        h = human.get(k["sheet_id"])
        if h is None:
            continue
        entry = {"human": h, **{j: k.get(f"verdict_{j}") for j in judges}}
        groups[str(k["arm"])].append(entry)
        groups["all"].append(entry)
    pairs = [("human", j) for j in judges] + [
        (a, b) for i, a in enumerate(judges) for b in judges[i + 1 :]
    ]
    rows = []
    for arm in sorted(groups, key=lambda a: (a == "all", a)):
        es = groups[arm]
        row: dict[str, Any] = {"arm": arm, "filled": len(es)}
        for who in ["human", *judges]:
            row[f"{who}_supported_pct"] = pct(sum(e[who] == "supported" for e in es), len(es))
        for a, b in pairs:
            row[f"{a}_vs_{b}_pct"] = pct(sum(e[a] == e[b] for e in es), len(es))
            row[f"{a}_vs_{b}_flag_pct"] = pct(
                sum(_supported(e[a]) == _supported(e[b]) for e in es), len(es)
            )
        rows.append(row)
    confusion: dict[str, dict[str, Counter[str]]] = {}
    for j in judges:
        c: dict[str, Counter[str]] = defaultdict(Counter)
        for e in groups["all"]:
            c[e["human"]][str(e[j])] += 1
        confusion[j] = c
    return {
        "sheet_entries": len(human),
        "filled": sum(v is not None for v in human.values()),
        "judges": judges,
        "by_arm": rows,
        "confusion": {j: {h: dict(v) for h, v in c.items()} for j, c in confusion.items()},
    }


def literature_report(
    human: Mapping[str, str | None], key: Sequence[Mapping[str, str]]
) -> dict[str, Any]:
    """Precision of the extra literature lines: relevant / filled."""
    known = {row["sheet_id"] for row in key}
    filled = {k: v for k, v in human.items() if v is not None and k in known}
    yes = sum(v == "yes" for v in filled.values())
    return {
        "sheet_entries": len(human),
        "filled": len(filled),
        "relevant": yes,
        "precision_pct": pct(yes, len(filled)),
    }


def run(audit_dir: Path, sheets_dir: Path | None = None) -> dict[str, Any]:
    """Read both filled sheets first (from `sheets_dir` when given, e.g. the sheets saved from
    the audit page `veritum viewer audit`; else from `audit_dir`), then join the keys."""
    sheets = audit_dir if sheets_dir is None else sheets_dir
    s_human = parse_sentence_sheet((sheets / "audit_sentences.md").read_text("utf-8"))
    l_human = parse_literature_sheet((sheets / "audit_literature.md").read_text("utf-8"))
    s_key = read_key(audit_dir / "audit_sentences_key.tsv")
    l_key = read_key(audit_dir / "audit_literature_key.tsv")
    return {
        "sentences": sentence_report(s_human, s_key),
        "literature": literature_report(l_human, l_key),
    }


def render(report: Mapping[str, Any]) -> str:
    s, lit = report["sentences"], report["literature"]
    out = [
        "# Hand audit: human vs judges\n",
        f"Sentences: {s['filled']} of {s['sheet_entries']} filled. "
        f"Judges: {', '.join(s['judges'])}.\n",
        md_table(s["by_arm"]),
        "\nHuman verdict (rows) vs each judge (columns):\n",
    ]
    for j, c in s["confusion"].items():
        labels = sorted({k for v in c.values() for k in v} | set(c))
        rows = [
            {"human": h, **{lab: c.get(h, {}).get(lab, 0) for lab in labels}} for h in sorted(c)
        ]
        out += [f"\n{j}:\n", md_table(rows, ["human", *labels])]
    out.append(
        f"\nExtra literature lines: {lit['filled']} of {lit['sheet_entries']} filled; relevant "
        f"{lit['relevant']} (precision {lit['precision_pct']}%).\n"
    )
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("audit_dir", type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument(
        "--sheets", type=Path, default=None, help="folder of the filled sheets (default: audit_dir)"
    )
    args = p.parse_args(argv)
    text = render(run(args.audit_dir, args.sheets))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
