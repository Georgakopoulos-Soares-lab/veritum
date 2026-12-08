"""Data deposit, the runs archive (formerly "part 2"): the saved run outputs behind the
manuscript, scrubbed for release.

`veritum data deposit-runs --runs <runs folder> --out <folder inside this repo>` copies the run
outputs listed in `INCLUDE` (reports of every configuration, judge verdicts, scored files and the
analysis outputs) and scrubs every JSON, JSONL, Markdown and text file on the way:

1. Literature text: abstracts and full text (`abstract`, `body` of literature documents) are
   removed, and so is every literature passage (`quote` of a tool's literature item, the quoted
   part of a literature evidence `description`) that is not one of the verified sentences the
   reports quote (or an article title). Strings that hold JSON (or JSON cut by the judge's size
   cap) are scrubbed inside.
2. Horak et al. 2022 expert classes: per-variant `truth`, `expert*` and `horak_*` fields of
   Horak cases are removed; agreement counts and tables of counts stay.
3. CIViC-Fact: no per-pair rows or rendered claims (only aggregate results are copied).
4. Hand audit: only the files in `AUDIT_FILES` (the keys, the seeds, the two filled sheets, their
   label checksums, the lock time and the report) are copied, byte for byte and never scrubbed, so
   `audit_labels.sha256` still checks the sheets; the blank sheets and every other path with an
   `audit` part are skipped.
5. MaveDB: scores of score sets whose license is not CC0 or CC BY are removed from tool outputs
   and report lines (the set, its URN and its license stay).
6. API keys, request headers, absolute paths and user names are replaced.
7. Process records that are not results (`budget` and `spend` blocks with the authors' spending)
   are dropped.

Every scrub is counted in `SCRUB_REPORT.json`. The record's README, license and AlphaGenome
notice are copied from `docs/` (`copy_notices`). `MANIFEST.tsv` (sha256 of every file) and
`FILES.md` are written last. No model call; reads are not restricted, writes stay in the repo.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import shutil
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REMOVED = "[removed for the deposit: literature text; see the verified quote lines]"
REMOVED_HORAK = "[removed for the deposit: Horak et al. 2022 expert class]"
REMOVED_MAVEDB = "[removed for the deposit: MaveDB score set not CC0 or CC BY]"

# Folder or file patterns under runs/ (fnmatch on the relative POSIX path).
INCLUDE: tuple[str, ...] = (
    "s9-test/arms/*/run*/*.json",
    "s9-test/judgments-r1-both.jsonl",
    "s9-test/scored-gemini/*",
    "s9-test/scored-r1-both/*",
    "s9-test-arm3-r1/traces/*",
    "s9-test-arm5-r1/traces/*",
    "s9-horak/arms/*/run*/*.json",
    "s9-horak/scored/*",
    "s9-heldout/arms/*/run*/*.json",
    "s9-heldout/scored/*",
    "s9-probe/probe_summary.json",
    "s9-probe/probe.tsv",
    "s9-probe/answers.jsonl",
    "s9b-civicfact/reason_tally.txt",
    "s9b-civicfact/results.json",
    "s10/s10.json",
    "s10/s10-tables.md",
    "s10b/arms/*",
    "s10b/arms/*/run*/*.json",
    "s10b/scored/*",
    "s10b/s10b.json",
    "s10b/s10b-tables.md",
    "s10b/s10b-unsupported.md",
    "s10b-gemini-arm3-r1/traces/*",
    "s10b-gemini-arm5-r1/traces/*",
    "s13-test/arms/*/run*/*.json",
    "s13-test/scored-*/*",
    "s13/part-e/*",
    "s13-horak/arms/*/run*/*.json",
    "s13-horak/scored/*",
    "s13-horak/compare/*",
    "s13b/*",
    "s13b-test/arms/*/run*/*.json",
    "s13b-test/scored-*/*",
    "s13b-test/compare/*",
    "s13c/judgments-*.jsonl",
    "s13c/sample.json",
    "s13c/s13c-results.json",
    "s13c/s13c-not-supported.md",
    "s14/part-b/*",
    "s14-test/arms/*/run*/*.json",
    "s14-test/arms/lines/*",
    "s14-test/scored-*/*",
    "s14b/part-b/*",
    "s14b-test/arms/*/run*/*.json",
    "s14b-test/arms/lines/*",
    "s14b-test/scored-*/*",
)
SKIP_SUFFIXES = (".log", ".patch", ".sqlite")
# The hand audit (reported in the manuscript): copied byte for byte, never scrubbed.
AUDIT_FILES: tuple[str, ...] = (
    "s9-test/audit/audit_sentences_key.tsv",
    "s9-test/audit/audit_literature_key.tsv",
    "s9-test/audit/audit_seed.json",
    "s9-test/audit/filled/audit_sentences.md",
    "s9-test/audit/filled/audit_literature.md",
    "s9-test/audit/filled/audit_labels.sha256",
    "s9-test/audit/filled/locked_at.txt",
    "s9-test/audit/filled/audit_report.md",
)
CIVICFACT_AGGREGATE_KEYS = ("pairs", "agree", "flag_agree", "by_gold", "confusion")
DROP_TOP_KEYS = {"s10/s10.json": ("budget",), "s10b/s10b.json": ("spend",)}
DROP_MD_SECTIONS = {"s10b/s10b-tables.md": ("## Spend",)}
LIT_SOURCES = frozenset({"PubMed", "Europe PMC", "PMC", "bioRxiv", "medRxiv"})
HORAK_KEYS = re.compile(r"^(truth|expert.*|horak_.*)$")
_KEY = re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}")
_JSON_TEXT_FIELD = re.compile(r'("(?:abstract|body)"\s*:\s*)"(?:[^"\\]|\\.)*("|$)')
_JSON_QUOTE_FIELD = re.compile(r'("quote"\s*:\s*)"((?:[^"\\]|\\.)*)"')
_QUOTED = re.compile(r'"([^"]{20,})"')


@dataclass
class Scrubber:
    """State of one deposit build: verified sentences, license list, user paths, counts."""

    verified: set[str]
    blocked_mavedb: set[str]
    user_paths: tuple[str, ...] = ()
    user_names: tuple[str, ...] = ()
    counts: Counter[str] = field(default_factory=Counter)

    # ------------------------------------------------------------------ strings

    def text(self, s: str) -> str:
        """Keys, absolute paths and user names out of any string."""
        out = _KEY.sub("[redacted key]", s)
        for p in self.user_paths:
            if p in out:
                out = out.replace(p, "" if p.endswith("/") else "~")
                self.counts["absolute path"] += 1
        for n in self.user_names:
            if n in out:
                out = out.replace(n, "user")
                self.counts["user name"] += 1
        if out != s and _KEY.search(s):
            self.counts["api key"] += 1
        return out

    def json_text(self, s: str) -> str:
        """A string that holds JSON, possibly cut short: scrub inside it."""
        stripped = s.lstrip()
        if stripped[:1] in "{[":
            try:
                obj = json.loads(s)
            except ValueError:
                pass
            else:
                return json.dumps(self.value(obj, False), ensure_ascii=False)
        out = _JSON_TEXT_FIELD.sub(self._field_sub, s)
        out = _JSON_QUOTE_FIELD.sub(self._quote_sub, out)
        return out

    def _field_sub(self, m: re.Match[str]) -> str:
        self.counts["literature text in a JSON string"] += 1
        return f'{m.group(1)}"{REMOVED}"'

    def _quote_sub(self, m: re.Match[str]) -> str:
        try:
            quote = json.loads(f'"{m.group(2)}"')
        except ValueError:
            quote = m.group(2)
        if quote in self.verified:
            return m.group(0)
        self.counts["literature passage in a JSON string"] += 1
        return f'{m.group(1)}"{REMOVED}"'

    # ------------------------------------------------------------------ JSON values

    def value(self, obj: Any, horak: bool) -> Any:
        if isinstance(obj, dict):
            return self.mapping(obj, horak)
        if isinstance(obj, list):
            return [self.value(x, horak) for x in obj]
        if isinstance(obj, str):
            s = self.text(obj)
            if ('"abstract"' in s or '"body"' in s or '"quote"' in s) or s.lstrip()[:1] in "{[":
                s = self.json_text(s)
            return s
        return obj

    def mapping(self, d: dict[str, Any], horak: bool) -> dict[str, Any]:
        out: dict[str, Any] = {}
        name = str(d.get("name") or d.get("item_id") or "")
        horak_row = horak or name.upper().startswith("HORAK")
        literature = _is_literature(d)
        for k, v in d.items():
            if horak_row and HORAK_KEYS.match(k) and not isinstance(v, dict):
                out[k] = REMOVED_HORAK
                self.counts["Horak expert field"] += 1
                continue
            if (
                k in ("abstract", "body")
                and isinstance(v, str)
                and v
                and (literature or k == "abstract")
            ):
                out[k] = REMOVED
                self.counts[f"literature {k}"] += 1
                continue
            if k == "quote" and isinstance(v, str) and literature and not self._keep_quote(d, v):
                out[k] = REMOVED
                self.counts["literature passage"] += 1
                continue
            if k == "description" and isinstance(v, str) and d.get("source") in LIT_SOURCES:
                out[k] = self._description(v)
                continue
            out[k] = self.value(v, horak_row or "horak" in k.lower())
        return self._mavedb(out)

    def _keep_quote(self, d: dict[str, Any], quote: str) -> bool:
        where = d.get("quote_at") or {}
        return quote in self.verified or (isinstance(where, dict) and where.get("field") == "title")

    def _description(self, text: str) -> str:
        def sub(m: re.Match[str]) -> str:
            if m.group(1) in self.verified:
                return m.group(0)
            self.counts["literature passage in a description"] += 1
            return f'"{REMOVED}"'

        return _QUOTED.sub(sub, self.text(text))

    def _mavedb(self, d: dict[str, Any]) -> dict[str, Any]:
        """Remove scores of blocked MaveDB sets (tool-output matches, evidence items, lines)."""
        urn = _mavedb_urn(d)
        if urn is None or urn not in self.blocked_mavedb:
            return d
        changed = False
        for k in ("score", "value"):
            if d.get(k) is not None:
                d[k] = None
                changed = True
        for k in ("text", "description"):
            if isinstance(d.get(k), str):
                d[k] = REMOVED_MAVEDB
                changed = True
        if changed:
            self.counts["MaveDB score (license)"] += 1
        return d


def _is_literature(d: dict[str, Any]) -> bool:
    ident = str(d.get("id") or d.get("doc_id") or d.get("record_id") or "")
    return (
        d.get("source") in LIT_SOURCES
        or ident.startswith(("PMID:", "PMC", "DOI:"))
        or "pmid" in d
        or "pmcid" in d
    )


def _mavedb_urn(d: dict[str, Any]) -> str | None:
    for k in ("urn", "source_record_id", "accession"):
        v = d.get(k)
        if isinstance(v, str) and v.startswith("urn:mavedb:"):
            return v.split("#", 1)[0]
    return None


# ---------------------------------------------------------------------- inputs


def included(runs: Path, patterns: Iterable[str] = INCLUDE) -> list[Path]:
    """Files under `runs` matching the patterns; never an audit folder, log or database."""
    pats = tuple(patterns)
    out = []
    for path in sorted(runs.rglob("*")):
        rel = path.relative_to(runs).as_posix()
        if "audit" in rel.split("/") or not path.is_file() or path.suffix in SKIP_SUFFIXES:
            continue
        if any(fnmatch.fnmatch(rel, p) for p in pats):
            out.append(path)
    return out


def copy_audit(runs: Path, out: Path, names: Iterable[str] = AUDIT_FILES) -> list[str]:
    """Copy the hand-audit files byte for byte (missing ones are skipped and not listed)."""
    copied = []
    for rel in names:
        src = runs / rel
        if src.is_file():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out / rel)
            copied.append(rel)
    return copied


def blocked_mavedb_sets(licenses_md: Path) -> set[str]:
    """Score sets marked "no" in docs/mavedb-licenses.md (not CC0 or CC BY)."""
    out = set()
    for line in licenses_md.read_text("utf-8").splitlines():
        m = re.match(r"\| \[(urn:mavedb:[^\]]+)\].*\| (yes|no) \|\s*$", line)
        if m and m.group(2) == "no":
            out.add(m.group(1))
    return out


def iter_json_values(path: Path) -> Iterator[Any]:
    if path.suffix == ".json":
        yield json.loads(path.read_text("utf-8"))
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def verified_sentences(files: Iterable[Path]) -> tuple[set[str], list[str]]:
    """Verified quote sentences in the reports (collector quotes marked verified, and quotes an
    agent passed to `verify_citation` that the tool found verbatim), and every literature text
    seen (for the leak check)."""
    verified: set[str] = set()
    texts: list[str] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            q = o.get("quote")
            if isinstance(q, dict) and q.get("verification") == "verified" and q.get("sentence"):
                verified.add(str(q["sentence"]))
            if o.get("tool") == "verify_citation":  # an agent's quote the tool found verbatim
                ins, outs = o.get("inputs") or {}, o.get("outputs") or {}
                if outs.get("verification") == "verified" and isinstance(ins.get("quote"), str):
                    verified.add(ins["quote"])
            for k in ("abstract", "body"):
                if isinstance(o.get(k), str) and len(o[k]) > 200:
                    texts.append(o[k])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for f in files:
        if f.suffix in (".json", ".jsonl"):
            for obj in iter_json_values(f):
                walk(obj)
    return verified, texts


# ---------------------------------------------------------------------- build


def scrub_file(src: Path, dst: Path, rel: str, s: Scrubber) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    horak = "horak" in rel
    if src.suffix == ".json":
        obj = json.loads(src.read_text("utf-8"))
        if rel == "s9b-civicfact/results.json":
            obj = {k: obj[k] for k in CIVICFACT_AGGREGATE_KEYS if k in obj}
            s.counts["CIViC-Fact per-pair rows dropped"] += 1
        for key in DROP_TOP_KEYS.get(rel, ()):
            if obj.pop(key, None) is not None:
                s.counts[f"process record dropped ({key})"] += 1
        dst.write_text(
            json.dumps(s.value(obj, horak), indent=1, ensure_ascii=False) + "\n", "utf-8"
        )
    elif src.suffix == ".jsonl":
        with src.open(encoding="utf-8") as fh, dst.open("w", encoding="utf-8") as out:
            for line in fh:
                if line.strip():
                    obj = s.value(json.loads(line), horak)
                    out.write(json.dumps(obj, ensure_ascii=False) + "\n")
    elif src.suffix in (".md", ".txt", ".tsv"):
        text = src.read_text("utf-8")
        for head in DROP_MD_SECTIONS.get(rel, ()):
            if head in text:
                text = text[: text.index(head)].rstrip() + "\n"
                s.counts["process record dropped (Markdown section)"] += 1
        dst.write_text(s.json_text(s.text(text)), "utf-8")
    else:
        shutil.copyfile(src, dst)


def leak_check(out: Path, texts: Iterable[str], verified: set[str], window: int = 60) -> int:
    """Count literature texts that still have a passage (not part of a verified sentence) in the
    deposit. Three windows of `window` characters per distinct text are searched for. Every
    window holds a `step`-character piece starting at a multiple of `step` in any file where it
    occurs, so looking those pieces up every `step` characters finds every occurrence; each hit
    is then confirmed exactly."""
    step = window // 3
    probes: set[str] = set()
    for t in set(texts):
        for start in (len(t) // 5, len(t) // 2, (4 * len(t)) // 5):
            w = t[start : start + window]
            if len(w) == window and '"' not in w and "\\" not in w and "\n" not in w:
                if not any(w in v for v in verified):
                    probes.add(w)
    if not probes:
        return 0
    pieces: dict[str, list[tuple[str, int]]] = {}
    for probe in probes:
        for off in range(window - step + 1):
            pieces.setdefault(probe[off : off + step], []).append((probe, off))
    found: set[str] = set()
    for f in out.rglob("*"):
        if not (f.is_file() and f.suffix in (".json", ".jsonl", ".md", ".txt", ".tsv")):
            continue
        body = f.read_text("utf-8")
        for i in range(0, len(body) - step + 1, step):
            hits = pieces.get(body[i : i + step])
            if hits:
                for probe, off in hits:
                    if probe not in found and body[i - off : i - off + window] == probe:
                        found.add(probe)
    return len(found)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(out: Path) -> list[tuple[str, int, str]]:
    rows = []
    for f in sorted(out.rglob("*")):
        rel = f.relative_to(out).as_posix()
        if f.is_file() and rel not in ("MANIFEST.tsv",):
            rows.append((rel, f.stat().st_size, sha256_of(f)))
    lines = ["path\tbytes\tsha256"] + [f"{r}\t{b}\t{h}" for r, b, h in rows]
    (out / "MANIFEST.tsv").write_text("\n".join(lines) + "\n", "utf-8")
    return rows


def copy_notices(out: Path, repo: Path) -> list[str]:
    """Copy the record's README, license and AlphaGenome notice (`deposit.DEPOSIT_NOTICES`)
    from the repo at `repo` to the top of `out`, byte for byte; returns their deposit paths."""
    from veritum.release.deposit import DEPOSIT_NOTICES

    out.mkdir(parents=True, exist_ok=True)
    for dest, src in DEPOSIT_NOTICES.items():
        shutil.copyfile(repo / src, out / dest)
    return list(DEPOSIT_NOTICES)


def build(
    runs: Path,
    out: Path,
    licenses_md: Path,
    user_paths: tuple[str, ...] = (),
    user_names: tuple[str, ...] = (),
    log: Any = print,
    repo: Path | None = None,
) -> dict[str, Any]:
    files = included(runs)
    log(f"{len(files)} files to scrub")
    verified, texts = verified_sentences(files)
    log(f"{len(verified)} verified sentences; {len(texts)} literature texts seen")
    s = Scrubber(verified, blocked_mavedb_sets(licenses_md), user_paths, user_names)
    for i, src in enumerate(files, 1):
        rel = src.relative_to(runs).as_posix()
        scrub_file(src, out / "runs" / rel, rel, s)
        if i % 2000 == 0:
            log(f"  {i} files")
    copied_audit = copy_audit(runs, out / "runs")
    log(f"{len(copied_audit)} hand-audit files copied byte for byte")
    leaks = leak_check(out / "runs", texts, verified)
    report = {
        "files": len(files),
        "verified_sentences": len(verified),
        "literature_texts_seen": len(texts),
        "literature_leaks_found": leaks,
        "blocked_mavedb_sets": sorted(s.blocked_mavedb),
        "scrubs": dict(sorted(s.counts.items())),
    }
    (out / "SCRUB_REPORT.json").write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    if repo is not None:
        copy_notices(out, repo)
    return report
