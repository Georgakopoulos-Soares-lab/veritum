"""`veritum bench build` and `veritum bench freeze`: write the evaluation set and freeze it.

Outputs go to `data/benchmark/s4/` (gitignored; inside the write guard), with the set's own
manifest; the frozen exclusion inputs (cases used in VERITUM's preliminary development and
preliminary testing) are read from `data/benchmark/exclusions/`.

Nothing here runs the collector, `therapy_section` or a tool: the sealed test slice is never
given to system code.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import json
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from veritum import paths
from veritum.benchmarks import civicfact, contamination, horak
from veritum.benchmarks.civic_levels import LEVEL_ORDER, best_level
from veritum.benchmarks.heldout import (
    change_sets,
    civic_heldout,
    clinvar_heldout,
    conditional_resistance,
    new_civic_items,
    new_therapy_items,
    resistance_triples,
)
from veritum.benchmarks.references import ReferenceBuilder, VariantRow, summary_counts
from veritum.benchmarks.selection import Item, disjoint, select, strata_counts
from veritum.benchmarks.sources import config
from veritum.ingest.sources import CIVICFACT_BUILD, OPENFDA_LABEL_EXPORT

OUT = "benchmark/s4"
MANIFEST_COLUMNS = [
    "set",
    "stratum",
    "slice",
    "item_id",
    "cohort",
    "sample_id",
    "cancer_type",
    "oncotree",
    "gene",
    "protein_change",
    "variant_class",
    "chrom",
    "start",
    "ref",
    "alt",
    "hgvsc",
    "pilot_reasons",
    "ref_civic",
    "ref_clinvar",
    "ref_hotspots",
    "ref_mavedb",
    "ref_mavedb_status",
    "ref_gnomad",
    "ref_gnomad_status",
    "ref_fda",
    "ref_literature_pmids",
    "ref_resistance_triples",
    "ref_conditional_resistance",
    "ref_civic_new_therapy",
]
BATCH_COLUMNS = [
    "id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "cancer_type",
    "gene",
    "protein_change",
    "sample_id",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def manifest_row(item: Item, set_name: str, refs: dict[str, Any]) -> dict[str, Any]:
    r = item.row
    c = summary_counts(refs)
    return {
        "set": set_name,
        "stratum": item.stratum,
        "slice": item.slice,
        "item_id": r.item_id,
        "cohort": r.cohort,
        "sample_id": r.sample_id,
        "cancer_type": r.cancer_type,
        "oncotree": r.oncotree,
        "gene": r.gene,
        "protein_change": r.protein_change,
        "variant_class": r.variant_class,
        "chrom": r.key.chrom,
        "start": r.key.start,
        "ref": r.key.ref,
        "alt": r.key.alt,
        "hgvsc": r.hgvsc,
        "pilot_reasons": "; ".join(item.pilot_reasons),
        "ref_civic": c["civic"],
        "ref_clinvar": c["clinvar"],
        "ref_hotspots": c["hotspots"],
        "ref_mavedb": c["mavedb"],
        "ref_mavedb_status": refs["mavedb"]["status"],
        "ref_gnomad": c["gnomad"],
        "ref_gnomad_status": refs["gnomad"]["status"],
        "ref_fda": c["fda"],
        "ref_literature_pmids": c["literature_pmids"],
        "ref_resistance_triples": len(refs["therapy"]["resistance_triples"]),
        "ref_conditional_resistance": len(refs["therapy"].get("conditional_resistance") or []),
        "ref_civic_new_therapy": len(refs["therapy"]["civic_new_items"]),
    }


def batch_row(r: VariantRow) -> dict[str, Any]:
    """A collector batch row; a MAF splice placeholder ("X1067_splice") is no protein change."""
    return {
        "id": r.item_id.replace(":", "_"),
        "chrom": r.key.chrom,
        "pos": r.key.start,
        "ref": r.key.ref,
        "alt": r.key.alt,
        "cancer_type": r.cancer_type,
        "gene": r.gene,
        "protein_change": "" if r.protein_change.endswith("_splice") else r.protein_change,
        "sample_id": r.sample_id,
    }


def write_gzip_lines(path: Path, lines: Iterable[str]) -> None:
    """Gzip with no file name or time in the header, so equal content gives equal bytes."""
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        for line in lines:
            gz.write((line + "\n").encode("utf-8"))


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=columns, delimiter="\t", extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def literature_summary(all_refs: list[dict[str, Any]]) -> dict[str, Any]:
    status: dict[str, str] = {}
    level: dict[str, str] = {}
    per_variant = []
    pairs_by_level: Counter[str] = Counter()
    for refs in all_refs:
        per_variant.append(len(refs["literature"]))
        for lit in refs["literature"]:
            status[lit["pmid"]] = lit["open_access"]
            lvl = lit.get("match_level", "exact")
            pairs_by_level[lvl] += 1
            level[lit["pmid"]] = best_level([lvl, level.get(lit["pmid"], lvl)])
    counts = Counter(status.values())
    in_pmc = counts["pmc"] + counts["pmc_cc"]
    known = in_pmc + counts["no_pmc"]
    return {
        "unique_pmids": len(status),
        "pmid_variant_pairs": sum(per_variant),
        "variants_with_pmids": sum(1 for n in per_variant if n),
        "pmids_by_best_level": dict(sorted(Counter(level.values()).items(), key=_level_key)),
        "pmid_variant_pairs_by_level": dict(sorted(pairs_by_level.items(), key=_level_key)),
        "open_access": dict(counts),
        "in_pmc_share_known": round(in_pmc / known, 3) if known else None,
        "in_pmc_share_all": round(in_pmc / len(status), 3) if status else None,
        "cc_license_share_all": round(counts["pmc_cc"] / len(status), 3) if status else None,
    }


def _level_key(item: tuple[str, int]) -> int:
    order = (*LEVEL_ORDER, "gene", "other")
    return order.index(item[0]) if item[0] in order else len(order)


def by_level(records: list[dict[str, Any]]) -> dict[str, int]:
    return dict(
        sorted(Counter(r.get("match_level", "exact") for r in records).items(), key=_level_key)
    )


def pilot_reference_check(
    pilot: list[Item], refs_by_item: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """The pilot slice's named cases against their reference records: each resistance
    case's triples (drug, level, cancer-type match), each FDA pair's FDA matches, and each
    mainly-germline case's germline ClinVar rows."""
    out: dict[str, list[dict[str, Any]]] = {"resistance_cases": [], "fda_pairs": [], "germline": []}
    for i in pilot:
        refs = refs_by_item[i.row.item_id]
        name = f"{i.row.gene} {i.row.protein_change or i.row.hgvsc} {i.row.cancer_type}"
        reason = i.pilot_reasons[0] if i.pilot_reasons else ""
        if reason.startswith("resistance"):
            triples = refs["therapy"]["resistance_triples"]
            out["resistance_cases"].append(
                {
                    "case": name,
                    "triples": len(triples),
                    "same_cancer_type": sum(t["cancer_type_match"] == "same" for t in triples),
                    "by_level": by_level(triples),
                    "drugs": sorted({t["drug"].lower() for t in triples}),
                }
            )
        elif reason.startswith("FDA"):
            fda = [m for m in refs["therapy"]["fda"] if m["direction"] == "sensitivity"]
            out["fda_pairs"].append(
                {"case": name, "fda_sensitivity_matches": len(fda), "levels": by_level(fda)}
            )
        elif i.stratum == "mainly_germline":
            rows = [
                a
                for c in refs["clinvar"]
                for a in c["assertions"]
                if a["expected_section"] == "germline"
            ]
            out["germline"].append({"case": name, "germline_clinvar_rows": len(rows)})
    met = (
        all(c["triples"] > 0 for c in out["resistance_cases"])
        and all(c["fda_sensitivity_matches"] > 0 for c in out["fda_pairs"])
        and len(out["resistance_cases"]) >= 3
        and len(out["fda_pairs"]) >= 2
        and len(out["germline"]) >= 3
    )
    return {**out, "met": met}


def heldout_contamination_items(heldout: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for h in heldout:
        if h["source"] == "ClinVar":
            chrom, start, ref, alt = h["key"].split(":")
            out.append(
                {
                    "source": "ClinVar",
                    "item_id": h["item_id"],
                    "gene": h["gene"],
                    "chrom": chrom,
                    "vcf_pos": start,
                    "vcf_ref": ref,
                    "vcf_alt": alt,
                    "protein_change": "",
                    "consequence": "",
                }
            )
        else:
            out.append(
                {
                    k: h[k]
                    for k in (
                        "source",
                        "item_id",
                        "molecular_profile",
                        "disease",
                        "evidence_type",
                        "therapies",
                    )
                }
            )
    return out


def build(
    data_dir: Path,
    progress: Callable[[str], None] = print,
    out_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = config()
    out_dir = out_dir or data_dir / OUT
    check_not_frozen(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    builder = ReferenceBuilder(data_dir, cache_dir or paths.REPO_ROOT / "cache")
    sel = select(data_dir, builder, progress)
    progress("reference records")
    new_items = new_civic_items(data_dir)
    refs_by_item: dict[str, dict[str, Any]] = {}
    rows = []
    for set_name, items in (("report", sel.items), ("dev", sel.dev)):
        for item in items:
            refs = builder.references(item.row)
            leveled = builder.civic_leveled(item.row)
            refs["therapy"] = {
                "fda": refs["fda"],
                "civic_new_items": new_therapy_items(item.row, new_items, data_dir),
                "resistance_triples": resistance_triples(item.row, leveled),
                "conditional_resistance": conditional_resistance(item.row, leveled),
            }
            refs_by_item[item.row.item_id] = refs
            rows.append(manifest_row(item, set_name, refs))
    progress("time-held-out set")
    tcga_changes, pcawg_changes, grch37 = change_sets(data_dir)
    civic_new = civic_heldout(data_dir, tcga_changes, pcawg_changes, grch37, builder.literature)
    clinvar_new, clinvar_all = clinvar_heldout(data_dir)
    heldout = civic_new + clinvar_new
    for h in heldout:
        rows.append(
            {
                "set": "time_held_out",
                "stratum": h["source"],
                "slice": "held_out",
                "item_id": h["item_id"],
                "cohort": "+".join(
                    c for c, f in (("TCGA", h["seen_in_tcga"]), ("PCAWG", h["seen_in_pcawg"])) if f
                ),
                "gene": h.get("gene") or h.get("variants", ""),
            }
        )
    progress("CIViC-Fact")
    cf_path = data_dir / "raw" / "civicfact" / f"civicfact-{CIVICFACT_BUILD}" / "data.jsonl.gz"
    cf_rows = civicfact.slim(civicfact.load_pairs(cf_path))
    write_gzip_lines(out_dir / "civicfact_pairs.jsonl.gz", (json.dumps(r) for r in cf_rows))
    progress("Horak et al. 2022")
    horak_set = horak.build_horak(data_dir)
    if horak_set is not None:
        with (out_dir / "horak.jsonl").open("w", encoding="utf-8") as fh:
            for r in horak_set["rows"]:
                fh.write(json.dumps(r) + "\n")
    progress("contamination probe (prepared, not run)")
    probe_cfg = cfg["contamination"]
    from veritum.llm.prices import TokenUsage, cost_usd, load_prices

    table = load_prices()
    requests = [
        contamination.request(probe_cfg["model"], int(probe_cfg["max_tokens"]), i)
        for i in heldout_contamination_items(heldout)
    ]
    est = contamination.estimate(
        requests,
        lambda i, o: cost_usd(
            table, probe_cfg["model"], TokenUsage(input_tokens=i, output_tokens=o)
        ),
        float(probe_cfg["chars_per_token"]),
        int(probe_cfg["output_typical"]),
        int(probe_cfg["output_high"]),
    )
    with (out_dir / "contamination_requests.jsonl").open("w", encoding="utf-8") as fh:
        for held, req in zip(heldout, requests, strict=True):
            fh.write(json.dumps({"item_id": held["item_id"], "request": req}) + "\n")

    progress("writing files")
    write_tsv(out_dir / "manifest.tsv", rows, MANIFEST_COLUMNS)
    with (out_dir / "references.jsonl").open("w", encoding="utf-8") as fh:
        for item_id, refs in refs_by_item.items():
            fh.write(json.dumps({"item_id": item_id, "references": refs}, default=str) + "\n")
    with (out_dir / "heldout.jsonl").open("w", encoding="utf-8") as fh:
        for h in heldout:
            fh.write(json.dumps(h, default=str) + "\n")
    write_tsv(
        out_dir / "excluded_patients.tsv", sel.exclusions.rows(), ["patient_or_donor", "reason"]
    )
    write_tsv(
        out_dir / "pilot.tsv",
        [batch_row(i.row) for i in sel.items if i.slice == "pilot"],
        BATCH_COLUMNS,
    )
    write_tsv(out_dir / "dev.tsv", [batch_row(i.row) for i in sel.dev], BATCH_COLUMNS)

    report_refs = [refs_by_item[i.row.item_id] for i in sel.items]
    ref_totals: Counter[str] = Counter()
    for refs in report_refs:
        ref_totals.update(summary_counts(refs))
    summary = {
        "strata_targets": cfg["strata"],
        "strata_available_tumors": sel.available,
        "counts_per_stratum_and_slice": strata_counts(sel.items),
        "report_set": len(sel.items),
        "slices": dict(Counter(i.slice for i in sel.items)),
        "dev_slice": len(sel.dev),
        "dev_by_stratum": dict(Counter(i.stratum for i in sel.dev)),
        "cancer_types": dict(Counter(i.row.cancer_type for i in sel.items).most_common()),
        "pilot_requirements": sel.pilot_check,
        "disjoint": disjoint(sel),
        "excluded": {
            "patients_or_donors": len(sel.exclusions.patients),
            "by_reason": dict(Counter(sel.exclusions.patients.values())),
            "t1_variants": len(sel.exclusions.variants),
        },
        "reference_records_report_set": dict(ref_totals),
        "per_slice": slice_counts(
            refs_by_item, {i.row.item_id: i.slice for i in [*sel.items, *sel.dev]}
        ),
        "civic_by_level_report_set": by_level([c for r in report_refs for c in r["civic"]]),
        "pilot_reference_check": pilot_reference_check(
            [i for i in sel.items if i.slice == "pilot"], refs_by_item
        ),
        "variants_with_any_reference": sum(
            1
            for r in report_refs
            if any(
                summary_counts(r)[k]
                for k in ("civic", "clinvar", "hotspots", "mavedb", "gnomad", "fda")
            )
        ),
        "mavedb_status": dict(Counter(r["mavedb"]["status"] for r in report_refs)),
        "gnomad_status": dict(Counter(r["gnomad"]["status"] for r in report_refs)),
        "literature": literature_summary(report_refs),
        "therapy": {
            "fda_matches": sum(len(r["therapy"]["fda"]) for r in report_refs),
            "fda_by_level": dict(
                Counter(m["level"] for r in report_refs for m in r["therapy"]["fda"])
            ),
            "fda_by_level_and_direction": fda_level_direction(report_refs),
            "variants_with_fda": sum(1 for r in report_refs if r["therapy"]["fda"]),
            "civic_new_therapy_items": sum(
                len(r["therapy"]["civic_new_items"]) for r in report_refs
            ),
            "resistance_triples": sum(len(r["therapy"]["resistance_triples"]) for r in report_refs),
            "resistance_triples_by_level": by_level(
                [t for r in report_refs for t in r["therapy"]["resistance_triples"]]
            ),
            "resistance_triples_same_cancer_type_by_level": by_level(
                [
                    t
                    for r in report_refs
                    for t in r["therapy"]["resistance_triples"]
                    if t["cancer_type_match"] == "same"
                ]
            ),
            "resistance_triples_same_cancer_type": sum(
                1
                for r in report_refs
                for t in r["therapy"]["resistance_triples"]
                if t["cancer_type_match"] == "same"
            ),
            "variants_with_resistance_triple_same_type": sum(
                1
                for r in report_refs
                if any(t["cancer_type_match"] == "same" for t in r["therapy"]["resistance_triples"])
            ),
            "conditional_resistance": sum(
                len(r["therapy"]["conditional_resistance"]) for r in report_refs
            ),
            "conditional_resistance_same_cancer_type": sum(
                1
                for r in report_refs
                for c in r["therapy"]["conditional_resistance"]
                if c["cancer_type_match"] == "same"
            ),
        },
        "time_held_out": {
            "civic_new_items_all": len(new_items),
            "civic_new_items_tcga_pcawg": len(civic_new),
            "civic_by_type": dict(Counter(h["evidence_type"] for h in civic_new)),
            "civic_published_before_pin": dict(
                Counter(h["published_before_pin"] for h in civic_new)
            ),
            "clinvar_changes_all": clinvar_all,
            "clinvar_changes_tcga_pcawg": len(clinvar_new),
            "clinvar_by_change": dict(Counter(h["change"] for h in clinvar_new)),
        },
        "horak": (
            {"status": "loaded", **horak_set["counts"]}
            if horak_set is not None
            else {"status": "not loaded: supplementary tables not in data/raw/horak2022"}
        ),
        "civicfact": {"build": CIVICFACT_BUILD, **civicfact.counts(cf_rows)},
        "contamination_probe": {"model": probe_cfg["model"], **est.__dict__},
        "sources": {
            "civic_pinned": cfg["snapshots"]["civic_pinned"],
            "clinvar_pinned": cfg["snapshots"]["clinvar_pinned"],
            "openfda_export": OPENFDA_LABEL_EXPORT,
            "mavedb_release": "2026.3.2 (copied cache)",
            "gnomad": "v4.1 exomes AF extract",
            "hotspots": "v2",
            "civicfact_build": CIVICFACT_BUILD,
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return summary


def slice_counts(
    refs_by_item: dict[str, dict[str, Any]], slice_of: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Per slice (dev, pilot, test): reference records by source (expected lines only, as
    `summary_counts`), MaveDB found variants, FDA matches per level, resistance triples (all and
    same cancer type) and conditional resistance items (all and same cancer type)."""
    out: dict[str, dict[str, Any]] = {}
    for item_id, refs in refs_by_item.items():
        name = slice_of.get(item_id)
        if name is None:
            continue
        cell = out.setdefault(
            name,
            {
                "variants": 0,
                "records": Counter(),
                "fda_by_level": Counter(),
                "mavedb_found_variants": 0,
                "resistance_triples": 0,
                "resistance_triples_same_cancer_type": 0,
                "conditional_resistance": 0,
                "conditional_resistance_same_cancer_type": 0,
            },
        )
        therapy = refs.get("therapy") or {}
        triples = therapy.get("resistance_triples") or []
        conditional = therapy.get("conditional_resistance") or []
        cell["variants"] += 1
        cell["records"].update(summary_counts(refs))
        cell["fda_by_level"].update(m["level"] for m in refs.get("fda") or [])
        cell["mavedb_found_variants"] += (refs.get("mavedb") or {}).get("status") == "found"
        cell["resistance_triples"] += len(triples)
        cell["resistance_triples_same_cancer_type"] += sum(
            t.get("cancer_type_match") == "same" for t in triples
        )
        cell["conditional_resistance"] += len(conditional)
        cell["conditional_resistance_same_cancer_type"] += sum(
            c.get("cancer_type_match") == "same" for c in conditional
        )
    return {
        k: {
            **v,
            "records": dict(sorted(v["records"].items())),
            "fda_by_level": dict(sorted(v["fda_by_level"].items())),
        }
        for k, v in sorted(out.items())
    }


def folder_slice_counts(folder: Path) -> dict[str, dict[str, Any]]:
    """`slice_counts` of a written (or archived) set: its manifest.tsv and references.jsonl."""
    with (folder / "manifest.tsv").open(encoding="utf-8", newline="") as fh:
        slice_of = {
            r["item_id"]: r["slice"]
            for r in csv.DictReader(fh, delimiter="\t")
            if r["set"] in ("report", "dev")
        }
    refs: dict[str, dict[str, Any]] = {}
    with (folder / "references.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                refs[rec["item_id"]] = rec["references"]
    return slice_counts(refs, slice_of)


def fda_level_direction(report_refs: list[dict[str, Any]]) -> dict[str, int]:
    """FDA matches of the report set per "level/direction"."""
    c = Counter(f"{m['level']}/{m['direction']}" for r in report_refs for m in r["therapy"]["fda"])
    return dict(sorted(c.items()))


# Tracked paths that decide the outputs: these must be committed before a freeze. Other
# tracked files (docs, README) may carry uncommitted edits; freeze.json lists them.
FREEZE_PATHS = ("src", "configs", "tests", "pyproject.toml", "uv.lock")


def _changed(repo: Path, paths_: tuple[str, ...] = ()) -> list[str]:
    out = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", *paths_],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(line[3:] for line in out.splitlines() if line.strip())


def git_state(repo: Path = paths.REPO_ROOT) -> tuple[str, list[str], list[str]]:
    """(HEAD commit, uncommitted output-deciding paths, other uncommitted tracked paths)."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    code = _changed(repo, FREEZE_PATHS)
    other = [p for p in _changed(repo) if p not in code]
    return commit, code, other


class FreezeError(RuntimeError):
    pass


V1_DIR = "v1"
SELECTION_COLUMNS = ("set", "stratum", "slice", "item_id")


def _freeze_version(record: dict[str, Any]) -> int:
    return int(record.get("freeze_version", 1))


def version_dir(version: int) -> str:
    """The archive folder of a freeze version (`v1/`, `v2/`, ...)."""
    return f"v{version}"


def check_not_frozen(out_dir: Path) -> None:
    """A build may not overwrite a frozen set: allowed only when the current freeze (vN) and
    its files are archived in `vN/` (the rebuild for vN+1)."""
    target = out_dir / "freeze.json"
    if not target.exists():
        return
    n = _freeze_version(json.loads(target.read_text(encoding="utf-8")))
    archived = out_dir / version_dir(n) / "freeze.json"
    if not archived.is_file() or sha256(archived) != sha256(target):
        raise FreezeError(f"{out_dir} is frozen (v{n}); archive v{n} before a v{n + 1} rebuild")


def archive(data_dir: Path, expect: int | None = None) -> list[str]:
    """Copy the current freeze (vN) and every file it lists into `vN/`, byte for byte,
    checking each sha256 against the record. Returns the archived file names."""
    out_dir = data_dir / OUT
    target = out_dir / "freeze.json"
    if not target.exists():
        raise FreezeError("no freeze.json to archive")
    record = json.loads(target.read_text(encoding="utf-8"))
    n = _freeze_version(record)
    if expect is not None and n != expect:
        raise FreezeError(f"freeze.json is not v{expect}")
    folder = out_dir / version_dir(n)
    if folder.exists():
        raise FreezeError(f"{folder} exists")
    for name, meta in record["files"].items():
        if sha256(out_dir / name) != meta["sha256"]:
            raise FreezeError(f"{name} no longer matches the v{n} freeze")
    folder.mkdir()
    names = [*record["files"], "freeze.json"]
    for name in names:
        (folder / name).write_bytes((out_dir / name).read_bytes())
    for name, meta in record["files"].items():
        if sha256(folder / name) != meta["sha256"]:
            raise FreezeError(f"archived {name} differs from the v{n} freeze")
    return names


def archive_v1(data_dir: Path) -> list[str]:
    """`archive` for the v1 freeze (done when v2 was built)."""
    return archive(data_dir, 1)


def selection_rows(path: Path) -> list[tuple[str, ...]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return [tuple(r[c] for c in SELECTION_COLUMNS) for r in csv.DictReader(fh, delimiter="\t")]


def _previous(out_dir: Path, current: dict[str, Any]) -> int:
    """Check that the current freeze (vN) is archived unchanged and that the selection is the
    same as vN's (and v1's); return N."""
    n = _freeze_version(current)
    folder = out_dir / version_dir(n)
    archived = folder / "freeze.json"
    if not archived.is_file() or sha256(archived) != sha256(out_dir / "freeze.json"):
        raise FreezeError(f"archive v{n} (veritum bench archive) before a v{n + 1} freeze")
    for name, meta in current["files"].items():
        if sha256(folder / name) != meta["sha256"]:
            raise FreezeError(f"archived v{n} file {name} changed")
    now = selection_rows(out_dir / "manifest.tsv")
    for k in sorted({1, n}):
        old = out_dir / version_dir(k) / "manifest.tsv"
        if old.is_file() and now != selection_rows(old):
            raise FreezeError(f"the selection differs from v{k}; a v{n + 1} freeze keeps it")
    return n


def freeze(data_dir: Path, today: dt.date | None = None, reason: str = "") -> dict[str, Any]:
    """Write `freeze.json`: seed, snapshot dates, git commit, the data manifest's sha256, each
    output file's sha256, counts per stratum and slice. Refuses uncommitted changes in
    `FREEZE_PATHS` (other uncommitted tracked files are listed).

    v1 is written once. A later freeze vN+1 (with a `reason`) replaces vN only when vN and its
    files are archived unchanged in `vN/` and the selection (set, stratum, slice, item ID of
    every manifest row) is the same as vN's and v1's; it records vN's sha256 and which files
    changed."""
    out_dir = data_dir / OUT
    target = out_dir / "freeze.json"
    version, previous, n = 1, None, 0
    if target.exists():
        current = json.loads(target.read_text(encoding="utf-8"))
        if not reason:
            raise FreezeError(f"{target} exists: the evaluation set is already frozen")
        n = _previous(out_dir, current)
        version, previous = n + 1, current
    elif reason:
        raise FreezeError("no v1 freeze to supersede")
    commit, code, other = git_state()
    if code:
        raise FreezeError(f"uncommitted changes in {', '.join(code)}; commit before freezing")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    cfg = config()
    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "freeze.json")
    file_shas = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files}
    record: dict[str, Any] = {}
    if previous is not None:
        old = previous["files"]
        folder = version_dir(n)
        record = {
            "freeze_version": version,
            "reason": reason,
            "supersedes": {
                "version": n,
                "path": f"{folder}/freeze.json",
                "sha256": sha256(out_dir / folder / "freeze.json"),
                "git_commit": previous["git_commit"],
                "data_manifest_sha256": previous["data_manifest_sha256"],
            },
            "selection_unchanged": True,
            f"changed_from_v{n}": sorted(
                k for k in file_shas if k not in old or old[k]["sha256"] != file_shas[k]["sha256"]
            ),
            f"unchanged_from_v{n}": sorted(
                k for k in file_shas if k in old and old[k]["sha256"] == file_shas[k]["sha256"]
            ),
        }
        if version == 2:
            record["fda_by_level_and_direction_v1"] = _v1_fda_counts(out_dir / V1_DIR, previous)
        else:
            record[f"counts_v{n}"] = _previous_counts(out_dir / folder)
    record |= {
        "frozen_on": (today or dt.date.today()).isoformat(),
        "git_commit": commit,
        "uncommitted_other_files": other,
        "seed": cfg["seed"],
        "snapshots": cfg["snapshots"],
        "data_manifest_sha256": sha256(data_dir / "manifest.yaml"),
        "config_sha256": sha256(paths.REPO_ROOT / "configs" / "benchmark.yaml"),
        "files": file_shas,
        "counts_per_stratum_and_slice": summary["counts_per_stratum_and_slice"],
        "report_set": summary["report_set"],
        "dev_slice": summary["dev_slice"],
        "time_held_out": summary["time_held_out"],
        "civicfact": {k: summary["civicfact"][k] for k in ("build", "pairs", "verifier_subset")},
        "horak": summary["horak"],
        "sources": summary["sources"],
    }
    if version >= 2:
        record["fda_by_level_and_direction"] = summary["therapy"]["fda_by_level_and_direction"]
        record["literature"] = summary["literature"]
    if version >= 3:
        record["civic_by_level_report_set"] = summary.get("civic_by_level_report_set")
        record["resistance_triples"] = {
            k: summary["therapy"].get(k)
            for k in (
                "resistance_triples",
                "resistance_triples_by_level",
                "resistance_triples_same_cancer_type",
                "resistance_triples_same_cancer_type_by_level",
                "variants_with_resistance_triple_same_type",
            )
        }
        record["pilot_reference_check"] = summary.get("pilot_reference_check")
    if version >= 4:
        record["resistance_triples"] |= {
            k: summary["therapy"].get(k)
            for k in ("conditional_resistance", "conditional_resistance_same_cancer_type")
        }
        record["per_slice"] = summary.get("per_slice")
        record[f"per_slice_v{n}"] = folder_slice_counts(out_dir / version_dir(n))
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def _previous_counts(folder: Path) -> dict[str, Any]:
    """Reference counts of an archived freeze (from its summary.json)."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    therapy = summary.get("therapy", {})
    return {
        "reference_records_report_set": summary.get("reference_records_report_set"),
        "civic_by_level_report_set": summary.get("civic_by_level_report_set"),
        "resistance_triples": therapy.get("resistance_triples"),
        "resistance_triples_same_cancer_type": therapy.get("resistance_triples_same_cancer_type"),
        "variants_with_resistance_triple_same_type": therapy.get(
            "variants_with_resistance_triple_same_type"
        ),
        "literature_unique_pmids": summary.get("literature", {}).get("unique_pmids"),
    }


def _v1_fda_counts(v1_dir: Path, previous: dict[str, Any]) -> dict[str, int]:
    """FDA matches per level/direction in the archived v1 references (report set only)."""
    report = set()
    with (v1_dir / "manifest.tsv").open(encoding="utf-8", newline="") as fh:
        report = {r["item_id"] for r in csv.DictReader(fh, delimiter="\t") if r["set"] == "report"}
    refs = []
    with (v1_dir / "references.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["item_id"] in report:
                refs.append(rec["references"])
    return fda_level_direction(refs)
