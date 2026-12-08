"""Coding consequence of every possible SNV in a gene's canonical CDS.

Classes used by the AVI calibration:
- `truncating`: stop gained;
- `missense`: one amino acid replaced by another;
- `other`: synonymous, start lost (Met1 changed) and changes in an incomplete last codon.
Start-lost SNVs are put in `other`, not `truncating`, because their effect depends on the next
in-frame start; they are few. The canonical CDS is GENCODE v46's `CDS` features of the
Ensembl-canonical transcript, which exclude the stop codon, so no SNV here is stop-lost.
Translation uses the standard genetic code on the GRCh38 reference (no new dependency).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from veritum.tools import gencode, reference
from veritum.tools.base import ToolContext, ToolError

CLASSES = ("missense", "truncating", "other")
BASES = "ACGT"
# Standard code, codons in TCAG order is the usual table; here indexed 16*b1 + 4*b2 + b3 with
# A0 C1 G2 T3.
_AA = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L",
    "CTG": "L", "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V",
    "GTA": "V", "GTG": "V", "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P",
    "CCC": "P", "CCA": "P", "CCG": "P", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A", "TAT": "Y", "TAC": "Y", "TAA": "*",
    "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q", "AAT": "N", "AAC": "N",
    "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E", "TGT": "C",
    "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G",
    "GGG": "G",
}  # fmt: skip
CODON_TABLE = np.array([_AA[a + b + c] for a in BASES for b in BASES for c in BASES], dtype="<U1")


def classify(ref_aa: str, alt_aa: str, codon_index: int, complete: bool) -> str:
    """Consequence class of one amino-acid change."""
    if not complete:
        return "other"
    if codon_index == 0 and ref_aa != alt_aa:
        return "other"  # start lost
    if alt_aa == "*" and ref_aa != "*":
        return "truncating"
    if ref_aa == alt_aa:
        return "other"  # synonymous
    return "missense"


def cds_positions(cds: pd.DataFrame) -> tuple[str, str, np.ndarray]:
    """(chrom, strand, genomic positions in transcript order) of one canonical CDS."""
    chrom = str(cds["chrom"].iloc[0])
    rows = cds[cds["chrom"] == chrom]
    strand = str(rows["strand"].iloc[0])
    segs = sorted(zip(rows["start"], rows["end"], strict=True))
    pos = np.concatenate([np.arange(s, e + 1) for s, e in segs]).astype(np.int64)
    return chrom, strand, pos[::-1] if strand == "-" else pos


def consequence_table(codes: np.ndarray, positions: np.ndarray, strand: str) -> pd.DataFrame:
    """All SNVs of a CDS: pos, ref, alt (genomic, + strand), codon, aa_ref, aa_alt, consequence.

    `codes`: genomic + strand base codes (A0 C1 G2 T3, N4) at `positions` (transcript order).
    Positions whose codon contains an N are skipped.
    """
    codes = np.asarray(codes, dtype=np.int64)
    coding = np.where(codes < 4, 3 - codes, 4) if strand == "-" else codes
    n = len(coding)
    n_full = n // 3
    codon = np.arange(n) // 3
    frame = np.arange(n) % 3
    weight = np.array([16, 4, 1])[frame]
    trip = coding[: 3 * n_full].reshape(n_full, 3)
    has_n = np.r_[(trip > 3).any(axis=1), np.zeros(1, bool)]
    codon_code = np.r_[(trip * np.array([16, 4, 1])).sum(axis=1), 0]
    c = np.minimum(codon, n_full)  # index n_full = the incomplete tail
    complete = codon < n_full
    frames = []
    for alt in range(4):
        alt_coding = 3 - alt if strand == "-" else alt
        keep = (codes != alt) & (codes < 4) & ~has_n[c]
        idx = np.nonzero(keep)[0]
        ref_code = codon_code[c[idx]]
        mut_code = ref_code + (alt_coding - coding[idx]) * weight[idx]
        full = complete[idx]
        ref_aa = np.where(full, CODON_TABLE[np.where(full, ref_code, 0)], "?")
        alt_aa = np.where(full, CODON_TABLE[np.clip(np.where(full, mut_code, 0), 0, 63)], "?")
        cons = np.where(
            ~full,
            "other",
            np.where(
                (codon[idx] == 0) & (ref_aa != alt_aa),
                "other",
                np.where(
                    (alt_aa == "*") & (ref_aa != "*"),
                    "truncating",
                    np.where(ref_aa == alt_aa, "other", "missense"),
                ),
            ),
        )
        frames.append(
            pd.DataFrame(
                {
                    "pos": positions[idx].astype(np.int64),
                    "ref": np.array(list(BASES))[codes[idx]],
                    "alt": BASES[alt],
                    "codon": codon[idx] + 1,
                    "aa_ref": ref_aa,
                    "aa_alt": alt_aa,
                    "consequence": cons,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(["pos", "alt"], ignore_index=True)


class NoCanonicalCDSError(ToolError):
    """The gene (symbol or Ensembl ID) has no canonical protein-coding CDS in GENCODE v46."""


def gene_consequences(ctx: ToolContext, gene: str) -> pd.DataFrame:
    """Consequence of every possible SNV in the gene's canonical CDS (gene symbol or Ensembl ID)."""
    cds = gencode.cds_table(ctx)
    rows = cds[(cds["gene_name"] == gene) | (cds["gene_id"] == gene)]
    if rows.empty:
        raise NoCanonicalCDSError(f"{gene} has no canonical protein-coding CDS in GENCODE v46")
    rows = rows[rows["gene_id"] == rows["gene_id"].iloc[0]]
    chrom, strand, positions = cds_positions(rows)
    ref = reference.load_reference(ctx)
    lo, hi = int(positions.min()), int(positions.max())
    window = ref.codes(chrom, lo, hi)
    codes = window[positions - lo].astype(np.int64)
    return consequence_table(codes, positions, strand)


def snv_consequence(ctx: ToolContext, gene: str, pos: int, ref: str, alt: str) -> str | None:
    """Class of one SNV in the gene's canonical CDS; None if it is not a CDS SNV there or the
    reference base differs."""
    table = gene_consequences(ctx, gene)
    hit = table[(table["pos"] == pos) & (table["alt"] == alt)]
    if hit.empty or str(hit["ref"].iloc[0]) != ref:
        return None
    return str(hit["consequence"].iloc[0])


COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}


def cdna_change(
    ctx: ToolContext, gene: str, chrom: str, pos: int, ref: str, alt: str
) -> str | None:
    """HGVS c. notation of an SNV in the gene's GENCODE v46 canonical CDS (e.g. KRAS
    chr12:25245350 C>A -> c.35G>T), on the coding strand; None for other variants (one of
    the forms the LitVar2 mention filter looks for)."""
    if ref not in COMPLEMENT or alt not in COMPLEMENT:
        return None
    cds = gencode.cds_table(ctx)
    rows = cds[cds["gene_name"] == gene]
    if rows.empty:
        return None
    rows = rows[rows["gene_id"] == rows["gene_id"].iloc[0]]
    cds_chrom, strand, positions = cds_positions(rows)
    hit = np.nonzero(positions == pos)[0]
    if cds_chrom != chrom or hit.size == 0:
        return None
    if strand == "-":
        ref, alt = COMPLEMENT[ref], COMPLEMENT[alt]
    return f"c.{int(hit[0]) + 1}{ref}>{alt}"


# --------------------------------------------------------------------------- indel cDNA


def _revcomp(seq: str) -> str:
    return "".join(COMPLEMENT.get(b, "N") for b in reversed(seq))


def _junctions(positions: np.ndarray, strand: str) -> set[int]:
    """CDS indices k where k and k+1 are not adjacent in the genome (an exon junction)."""
    step = -1 if strand == "-" else 1
    gaps = np.nonzero(np.diff(positions) != step)[0]
    return {int(k) for k in gaps}


def hgvs_deletion(coding: str, first: int, last: int, joins: set[int]) -> str:
    """c. notation of a deletion of CDS indices first..last (0-based, coding strand), shifted
    3' as HGVS asks (not across an exon junction), with the deleted bases ("c.157delG")."""
    while last + 1 < len(coding) and last not in joins and coding[first] == coding[last + 1]:
        first, last = first + 1, last + 1
    where = f"{first + 1}" if first == last else f"{first + 1}_{last + 1}"
    return f"c.{where}del{coding[first : last + 1]}"


def hgvs_insertion(coding: str, after: int, seq: str, joins: set[int]) -> str:
    """c. notation of `seq` (coding strand) inserted after CDS index `after` (0-based): shifted
    3', and written as a duplication when it repeats the bases before it ("c.1882dupT")."""
    while after + 2 < len(coding) and after + 1 not in joins and coding[after + 1] == seq[0]:
        seq, after = seq[1:] + seq[0], after + 1
    n = len(seq)
    if after - n + 1 >= 0 and coding[after - n + 1 : after + 1] == seq:
        where = f"{after - n + 2}" if n == 1 else f"{after - n + 2}_{after + 1}"
        return f"c.{where}dup{seq}"
    return f"c.{after + 1}_{after + 2}ins{seq}"


def coding_sequence(ctx: ToolContext, chrom: str, strand: str, positions: np.ndarray) -> str:
    """The CDS bases on the coding strand, in transcript order."""
    lo, hi = int(positions.min()), int(positions.max())
    genomic = reference.load_reference(ctx).fetch(chrom, lo, hi).upper()
    bases = "".join(genomic[int(p) - lo] for p in positions)  # already in transcript order
    return "".join(COMPLEMENT.get(b, "N") for b in bases) if strand == "-" else bases


def indel_cdna_change(
    ctx: ToolContext, gene: str, chrom: str, pos: int, ref: str, alt: str
) -> str | None:
    """HGVS c. notation of a small deletion or insertion (MAF-style alleles, GRCh38) inside the
    gene's GENCODE v46 canonical CDS, in the MAF's style with bases (e.g. STK11 chr19:1207066
    G>- -> c.157delG), shifted 3'; None when it is not wholly in the CDS, is not a pure
    deletion or insertion, or the reference does not match (one of the forms the
    literature tools look for)."""
    if (ref == "-") == (alt == "-") or not set(ref + alt) <= set("ACGT-"):
        return None
    cds = gencode.cds_table(ctx)
    rows = cds[cds["gene_name"] == gene]
    if rows.empty:
        return None
    rows = rows[rows["gene_id"] == rows["gene_id"].iloc[0]]
    cds_chrom, strand, positions = cds_positions(rows)
    if cds_chrom != chrom:
        return None
    index = {int(p): i for i, p in enumerate(positions)}
    joins = _junctions(positions, strand)
    coding = coding_sequence(ctx, chrom, strand, positions)
    if alt == "-":  # deletion of pos .. pos + len(ref) - 1
        idx = [index.get(p) for p in range(pos, pos + len(ref))]
        if any(i is None for i in idx):
            return None
        ids = sorted(i for i in idx if i is not None)
        first, last = ids[0], ids[-1]
        if last - first + 1 != len(ref) or any(k in joins for k in range(first, last)):
            return None
        deleted = ref if strand == "+" else _revcomp(ref)
        if coding[first : last + 1] != deleted:
            return None
        return hgvs_deletion(coding, first, last, joins)
    a, b = index.get(pos), index.get(pos + 1)  # insertion between pos and pos + 1
    if a is None or b is None or abs(a - b) != 1:
        return None
    seq = alt if strand == "+" else _revcomp(alt)
    return hgvs_insertion(coding, min(a, b), seq, joins)
