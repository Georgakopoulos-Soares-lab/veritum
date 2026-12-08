"""Mutation spectra: the 96 SNV channels, trinucleotide opportunities, named features, and
homopolymer indels. Pure functions over base codes (A0 C1 G2 T3 N4, tools/reference.py).

Channels follow the usual pyrimidine convention: a change is written from the pyrimidine
(C or T) strand, so G>T at AGC is C>A at GCT. Channel index = substitution x 16 + 5' base x 4 +
3' base, substitutions in the order C>A, C>G, C>T, T>A, T>C, T>G. Opportunities are counted per
folded trinucleotide (32 contexts: pyrimidine center), so the rate of a channel is its share of
the sample's SNVs divided by the number of sites with its trinucleotide in the territory.
No signature fitting (decision 2): the spectrum itself drives the background.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

BASES = "ACGT"
SUBS = (("C", "A"), ("C", "G"), ("C", "T"), ("T", "A"), ("T", "C"), ("T", "G"))
CHANNELS = tuple(f"{b5}[{r}>{a}]{b3}" for r, a in SUBS for b5 in BASES for b3 in BASES)
_SUB_INDEX = {s: i for i, s in enumerate(SUBS)}
_COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


def channel_index(left: str, ref: str, right: str, alt: str) -> int | None:
    """96-channel index of ref>alt between left and right (None if not a clean SNV context)."""
    if (
        ref not in _COMP
        or alt not in _COMP
        or ref == alt
        or left not in _COMP
        or right not in _COMP
    ):
        return None
    if ref in "AG":
        left, ref, right, alt = _COMP[right], _COMP[ref], _COMP[left], _COMP[alt]
    return _SUB_INDEX[(ref, alt)] * 16 + BASES.index(left) * 4 + BASES.index(right)


def trinuc_of_channel(channel: int) -> int:
    """Folded trinucleotide index (0..31: center C=0..15, T=16..31) of a channel."""
    sub, context = divmod(channel, 16)
    return (0 if sub < 3 else 16) + context


def trinuc_counts(codes: np.ndarray) -> np.ndarray:
    """Counts of the 32 folded trinucleotides centered on codes[1:-1] (contexts with N skipped)."""
    if len(codes) < 3:
        return np.zeros(32, dtype=np.int64)
    left, mid, right = (
        codes[:-2].astype(np.int64),
        codes[1:-1].astype(np.int64),
        codes[2:].astype(np.int64),
    )
    ok = (left < 4) & (mid < 4) & (right < 4)
    left, mid, right = left[ok], mid[ok], right[ok]
    purine = (mid == 0) | (mid == 2)  # A or G center: take the other strand
    l2 = np.where(purine, 3 - right, left)
    r2 = np.where(purine, 3 - left, right)
    m2 = np.where(purine, 3 - mid, mid)
    centre = (m2 == 3).astype(np.int64)  # C -> 0, T -> 1
    return np.bincount(centre * 16 + l2 * 4 + r2, minlength=32)


def site_channels(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each center position of codes[1:-1] and each of its 3 alternative bases: the alt
    base code and the 96-channel index (-1 where the context has an N). Shapes (n, 3)."""
    left, mid, right = (
        codes[:-2].astype(np.int64),
        codes[1:-1].astype(np.int64),
        codes[2:].astype(np.int64),
    )
    n = len(mid)
    alts = np.zeros((n, 3), dtype=np.int64)
    chans = np.full((n, 3), -1, dtype=np.int64)
    for j in range(3):
        alt = (mid + 1 + j) % 4
        alts[:, j] = alt
        purine = (mid == 0) | (mid == 2)
        m2 = np.where(purine, 3 - mid, mid)
        a2 = np.where(purine, 3 - alt, alt)
        l2 = np.where(purine, 3 - right, left)
        r2 = np.where(purine, 3 - left, right)
        # substitution index within C>(A,G,T) or T>(A,C,G)
        sub = np.where(
            m2 == 1,
            np.select([a2 == 0, a2 == 2, a2 == 3], [0, 1, 2], -1),
            np.select([a2 == 0, a2 == 1, a2 == 2], [3, 4, 5], -1),
        )
        ok = (left < 4) & (mid < 4) & (right < 4) & (sub >= 0)
        chans[:, j] = np.where(ok, sub * 16 + l2 * 4 + r2, -1)
    return alts, chans


def spectrum(channels: Iterable[int | None]) -> np.ndarray:
    """Counts per channel (None ignored)."""
    counts = np.zeros(96, dtype=np.int64)
    for c in channels:
        if c is not None:
            counts[c] += 1
    return counts


def rates(
    counts: np.ndarray, opportunities32: np.ndarray, n_snvs: int, pseudocount: float
) -> np.ndarray:
    """Expected SNVs per site and alt base for each channel: n x p(channel) / sites(trinuc)."""
    p = (counts + pseudocount) / (counts.sum() + 96 * pseudocount)
    opp = np.array([opportunities32[trinuc_of_channel(c)] for c in range(96)], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(opp > 0, n_snvs * p / opp, 0.0)
    return np.asarray(out, dtype=float)


def named_features(counts: np.ndarray) -> dict[str, float | None]:
    """C>T at CpG and APOBEC-context (TCW>T/G) shares of the sample's SNVs."""
    total = int(counts.sum())
    if total == 0:
        return {"ct_at_cpg_fraction": None, "apobec_tcw_fraction": None}
    ct_cpg = sum(counts[2 * 16 + b5 * 4 + 2] for b5 in range(4))  # C>T with 3' G
    apobec = sum(counts[s * 16 + 3 * 4 + r] for s in (1, 2) for r in (0, 3))  # T[C>G/T]A|T
    return {
        "ct_at_cpg_fraction": float(ct_cpg) / total,
        "apobec_tcw_fraction": float(apobec) / total,
    }


def homopolymer_run(codes: np.ndarray, centre: int, base: int) -> int:
    """Length of the run of `base` through index `centre` of `codes` (0 if codes[center] differs
    and neither neighbor continues it)."""
    n = len(codes)
    left = centre
    while left - 1 >= 0 and codes[left - 1] == base:
        left -= 1
    right = centre - 1
    while right + 1 < n and codes[right + 1] == base:
        right += 1
    return max(0, right - left + 1)


def indel_at_homopolymer(
    kind: str, inserted_or_deleted: str, codes: np.ndarray, anchor: int, min_run: int
) -> bool:
    """Is a 1-bp indel at a homopolymer of at least `min_run` reference bases?

    `codes` is reference sequence around the event and `anchor` the index of the first
    reference base after the event point: the deleted base itself for a deletion, the base
    right after the insertion point for an insertion. The run is counted in the reference
    (the deleted base included).
    """
    if len(inserted_or_deleted) != 1 or inserted_or_deleted not in BASES:
        return False
    base = BASES.index(inserted_or_deleted)
    if kind == "DEL":
        return homopolymer_run(codes, anchor, base) >= min_run if codes[anchor] == base else False
    # insertion between anchor-1 and anchor: run of `base` on either side
    run = 0
    i = anchor
    while i < len(codes) and codes[i] == base:
        run += 1
        i += 1
    i = anchor - 1
    while i >= 0 and codes[i] == base:
        run += 1
        i -= 1
    return run >= min_run


def channel_names(indices: Sequence[int]) -> list[str]:
    return [CHANNELS[i] for i in indices]
