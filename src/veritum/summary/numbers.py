"""The number gate: every number in a summary sentence appears in its cited lines at the
precision shown.

Number parsing, identifier stripping and the tolerance lookup come from VERITUM's preliminary
development: a number written with k decimals matches a line value within half a
unit of its last digit ("0.99" matches 0.9891; "29" matches 29.4; "0.1%" matches 0.00109).
Identifiers (gene and protein names, IDs, dates, tool-call IDs) are removed from the sentence before
its numbers are read. On the lines' side every digit run counts too (the 61 in "NRAS Q61"), so a
sentence may say "codon 61".
"""

from __future__ import annotations

import bisect
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from veritum.schemas.report import EvidenceLine

_IDENTIFIERS = [
    re.compile(r"\[?tc-[A-Za-z0-9-]+\]?"),
    re.compile(r"\bL\d{2,}\b"),  # line IDs
    re.compile(r"[\w.~-]*/[\w.-]+/[\w./-]+"),  # paths, URNs with slashes
    re.compile(r"(?<![\w-])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8}\b"),
    re.compile(r"\bTCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-\d{2}[A-Z]?)?\b"),
    re.compile(r"\bp\.[^\s,;|)\]]+"),
    re.compile(r"\bc\.[^\s,;|)\]]+"),
    re.compile(r"\bchr[0-9XYM]+[:_]\d[\d,]*(?:[-_:][^\s|,;)]*)?"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    # TP53, V600E, R130*, EID1226, VCV000073058, 10x (not 1.2e-5: an exponent is a number)
    re.compile(r"\b[A-Za-z][\w.]*\d[\w.*]*|\b\d+[A-DF-Za-df-z_][\w*]*"),
]
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:[eE]([-+−]?\d+))?(%?)")
_DIGITS = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class ReportNumber:
    text: str
    value: float
    tolerance: float


def strip_identifiers(text: str) -> str:
    for pattern in _IDENTIFIERS:
        text = pattern.sub(" ", text)
    return text


def parse_numbers(text: str) -> Iterator[ReportNumber]:
    """Numbers with the tolerance implied by how they are written (half the last digit)."""
    for m in _NUMBER.finditer(text):
        whole, frac, exp, pct = m.group(1), m.group(2) or "", m.group(3), m.group(4)
        value = float(whole.replace(",", "") + frac)
        decimals = len(frac) - 1 if frac else 0
        tol = 0.5 * 10.0**-decimals
        if exp is not None:
            e = int(exp.replace("−", "-"))
            if abs(e) > 300:  # not a value (e.g. a hash fragment)
                continue
            value, tol = value * 10.0**e, tol * 10.0**e
        if pct:
            value, tol = value / 100, tol / 100
        yield ReportNumber(m.group(0), value, tol)


class NumberIndex:
    """Sorted numbers for tolerance lookups."""

    def __init__(self, values: Iterable[float]) -> None:
        self.values = sorted({abs(v) for v in values if math.isfinite(v)})

    def has(self, value: float, tol: float) -> bool:
        value = abs(value)
        lo = bisect.bisect_left(self.values, value - tol * (1 + 1e-9) - 1e-12)
        return lo < len(self.values) and self.values[lo] <= value + tol * (1 + 1e-9) + 1e-12

    def __len__(self) -> int:
        return len(self.values)


def line_numbers(lines: Iterable[EvidenceLine]) -> NumberIndex:
    """Every number in the lines' text, quote sentence and record ID (digit runs included)."""
    values: list[float] = []
    for line in lines:
        texts = [line.text, line.source_record_id]
        if line.quote is not None:
            texts.append(line.quote.sentence)
        for text in texts:
            values.extend(n.value for n in parse_numbers(text))
            values.extend(float(d) for d in _DIGITS.findall(text))
    return NumberIndex(values)


def untraced_numbers(sentence: str, lines: Iterable[EvidenceLine]) -> list[str]:
    """Numbers of `sentence` that none of `lines` holds at the precision shown."""
    index = line_numbers(lines)
    return [
        n.text
        for n in parse_numbers(strip_identifiers(sentence))
        if not index.has(n.value, n.tolerance)
    ]
