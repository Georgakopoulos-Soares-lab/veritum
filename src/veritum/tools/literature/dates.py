"""Publication dates of literature records and the `as_of` filter.

PubMed: the date used is the earliest of the electronic date, the print date and the date the
record entered PubMed (entrez). A print date given only as a month, season or year counts as the
last day of that period, so a partial date never lets a record in early; the entrez date then
usually gives the exact day. Europe PMC: `firstPublicationDate`. Preprints: the posting date of
version 1. A record without a usable date is excluded in evaluation mode and counted.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
SEASONS = {
    "spring": (3, 5),
    "summer": (6, 8),
    "fall": (9, 11),
    "autumn": (9, 11),
    "winter": (12, 2),
}


def _month(token: str) -> int | None:
    return MONTHS.get(token.lower()[:3])


def period_end(text: str | None) -> tuple[dt.date, str] | None:
    """Last day of a PubMed date string and its precision: `2017 Dec 15` (day), `2006 Nov`
    (month), `2018 Jan-Feb` (month), `2018 Spring` (season), `2018` (year)."""
    if not text:
        return None
    text = text.strip().replace("/", " ")
    years = [int(y) for y in re.findall(r"\b(1[89]\d\d|2\d\d\d)\b", text)]
    if not years:
        return None
    year = years[-1]
    rest = re.sub(r"\b(1[89]\d\d|2\d\d\d)\b", " ", text).split()
    words = [w for part in rest for w in part.split("-") if w]
    season = next((SEASONS[w.lower()] for w in words if w.lower() in SEASONS), None)
    if season:
        end_month = season[1]
        if end_month < season[0] and len(years) == 1:
            year += 1  # Winter 2018 runs into 2019
        return dt.date(year, end_month, calendar.monthrange(year, end_month)[1]), "season"
    named = [m for m in (_month(w) for w in words if not w.isdigit()) if m]
    numbers = [int(w) for w in words if w.isdigit()]
    if not named and len(numbers) >= 2:  # numeric "2006 10 22"
        return dt.date(year, numbers[0], numbers[1]), "day"
    if not named and len(numbers) == 1:  # numeric "2006 10"
        named = numbers
        numbers = []
    if not named:
        return dt.date(year, 12, 31), "year"
    month = named[-1]
    if len(named) == 1 and numbers:
        return dt.date(year, month, numbers[-1]), "day"
    return dt.date(year, month, calendar.monthrange(year, month)[1]), "month"


def parse_day(text: str | None) -> dt.date | None:
    """A full date (`2017 Dec 15`, `2017/12/17 06:00`, `2017-12-15`); None if partial."""
    if not text:
        return None
    iso = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text.strip())
    if iso:
        return dt.date(int(iso[1]), int(iso[2]), int(iso[3]))
    parsed = period_end(text)
    return parsed[0] if parsed and parsed[1] == "day" else None


def pubmed_date(
    electronic: str | None, printed: str | None, entrez: str | None
) -> tuple[dt.date | None, str | None]:
    """(date used, basis): the earliest of the electronic, print (end of its period) and
    entrez dates."""
    candidates: list[tuple[dt.date, str]] = []
    e = parse_day(electronic)
    if e:
        candidates.append((e, "electronic"))
    p = period_end(printed)
    if p:
        candidates.append((p[0], "print" if p[1] == "day" else f"print (end of {p[1]})"))
    z = parse_day(entrez)
    if z:
        candidates.append((z, "entrez"))
    if not candidates:
        return None, None
    return min(candidates)


@dataclass
class DateFilter:
    """Applies `as_of` to records and keeps the record of what it did."""

    as_of: dt.date | None
    record_dates: dict[str, str] = field(default_factory=dict)
    no_date: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)

    def keep(self, record_id: str, date: dt.date | None) -> bool:
        if self.as_of is None:
            return True
        if date is None:
            self.no_date.append(record_id)
            return False
        if date > self.as_of:
            self.after.append(record_id)
            return False
        self.record_dates[record_id] = date.isoformat()
        return True

    def filter(self, items: Iterable[tuple[str, dt.date | None]]) -> list[str]:
        return [rid for rid, day in items if self.keep(rid, day)]

    def record(self, returned: Iterable[str] | None = None) -> dict[str, Any]:
        """The time-freeze record for the outputs (None outside evaluation mode). Dates are
        listed for the returned records (all kept records when `returned` is None)."""
        if self.as_of is None:
            return {}
        ids = list(self.record_dates) if returned is None else list(returned)
        return {
            "as_of": self.as_of.isoformat(),
            "record_dates": {i: self.record_dates[i] for i in ids if i in self.record_dates},
            "n_kept": len(self.record_dates),
            "n_excluded_no_date": len(self.no_date),
            "excluded_no_date": self.no_date[:50],
            "n_excluded_after_as_of": len(self.after),
        }
