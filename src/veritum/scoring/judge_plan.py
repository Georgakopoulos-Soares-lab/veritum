"""Dry run of the judging: what `veritum score run` would send, without sending anything.

`PlanJudge` stands in for a judge backend inside the real judging code (`judge_summaries`, with
its per-run reuse of identical sentences and its arm order): it records each request it is given
and answers every sentence "supported" with headline "not_stated", so the reuse index fills as it
would. Those placeholder answers are never saved and never scored. `label_plan` turns what it saw
into requests per run label, the number of Gemini jobs of at most `batch_size` requests, and an
estimated worst-case reservation per job (prompt characters / 4 input tokens plus the judge's
output cap, at batch prices on the run date).
"""

from __future__ import annotations

import datetime as dt
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from veritum.scoring.judge import (
    JUDGE_MAX_OUTPUT_TOKENS,
    JUDGE_SYSTEM,
    JudgeRequest,
    JudgeResponse,
)

SENTENCE_ID = re.compile(r'"sentence_id": "([^"]+)"')


@dataclass
class PlanJudge:
    """A judge backend that sends nothing (dry runs)."""

    name: str
    model: str
    label: str
    seen: list[JudgeRequest] = field(default_factory=list)

    def run(self, requests: Sequence[JudgeRequest]) -> dict[str, JudgeResponse]:
        out = {}
        for r in requests:
            self.seen.append(r)
            verdicts = [
                {"sentence_id": sid, "reason": "plan only (not sent)", "verdict": "supported"}
                for sid in SENTENCE_ID.findall(r.user)
            ]
            head = {"reason": "plan only", "label": "not_stated"}
            data = {"verdicts": verdicts, "headline": head}
            out[r.custom_id] = JudgeResponse(r.custom_id, data, self.model)
        return out


def request_tokens(user: str) -> int:
    return math.ceil((len(JUDGE_SYSTEM) + len(user)) / 4) + 10


def label_plan(
    judges: Sequence[PlanJudge],
    *,
    batch_size: int | None,
    run_date: dt.date,
) -> list[dict[str, Any]]:
    """One row per judge label: summaries' requests (identical requests counted once, as the
    Gemini judge sends them), jobs, and the estimated worst-case reservation of its largest job."""
    from veritum.llm.prices import upper_bound_usd
    from veritum.scoring.measures import price_table_for, priced_model

    rows = []
    for j in judges:
        table = price_table_for(j.model, run_date)
        model = priced_model(table, j.model)
        unique = list({r.user: r for r in j.seen}.values())
        size = batch_size if (j.name == "gemini" and batch_size) else max(1, len(unique))
        jobs = [unique[i : i + size] for i in range(0, len(unique), size)] if unique else []
        reserve = 0.0
        for job in jobs:
            usd = 0.0
            for r in job:
                usd += upper_bound_usd(
                    table, model, request_tokens(r.user), JUDGE_MAX_OUTPUT_TOKENS, batch=True
                )
            reserve = max(reserve, usd)
        rows.append(
            {
                "judge": j.name,
                "label": j.label,
                "requests": len(j.seen),
                "unique_requests": len(unique),
                "jobs": len(jobs),
                "largest_job_reservation_usd": round(reserve, 2),
            }
        )
    return rows
