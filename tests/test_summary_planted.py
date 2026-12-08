"""The planted-error set: well-formed, self-contained, and scored by the rule checks (no API)."""

from __future__ import annotations

from collections import Counter

from summary_fakes import ScriptedCaller

from veritum.summary import planted


def test_set_is_well_formed() -> None:
    items = planted.load_items()
    contexts = planted.load_contexts()
    labels = Counter(i["label"] for i in items)
    assert labels["correct"] >= 30 and sum(v for k, v in labels.items() if k != "correct") >= 30
    assert set(labels) == {*planted.ERROR_TYPES, "correct"}
    assert len({i["item_id"] for i in items}) == len(items)
    for item in items:
        ctx = contexts[item["report"]]
        assert all(c in ctx.lines for c in item["cites"]), item["item_id"]
    # never the KRAS G12V test-slice change
    assert not any("KRAS G12V" in i["text"] for i in items)


def test_rules_only_scoring() -> None:
    results = planted.evaluate(planted.load_items(), planted.load_contexts(), None)
    rows = {r["label"]: r for r in planted.catch_table(results)}
    assert rows["correct"]["rules"] == 0  # no false alarms on the correct sentences
    assert rows["all errors"]["rules"] >= 20
    assert rows["no_cited_support"]["rules"] == 0  # left to the verifier by design
    assert "| Type |" in planted.markdown_table(list(rows.values()))


def test_verifier_scoring_with_a_scripted_caller() -> None:
    def verifier(_request: object) -> dict[str, object]:
        return {"verdicts": [{"sentence_id": "S01", "reason": "x", "verdict": "unsupported"}]}

    caller = ScriptedCaller({"verifier": verifier})  # type: ignore[dict-item]
    results = planted.evaluate(planted.load_items(), planted.load_contexts(), caller)
    first = {r.item_id: r for r in results}
    assert first["E01"].verdict == "unsupported"  # E01 is S01 of its report
    assert any(r.verdict == "not_enough_information" for r in results)
