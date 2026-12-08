from typing import Any

import pytest
from pydantic import ValidationError

from veritum.schemas.evidence import (
    BurdenComponent,
    ConfounderCheck,
    EvidenceItem,
    Impact,
    Selection,
    ToolCall,
    Variant,
)
from veritum.tools.base import DRIVER_LABEL_WORDS, NEGATIVE_CLAIM_WORDS

# Tests of the shared models (ToolCall, Variant, EvidenceItem, parts of the record), with a
# small inline tool call.
_INPUTS: dict[str, Any] = {"variant": {"chrom": "chr7", "pos": 140753336, "ref": "A", "alt": "T"}}


@pytest.fixture
def example() -> dict[str, Any]:
    call = {
        "id": "tc-1",
        "tool": "alphamissense_score",
        "tool_version": "1",
        "inputs": _INPUTS,
        "inputs_hash": ToolCall.hash_inputs(_INPUTS),
        "outputs": {"status": "found"},
        "model_version": None,
        "started_at": "2026-11-06T12:00:00Z",
        "finished_at": "2026-11-06T12:00:01Z",
    }
    return {"tool_calls": [call]}


def _evidence(**overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "source": "AlphaMissense",
        "source_record_id": None,
        "evidence_type": "predicted",
        "description": "test",
        "value": 0.5,
        "unit": None,
        "model_version": "v1",
        "tissue": None,
        "calibrated_strength": None,
        "tool_call_id": "tc-1",
    }
    item.update(overrides)
    return item


def test_predicted_evidence_requires_model_version() -> None:
    with pytest.raises(ValidationError, match="predicted evidence requires model_version"):
        EvidenceItem.model_validate(_evidence(model_version=None))
    EvidenceItem.model_validate(_evidence(evidence_type="known", model_version=None))


def test_bad_tissue_id_fails() -> None:
    with pytest.raises(ValidationError):
        EvidenceItem.model_validate(_evidence(tissue="skin"))
    EvidenceItem.model_validate(_evidence(tissue="CL:0000148"))


@pytest.mark.parametrize("field,value", [("ref", "N"), ("alt", "a"), ("alt", "A-"), ("ref", "")])
def test_bad_alleles_fail(field: str, value: str) -> None:
    data = {"chrom": "chr1", "pos": 1, "ref": "A", "alt": "G", field: value}
    with pytest.raises(ValidationError):
        Variant.model_validate(data)


@pytest.mark.parametrize("chrom", ["1", "chr23", "chrMT", "chr0"])
def test_bad_chrom_fails(chrom: str) -> None:
    with pytest.raises(ValidationError):
        Variant(chrom=chrom, pos=1, ref="A", alt="G")


def test_variant_rejects_other_builds_and_zero_pos() -> None:
    with pytest.raises(ValidationError):
        Variant.model_validate(
            {"chrom": "chr1", "pos": 1, "ref": "A", "alt": "G", "build": "GRCh37"}
        )
    with pytest.raises(ValidationError):
        Variant(chrom="chr1", pos=0, ref="A", alt="G")


def test_variant_key() -> None:
    assert Variant(chrom="chr1", pos=12345, ref="A", alt="G").key == "chr1:12345:A>G"
    assert Variant(chrom="chrX", pos=7, ref="AT", alt="A").key == "chrX:7:AT>A"


def test_hash_inputs_is_stable_regardless_of_key_order() -> None:
    a = {"variant": "chr1:1:A>G", "tissue": "UBERON:0002097", "opts": {"x": 1, "y": [1, 2]}}
    b = {"opts": {"y": [1, 2], "x": 1}, "tissue": "UBERON:0002097", "variant": "chr1:1:A>G"}
    assert ToolCall.hash_inputs(a) == ToolCall.hash_inputs(b)
    assert len(ToolCall.hash_inputs(a)) == 64
    assert ToolCall.hash_inputs(a) != ToolCall.hash_inputs({**a, "tissue": "CL:0000148"})


def test_tool_call_rejects_wrong_hash_and_naive_datetimes(example: dict[str, Any]) -> None:
    call = example["tool_calls"][0]
    with pytest.raises(ValidationError, match="inputs_hash does not match"):
        ToolCall.model_validate({**call, "inputs_hash": "0" * 64})
    with pytest.raises(ValidationError):
        ToolCall.model_validate({**call, "started_at": "2026-11-06T12:00:00"})
    with pytest.raises(ValidationError, match="finished_at is before started_at"):
        ToolCall.model_validate({**call, "finished_at": "2026-11-06T11:00:00Z"})


def test_datetimes_are_normalised_to_utc(example: dict[str, Any]) -> None:
    call = ToolCall.model_validate(
        {
            **example["tool_calls"][0],
            "started_at": "2026-11-06T07:00:00-05:00",
            "finished_at": "2026-11-06T07:00:01-05:00",
        }
    )
    assert call.started_at.utcoffset() is not None
    assert call.started_at.utcoffset().total_seconds() == 0  # type: ignore[union-attr]
    assert call.started_at.hour == 12


@pytest.fixture
def outcome(example: dict[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = example["outcome_analyses"][0]
    return data


def test_gtex_source_and_clonality_check_accepted() -> None:
    item = EvidenceItem.model_validate(
        _evidence(source="GTEx", evidence_type="measured", model_version=None)
    )
    assert item.source == "GTEx"
    check = ConfounderCheck(test="clonality", result="r", passed=True, tool_call_id="tc-1")
    assert check.test == "clonality"


def _impact(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "score": 0.9,
        "basis": "predicted",
        "tool_call_ids": ["tc-1"],
        "reason": "r",
    }
    data.update(overrides)
    return data


def _selection(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "level": "weak",
        "background_expected": 1.0,
        "tool_call_id": "tc-1",
        "reason": "r",
    }
    data.update(overrides)
    return data


def _burden(example: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {**example["gene_burden"][0], **overrides}
    return data


def test_impact_score_bounds_and_tool_calls() -> None:
    Impact.model_validate(_impact(score=0.0))
    Impact.model_validate(_impact(score=1.0))
    for bad in (-0.01, 1.01):
        with pytest.raises(ValidationError):
            Impact.model_validate(_impact(score=bad))
    with pytest.raises(ValidationError, match="at least one tool_call_id"):
        Impact.model_validate(_impact(tool_call_ids=[]))
    with pytest.raises(ValidationError, match="at least one tool_call_id"):
        Impact.model_validate(_impact(score=None, basis="known", tool_call_ids=[]))
    with pytest.raises(ValidationError, match="basis other than 'none'"):
        Impact.model_validate(_impact(basis="none"))
    Impact.model_validate(_impact(score=None, basis="none", tool_call_ids=[]))
    Impact.model_validate(_impact(score=None, basis="measured"))


def test_selection_needs_tool_call_unless_insufficient() -> None:
    for level in ("strong", "moderate", "weak", "none_beyond_background"):
        with pytest.raises(ValidationError, match="requires a tool_call_id"):
            Selection.model_validate(_selection(level=level, tool_call_id=None))
        Selection.model_validate(_selection(level=level))
    Selection.model_validate(
        _selection(level="insufficient", tool_call_id=None, background_expected=None)
    )
    with pytest.raises(ValidationError):
        Selection.model_validate(_selection(level="passenger"))
    with pytest.raises(ValidationError):
        Selection.model_validate(_selection(background_expected=-1.0))


def test_reasons_are_at_most_300_characters() -> None:
    Impact.model_validate(_impact(reason="x" * 300))
    with pytest.raises(ValidationError):
        Impact.model_validate(_impact(reason="x" * 301))
    with pytest.raises(ValidationError):
        Selection.model_validate(_selection(reason="x" * 301))


def test_driver_label_words_shared_with_negative_claim_words() -> None:
    assert set(DRIVER_LABEL_WORDS) == {"passenger", "non-driver", "not a driver"}
    assert set(DRIVER_LABEL_WORDS) <= set(NEGATIVE_CLAIM_WORDS)


def test_burden_component_rules() -> None:
    variant = {"chrom": "chr1", "pos": 10, "ref": "A", "alt": "G"}
    base = {"impact_score": 0.5, "impact_basis": "predicted", "tool_call_id": "tc-1"}
    BurdenComponent.model_validate({**base, "element": variant, "region_type": "coding"})
    BurdenComponent.model_validate({**base, "element": "copy_number", "region_type": None})
    with pytest.raises(ValidationError, match="requires a region_type"):
        BurdenComponent.model_validate({**base, "element": variant, "region_type": None})
    with pytest.raises(ValidationError, match="has no region_type"):
        BurdenComponent.model_validate({**base, "element": "copy_number", "region_type": "coding"})
    with pytest.raises(ValidationError):
        BurdenComponent.model_validate({**base, "element": "amplification", "region_type": None})
    with pytest.raises(ValidationError, match="other than 'none'"):
        BurdenComponent.model_validate(
            {**base, "element": variant, "region_type": "coding", "impact_basis": "none"}
        )
