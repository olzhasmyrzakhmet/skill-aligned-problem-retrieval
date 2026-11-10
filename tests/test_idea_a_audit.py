import hashlib
import json

import pytest

from bank.idea_a_audit import classify_support, classify_solution, select_stratified, save_selection


def test_metadata_presence_does_not_prove_supported():
    assert classify_support(None) == "UNKNOWN"
    assert classify_support({"ocr_complete": True, "figure_complete": True}) == "UNKNOWN"


def test_support_needs_all_four_manually_verified_dimensions():
    review = dict(ocr_complete=True, figure_complete=True, shared_context_complete=True, crop_complete=True)
    assert classify_support(review) == "VERIFIED_SUPPORTED"
    review["shared_context_complete"] = False
    assert classify_support(review) == "VERIFIED_INCOMPLETE"
    review["shared_context_complete"] = None
    assert classify_support(review) == "UNKNOWN"


def test_solution_requires_target_link_and_worked_reasoning():
    assert classify_solution(None) == "UNKNOWN"
    assert classify_solution(dict(target_match=True, worked_reasoning=None)) == "UNKNOWN"
    assert classify_solution(dict(target_match=True, worked_reasoning=False)) == "VERIFIED_ANSWERS_ONLY"
    assert classify_solution(dict(target_match=False, worked_reasoning=True)) == "VERIFIED_TARGET_MISMATCH"
    assert classify_solution(dict(target_match=True, worked_reasoning=True)) == "VERIFIED_MATCHING_WORKED"


def test_selection_is_order_independent_stratified_and_excludes_reserved():
    rows = [dict(id=str(i), semester=str(i % 2)) for i in range(12)]
    a = select_stratified(rows, ["semester"], 2, "seed", {"0"})
    assert a == select_stratified(rows[::-1], ["semester"], 2, "seed", {"0"})
    assert len(a) == 4 and "0" not in {r["id"] for r in a}
    assert len({r["selection_hash"] for r in a}) == 4


def test_manifest_saved_immutably_and_tampering_detected(tmp_path):
    path = tmp_path / "queries.json"
    data = dict(queries=[dict(id="x")], selection_seed="seed")
    digest = save_selection(path, data)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert save_selection(path, data) == digest
    with pytest.raises(ValueError, match="immutable"):
        save_selection(path, dict(queries=[]))


def test_readiness_proxy_requires_joint_conditions_and_is_not_semantic_support():
    from bank.idea_a_audit import readiness_proxy
    row = dict(ocr_text="condition", has_figure=True, figure_description="diagram", qc=dict(in_bounds=True, overlap=False, qc_flag=False))
    assert readiness_proxy(row, True, True) is True
    assert classify_support(None) == "UNKNOWN"
    assert readiness_proxy(row, True, False) is False
    row["figure_description"] = ""
    assert readiness_proxy(row, True, True) is False
    row["has_figure"] = None
    assert readiness_proxy(row, True, True) is False


def test_review_input_hash_binds_ocr_and_description():
    from bank.idea_a_audit import input_hash, validate_review
    row = dict(ocr_text="x>2", figure_description="line")
    context = dict(crop=dict(sha256="crop"), full_page=dict(sha256="page"))
    review = dict(evidence_input_sha256=input_hash(row), evidence_sha256=dict(crop="crop", full_page="page"))
    validate_review(row, review, context, None)
    row["ocr_text"] = "x<2"
    with pytest.raises(ValueError, match="input hash"):
        validate_review(row, review, context, None)
    review["evidence_input_sha256"] = input_hash(row)
    review["evidence_sha256"] = {}
    with pytest.raises(ValueError, match="evidence"):
        validate_review(row, review, context, None)

