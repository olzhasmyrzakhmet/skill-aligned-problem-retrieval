import base64
import hashlib
import json

import pytest

from bank.source_context import context_bundle, message_blocks


ITEM = "42b0e0ed-d999-4734-9b43-01bb182e80c3"
BOOK = "685565bd-e8f7-f4b9-0db2-750e183fc2d5"


def make_sources(tmp_path, page=0):
    (tmp_path / "crops").mkdir(exist_ok=True)
    (tmp_path / "pages").mkdir(exist_ok=True)
    (tmp_path / "crops" / f"{ITEM}.webp").write_bytes(b"target-crop")
    (tmp_path / "pages" / f"{BOOK}_{page:04d}.webp").write_bytes(b"full-page")
    return {"id": ITEM, "workbookId": BOOK, "page": page, "number": "5-3", "answer": "secret_answer"}


def test_bundle_uses_problem_page_zero_and_does_not_expose_answer(tmp_path):
    row = make_sources(tmp_path)
    row["solPage"] = 71
    bundle = context_bundle(row, tmp_path)
    assert bundle["status"] == "crop_and_page_available"
    assert bundle["full_page"]["path"].endswith("_0000.webp")
    assert bundle["full_page"]["sha256"] == hashlib.sha256(b"full-page").hexdigest()
    assert bundle["goal_inferred"] is False
    assert "secret_answer" not in json.dumps(bundle)


def test_missing_page_does_not_imply_the_crop_has_complete_instructions(tmp_path):
    row = make_sources(tmp_path)
    (tmp_path / "pages" / f"{BOOK}_0000.webp").unlink()
    bundle = context_bundle(row, tmp_path)
    assert bundle["status"] == "crop_only_page_missing"
    assert bundle["full_page"] is None
    assert bundle["context_completeness"] == "unverified"


def test_full_page_cannot_replace_a_missing_target_crop(tmp_path):
    row = make_sources(tmp_path)
    (tmp_path / "crops" / f"{ITEM}.webp").unlink()
    bundle = context_bundle(row, tmp_path)
    assert bundle["status"] == "target_crop_missing"
    with pytest.raises(ValueError, match="target crop"):
        message_blocks(bundle)


def test_message_keeps_target_crop_first_and_page_as_context_without_answers(tmp_path):
    blocks = message_blocks(context_bundle(make_sources(tmp_path, 49), tmp_path))
    images = [b for b in blocks if b["type"] == "image"]
    assert [base64.b64decode(b["source"]["data"]) for b in images] == [b"target-crop", b"full-page"]
    assert "secret_answer" not in json.dumps(blocks)
    assert "5-3" in blocks[0]["text"]


def test_context_link_cannot_silently_drift_to_another_page(tmp_path):
    row = make_sources(tmp_path, 49)
    row["page"] = 50
    assert context_bundle(row, tmp_path)["full_page"] is None


def test_image_mutation_after_bundle_creation_is_detected(tmp_path):
    bundle = context_bundle(make_sources(tmp_path), tmp_path)
    (tmp_path / "crops" / f"{ITEM}.webp").write_bytes(b"different-source")
    with pytest.raises(ValueError, match="changed"):
        message_blocks(bundle)
