import base64
import importlib
import io
import json

import pytest


INST = "42b0e0ed-d999-4734-9b43-01bb182e80c3"
WB = "685565bd-e8f7-f4b9-0db2-750e183fc2d5"
ITEM = "6f95d291-fc59-a43d-99aa-669bb2d4d9a4"
WEBP = b"RIFF" + (8).to_bytes(4, "little") + b"WEBPmock"


def adapter():
    return importlib.import_module("bank.solution_context")


def item(**changes):
    return {"inst": INST, "workbookId": WB, "solPage": 0, "id": ITEM, "number": "15-2",
            "answer": "DO_NOT_EXPOSE_ANSWER", "grade": "DO_NOT_EXPOSE_GRADE", **changes}


def mock_fetch(monkeypatch, data=WEBP, redirect=False):
    seen = []
    class Response(io.BytesIO):
        def geturl(self):
            return "https://wrong.example/problems/0000.webp" if redirect else seen[-1][0]
    def opened(request, timeout):
        seen.append((request.full_url, timeout))
        return Response(data)
    monkeypatch.setattr(adapter().urllib.request, "urlopen", opened)
    return seen


def cached(tmp_path, monkeypatch):
    mock_fetch(monkeypatch)
    return adapter().fetch_solution_page(item(), tmp_path)


def test_explicit_solution_route_and_cache_do_not_collide_with_problem_page(tmp_path):
    ref = adapter().solution_reference(item(), tmp_path)
    assert ref["url"].endswith(f"/i/{INST}/w/{WB}/solutions/0000.webp")
    assert ref["image_path"] == str(tmp_path / "solution_pages" / INST / WB / "0000.webp")
    (tmp_path / "pages").mkdir()
    (tmp_path / "pages" / f"{WB}_0000.webp").write_bytes(WEBP)
    bundle = adapter().solution_bundle(item(), tmp_path)
    assert bundle["status"] == "solution_source_missing"
    assert bundle["source"] is None
    assert bundle["solution_link_verified"] is None
    assert bundle["contains_worked_reasoning"] is None


def test_institution_is_part_of_cache_identity(tmp_path):
    first = adapter().solution_reference(item(), tmp_path)
    second = adapter().solution_reference(item(inst="c528be9f-e399-0623-aeb4-9dcc008d739b"), tmp_path)
    assert first["image_path"] != second["image_path"]


@pytest.mark.parametrize("changes", [
    {"solPage": True}, {"solPage": -1}, {"solPage": "0"}, {"inst": "../escape"},
    {"workbookId": "not-a-uuid"}, {"id": "../bad"}, {"inst": 42},
])
def test_invalid_source_identity_fails_closed(tmp_path, changes):
    with pytest.raises(ValueError):
        adapter().solution_reference(item(**changes), tmp_path)


@pytest.mark.parametrize("field", ["inst", "workbookId", "solPage", "id"])
def test_missing_metadata_is_explicit_unknown(tmp_path, field):
    row = item(); row[field] = None
    bundle = adapter().solution_bundle(row, tmp_path)
    assert bundle["status"] == "missing_solution_metadata"
    assert bundle["source"] is None


def test_explicit_fetch_is_bounded_and_writes_origin(tmp_path, monkeypatch):
    seen = mock_fetch(monkeypatch)
    bundle = adapter().fetch_solution_page(item(), tmp_path)
    assert len(seen) == 1 and seen[0][1] == 30
    assert bundle["status"] == "solution_document_available"
    origin = json.loads(open(bundle["origin_path"], encoding="utf8").read())
    assert origin["kind"] == "solution"
    assert origin["bytes"] == len(WEBP)
    assert origin["item_reference"]["id"] == ITEM
    assert "DO_NOT_EXPOSE" not in json.dumps(origin)
    adapter().fetch_solution_page(item(), tmp_path)
    assert len(seen) == 1


@pytest.mark.parametrize("field,value", [("kind", "problem"), ("url", "https://wrong.example/solutions/0000.webp"),
                                       ("sha256", "0" * 64), ("bytes", 1)])
def test_wrong_provenance_is_rejected(tmp_path, monkeypatch, field, value):
    bundle = cached(tmp_path, monkeypatch)
    path = bundle["origin_path"]
    origin = json.loads(open(path, encoding="utf8").read()); origin[field] = value
    with open(path, "w", encoding="utf8") as stream: json.dump(origin, stream)
    with pytest.raises(ValueError): adapter().solution_bundle(item(), tmp_path)


def test_wrong_page_in_origin_is_rejected(tmp_path, monkeypatch):
    bundle = cached(tmp_path, monkeypatch)
    path = bundle["origin_path"]
    origin = json.loads(open(path, encoding="utf8").read()); origin["item_reference"]["solPage"] = 7
    with open(path, "w", encoding="utf8") as stream: json.dump(origin, stream)
    with pytest.raises(ValueError): adapter().solution_bundle(item(), tmp_path)


def test_ambiguous_duplicate_kind_in_origin_is_rejected(tmp_path, monkeypatch):
    bundle = cached(tmp_path, monkeypatch)
    path = bundle["origin_path"]
    with open(path, encoding="utf8") as stream: text = stream.read()
    with open(path, "w", encoding="utf8") as stream: stream.write('{"kind":"problem",' + text[1:])
    with pytest.raises(ValueError, match="duplicate"):
        adapter().solution_bundle(item(), tmp_path)


def test_bundle_cannot_substitute_a_problem_cache_path_even_for_identical_bytes(tmp_path, monkeypatch):
    bundle = cached(tmp_path, monkeypatch)
    other = tmp_path / "pages" / f"{WB}_0000.webp"
    other.parent.mkdir()
    other.write_bytes(WEBP)
    bundle["source"]["path"] = str(other)
    with pytest.raises(ValueError): adapter().message_blocks(bundle)


def test_page_reuse_preserves_origin_but_does_not_claim_a_verified_link(tmp_path, monkeypatch):
    first = cached(tmp_path, monkeypatch)
    row = item(id="71b56975-c322-e383-8ecb-dfb70da58538", number="16")
    other = adapter().solution_bundle(row, tmp_path)
    assert other["source"] == first["source"]
    assert other["item_reference"]["id"] == row["id"]
    assert other["solution_link_verified"] is None
    assert other["contains_worked_reasoning"] is None


def test_model_content_rechecks_origin_and_never_exposes_answer_or_claims_reasoning(tmp_path, monkeypatch):
    bundle = cached(tmp_path, monkeypatch)
    blocks = adapter().message_blocks(bundle)
    assert "DO_NOT_EXPOSE" not in json.dumps(blocks)
    assert "unverified" in blocks[0]["text"]
    assert "15-2" in blocks[0]["text"]
    assert base64.b64decode(blocks[1]["source"]["data"]) == WEBP
    with open(bundle["source"]["path"], "wb") as stream: stream.write(WEBP + b"changed")
    with pytest.raises(ValueError): adapter().message_blocks(bundle)


def test_missing_origin_does_not_trust_the_image(tmp_path, monkeypatch):
    bundle = cached(tmp_path, monkeypatch)
    from pathlib import Path
    Path(bundle["origin_path"]).unlink()
    assert adapter().solution_bundle(item(), tmp_path)["source"] is None
    with pytest.raises(ValueError): adapter().message_blocks(bundle)


@pytest.mark.parametrize("data,redirect", [(WEBP, True), (b"html", False)])
def test_redirect_or_non_webp_response_never_becomes_a_trusted_cache(tmp_path, monkeypatch, data, redirect):
    mock_fetch(monkeypatch, data, redirect)
    with pytest.raises(ValueError): adapter().fetch_solution_page(item(), tmp_path)
    assert not list(tmp_path.rglob("*.webp"))


def test_oversize_response_is_rejected_before_cache_write(tmp_path, monkeypatch):
    mock_fetch(monkeypatch, WEBP + b"0" * (adapter().MAX_BYTES + 1))
    with pytest.raises(ValueError): adapter().fetch_solution_page(item(), tmp_path)
    assert not list(tmp_path.rglob("*.webp"))
