import base64
import importlib
import io
import json

import pytest

from bank import solution_context as S


INST = "42b0e0ed-d999-4734-9b43-01bb182e80c3"
WB = "685565bd-e8f7-f4b9-0db2-750e183fc2d5"
IDS = [f"{i:08d}-3333-4333-8333-333333333333" for i in range(1, 5)]
PROBLEM = b"RIFF0000WEBPproblem-page"
SOLUTION = b"RIFF0000WEBPofficial-document"


def consumer():
    return importlib.import_module("bank.train_l2")


def setup_bank(tmp_path, monkeypatch, cached=False):
    module = consumer()
    monkeypatch.setattr(module, "BANK", tmp_path)
    (tmp_path / "pages").mkdir(exist_ok=True)
    (tmp_path / "pages" / f"{WB}_0000.webp").write_bytes(PROBLEM)
    rows = {pid: {"id": pid, "inst": INST, "workbookId": WB, "solPage": 0, "number": str(i+1),
                  "has_solution": True, "answer": "SECRET_DATABASE_ANSWER"} for i, pid in enumerate(IDS)}
    ex = dict(zip(("qid", "pos", "neg_a", "neg_b"), IDS), tmpl_a=1)
    text = {pid: f"math statement {i}" for i, pid in enumerate(IDS)}
    if cached:
        class Response(io.BytesIO):
            def geturl(self):
                return S.solution_reference(rows[IDS[0]], tmp_path)["url"]
        monkeypatch.setattr(S.urllib.request, "urlopen", lambda *a, **k: Response(SOLUTION))
        S.fetch_solution_page(rows[IDS[0]], tmp_path)
    def no_network(*a, **k):
        raise AssertionError("verification request must not fetch a source")
    monkeypatch.setattr(S.urllib.request, "urlopen", no_network)
    monkeypatch.setattr(S, "fetch_solution_page", no_network)
    return module, ex, text, rows


def images(request):
    return [base64.b64decode(block["source"]["data"]) for block in request["messages"][0]["content"] if block["type"] == "image"]


def test_actual_consumer_uses_only_origin_verified_solution_cache(tmp_path, monkeypatch):
    module, ex, text, rows = setup_bank(tmp_path, monkeypatch, cached=True)
    request = module.verify_request(ex, text, rows)
    assert images(request) == [SOLUTION] * 4
    serialized = json.dumps(request)
    assert "SECRET_DATABASE_ANSWER" not in serialized
    assert "link and reasoning unverified" in serialized
    assert module.VERIFY_SOURCE_VERSION in serialized
    assert (tmp_path / "pages" / f"{WB}_0000.webp").read_bytes() == PROBLEM


def test_actual_consumer_missing_solution_cache_never_attaches_problem_page(tmp_path, monkeypatch):
    module, ex, text, rows = setup_bank(tmp_path, monkeypatch)
    request = module.verify_request(ex, text, rows)
    assert images(request) == []
    assert "source unknown" in json.dumps(request)
    assert (tmp_path / "pages" / f"{WB}_0000.webp").read_bytes() == PROBLEM


def test_actual_consumer_missing_metadata_is_unknown_even_if_has_solution(tmp_path, monkeypatch):
    module, ex, text, rows = setup_bank(tmp_path, monkeypatch)
    for row in rows.values(): row["inst"] = None
    request = module.verify_request(ex, text, rows)
    assert images(request) == []
    assert "missing_solution_metadata" in json.dumps(request)


def test_corrupted_origin_is_not_silently_replaced_with_problem_cache(tmp_path, monkeypatch):
    module, ex, text, rows = setup_bank(tmp_path, monkeypatch, cached=True)
    origin = S.solution_reference(rows[IDS[0]], tmp_path)["origin_path"]
    from pathlib import Path
    body = json.loads(Path(origin).read_text(encoding="utf8")); body["kind"] = "problem"
    Path(origin).write_text(json.dumps(body), encoding="utf8")
    with pytest.raises(ValueError): module.verify_request(ex, text, rows)


def test_unsafe_legacy_page_block_is_removed_or_hard_fails(tmp_path, monkeypatch):
    module, _, _, _ = setup_bank(tmp_path, monkeypatch)
    if hasattr(module, "page_block"):
        with pytest.raises(RuntimeError): module.page_block(WB, 0)


@pytest.mark.parametrize("names", [("verify_raw.json",), ("verified.json",), ("verify_raw.json", "verified.json"), ("verify_source.json",)])
def test_stage_guard_precedes_load_provider_and_writes_and_preserves_old_artifacts(tmp_path, monkeypatch, names):
    module = consumer()
    monkeypatch.setattr(module, "L2", tmp_path)
    ledger_before = module.ev.USAGE
    before = {}
    for name in names:
        before[name] = b"historical bytes; do not parse or overwrite"
        (tmp_path / name).write_bytes(before[name])
    def forbidden(*a, **k):
        raise AssertionError("stage guard must execute before load/provider IO")
    monkeypatch.setattr(module, "load_examples", forbidden)
    monkeypatch.setattr(module.pl, "read_parquet", forbidden)
    monkeypatch.setattr(module.ev, "guard", forbidden)
    monkeypatch.setattr(module, "run_chunks", forbidden)
    with pytest.raises(SystemExit, match="source|historical|namespace"):
        module.stage_verify()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(before)
    assert all((tmp_path / name).read_bytes() == data for name, data in before.items())
    assert module.ev.USAGE == ledger_before


def test_fresh_namespace_records_source_version_before_provider_io(tmp_path, monkeypatch):
    module, ex, text, rows = setup_bank(tmp_path, monkeypatch)
    run = tmp_path / "fresh-run"; run.mkdir()
    monkeypatch.setattr(module, "L2", run)
    monkeypatch.setattr(module.ev, "USAGE", module.ev.USAGE)
    monkeypatch.setattr(module.ev, "EST_USD", dict(module.ev.EST_USD))
    ex_all = {"train": [ex]}
    (run / "examples.json").write_text(json.dumps(ex_all), encoding="utf8")
    monkeypatch.setattr(module, "load_examples", lambda: ex_all)
    import polars as pl
    def parquet(path):
        if path.name == "items.parquet": return pl.DataFrame(list(rows.values()))
        if path.name == "figures.parquet": return pl.DataFrame({"id": IDS, "has_figure": [False]*4, "description": [""]*4})
        if path.name == "ocr_prob.parquet": return pl.DataFrame({"id": list(text), "text": list(text.values())})
        raise AssertionError(path)
    monkeypatch.setattr(module.pl, "read_parquet", parquet)
    monkeypatch.setattr(module.ev, "guard", lambda *a: None)
    def provider(reqs, *args):
        source = json.loads((run / "verify_source.json").read_text(encoding="utf8"))
        assert source["source_version"] == module.VERIFY_SOURCE_VERSION
        assert source["request_payload_sha256"]
        assert not source["solution_link_verified"] and not source["contains_worked_reasoning"]
        assert set(reqs) == {ex["qid"]}
        assert module.ev.USAGE == run / "usage.jsonl"
        return {}
    monkeypatch.setattr(module, "run_chunks", provider)
    monkeypatch.setattr(module, "summarise_verify", lambda *a: None)
    module.stage_verify()
    assert (run / "verify_raw.json").exists()
