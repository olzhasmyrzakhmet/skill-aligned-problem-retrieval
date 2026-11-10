import json
import hashlib

import polars as pl
import pytest

from bank import idea_a_repair as repair


def test_failed_flagged_input_stays_unresolved_and_blocks_ready(tmp_path, monkeypatch):
    pl.DataFrame({"id": ["flagged", "normal"]}).write_parquet(tmp_path / "items.parquet")
    pl.DataFrame({"id": ["flagged", "normal"], "text": ["broken text", "complete"]}).write_parquet(tmp_path / "ocr_prob.parquet")
    flags = tmp_path / "flags.parquet"
    pl.DataFrame({"id": ["flagged", "normal"], "flagged": [True, False]}).write_parquet(flags)
    monkeypatch.setattr(repair, "BANK", tmp_path)
    monkeypatch.setattr(repair, "OUT", tmp_path)
    monkeypatch.setattr(repair, "FLAGS", flags)
    monkeypatch.setattr(repair, "TEXT_A", tmp_path / "text_a.parquet")
    monkeypatch.setattr(repair, "page_requests", lambda: [{"key": "page", "rows": [{"id": "flagged"}]}])
    monkeypatch.setattr(repair, "load_raw", lambda: [])
    with pytest.raises(SystemExit, match="unresolved"):
        repair.merge()
    rows = dict(pl.read_parquet(repair.TEXT_A).select("id", "status").iter_rows())
    assert rows == {"flagged": "unresolved", "normal": "not_flagged"}
    report = json.loads((tmp_path / "merge_report.json").read_text())
    assert report["ready"] is False
    assert report["unresolved_ids"] == ["flagged"]


def test_successful_repair_keeps_changed_text_and_ready(tmp_path, monkeypatch):
    pl.DataFrame({"id": ["x"]}).write_parquet(tmp_path / "items.parquet")
    pl.DataFrame({"id": ["x"], "text": ["old"]}).write_parquet(tmp_path / "ocr_prob.parquet")
    flags = tmp_path / "flags.parquet"
    pl.DataFrame({"id": ["x"], "flagged": [True]}).write_parquet(flags)
    for name, value in {"BANK": tmp_path, "OUT": tmp_path, "FLAGS": flags, "TEXT_A": tmp_path / "text_a.parquet"}.items():
        monkeypatch.setattr(repair, name, value)
    monkeypatch.setattr(repair, "page_requests", lambda: [{"key": "page", "rows": [{"id": "x"}]}])
    monkeypatch.setattr(repair, "load_raw", lambda: [{"key": "page", "ok": True, "text": "1\tcut\tshared\tnew body"}])
    repair.merge()
    row = pl.read_parquet(repair.TEXT_A).row(0, named=True)
    assert row["text"] == "shared\nnew body"
    assert row["status"] == "cut" and row["changed"]
    assert json.loads((tmp_path / "merge_report.json").read_text())["ready"] is True


@pytest.mark.parametrize("bad_hash", [False, True])
def test_manual_overlay_keeps_only_verified_target_body(tmp_path, monkeypatch, bad_hash):
    from pilot import config as C
    pl.DataFrame({"id": ["x"]}).write_parquet(tmp_path / "items.parquet")
    pl.DataFrame({"id": ["x"], "text": ["old and sibling"]}).write_parquet(tmp_path / "ocr_prob.parquet")
    pl.DataFrame({"id": ["x"], "flagged": [True]}).write_parquet(tmp_path / "flags.parquet")
    for name, value in {"BANK": tmp_path, "OUT": tmp_path, "FLAGS": tmp_path / "flags.parquet", "TEXT_A": tmp_path / "text_a.parquet"}.items():
        monkeypatch.setattr(repair, name, value)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(repair, "page_requests", lambda: [{"key": "page", "rows": [{"id": "x"}]}])
    machine = [{"key": "page", "ok": False, "text": "1 stem shared (1) FH (2) FD"}]
    monkeypatch.setattr(repair, "load_raw", lambda: machine)
    record = {"id": "x", "page_key": "page", "status": "stem", "stem": "verified dimensions", "body": "(2) FD", "replace_body": True,
              "source_path": "page.webp", "crop_path": "x.webp", "verified_by": "visual fixture inspection", "note": "content only, not labels"}
    for kind in ("source", "crop"):
        data = kind.encode()
        (tmp_path / record[kind + "_path"]).write_bytes(data)
        record[kind + "_sha256"] = hashlib.sha256(data).hexdigest()
    if bad_hash:
        record["crop_sha256"] = "wrong"
    (tmp_path / "repair_manual.json").write_text(json.dumps({"schema": "idea_a_manual_repair_v1", "records": [record]}))
    if bad_hash:
        with pytest.raises(ValueError, match="hash mismatch"):
            repair.merge()
        assert not repair.TEXT_A.exists()
    else:
        repair.merge()
        row = pl.read_parquet(repair.TEXT_A).row(0, named=True)
        assert row["text"] == "verified dimensions\n(2) FD"
        assert row["repair_source"] == "manual"
        assert json.loads(row["manual_provenance"])["verified_by"] == record["verified_by"]
        assert machine[0]["text"] == "1 stem shared (1) FH (2) FD"
        report = json.loads((tmp_path / "merge_report.json").read_text())
        assert report["ready"] and report["manual_ids"] == ["x"]
