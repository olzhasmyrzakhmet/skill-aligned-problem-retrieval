"""Synthetic software tests only; all files stay in pytest's temporary directory."""
import importlib
import importlib.util
import json
import random
import re
import shutil
import subprocess
from types import SimpleNamespace

import polars as pl
import pytest
from PIL import Image

from bank import idea_a_eval as E


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    assert importlib.util.find_spec("bank.idea_a_test_review") is not None, "review bridge is not implemented"
    R = importlib.import_module("bank.idea_a_test_review")
    bank = tmp_path / "SYNTHETIC_ONLY"
    out = bank / "idea_a"
    out.mkdir(parents=True)
    for module, key, value in [(E, "OUT", out), (E, "BANK", bank), (E.I, "BANK", bank),
                               (E.I, "OUT", out), (E.I, "CROPS_A", bank / "crops_a"),
                               (E.I, "TEXT_A", out / "text_a.parquet"),
                               (E, "LISTS", out / "test_lists.json"), (E, "RES_J", out / "judge.parquet")]:
        monkeypatch.setattr(module, key, value)
    queries = [f"q{i:02}" for i in range(80)]
    rankings = {name: {q: [f"c{i:02}_{j}" for j in range(5)] if i < 10 else []
                       for i, q in enumerate(queries)} for name in ("A0", "A1", "B0", "B1")}
    pairs = [(q, c) for q, ids in rankings["A0"].items() for c in ids]
    sample = random.Random(0).sample(sorted(pairs), 40)
    review = next(p for p in pairs if p not in sample)
    rows = [{"qid": q, "cid": c, "verdict": "review" if (q, c) == review else "exact",
             "relation": "none" if (q, c) == review else "copy"} for q, c in pairs]
    ids = queries + [c for _, c in pairs]
    E.write_json(bank / E.TEST / "queries.json", queries)
    E.write_json(E.LISTS, rankings)
    pl.DataFrame(rows).write_parquet(E.RES_J)
    pl.DataFrame({"id": ids, "text": ["SYNTHETIC repaired: 2x + 3 = 11"] * len(ids),
                  "status": ["complete"] * len(ids)}).write_parquet(E.I.TEXT_A)
    pl.DataFrame({"id": ids, "majorUnit": ["중1-1"] * len(ids), "minorUnit": ["Synthetic unit"] * len(ids),
                  "workbookId": ["synthetic"] * len(ids)}).write_parquet(bank / "items.parquet")
    pl.DataFrame({"id": ids, "text": ["SYNTHETIC original: 2x + 3"] * len(ids)}).write_parquet(bank / "ocr_prob.parquet")
    pl.DataFrame({"id": ids, "has_figure": [True] * len(ids),
                  "description": ["SYNTHETIC figure: segment AB"] * len(ids)}).write_parquet(bank / "figures.parquet")
    for folder in (bank / "crops", bank / "crops_a"):
        folder.mkdir()
        for i in ids:
            Image.new("RGB", (24, 16), "white").save(folder / f"{i}.webp")
    E.write_json(E.LISTS.with_suffix(".sources.json"), E.list_sources())
    E.human_check(rankings, rows)  # The real evaluator creates the synthetic manifest.
    page = tmp_path / "SYNTHETIC_review.html"
    return SimpleNamespace(R=R, bank=bank, out=out, page=page, rankings=rankings, rows=rows,
                           sample=sample, review=review, tmp=tmp_path)


def page_data(page):
    return json.loads(re.search(r'<script id="review-data" type="application/json">(.*?)</script>',
                               page.read_text(encoding="utf-8"), re.S).group(1))


def exported(f, state, reviewer="SYNTHETIC fixture reviewer"):
    """Execute the actual page's pure export function, not a Python reimplementation."""
    node = shutil.which("node")
    assert node, "Node is required for the page-export integration tests"
    html = f.page.read_text(encoding="utf-8")
    logic = re.search(r'<script id="export-logic">(.*?)</script>', html, re.S).group(1)
    runner = f.tmp / "export.cjs"
    runner.write_text(logic + '\nconst x=JSON.parse(require("fs").readFileSync(0,"utf8"));\n'
                      'try { process.stdout.write(JSON.stringify(exportAnswers(x.bundle,x.state,x.reviewer))); }'
                      'catch(e) { process.stdout.write(JSON.stringify({error:e.message})); }', encoding="utf-8")
    result = subprocess.run([node, str(runner)], input=json.dumps({"bundle": page_data(f.page), "state": state,
                                                                "reviewer": reviewer}),
                            text=True, capture_output=True, check=True, encoding="utf-8")
    data = json.loads(result.stdout)
    if "error" in data:
        raise ValueError(data["error"])
    return data


def write_export(f, data):
    path = f.tmp / "SYNTHETIC_export.json"
    E.write_json(path, data)
    return path


def one_answer(f):
    item = page_data(f.page)["pairs"][0]
    return exported(f, {item["pid"]: {"verdict": "exact", "relation": "apply", "comment": "Synthetic only"}})


def test_build_binds_unique_union_and_displays_sources_without_labels(fixture):
    f = fixture
    receipt_path = f.R.build_page(f.page)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload = page_data(f.page)
    manifest = json.loads((f.out / "test_human_manifest.json").read_text(encoding="utf-8"))
    assert payload["manifest_sha256"] == E.digest(manifest)
    assert len(payload["pairs"]) == 41
    assert [(r["qid"], r["cid"]) for r in payload["pairs"]] == sorted(set(f.sample) | {f.review})
    assert len({r["pid"] for r in payload["pairs"]}) == 41
    assert set(payload["pairs"][0]) == {"pid", "qid", "cid", "q", "c"}
    side = payload["pairs"][0]["q"]
    assert side["text"] == "SYNTHETIC repaired: 2x + 3 = 11"
    assert side["original_text"] == "SYNTHETIC original: 2x + 3"
    assert side["figure"] == "SYNTHETIC figure: segment AB"
    assert len(side["images"]) == 2
    assert receipt["page_sha256"] == E.file_hash(f.page)
    assert f.R.build_page(f.page) == receipt_path  # Same immutable build is idempotent.
    assert not (f.out / "answers").exists()


def test_missing_manifest_never_creates_a_page_or_manifest(fixture):
    f = fixture
    manifest = f.out / "test_human_manifest.json"
    manifest.unlink()
    with pytest.raises(FileNotFoundError, match="manifest"):
        f.R.build_page(f.page)
    assert not manifest.exists() and not f.page.exists()


@pytest.mark.parametrize("source", ["lists", "judge", "text", "figure", "crop", "new_crop", "ocr", "items", "queries"])
def test_stale_sources_reject_import(fixture, source):
    f = fixture
    if source == "new_crop":
        (f.bank / "crops_a" / f"{f.sample[0][0]}.webp").unlink()
    f.R.build_page(f.page)
    export = write_export(f, one_answer(f))
    paths = {"lists": E.LISTS, "judge": E.RES_J, "text": E.I.TEXT_A,
             "figure": f.bank / "figures.parquet", "crop": f.bank / "crops" / f"{f.sample[0][0]}.webp",
             "new_crop": f.bank / "crops_a" / f"{f.sample[0][0]}.webp", "ocr": f.bank / "ocr_prob.parquet",
             "items": f.bank / "items.parquet", "queries": f.bank / E.TEST / "queries.json"}
    path = paths[source]
    path.write_bytes((path.read_bytes() if path.exists() else b"") + b"changed")
    with pytest.raises(ValueError, match="source|binding"):
        f.R.import_answers(export, f.page)
    assert not (f.out / "answers").exists()


def test_refingerprinted_manifest_cannot_reuse_page(fixture):
    f = fixture
    f.R.build_page(f.page)
    export = write_export(f, one_answer(f))
    path = f.out / "test_human_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["sample_pairs"].reverse()
    E.write_json(path, manifest)
    with pytest.raises(ValueError, match="manifest|binding"):
        f.R.import_answers(export, f.page)


def test_tampered_page_or_mapping_is_rejected(fixture):
    f = fixture
    receipt_path = f.R.build_page(f.page)
    export = write_export(f, one_answer(f))
    original = f.page.read_bytes()
    f.page.write_bytes(original + b"tampered")
    with pytest.raises(ValueError, match="page"):
        f.R.import_answers(export, f.page)
    f.page.write_bytes(original)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["page_manifest"]["mapping"][0]["cid"] = "unknown"
    E.write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match="manifest|binding"):
        f.R.import_answers(export, f.page)


@pytest.mark.parametrize("mutation", ["unknown", "duplicate", "verdict", "relation", "positive_relation", "reviewer", "source", "manifest", "page_binding", "empty"])
def test_invalid_exports_do_not_create_answers(fixture, mutation):
    f = fixture
    f.R.build_page(f.page)
    data = one_answer(f)
    if mutation == "unknown": data["answers"][0]["cid"] = "unknown"
    elif mutation == "duplicate": data["answers"].append(dict(data["answers"][0]))
    elif mutation == "verdict": data["answers"][0]["verdict"] = "yes"
    elif mutation == "relation": data["answers"][0]["relation"] = "other"
    elif mutation == "positive_relation": data["answers"][0]["relation"] = "none"
    elif mutation == "reviewer": data["reviewer"] = "  "
    elif mutation == "source": data["source"] = "model"
    elif mutation == "manifest": data["manifest_sha256"] = "0" * 64
    elif mutation == "page_binding": data["page_manifest_sha256"] = "0" * 64
    elif mutation == "empty": data["answers"] = []
    with pytest.raises(ValueError):
        f.R.import_answers(write_export(f, data), f.page)
    assert not (f.out / "answers").exists()


def test_page_exports_only_entered_valid_answers_and_review_stays_unresolved(fixture):
    f = fixture
    f.R.build_page(f.page)
    a, b, c, *_ = page_data(f.page)["pairs"]
    state = {a["pid"]: {"verdict": "ok", "relation": "story"}, b["pid"]: {"verdict": "review"},
             c["pid"]: {"verdict": "exact"}}
    data = exported(f, state)
    assert data["answers"] == [{"qid": a["qid"], "cid": a["cid"], "verdict": "ok", "relation": "story"},
                               {"qid": b["qid"], "cid": b["cid"], "verdict": "review", "relation": "none"}]
    f.R.import_answers(write_export(f, data), f.page)
    status, resolved = E.human_check(f.rankings, f.rows)
    assert status["complete"] is False and len(resolved) == 2
    assert status["sample_checked"] == int((a["qid"], a["cid"]) in f.sample)


@pytest.mark.parametrize("state,reviewer", [({}, "Synthetic reviewer"), ({}, ""), ({"pair_0001": {"comment": "only a note"}}, "Synthetic reviewer"),
                                           ({"pair_0001": {"verdict": "exact"}}, "Synthetic reviewer")])
def test_blank_or_unanswered_page_cannot_export_evidence(fixture, state, reviewer):
    f = fixture
    f.R.build_page(f.page)
    with pytest.raises(ValueError):
        exported(f, state, reviewer)


def test_page_requires_name_even_with_completed_answer(fixture):
    f = fixture
    f.R.build_page(f.page)
    pid = page_data(f.page)["pairs"][0]["pid"]
    with pytest.raises(ValueError, match="проверяющего"):
        exported(f, {pid: {"verdict": "no"}}, "  ")


def test_saved_answers_cannot_cross_manifest_or_display_bindings(fixture):
    f = fixture
    f.R.build_page(f.page)
    html = f.page.read_text(encoding="utf-8")
    logic = re.search(r'<script id="export-logic">(.*?)</script>', html, re.S).group(1)
    runner = f.tmp / "storage.cjs"
    runner.write_text(logic + '''
const first={manifest_sha256:"manifest-one",page_manifest_sha256:"page-one",pairs:[{pid:"pair_0001"}]};
const saved={page_manifest_sha256:"page-one",answers:{pair_0001:{verdict:"review"}},reviewer:"Synthetic",index:0};
const changed={...first,page_manifest_sha256:"page-two"};
console.log(JSON.stringify({same:restoreReview(first,saved),changed:restoreReview(changed,saved),
  empty:restoreReview(first,null),keysDiffer:storageKey(first)!==storageKey({...first,manifest_sha256:"manifest-two"})}));
''', encoding="utf-8")
    result = subprocess.run([shutil.which("node"), str(runner)], text=True, capture_output=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    got = json.loads(result.stdout)
    assert got["same"]["answers"] == {"pair_0001": {"verdict": "review"}}
    assert got["same"]["reviewer"] == "Synthetic"
    assert got["changed"] == {"answers": {}, "reviewer": "", "index": 0}
    assert got["empty"] == {"answers": {}, "reviewer": "", "index": 0}
    assert got["keysDiffer"] is True


def test_build_preserves_different_existing_page(fixture):
    f = fixture
    f.page.write_text("existing unrelated page", encoding="utf-8")
    with pytest.raises(FileExistsError):
        f.R.build_page(f.page)
    assert f.page.read_text(encoding="utf-8") == "existing unrelated page"
    assert not f.page.with_suffix(".manifest.json").exists()


@pytest.mark.parametrize("change", ["template", "display_payload"])
def test_export_and_saved_answers_are_bound_to_actual_renderer(fixture, monkeypatch, change):
    f = fixture
    f.R.build_page(f.page)
    old_bundle = page_data(f.page)
    old_export = write_export(f, one_answer(f))
    if change == "template":
        template = f.tmp / "changed_template.html"
        template.write_text(f.R.PAGE.read_text(encoding="utf-8").replace(
            'side("Задача A: решена на уроке",p.q)', 'side("Задача A: решена на уроке",p.c)'), encoding="utf-8")
        monkeypatch.setattr(f.R, "PAGE", template)
    else:
        original_side = f.R._side
        monkeypatch.setattr(f.R, "_side", lambda *args: {**original_side(*args), "text": "SYNTHETIC changed displayed condition"})
    new_page = f.tmp / "changed_page.html"
    f.R.build_page(new_page)
    new_bundle = page_data(new_page)
    assert old_bundle["manifest_sha256"] == new_bundle["manifest_sha256"]
    with pytest.raises(ValueError, match="binding"):
        f.R.import_answers(old_export, new_page)
    assert old_bundle["page_manifest_sha256"] != new_bundle["page_manifest_sha256"]
    logic = re.search(r'<script id="export-logic">(.*?)</script>', new_page.read_text(encoding="utf-8"), re.S).group(1)
    runner = f.tmp / "renderer_storage.cjs"
    runner.write_text(logic + '''
const x=JSON.parse(require("fs").readFileSync(0,"utf8"));
const saved={page_manifest_sha256:x.old.page_manifest_sha256,reviewer:"Synthetic",index:3,
  answers:{[x.old.pairs[0].pid]:{verdict:"no"}}};
console.log(JSON.stringify(restoreReview(x.current,saved)));
''', encoding="utf-8")
    result = subprocess.run([shutil.which("node"), str(runner)], input=json.dumps({"old": old_bundle, "current": new_bundle}),
                            text=True, capture_output=True, encoding="utf-8", check=True)
    assert json.loads(result.stdout) == {"answers": {}, "reviewer": "", "index": 0}
    assert not (f.out / "answers").exists()


def test_rendered_content_must_match_binding_even_if_page_receipt_hash_is_rewritten(fixture):
    f = fixture
    receipt_path = f.R.build_page(f.page)
    export = write_export(f, one_answer(f))
    f.page.write_text(f.page.read_text(encoding="utf-8").replace("SYNTHETIC repaired", "Changed displayed text"), encoding="utf-8")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["page_sha256"] = E.file_hash(f.page)
    E.write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match="render|payload|binding"):
        f.R.import_answers(export, f.page)
    assert not (f.out / "answers").exists()


def test_full_fixture_roundtrip_and_explicit_replacement_preserves_old_answers(fixture):
    f = fixture
    f.R.build_page(f.page)
    initial = one_answer(f)
    export = write_export(f, initial)
    answer_path = f.R.import_answers(export, f.page)
    old_bytes = answer_path.read_bytes()
    assert f.R.import_answers(export, f.page) == answer_path
    state = {p["pid"]: {"verdict": "no"} for p in page_data(f.page)["pairs"]}
    export = write_export(f, exported(f, state))
    with pytest.raises(FileExistsError):
        f.R.import_answers(export, f.page)
    assert answer_path.read_bytes() == old_bytes
    f.R.import_answers(export, f.page, replace=True)
    backups = list(answer_path.parent.glob("test_review.*.previous.json"))
    assert len(backups) == 1 and backups[0].read_bytes() == old_bytes
    status, resolved = E.human_check(f.rankings, f.rows)
    assert status["complete"] is True
    assert status["sample_checked"] == 40 and status["reviews_resolved"] == 1 and len(resolved) == 41


def translation_packet(f):
    assert hasattr(f.R, "translation_template"), "source-bound translation template is not implemented"
    path = f.tmp / "SYNTHETIC_ru_conditions.json"
    f.R.translation_template(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["translator"] = {"kind": "machine", "name": "SYNTHETIC translator", "provenance": "Isolated software fixture, no real translation."}
    for entry in data["entries"]:
        entry["ru_condition"] = f"СИНТЕТИЧЕСКОЕ условие {entry['id']}: найдите x."
    E.write_json(path, data)
    return path, data


def test_translation_template_is_blank_exact_blind_and_deterministic(fixture, monkeypatch, capsys):
    f = fixture
    assert hasattr(f.R, "translation_template"), "source-bound translation template is not implemented"
    path = f.tmp / "blank_translation.json"
    monkeypatch.setattr("sys.argv", ["idea_a_test_review", "translation-template", "--output", str(path)])
    f.R.main()
    assert str(path) in capsys.readouterr().out
    data = json.loads(path.read_text(encoding="utf-8"))
    expected_ids = sorted({i for pair in [*f.sample, f.review] for i in pair})
    assert data["schema"] == "idea_a_test_ru_conditions_v1"
    assert data["translator"] == {"kind": "", "name": "", "provenance": ""}
    assert [entry["id"] for entry in data["entries"]] == expected_ids
    assert set(data) == {"schema", "manifest_sha256", "sources_sha256", "translator", "entries"}
    for entry in data["entries"]:
        assert set(entry) == {"id", "source_sha256", "source", "ru_condition"}
        assert entry["ru_condition"] == ""
        assert entry["source"]["text"] == "SYNTHETIC repaired: 2x + 3 = 11"
        assert entry["source"]["figure"] == "SYNTHETIC figure: segment AB"
        assert all(entry["id"] in crop["path"] for crop in entry["source"]["crops"].values())
        assert entry["source_sha256"] == E.digest({"id": entry["id"], "source": entry["source"]})
    before = path.read_bytes()
    f.R.translation_template(path)
    assert path.read_bytes() == before
    assert not (f.out / "answers").exists()


def test_translation_template_requires_evaluator_manifest(fixture):
    f = fixture
    assert hasattr(f.R, "translation_template"), "source-bound translation template is not implemented"
    (f.out / "test_human_manifest.json").unlink()
    output = f.tmp / "not_created.json"
    with pytest.raises(FileNotFoundError):
        f.R.translation_template(output)
    assert not output.exists()


@pytest.mark.parametrize("mutation", ["manifest", "sources", "partial", "extra", "duplicate", "source_digest",
                                      "source_text", "swap_ids", "empty", "kind", "name", "provenance",
                                      "extra_field", "solution_field"])
def test_translation_packet_mutations_fail_before_page_creation(fixture, mutation):
    f = fixture
    path, data = translation_packet(f)
    row = data["entries"][0]
    if mutation == "manifest": data["manifest_sha256"] = "0" * 64
    elif mutation == "sources": data["sources_sha256"] = "0" * 64
    elif mutation == "partial": data["entries"].pop()
    elif mutation == "extra": data["entries"].append({**row, "id": "unknown"})
    elif mutation == "duplicate": data["entries"][1] = dict(row)
    elif mutation == "source_digest": row["source_sha256"] = "0" * 64
    elif mutation == "source_text":
        row["source"]["text"] = "Changed source text"
        row["source_sha256"] = E.digest({"id": row["id"], "source": row["source"]})
    elif mutation == "swap_ids":
        row["id"], data["entries"][1]["id"] = data["entries"][1]["id"], row["id"]
    elif mutation == "empty": row["ru_condition"] = "  "
    elif mutation == "kind": data["translator"]["kind"] = "verified"
    elif mutation == "name": data["translator"]["name"] = " "
    elif mutation == "provenance": data["translator"]["provenance"] = ""
    elif mutation == "extra_field": data["judge_verdict"] = "exact"
    elif mutation == "solution_field": row["solution"] = "not allowed"
    E.write_json(path, data)
    with pytest.raises(ValueError):
        f.R.build_page(f.page, translations=path)
    assert not f.page.exists() and not f.page.with_suffix(".manifest.json").exists()
    assert not (f.out / "answers").exists()


def test_translated_page_matches_ids_preserves_originals_and_roundtrips(fixture, monkeypatch, capsys):
    f = fixture
    path, packet = translation_packet(f)
    packet["entries"].reverse()  # Mapping must use IDs, never packet order.
    E.write_json(path, packet)
    monkeypatch.setattr("sys.argv", ["idea_a_test_review", "build", "--output", str(f.page), "--translations", str(path)])
    f.R.main()
    receipt_path = f.page.with_suffix(".manifest.json")
    assert str(receipt_path) in capsys.readouterr().out
    data = page_data(f.page)
    assert data["translation"] == packet["translator"]
    for pair in data["pairs"]:
        for key, id_key in (("q", "qid"), ("c", "cid")):
            assert pair[key]["ru_condition"] == f"СИНТЕТИЧЕСКОЕ условие {pair[id_key]}: найдите x."
            assert pair[key]["text"] == "SYNTHETIC repaired: 2x + 3 = 11"
            assert pair[key]["original_text"] == "SYNTHETIC original: 2x + 3"
            assert len(pair[key]["images"]) == 2
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["page_manifest"]["translations"]["sha256"] == E.file_hash(path)
    assert receipt["page_manifest"]["translations"]["path"] == str(path.resolve())
    with pytest.raises(ValueError):
        exported(f, {})
    state = {pair["pid"]: {"verdict": "no"} for pair in data["pairs"]}
    f.R.import_answers(write_export(f, exported(f, state)), f.page)
    status, _ = E.human_check(f.rankings, f.rows)
    assert status["complete"] is True and status["sample_checked"] == 40 and status["reviews_resolved"] == 1


def test_translation_packet_is_stale_after_source_figure_change(fixture):
    f = fixture
    path, _ = translation_packet(f)
    figures = f.bank / "figures.parquet"
    pl.read_parquet(figures).with_columns(pl.lit("Changed source figure").alias("description")).write_parquet(figures)
    with pytest.raises(ValueError, match="source binding"):
        f.R.build_page(f.page, translations=path)
    assert not f.page.exists()


def test_translation_condition_and_provenance_cannot_break_out_of_page_json(fixture):
    f = fixture
    path, packet = translation_packet(f)
    text = '</script><script>bad()</script><b>СИНТЕТИЧЕСКОЕ условие</b> & "'
    packet["entries"][0]["ru_condition"] = text
    packet["translator"]["provenance"] = text
    E.write_json(path, packet)
    f.R.build_page(f.page, translations=path)
    html = f.page.read_text(encoding="utf-8")
    assert text not in html and html.count("</script>") == 3
    payload = page_data(f.page)
    assert payload["translation"]["provenance"] == text
    entry_id = packet["entries"][0]["id"]
    shown = [p[k] for p in payload["pairs"] for k, id_key in (("q", "qid"), ("c", "cid")) if p[id_key] == entry_id]
    assert shown and all(side["ru_condition"] == text for side in shown)
    export = one_answer(f)  # Actual page JS remains parseable and usable.
    assert len(export["answers"]) == 1


@pytest.mark.parametrize("mutation", ["condition", "provenance", "removed"])
def test_translation_packet_change_rejects_old_page_export(fixture, mutation):
    f = fixture
    path, packet = translation_packet(f)
    f.R.build_page(f.page, translations=path)
    export = write_export(f, one_answer(f))
    if mutation == "removed":
        path.unlink()
    else:
        if mutation == "condition": packet["entries"][0]["ru_condition"] += " Изменённый текст."
        else: packet["translator"]["provenance"] = "Changed provenance"
        E.write_json(path, packet)
    with pytest.raises((ValueError, FileNotFoundError)):
        f.R.import_answers(export, f.page)
    assert not (f.out / "answers").exists()


def test_translation_change_invalidates_export_and_actual_storage_binding(fixture):
    f = fixture
    path, packet = translation_packet(f)
    f.R.build_page(f.page, translations=path)
    old = page_data(f.page)
    export = write_export(f, one_answer(f))
    packet["entries"][0]["ru_condition"] += " Дополнение условия."
    E.write_json(path, packet)
    new_page = f.tmp / "new_translation.html"
    f.R.build_page(new_page, translations=path)
    new = page_data(new_page)
    with pytest.raises(ValueError, match="binding"):
        f.R.import_answers(export, new_page)
    logic = re.search(r'<script id="export-logic">(.*?)</script>', new_page.read_text(encoding="utf-8"), re.S).group(1)
    runner = f.tmp / "translation_storage.cjs"
    runner.write_text(logic + '''
const x=JSON.parse(require("fs").readFileSync(0,"utf8"));
const saved={page_manifest_sha256:x.old.page_manifest_sha256,reviewer:"Synthetic",index:1,
  answers:{[x.old.pairs[0].pid]:{verdict:"no"}}};
console.log(JSON.stringify({state:restoreReview(x.current,saved),notice:translationNotice(x.current.translation)}));
''', encoding="utf-8")
    result = subprocess.run([shutil.which("node"), str(runner)], input=json.dumps({"old": old, "current": new}),
                            text=True, capture_output=True, encoding="utf-8", check=True)
    got = json.loads(result.stdout)
    assert got["state"] == {"answers": {}, "reviewer": "", "index": 0}
    assert "Машинный" in got["notice"] and "SYNTHETIC translator" in got["notice"]
    assert "не подтверждает" in got["notice"]


@pytest.mark.parametrize("level", ["schema", "translator", "condition", "crop", "escaped_condition"])
def test_translation_packet_rejects_duplicate_json_keys_at_every_level(fixture, level):
    f = fixture
    path, packet = translation_packet(f)
    entry = packet["entries"][0]
    fields = {"schema": ("schema", packet["schema"]), "translator": ("kind", packet["translator"]["kind"]),
              "condition": ("ru_condition", entry["ru_condition"]),
              "crop": ("path", entry["source"]["crops"]["original"]["path"]),
              "escaped_condition": ("ru_condition", entry["ru_condition"])}
    key, value = fields[level]
    member = json.dumps(key) + ":" + json.dumps(value, ensure_ascii=False)
    duplicate = ('"ru_\\u0063ondition":' + json.dumps(value, ensure_ascii=False)) if level == "escaped_condition" else member
    raw = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
    assert member in raw
    path.write_text(raw.replace(member, duplicate + "," + member, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        f.R.build_page(f.page, translations=path)
    assert not f.page.exists() and not f.page.with_suffix(".manifest.json").exists()
    assert not (f.out / "answers").exists()
