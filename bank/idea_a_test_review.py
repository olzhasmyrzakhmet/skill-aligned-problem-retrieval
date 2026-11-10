"""Blank, source-bound human review for the existing final Idea A evaluator.

Build only after idea_a_eval has produced test_human_manifest.json. No model calls,
automatic translations, suggested answers, or answer-file reads occur during building.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import random
import re

import polars as pl

from bank import idea_a_eval as E

PAGE = Path(__file__).with_name("idea_a_test_review_page.html")


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _read_manifest() -> dict:
    path = E.OUT / "test_human_manifest.json"
    manifest = _read_json(path)  # Never create a manifest or inspect human answers here.
    for key, source in (("lists_sha256", E.LISTS), ("judge_sha256", E.RES_J), ("text_a_sha256", E.I.TEXT_A)):
        if not source.exists() or manifest.get(key) != E.file_hash(source):
            raise ValueError(f"human manifest source binding changed: {key}")
    rankings = E.read_lists(E.test_queries())
    pairs = sorted({(q, c) for system in rankings.values() for q, ids in system.items() for c in ids})
    rows = pl.read_parquet(E.RES_J, columns=["qid", "cid", "verdict", "relation"]).to_dicts()
    if len(rows) != len(pairs) or {(r["qid"], r["cid"]) for r in rows} != set(pairs):
        raise ValueError("incomplete or duplicate judge sources")
    for row in rows:
        if (row["verdict"] not in E.VERDICT_RU or row["relation"] not in {*E.RELATION_RU, "none"}
                or (row["verdict"] in E.I.YES and row["relation"] not in E.RELATION_RU)):
            raise ValueError("invalid judge source verdict/relation")
    expected = {"schema": "idea_a_test_human_manifest_v1", "lists_sha256": E.file_hash(E.LISTS),
                "judge_sha256": E.file_hash(E.RES_J), "text_a_sha256": E.file_hash(E.I.TEXT_A), "seed": 0,
                "sample_pairs": random.Random(0).sample(pairs, min(40, len(pairs))),
                "review_pairs": sorted((r["qid"], r["cid"]) for r in rows if r["verdict"] == "review")}
    if E.digest(manifest) != E.digest(expected):
        raise ValueError("human manifest differs from the evaluator's deterministic manifest")
    if len(expected["sample_pairs"]) != 40:
        raise ValueError("the final review requires the evaluator's full 40-pair sample")
    return manifest


def _mapping(manifest: dict) -> list[dict]:
    pairs = sorted({tuple(p) for field in ("sample_pairs", "review_pairs") for p in manifest[field]})
    if any(not isinstance(i, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", i) for p in pairs for i in p):
        raise ValueError("invalid manifest task identifier")
    return [{"pid": f"pair_{n:04d}", "qid": q, "cid": c} for n, (q, c) in enumerate(pairs, 1)]


def _display_sources(mapping: list[dict]) -> dict:
    paths = {"items": E.I.BANK / "items.parquet", "ocr": E.I.BANK / "ocr_prob.parquet",
             "figures": E.I.BANK / "figures.parquet", "queries": E.BANK / E.TEST / "queries.json"}
    for i in sorted({r[k] for r in mapping for k in ("qid", "cid")}):
        paths[f"crop_original:{i}"] = E.I.BANK / "crops" / f"{i}.webp"
        paths[f"crop_repaired:{i}"] = E.I.CROPS_A / f"{i}.webp"
    # Missing crops are bound too: adding one later invalidates an old page.
    return {key: {"path": str(path.resolve()), "sha256": E.file_hash(path) if path.exists() else None}
            for key, path in paths.items()}


def _source_binding(manifest: dict) -> dict:
    mapping = _mapping(manifest)
    return {"schema": "idea_a_test_review_page_manifest_v1", "human_manifest_sha256": E.digest(manifest),
            **{key: manifest[key] for key in ("lists_sha256", "judge_sha256", "text_a_sha256")},
            "mapping": mapping, "display_sources": _display_sources(mapping)}


def _side(i: str, ctx: dict, original: dict) -> dict:
    images = []
    for label, path in (("Исправленный crop", E.I.CROPS_A / f"{i}.webp"),
                        ("Исходный crop", E.I.BANK / "crops" / f"{i}.webp")):
        if path.exists():
            images.append({"label": label, "src": "data:image/webp;base64," + base64.b64encode(path.read_bytes()).decode("ascii")})
    return {"semester": ctx["sem"].get(i) or "", "unit": ctx["minor"].get(i) or "",
            "text": ctx["text"].get(i) or "", "original_text": original.get(i) or "",
            "figure": ctx["fig"].get(i) or "", "images": images}


def _display_pairs(mapping: list[dict]) -> list[dict]:
    ctx = E.I.load_ctx()
    original = dict(pl.read_parquet(E.I.BANK / "ocr_prob.parquet", columns=["id", "text"]).iter_rows())
    sides = {i: _side(i, ctx, original) for i in sorted({row[k] for row in mapping for k in ("qid", "cid")})}
    return [{**row, "q": sides[row["qid"]], "c": sides[row["cid"]]} for row in mapping]


def _translation_entries(sources: dict, pairs: list[dict]) -> list[dict]:
    entries = {}
    for pair in pairs:
        for id_key, side_key in (("qid", "q"), ("cid", "c")):
            i, side = pair[id_key], pair[side_key]
            source = {key: side[key] for key in ("semester", "unit", "text", "original_text", "figure")}
            source["crops"] = {kind: sources["display_sources"][f"crop_{kind}:{i}"] for kind in ("original", "repaired")}
            entry = {"id": i, "source_sha256": E.digest({"id": i, "source": source}), "source": source, "ru_condition": ""}
            if i in entries and entries[i] != entry:
                raise ValueError("inconsistent displayed source for one problem ID")
            entries[i] = entry
    return [entries[i] for i in sorted(entries)]


def translation_template(output: Path) -> Path:
    """Write a deterministic blank local translation packet for the actual fixed sample."""
    manifest = _read_manifest()
    sources = _source_binding(manifest)
    packet = {"schema": "idea_a_test_ru_conditions_v1", "manifest_sha256": E.digest(manifest),
              "sources_sha256": E.digest(sources), "translator": {"kind": "", "name": "", "provenance": ""},
              "entries": _translation_entries(sources, _display_pairs(sources["mapping"]))}
    if _source_binding(_read_manifest()) != sources:
        raise ValueError("source binding changed while building the translation template")
    output = Path(output)
    _immutable_write(output, (json.dumps(packet, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return output


def _unique_json_members(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _with_translations(sources: dict, pairs: list[dict], path: Path | None) -> tuple[dict, list[dict]]:
    if path is None:
        return sources, pairs
    path = Path(path)
    raw = path.read_bytes()
    packet = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_json_members)
    if (not isinstance(packet, dict) or set(packet) != {"schema", "manifest_sha256", "sources_sha256", "translator", "entries"}
            or packet["schema"] != "idea_a_test_ru_conditions_v1"
            or packet["manifest_sha256"] != sources["human_manifest_sha256"] or packet["sources_sha256"] != E.digest(sources)):
        raise ValueError("translation packet schema/source binding is invalid")
    translator = packet["translator"]
    if (not isinstance(translator, dict) or set(translator) != {"kind", "name", "provenance"}
            or any(not isinstance(translator[key], str) or not translator[key].strip() for key in translator)
            or translator["kind"] not in {"human", "machine"}):
        raise ValueError("translation requires a declared kind, translator name and provenance")
    expected = {entry["id"]: entry for entry in _translation_entries(sources, pairs)}
    entries = packet["entries"]
    if not isinstance(entries, list) or len(entries) != len(expected):
        raise ValueError("translations must cover exactly the fixed displayed problem IDs")
    translated = {}
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {"id", "source_sha256", "source", "ru_condition"}
                or not isinstance(entry["id"], str) or entry["id"] not in expected or entry["id"] in translated):
            raise ValueError("unknown, duplicate or invalid translation entry")
        i = entry["id"]
        if entry["source_sha256"] != expected[i]["source_sha256"] or entry["source"] != expected[i]["source"]:
            raise ValueError("translation problem/source binding changed")
        if not isinstance(entry["ru_condition"], str) or not entry["ru_condition"].strip():
            raise ValueError("every translation needs a nonempty Russian condition")
        translated[i] = entry["ru_condition"]
    binding = {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "translator": translator}
    displayed = [{**pair, "q": {**pair["q"], "ru_condition": translated[pair["qid"]]},
                  "c": {**pair["c"], "ru_condition": translated[pair["cid"]]}} for pair in pairs]
    return {**sources, "translations": binding}, displayed


def _page_manifest(sources: dict, pairs: list[dict], template: bytes) -> dict:
    # Hash data before adding the resulting binding to the HTML; no circular hash.
    return {**sources, "template_sha256": hashlib.sha256(template).hexdigest(),
            "display_payload_sha256": E.digest(pairs)}


def _render_html(binding: dict, pairs: list[dict], template: bytes) -> bytes:
    payload = {"manifest_sha256": binding["human_manifest_sha256"],
               "page_manifest_sha256": E.digest(binding), "pairs": pairs}
    if "translations" in binding:
        payload["translation"] = binding["translations"]["translator"]
    embedded = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return template.decode("utf-8").replace("__BUNDLE__", embedded).encode("utf-8")


def _immutable_write(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"refusing to overwrite a different artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(content)


def build_page(output: Path, *, translations: Path | None = None) -> Path:
    """Build an unanswered page and immutable receipt from an existing final manifest."""
    output = Path(output)
    if output.suffix.lower() != ".html":
        raise ValueError("page output must have an .html suffix")
    manifest = _read_manifest()
    sources = _source_binding(manifest)
    template = PAGE.read_bytes()
    pairs = _display_pairs(sources["mapping"])
    page_sources, pairs = _with_translations(sources, pairs, translations)
    binding = _page_manifest(page_sources, pairs, template)
    html = _render_html(binding, pairs, template)
    if _source_binding(_read_manifest()) != sources or E.file_hash(PAGE) != binding["template_sha256"]:
        raise ValueError("source/template binding changed while building the page")
    if translations is not None and E.file_hash(Path(translations)) != binding["translations"]["sha256"]:
        raise ValueError("translation source binding changed while building the page")
    receipt = {"schema": "idea_a_test_review_receipt_v1", "page_manifest": binding,
               "page_manifest_sha256": E.digest(binding), "page_sha256": hashlib.sha256(html).hexdigest()}
    receipt_path = output.with_suffix(".manifest.json")
    receipt_bytes = (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # Check both before writing either, so a failed rebuild preserves the old pair.
    for path, content in ((output, html), (receipt_path, receipt_bytes)):
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"refusing to overwrite a different artifact: {path}")
    _immutable_write(output, html)
    _immutable_write(receipt_path, receipt_bytes)
    return receipt_path


def verify_page(page: Path) -> dict:
    """Revalidate page bytes, mapping, evaluator manifest and every display source."""
    page = Path(page)
    receipt = _read_json(page.with_suffix(".manifest.json"))
    if receipt.get("schema") != "idea_a_test_review_receipt_v1" or receipt.get("page_sha256") != E.file_hash(page):
        raise ValueError("review page changed or has an invalid receipt")
    binding = receipt.get("page_manifest")
    if not isinstance(binding, dict) or receipt.get("page_manifest_sha256") != E.digest(binding):
        raise ValueError("page manifest binding changed")
    manifest = _read_json(E.OUT / "test_human_manifest.json")
    if binding.get("human_manifest_sha256") != E.digest(manifest):
        raise ValueError("human manifest binding changed")
    # Check display files before parsing them, so stale/corrupt files fail as stale sources.
    sources = _source_binding(manifest)
    if any(binding.get(key) != value for key, value in sources.items()):
        raise ValueError("page manifest source binding changed")
    _read_manifest()
    template = PAGE.read_bytes()
    pairs = _display_pairs(sources["mapping"])
    translation_path = None
    if "translations" in binding:
        recorded = binding["translations"]
        if not isinstance(recorded, dict) or not isinstance(recorded.get("path"), str) or not recorded["path"]:
            raise ValueError("invalid translation file binding")
        translation_path = Path(recorded["path"])
    page_sources, pairs = _with_translations(sources, pairs, translation_path)
    if binding != _page_manifest(page_sources, pairs, template):
        raise ValueError("page template/display payload binding changed")
    if page.read_bytes() != _render_html(binding, pairs, template):
        raise ValueError("rendered page does not match its template/payload binding")
    return binding


def _validate_export(data: dict, binding: dict) -> dict:
    if (data.get("schema") != "idea_a_test_human_v1" or data.get("source") != "user"
            or data.get("manifest_sha256") != binding["human_manifest_sha256"]
            or data.get("page_manifest_sha256") != E.digest(binding)):
        raise ValueError("export source/manifest/page binding is invalid")
    reviewer = data.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("a real reviewer name is required")
    answers = data.get("answers")
    if not isinstance(answers, list) or not answers:
        raise ValueError("an unanswered export is not human evidence")
    required = {(r["qid"], r["cid"]) for r in binding["mapping"]}
    seen, validated = set(), []
    for a in answers:
        if not isinstance(a, dict) or any(not isinstance(a.get(k), str) for k in ("qid", "cid", "verdict", "relation")):
            raise ValueError("invalid answer structure")
        pair = (a["qid"], a["cid"])
        if pair not in required or pair in seen or a["verdict"] not in E.VERDICT_RU:
            raise ValueError("unknown, duplicate or invalid human answer pair")
        if a["relation"] not in {*E.RELATION_RU, "none"} or (a["verdict"] in E.I.YES and a["relation"] not in E.RELATION_RU):
            raise ValueError("positive human answers require an explicit valid relation")
        if a["verdict"] not in E.I.YES and a["relation"] != "none":
            raise ValueError("non-positive answers must use relation=none")
        row = {key: a[key] for key in ("qid", "cid", "verdict", "relation")}
        if "comment" in a:
            if not isinstance(a["comment"], str):
                raise ValueError("answer comment must be text")
            row["comment"] = a["comment"]
        seen.add(pair)
        validated.append(row)
    return {"schema": "idea_a_test_human_v1", "source": "user", "reviewer": reviewer.strip(),
            "manifest_sha256": binding["human_manifest_sha256"], "page_manifest_sha256": E.digest(binding),
            "answers": validated}


def import_answers(export_path: Path, page: Path, *, replace: bool = False) -> Path:
    """Import a supplied human export; replacements require an explicit flag and backup."""
    binding = verify_page(page)
    data = _validate_export(_read_json(Path(export_path)), binding)
    destination = E.OUT / "answers" / "test_review.json"
    if destination.exists():
        if _read_json(destination) == data:
            return destination
        if not replace:
            raise FileExistsError("different human answers already exist; use --replace only for an intentional reviewed update")
        old = destination.read_bytes()
        backup = destination.with_name(f"{destination.stem}.{hashlib.sha256(old).hexdigest()[:12]}.previous.json")
        _immutable_write(backup, old)
        E.write_json(destination, data)
    else:
        _immutable_write(destination, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build a blank page after the evaluator has created its human manifest")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--translations", type=Path, help="optional complete local source-bound Russian condition packet")
    translate = commands.add_parser("translation-template", help="write a blank translation packet for the actual evaluator manifest")
    translate.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify", help="check page/receipt/current source binding")
    check.add_argument("--page", type=Path, required=True)
    ingest = commands.add_parser("import", help="import an actual reviewer-supplied export")
    ingest.add_argument("export", type=Path)
    ingest.add_argument("--page", type=Path, required=True)
    ingest.add_argument("--replace", action="store_true", help="explicitly replace different answers, preserving the old file by hash")
    args = parser.parse_args()
    if args.command == "build":
        print(build_page(args.output, translations=args.translations))
    elif args.command == "translation-template":
        print(translation_template(args.output))
    elif args.command == "verify":
        binding = verify_page(args.page)
        print(json.dumps({"valid": True, "manifest_sha256": binding["human_manifest_sha256"],
                          "pairs": len(binding["mapping"])}, ensure_ascii=False))
    else:
        print(import_answers(args.export, args.page, replace=args.replace))


if __name__ == "__main__":
    main()
