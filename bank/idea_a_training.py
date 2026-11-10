"""Offline-only Idea A training preparation. Never reuses historical grades.

Real build requires an explicit new-schema label file and accepted labeler
validation. Missing inputs produce a blocked receipt, never invented labels.
No API clients, downloads, subprocesses, or remote jobs are used here.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

SCHEMA = "idea_a_training_labels_v1"
DATASET_SCHEMA = "idea_a_retrieval_dataset_v1"
POSITIVE = {"точно", "допустимо"}
VERDICTS = POSITIVE | {"нет", "разбор"}
RELATIONS = {"числовая копия", "другой сюжет", "другое применение"}
BUCKETS = {"same_topic_different_central_skill", "same_surface_different_calculation", "cross_topic_shared_tool"}
UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b")


def adapt_claude_rows(pair_records, label_records):
    """Explicit local adapter; never imports/runs the annotation module.

    Parser success does not confer approval. Negative categories must be
    supplied by an approved annotation, never guessed from text or similarity.
    The resulting rows still require accepted labeler validation to build.
    """
    pairs = {p["pid"]: p for p in pair_records}
    if len(pairs) != len(pair_records):
        raise ValueError("duplicate annotation pair id")
    verdicts = {"exact": "точно", "ok": "допустимо", "no": "нет", "review": "разбор"}
    relations = {"copy": "числовая копия", "story": "другой сюжет", "apply": "другое применение", "none": None}
    difficulties = {"easier": "проще", "same": "так же", "slight": "немного сложнее", "much": "намного сложнее", "none": None}
    result, seen = [], set()
    for row in label_records:
        if row["pid"] not in pairs or row["pid"] in seen:
            raise ValueError("unknown or duplicate annotation pid")
        seen.add(row["pid"])
        pair = pairs[row["pid"]]
        result.append({"qid": pair["qid"], "cid": pair["cid"], "verdict": verdicts[row["verdict"]],
                       "relation": relations[row["relation"]], "difficulty": difficulties[row["difficulty"]],
                       "skill": row.get("skill", ""), "approved": row.get("approved") is True and row.get("parse_ok") is not False,
                       "negative_reason_bucket": row.get("negative_reason_bucket")})
    return result


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_labeler(validation):
    required = {"labeler_id", "rubric_sha256", "prompt_sha256", "report_path", "report_sha256", "user_acceptance_ref"}
    if not isinstance(validation, dict) or any(not validation.get(k) for k in required):
        raise ValueError("missing labeler validation provenance")
    for key in ("rubric_sha256", "prompt_sha256", "report_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", validation[key]):
            raise ValueError(f"invalid validation {key}")
    path = Path(validation["report_path"])
    if not path.is_file() or sha256(path) != validation["report_sha256"]:
        raise ValueError("validation report missing or hash mismatch")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("validation report must be a JSON object")
    if report.get("passed") is not True or report.get("user_accepted") is not True:
        raise ValueError("labeler validation not passed and accepted by user")
    for key in ("labeler_id", "rubric_sha256", "prompt_sha256"):
        if report.get(key) != validation[key]:
            raise ValueError(f"validation report {key} mismatch")
    # Embed the hashed report so a self-contained kernel can enforce the gate.
    return dict(validation, report=report, report_bytes=path.read_bytes().decode("utf-8"))


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, node):
        self.parent.setdefault(node, node)
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while node != root:
            next_node = self.parent[node]
            self.parent[node] = root
            node = next_node
        return root

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def family_components(items, raw_records=()):
    """Union item ids, duplicate groups, and *all* raw parent edges transitively."""
    components = Components()
    for row in list(items) + list(raw_records):
        item = "id:" + str(row["id"])
        components.find(item)
        if row.get("dup_group") not in (None, ""):
            components.union(item, "dup:" + str(row["dup_group"]))
        if row.get("parentProblemId") not in (None, ""):
            components.union(item, "id:" + str(row["parentProblemId"]))
    return {node[3:]: components.find(node) for node in list(components.parent) if node.startswith("id:")}


def discover_exclusions(bank_dir):
    """Read eval query files at build time, plus teacher/expert and Idea A pair endpoints.

    UUID scan handles historical heterogeneous query schemas conservatively.
    Structured traversal additionally supports synthetic/non-UUID fixtures.
    """
    bank = Path(bank_dir)
    paths = set(bank.glob("eval*/queries.json"))
    pair_paths = set((bank / "idea_a").glob("*_pairs.json"))
    paths |= pair_paths
    paths |= {p for p in bank.rglob("*.json") if "teacher" in p.name.lower() or "expert" in p.name.lower()
              or any("teacher" in part.lower() or "expert" in part.lower() for part in p.relative_to(bank).parts[:-1])}
    excluded, sources = set(), []

    def visit(value, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                visit(v, k)
        elif isinstance(value, list):
            for v in value:
                visit(v, key)
        elif isinstance(value, str) and key in {"queries", "fresh", "qid", "cid", "query_id", "candidate_id"}:
            excluded.add(value)

    for path in sorted(paths):
        raw = path.read_text(encoding="utf-8")
        value = json.loads(raw)  # Malformed files fail closed instead of silently skipping.
        if path in pair_paths:
            pairs = value.get("pairs") if isinstance(value, dict) else value
            if not isinstance(pairs, list):
                raise ValueError(f"pair reservation must contain a list: {path}")
            for pair in pairs:
                if not isinstance(pair, dict) or any(not isinstance(pair.get(k), str) or not pair[k].strip() for k in ("qid", "cid")):
                    raise ValueError(f"pair reservation requires qid and cid: {path}")
                excluded.update((pair["qid"], pair["cid"]))
        else:
            visit(value)
            excluded.update(UUID_RE.findall(raw))  # Historical heterogeneous schemas remain conservative.
        sources.append({"path": str(path.resolve()), "sha256": sha256(path)})
    return excluded, sources


def item_text(row):
    text = str(row.get("ocr_text") or "").strip()
    if not text:
        raise ValueError(f"missing OCR text: {row['id']}")
    fields, provenance = ["ocr_text"], dict(row.get("text_provenance") or {})
    figure = str(row.get("figure_description") or "").strip()
    if figure:
        text += "\n[FIGURE]\n" + figure
        fields.append("figure_description")
    support = row.get("support")
    if support is not None:
        if (not isinstance(support, dict) or support.get("approved") is not True
                or any(not support.get(k) for k in ("text", "source_path", "source_sha256", "verified_by"))
                or not re.fullmatch("[0-9a-f]{64}", str(support.get("source_sha256")))):
            raise ValueError("support must have explicit approval and source provenance")
        text += "\n[APPROVED SUPPORT]\n" + support["text"]
        fields.append("approved_support")
        provenance["support"] = {k: support[k] for k in ("source_path", "source_sha256", "verified_by")}
    return {"text": text, "source_fields": fields, "provenance": provenance}


def _check_positive(q, c, families, *, synthetic=False):
    semesters = {f"중{year}-{term}": 2 * (year - 1) + term for year in (1, 2, 3) for term in (1, 2)}
    if not synthetic:
        if any(not r.get(k) for r in (q, c) for k in ("school", "workbookId", "majorUnit", "type")):
            raise ValueError("real positive missing eligibility metadata")
        if any(r["majorUnit"] not in semesters for r in (q, c)):
            raise ValueError("real positive has unknown semester metadata")
    if families[q["id"]] == families[c["id"]]:
        raise ValueError("positive is the same task family")
    if q.get("school") and c.get("school") and q["school"] != c["school"]:
        raise ValueError("positive crosses school stage")
    if q.get("workbookId") and q["workbookId"] == c.get("workbookId"):
        raise ValueError("positive is from same workbook")
    if c.get("type") in {"EXCLUDED_A", "EXCLUDED_B"}:
        raise ValueError("positive is not displayable")
    if q.get("majorUnit") in semesters and c.get("majorUnit") in semesters and semesters[c["majorUnit"]] > semesters[q["majorUnit"]]:
        raise ValueError("positive is from a later semester")


def prepare_dataset(items, labels, validation, heldout_ids, *, raw_records=(), dev_fraction=0.25, synthetic=False):
    if not 0 < dev_fraction < 1:
        raise ValueError("dev fraction must be between zero and one")
    provenance = validate_labeler(validation)
    if not synthetic and provenance["labeler_id"] == "SYNTHETIC_ONLY":
        raise ValueError("synthetic validation cannot authorize real data")
    by_id = {str(r["id"]): dict(r, id=str(r["id"])) for r in items}
    if len(by_id) != len(items):
        raise ValueError("duplicate item id")
    families = family_components(items, raw_records)
    heldout_families = {families[i] for i in heldout_ids if i in families}
    banned = {i for i, f in families.items() if f in heldout_families} | set(heldout_ids)
    kept, seen, counts = [], {}, Counter()
    for row in labels:
        if row.get("verdict") not in VERDICTS or row.get("approved") is not True:
            raise ValueError("only new explicitly approved Idea A verdicts are accepted")
        if row.get("verdict") == "разбор":
            counts["review_excluded"] += 1
            continue
        negative = row["verdict"] == "нет"
        if (row.get("relation") not in RELATIONS | ({None} if negative else set()) or not row.get("skill")
                or row.get("difficulty") not in {"проще", "так же", "немного сложнее", "намного сложнее"} | ({None} if negative else set())):
            raise ValueError("missing Idea A relation/skill/difficulty")
        if row["verdict"] == "нет" and row.get("negative_reason_bucket") not in BUCKETS:
            raise ValueError("explicit negative must have an approved hard-negative reason bucket")
        qid, cid = row["qid"], row["cid"]
        if qid not in by_id or cid not in by_id:
            raise ValueError("label endpoint absent from item bank")
        if qid in banned or cid in banned:
            counts["heldout_pairs_excluded"] += 1
            continue
        if qid == cid:
            raise ValueError("self pairs cannot train retrieval")
        if row["verdict"] in POSITIVE:
            _check_positive(by_id[qid], by_id[cid], families, synthetic=synthetic)
            if row["difficulty"] == "намного сложнее":
                raise ValueError("positive with unapproved much-harder difficulty")
        key = (qid, cid)
        clean = {k: row.get(k) for k in ("qid", "cid", "verdict", "relation", "skill", "difficulty", "negative_reason_bucket")}
        clean["approved"] = True
        if key in seen:
            if seen[key] != clean:
                raise ValueError("conflicting directional labels")
            continue
        seen[key] = clean
        kept.append(clean)
    if not kept:
        raise ValueError("no approved training pairs after family exclusions")
    # Pair-connected components strengthen the family split: an item cannot
    # appear on train/dev via different annotated edges.
    components = Components()
    for row in kept:
        components.union(families[row["qid"]], families[row["cid"]])
    roots = sorted({components.find(families[p["qid"]]) for p in kept},
                   key=lambda s: hashlib.sha256(("idea-a-family-split|" + s).encode()).hexdigest())
    if len(roots) < 2:
        raise ValueError("need at least two independent label-connected families for train/dev")
    n_dev = max(1, min(len(roots) - 1, round(len(roots) * dev_fraction)))
    dev_roots = set(roots[:n_dev])
    for row in kept:
        row["split"] = "dev" if components.find(families[row["qid"]]) in dev_roots else "train"
    positives, negatives = defaultdict(list), defaultdict(list)
    for row in kept:
        (positives if row["verdict"] in POSITIVE else negatives)[row["qid"]].append(row)
    triplets = [{"qid": q, "positive_id": p["cid"], "negative_id": n["cid"], "split": p["split"],
                 "negative_reason_bucket": n["negative_reason_bucket"]}
                for q, ps in positives.items() for p in ps for n in negatives[q]]
    missing_by_split = {}
    if BUCKETS - {t["negative_reason_bucket"] for t in triplets}:
        raise ValueError("dataset missing mandatory hard-negative buckets")
    for split in ("train", "dev"):
        if not any(t["split"] == split for t in triplets):
            raise ValueError(f"{split} has no explicit positive/negative triplets")
        missing = BUCKETS - {t["negative_reason_bucket"] for t in triplets if t["split"] == split}
        missing_by_split[split] = sorted(missing)
    endpoints = {p[k] for p in kept for k in ("qid", "cid")}
    safe_items = {i: dict(item_text(by_id[i]), family=families[i]) for i in sorted(endpoints)}
    return {"schema": DATASET_SCHEMA, "synthetic": synthetic, "validation": provenance,
            "items": safe_items, "pairs": kept, "triplets": triplets,
            "excluded_ids": sorted(banned), "report": {"status": "prepared_not_launched", "real_training_launched": False,
            "pairs": len(kept), "triplets": len(triplets), "label_connected_components": len(roots),
            "exclusion_counts": dict(counts), "negative_buckets": dict(Counter(t["negative_reason_bucket"] for t in triplets)),
            "missing_negative_buckets_by_split": missing_by_split,
            "split_pairs": dict(Counter(p["split"] for p in kept)), "numeric_copy_positives": sum(p["relation"] == "числовая копия" and p["verdict"] in POSITIVE for p in kept)}}


def build_real(labels_path, bank_dir, raw_dir, out_dir):
    """Read local new inputs only. No training is launched by a build."""
    labels_path, bank, out = Path(labels_path), Path(bank_dir), Path(out_dir)
    if not labels_path.is_file():
        report = {"status": "blocked_missing_validated_idea_a_labels", "real_training_launched": False,
                  "labels_path": str(labels_path), "reason": "No new approved Idea A labels; historical labels/L2 are forbidden."}
        write_json(out / "build_report.json", report)
        if (out / "dataset.json").exists():
            write_json(out / "dataset.json", {"status": report["status"], "invalidated_previous_dataset": True})
        return report
    try:
        envelope = json.loads(labels_path.read_text(encoding="utf-8"))
        if not isinstance(envelope, dict):
            raise ValueError("label envelope must be a JSON object")
        if envelope.get("schema") != SCHEMA:
            raise ValueError("requires new idea_a_training_labels_v1 envelope; old labels are not accepted")
        if not isinstance(envelope.get("pairs"), list) or any(not isinstance(row, dict) for row in envelope["pairs"]):
            raise ValueError("label envelope pairs must be a list of JSON objects")
        if not isinstance(envelope.get("validation"), dict):
            raise ValueError("label envelope validation must be a JSON object")
        val = dict(envelope.get("validation") or {})
        if val.get("report_path") and not Path(val["report_path"]).is_absolute():
            val["report_path"] = str((labels_path.parent / val["report_path"]).resolve())
        validate_labeler(val)  # Refuse before reading the bank if labeler unvalidated.
        import polars as pl
        items = pl.read_parquet(bank / "items.parquet").to_dicts()
        ocr = {r["id"]: r["text"] for r in pl.read_parquet(bank / "ocr_prob.parquet").to_dicts()}
        figure_path = bank / "figures.parquet"
        figures = {r["id"]: r["description"] for r in pl.read_parquet(figure_path).to_dicts()} if figure_path.exists() else {}
        hashes = {"ocr": {"path": str((bank / "ocr_prob.parquet").resolve()), "sha256": sha256(bank / "ocr_prob.parquet")}}
        if figure_path.exists():
            hashes["figure"] = {"path": str(figure_path.resolve()), "sha256": sha256(figure_path)}
        for row in items:
            row.update(ocr_text=ocr.get(row["id"]), figure_description=figures.get(row["id"]), text_provenance=hashes)
        raw_paths = sorted(Path(raw_dir).glob("*.parquet"))
        if not raw_paths:
            raise ValueError("raw parentProblemId metadata required; cannot rely on items table alone")
        raw = pl.concat([pl.read_parquet(p, columns=["id", "parentProblemId"]) for p in raw_paths]).to_dicts()
        excluded, sources = discover_exclusions(bank)
        dataset = prepare_dataset(items, envelope["pairs"], val, excluded, raw_records=raw)
        dataset["exclusion_sources"] = sources
        dataset["labels_source"] = {"path": str(labels_path.resolve()), "sha256": sha256(labels_path)}
        dataset["family_sources"] = [{"path": str(p.resolve()), "sha256": sha256(p)} for p in [bank / "items.parquet"] + raw_paths]
        write_json(out / "dataset.json", dataset)
        report = dataset["report"]
    except (ValueError, KeyError, TypeError, OSError) as error:
        report = {"status": "blocked_invalid_training_inputs", "real_training_launched": False, "reason": str(error)}
        if (out / "dataset.json").exists():
            write_json(out / "dataset.json", {"status": report["status"], "invalidated_previous_dataset": True})
    write_json(out / "build_report.json", report)
    return report


def write_synthetic_dataset(out_dir):
    """Synthetic fixtures only; never a source of real Idea A labels."""
    out = Path(out_dir)
    report = {"passed": True, "user_accepted": True, "labeler_id": "SYNTHETIC_ONLY",
              "rubric_sha256": "a" * 64, "prompt_sha256": "b" * 64}
    report_path = out / "synthetic_validation.json"
    write_json(report_path, report)
    val = {k: report[k] for k in ("labeler_id", "rubric_sha256", "prompt_sha256")}
    val.update(report_path=str(report_path.resolve()), report_sha256=sha256(report_path), user_acceptance_ref="SYNTHETIC FIXTURE — no real user acceptance")
    items, pairs = [], []
    for group in range(4):
        for candidate in range(5):
            items.append({"id": f"synthetic-{group}-{candidate}", "dup_group": f"synthetic-family-{group}-{candidate}",
                          "ocr_text": f"SYNTHETIC problem {group + 2}x + {candidate + 3} = 11", "figure_description": "SYNTHETIC figure"})
        for candidate in range(1, 5):
            pairs.append({"qid": f"synthetic-{group}-0", "cid": f"synthetic-{group}-{candidate}",
                          "verdict": "точно" if candidate == 1 else "нет", "relation": "числовая копия" if candidate == 1 else "другое применение",
                          "skill": "SYNTHETIC central skill", "difficulty": "так же", "approved": True,
                          "negative_reason_bucket": None if candidate == 1 else sorted(BUCKETS)[candidate - 2]})
    dataset = prepare_dataset(items, pairs, val, set(), synthetic=True)
    path = out / "dataset.json"
    write_json(path, dataset)
    write_json(out / "build_report.json", dataset["report"])
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--labels", type=Path, default=Path("data/bank/idea_a_training_labels.json"))
    parser.add_argument("--bank", type=Path, default=Path("data/bank"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/problems"))
    parser.add_argument("--out", type=Path, default=Path("data/bank/idea_a_training_prepare"))
    args = parser.parse_args()
    if args.synthetic:
        print(write_synthetic_dataset(args.out))
    else:
        print(json.dumps(build_real(args.labels, args.bank, args.raw, args.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
