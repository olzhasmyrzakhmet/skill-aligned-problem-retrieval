"""Local Idea A classifier. Human crossfit is development, never a final test.

python -m bank.idea_a_cpu human
python -m bank.idea_a_cpu bulk --labels data/bank/idea_a/rerank_a.parquet --allow-unvalidated
python -m bank.idea_a_cpu bulk --repaired --labels data/bank/idea_a/rerank_a.parquet --allow-unvalidated
python -m bank.idea_a_cpu predict --model MODEL --pairs PAIRS_JSON --output SCORES_JSON

No client, network, GPU, historical grades, labeler explanations or answer keys.
The fixed models and threshold are evaluated on all resolved development pairs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_key, "2")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import numpy as np
import polars as pl

from bank.idea_a_training import Components, UUID_RE, discover_exclusions, family_components

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data" / "bank"
DEFAULT_OUT = ROOT / "results" / "overnight_20261105" / "cpu"
MODELS = ("majority", "logistic_scalar", "histgb_scalar", "logistic_directional")
SEED = 17
SCALARS = 12
PROJECTION = 64
HUMAN_MANIFESTS = {"eval14_a_tune/queries.json", "eval15_a_check/queries.json",
                   "idea_a/tune_pairs.json", "idea_a/check_pairs.json"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": digest(path), "bytes": path.stat().st_size}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_human(bank: Path) -> tuple[list[dict], dict]:
    rows, sources, counts = [], [], Counter()
    for name in ("tune", "check"):
        pp, ap = bank / "idea_a" / f"{name}_pairs.json", bank / "idea_a" / "answers" / f"{name}.json"
        pair_list = json.loads(pp.read_text(encoding="utf-8"))
        pairs = {r["pid"]: r for r in pair_list}
        answers = json.loads(ap.read_text(encoding="utf-8"))["answers"]
        if len(pairs) != len(pair_list) or len({r["pid"] for r in answers}) != len(answers):
            raise ValueError("duplicate human pair or answer")
        for a in answers:
            verdict = a["verdict"]
            if verdict not in {"exact", "ok", "no", "review"}:
                raise ValueError(f"unknown verdict: {verdict}")
            p = pairs[a["pid"]]
            counts[verdict] += 1
            if verdict != "review":
                rows.append({"pid": a["pid"], "qid": p["qid"], "cid": p["cid"], "verdict": verdict,
                             "relation": a.get("relation", "none"), "y": int(verdict in {"exact", "ok"}), "source_set": name})
        sources.extend([source(pp), source(ap)])
    return rows, {"label_provenance": "user_tune_and_check_development", "sources": sources,
                  "total_answers": sum(counts.values()), "verdict_counts": dict(counts), "review_count": counts["review"]}


def family_metadata(bank: Path, raw_dir: Path) -> tuple[dict, dict, dict]:
    """Full parent-edge closure touching the bank, without storing 2M raw rows."""
    items_path = bank / "items.parquet"
    items = pl.read_parquet(items_path)
    paths = sorted(raw_dir.glob("*.parquet"))
    if not paths:
        raise ValueError("raw parent metadata is required")
    scan = pl.scan_parquet(paths).select("id", "parentProblemId").filter(pl.col("parentProblemId").is_not_null())
    known = set(items["id"].to_list())
    for iteration in range(100):
        edges = scan.filter(pl.col("id").is_in(list(known)) | pl.col("parentProblemId").is_in(list(known))).collect()
        expanded = known | set(edges["id"].to_list()) | set(edges["parentProblemId"].to_list())
        if expanded == known:
            break
        known = expanded
    else:
        raise ValueError("parent closure did not converge")
    family = family_components(items.select("id", "dup_group").to_dicts(), edges.to_dicts())
    before_text = len({family[i] for i in items["id"]})
    duplicate_path = bank / "idea_a" / "dup_edges.parquet"
    duplicates = pl.read_parquet(duplicate_path, columns=["a", "b"])
    linked = Components()
    # The same edge closure as idea_a_bank.text_families. The producer's
    # same_problem rule keeps different-number variants out of this edge set;
    # do not add an embedding-similarity or numerical-variant exclusion here.
    for a, b in duplicates.iter_rows():
        if a not in family or b not in family:
            raise ValueError("text duplicate edge endpoint absent from parent family metadata")
        linked.union(family[a], family[b])
    family = {i: linked.find(f) for i, f in family.items()}
    receipt = {"raw_sources": [source(p) for p in paths], "items_source": source(items_path),
               "connected_parent_edges": edges.height, "closure_iterations": iteration + 1,
               "bank_items": items.height, "bank_families": len({family[i] for i in items["id"]}),
               "text_duplicates": {"edge_source": source(duplicate_path), "edges": duplicates.height,
                                   "bank_families_before_text_closure": before_text,
                                   "closure": "transitive union of existing bank.idea_a_bank.same_problem edges; no numerical-variant ban",
                                   "producer_code_snapshot": source(ROOT / "bank" / "idea_a_bank.py")}}
    return family, {r["id"]: r for r in items.to_dicts()}, receipt


def protected_ids(bank: Path, human_development: bool) -> tuple[set[str], list[dict]]:
    """Only the two explicit human development manifests may be exempted."""
    _, discovered = discover_exclusions(bank)
    # Explicit fallback also protects candidate endpoints if an older generic
    # discovery helper only finds eval*/queries.json. Never open answer files.
    manifests = {Path(entry["path"]).resolve(): entry for entry in discovered}
    for path in (bank / "idea_a").glob("*_pairs.json"):
        manifests.setdefault(path.resolve(), source(path))
    excluded, receipts = set(), []
    for path, entry in sorted(manifests.items()):
        rel = path.relative_to(bank.resolve()).as_posix()
        if human_development and rel in HUMAN_MANIFESTS:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        is_teacher_or_expert = any(term in part.lower() for part in Path(rel).parts for term in ("teacher", "expert"))
        if is_teacher_or_expert:
            # Every endpoint in expert/teacher judgments is reserved, including
            # ids used as keys under "excluded". These are not the excluded_ids
            # selection-provenance field of an ordinary query-audit manifest.
            selected = payload
        elif isinstance(payload, list):
            selected = {"queries": payload}
        elif isinstance(payload, dict):
            selected = {key: payload[key] for key in ("queries", "fresh", "extra", "pairs") if key in payload}
            if not selected:
                raise ValueError(f"unknown reservation manifest structure: {path}")
        else:
            raise ValueError(f"unknown reservation manifest structure: {path}")
        # Audit manifests also contain all ids they EXCLUDED when selecting.
        # Those are provenance, not selected queries; reading them would erase
        # the explicit tune/check exemption. Every source manifest is scanned
        # independently, so actual old/final reservations remain protected.
        excluded.update(UUID_RE.findall(json.dumps(selected)))
        def visit(value, key=""):
            if isinstance(value, dict):
                for k, v in value.items():
                    visit(v, k)
            elif isinstance(value, list):
                for v in value:
                    visit(v, key)
            elif isinstance(value, str) and key in {"queries", "fresh", "extra", "qid", "cid", "query_id", "candidate_id"}:
                excluded.add(value)
        visit(selected)
        receipts.append(entry)
    return excluded, receipts


def audit_historical_human(bank: Path, historical: Path, output: Path, raw_dir: Path | None = None) -> dict:
    """Add a present-day leakage audit without changing historical evidence."""
    protected = [historical / name for name in ("human_model.joblib", "human_report.json", "human_oof_predictions.json",
                                               "reload_scores.json", "README.md") if (historical / name).is_file()]
    if output.resolve() in {p.resolve() for p in protected} or output.exists():
        raise ValueError("historical audit requires a new separate output file")
    originals = [source(p) for p in protected]
    rows = json.loads((historical / "human_oof_predictions.json").read_text(encoding="utf-8"))
    old = json.loads((historical / "human_report.json").read_text(encoding="utf-8"))
    families, _, receipt = family_metadata(bank, raw_dir or ROOT / "data" / "raw" / "problems")
    held, exclusions = protected_ids(bank, True)
    held_by_family = {}
    for item in held:
        held_by_family.setdefault(families.get(item, item), []).append(item)
    collisions, family_folds, family_rows = [], {}, {}
    for row in rows:
        pair_families = {families[row[k]] for k in ("qid", "cid")}
        matching = sorted({item for f in pair_families for item in held_by_family.get(f, [])})
        if matching:
            collisions.append({k: row[k] for k in ("pid", "qid", "cid", "fold")}
                              | {"matching_reserved_ids": matching, "families": sorted(pair_families)})
        for f in pair_families:
            family_folds.setdefault(f, set()).add(row["fold"])
            family_rows.setdefault(f, set()).add(row["pid"])
    crossed = [{"family": f, "folds": sorted(folds), "pair_ids": sorted(family_rows[f])}
               for f, folds in sorted(family_folds.items()) if len(folds) > 1]
    invalid = bool(collisions or crossed)
    result = {"status": "HISTORICAL_DEVELOPMENT_INVALID_UNDER_CURRENT_GUARDS" if invalid else "HISTORICAL_DEVELOPMENT_AUDITED_NOT_FINAL",
              "historical_pairs": len(rows), "historical_report_status": old["status"],
              "reserved_family_pair_collisions": collisions, "reserved_family_pair_collision_count": len(collisions),
              "cross_fold_family_collisions": crossed, "cross_fold_family_collision_count": len(crossed),
              "family_metadata": receipt, "exclusion_sources": exclusions,
              "human_development_exemptions": sorted(HUMAN_MANIFESTS), "original_artifacts": originals,
              "interpretation": "Historical scores and artifact are retained as executed. Any listed collision invalidates their current leakage-safe interpretation; this audit does not recompute or certify those scores.",
              "source_code": source(Path(__file__))}
    if originals != [source(p) for p in protected]:
        raise AssertionError("historical artifacts changed during audit")
    result["original_artifacts_unchanged"] = True
    write_json(output, result)
    return result


def filter_families(rows: list[dict], families: dict, excluded: set[str]) -> tuple[list[dict], int]:
    banned = {families.get(i, i) for i in excluded}
    kept = [r for r in rows if families[r["qid"]] not in banned and families[r["cid"]] not in banned]
    return kept, len(rows) - len(kept)


def grouped_folds(rows: list[dict], families: dict, folds: int = 5, seed: int = SEED):
    """A shared candidate joins query groups; no endpoint family crosses folds."""
    from sklearn.model_selection import StratifiedGroupKFold
    linked = Components()
    for r in rows:
        linked.union(families[r["qid"]], families[r["cid"]])
    groups = np.array([linked.find(families[r["qid"]]) for r in rows])
    y = np.array([r["y"] for r in rows])
    if len(set(groups)) < folds or len(set(y)) < 2:
        raise ValueError("too few independent groups or label classes")
    split = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(rows)), y, groups))
    for train, test in split:
        if len(set(y[train])) < 2:
            raise ValueError("training fold lacks a label class")
        a = {families[rows[i][k]] for i in train for k in ("qid", "cid")}
        b = {families[rows[i][k]] for i in test for k in ("qid", "cid")}
        if a & b:
            raise AssertionError("family leakage in fold")
    return split, groups


class FeatureStore:
    """Source-only vector comparisons; fixed projection is never fitted to labels."""
    def __init__(self, ids, docs, queries, metadata, lengths, seed: int = SEED):
        if docs.shape != queries.shape or docs.ndim != 2 or len(ids) != len(docs) or len(set(ids)) != len(ids):
            raise ValueError("embedding shapes or ids do not align")
        self.pos = {v: i for i, v in enumerate(ids)}
        self.docs, self.queries, self.metadata, self.lengths = docs, queries, metadata, lengths
        self.doc_norm, self.query_norm = np.empty(len(ids)), np.empty(len(ids))
        rng = np.random.default_rng(seed)
        matrix = (rng.standard_normal((docs.shape[1], PROJECTION)) / np.sqrt(PROJECTION)).astype(np.float32)
        self.dp = np.empty((len(ids), PROJECTION), dtype=np.float32)
        self.qp = np.empty_like(self.dp)
        for start in range(0, len(ids), 1024):
            stop = start + 1024
            d, q = np.asarray(docs[start:stop]), np.asarray(queries[start:stop])
            if not np.isfinite(d).all() or not np.isfinite(q).all():
                raise ValueError("embeddings must be finite")
            dn, qn = np.linalg.norm(d, axis=1), np.linalg.norm(q, axis=1)
            if np.any(dn == 0) or np.any(qn == 0):
                raise ValueError("zero embedding")
            self.doc_norm[start:stop], self.query_norm[start:stop] = dn, qn
            self.dp[start:stop], self.qp[start:stop] = (d / dn[:, None]) @ matrix, (q / qn[:, None]) @ matrix

    def transform(self, rows: list[dict]) -> np.ndarray:
        x = np.empty((len(rows), SCALARS + 3 * PROJECTION), dtype=np.float32)
        semesters = {f"중{y}-{t}": 2 * (y - 1) + t for y in (1, 2, 3) for t in (1, 2)}
        for start in range(0, len(rows), 1024):
            rs = rows[start:start + 1024]
            qi, ci = np.array([self.pos[r["qid"]] for r in rs]), np.array([self.pos[r["cid"]] for r in rs])
            dq, dc = self.docs[qi] / self.doc_norm[qi, None], self.docs[ci] / self.doc_norm[ci, None]
            qq, qc = self.queries[qi] / self.query_norm[qi, None], self.queries[ci] / self.query_norm[ci, None]
            qd, reverse = np.sum(qq * dc, axis=1), np.sum(qc * dq, axis=1)
            scalar = np.zeros((len(rs), SCALARS), dtype=np.float32)
            scalar[:, :5] = np.column_stack((qd, reverse, np.sum(dq * dc, axis=1), np.sum(qq * qc, axis=1), qd - reverse))
            for j, r in enumerate(rs):
                qm, cm = self.metadata.get(r["qid"], {}), self.metadata.get(r["cid"], {})
                ql, cl = np.log1p(self.lengths.get(r["qid"], 0)), np.log1p(self.lengths.get(r["cid"], 0))
                scalar[j, 5:] = [bool(qm.get("minorUnit")) and qm.get("minorUnit") == cm.get("minorUnit"),
                                 bool(qm.get("majorUnit")) and qm.get("majorUnit") == cm.get("majorUnit"),
                                 (semesters.get(qm.get("majorUnit"), 0) - semesters.get(cm.get("majorUnit"), 0)) / 5,
                                 ql / 10, cl / 10, (ql - cl) / 10, abs(ql - cl) / 10]
            qp, dp = self.qp[qi], self.dp[ci]
            x[start:start + len(rs)] = np.concatenate((scalar, qp * dp, qp - dp, np.abs(qp - dp)), axis=1)
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        return x


def repaired_overlay(bank: Path, ids: list[str], docs, queries, original: dict) -> tuple[object, object, dict, list[Path], dict]:
    """Bind current repaired text to the exact local embedding input snapshot.

    Existing remote run metadata has no submitted-input hash. The local input
    snapshot, output ids and vector bytes are pinned; this is not an independent
    attestation of what the remote provider executed.
    """
    repair = bank / "emb" / "repair"
    extra = [repair / p for p in ("ids.txt", "Z_txt.npy", "Z_txt.q.npy")]
    extra += [bank / "idea_a" / "text_a.parquet", bank.parent / "kaggle" / "bankemb_in" / "job.json",
              bank.parent / "kaggle" / "ideaembed_in" / "job.json", bank.parent / "kaggle" / "ideaembed_out" / "out" / "run.json"]
    for path in extra:
        if not path.is_file():
            raise FileNotFoundError(f"repaired profile requires {path}")
    overlay_ids = extra[0].read_text(encoding="utf-8").splitlines()
    od, oq = np.load(extra[1], mmap_mode="r"), np.load(extra[2], mmap_mode="r")
    base_job = json.loads(extra[4].read_text(encoding="utf-8"))
    repair_job = json.loads(extra[5].read_text(encoding="utf-8"))
    run = json.loads(extra[6].read_text(encoding="utf-8"))
    if base_job["ids"] != ids or len(base_job["texts"]) != len(ids):
        raise ValueError("base input ids/texts do not align with base vectors")
    if repair_job["ids"] != overlay_ids or len(repair_job["texts"]) != len(overlay_ids) or len(set(overlay_ids)) != len(overlay_ids):
        raise ValueError("repair input ids/texts do not align with overlay vectors")
    if not set(overlay_ids).issubset(ids) or od.shape != (len(overlay_ids), docs.shape[1]) or oq.shape != od.shape:
        raise ValueError("repair dimensions or ids do not align with base vectors")
    if base_job.get("instruction") != repair_job.get("instruction") or any(j.get("systems") != ["Z_txt"] for j in (base_job, repair_job)):
        raise ValueError("repair embedding instruction/system changed")
    info = run.get("info", {}).get("Z_txt", {})
    if info.get("n") != len(overlay_ids) or info.get("dim") != docs.shape[1] or info.get("model") != "Qwen/Qwen3-Embedding-4B" or info.get("nan") != 0:
        raise ValueError("repair run metadata does not align with vectors")
    base_text = dict(zip(ids, base_job["texts"]))
    if any(base_text[i] != original.get(i, "") for i in ids):
        raise ValueError("original OCR changed since base embedding input snapshot")
    current = pl.read_parquet(extra[3], columns=["id", "text"])
    if current.height != len(ids) or current["id"].n_unique() != len(ids) or set(current["id"].to_list()) != set(ids):
        raise ValueError("repaired text ids do not align with bank")
    desired = {i: t or "" for i, t in current.iter_rows()}
    manual_path = bank / "idea_a" / "repair_manual.json"
    pending_manual = set()
    if manual_path.exists():
        manual = json.loads(manual_path.read_text(encoding="utf-8"))
        if manual.get("schema") != "idea_a_manual_repair_v1":
            raise ValueError("unknown manual repair schema")
        seen = set()
        for row in manual["records"]:
            item = row["id"]
            if item not in desired or item in seen:
                raise ValueError("manual repair ids do not align with bank")
            seen.add(item)
            clean = lambda text: str(text or "").replace(" / ", "\n").strip()
            stem = clean(row.get("stem"))
            body = clean(row.get("body")) if row.get("replace_body") else original[item]
            expected = f"{stem}\n{body}".strip() if stem else body
            if desired[item] != expected:
                pending_manual.add(item)
            desired[item] = expected
        extra.append(manual_path)
    embedded = dict(base_text, **dict(zip(overlay_ids, repair_job["texts"])))
    stale = sorted(pending_manual | {i for i in ids if embedded[i] != desired[i]})
    if stale:
        raise ValueError(f"stale repaired vectors or unmerged manual text for {len(stale)} item(s): {','.join(stale)}")
    # Copies keep the original arrays and completed original model untouched.
    new_d, new_q = docs.copy(), queries.copy()
    index = {item: i for i, item in enumerate(ids)}
    at = [index[i] for i in overlay_ids]
    new_d[at], new_q[at] = od, oq
    details = {"name": "repaired", "repaired_items": len(overlay_ids), "stale_items": [],
               "text_binding": "exact local base/repair job text snapshots; current text and manual overlay must match",
               "remote_submitted_input_digest_available": False}
    return new_d, new_q, desired, extra, details


def load_features(bank: Path, metadata: dict, seed: int = SEED, profile: str = "original") -> tuple[FeatureStore, list[dict]]:
    if profile not in {"original", "repaired"}:
        raise ValueError("unknown feature profile")
    paths = [bank / "emb" / p for p in ("ids.txt", "Z_txt.npy", "Z_txt.q.npy")]
    paths.extend([bank / "items.parquet", bank / "ocr_prob.parquet"])
    ids = paths[0].read_text(encoding="utf-8").splitlines()
    docs, queries = np.load(paths[1], mmap_mode="r"), np.load(paths[2], mmap_mode="r")
    text = pl.read_parquet(paths[-1], columns=["id", "text"])
    texts = {i: t or "" for i, t in text.iter_rows()}
    details = {"name": "original", "repaired_items": 0}
    if profile == "repaired":
        docs, queries, texts, extra, details = repaired_overlay(bank, ids, docs, queries, texts)
        paths.extend(extra)
    store = FeatureStore(ids, docs, queries, metadata, {i: len(t) for i, t in texts.items()}, seed)
    store.profile_details = details
    return store, [source(p) for p in paths]


def fit_model(name: str, x: np.ndarray, y: np.ndarray):
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if name not in MODELS or not np.isfinite(x).all() or not set(y).issubset({0, 1}) or len(set(y)) != 2:
        raise ValueError("invalid model or training matrix/classes")
    if name == "majority":
        return DummyClassifier(strategy="prior").fit(x, y)
    selector = ColumnTransformer([("input", "passthrough", slice(0, SCALARS if name.endswith("scalar") else x.shape[1]))], remainder="drop")
    if name == "histgb_scalar":
        estimator = HistGradientBoostingClassifier(max_iter=80, max_depth=2, max_leaf_nodes=4, min_samples_leaf=8,
                                                   learning_rate=.05, l2_regularization=10, early_stopping=False, random_state=SEED)
    else:
        estimator = LogisticRegression(C=.03 if name == "logistic_directional" else 1., class_weight="balanced", max_iter=2000, random_state=SEED)
    model = Pipeline([("select", selector), ("scale", StandardScaler()), ("fit", estimator)])
    if name == "histgb_scalar":
        counts = np.bincount(y, minlength=2)
        return model.fit(x, y, fit__sample_weight=np.array([len(y) / (2 * counts[v]) for v in y]))
    return model.fit(x, y)


def predict_matrix(model, x: np.ndarray) -> np.ndarray:
    if not np.isfinite(x).all():
        raise ValueError("inference features must be finite")
    out = model.predict_proba(x)[:, list(model.classes_).index(1)]
    if not np.isfinite(out).all():
        raise ValueError("inference scores must be finite")
    return out


def save_model(path: Path, model, manifest: dict, name: str) -> None:
    import joblib
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"schema": "idea_a_cpu_v1", "model": model, "name": name, "threshold": .5,
                 "seed": SEED, "feature_dimension": SCALARS + 3 * PROJECTION, "manifest": manifest}, path)


def load_model(path: Path) -> dict:
    import joblib
    obj = joblib.load(path)  # Only artifacts produced locally by this module.
    if obj.get("schema") != "idea_a_cpu_v1":
        raise ValueError("unknown artifact schema")
    return obj


def metrics(y: np.ndarray, score: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score
    selected = score >= .5
    tp, fp = int(np.sum(selected & (y == 1))), int(np.sum(selected & (y == 0)))
    pos, neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    recall, specificity = tp / pos if pos else None, 1 - fp / neg if neg else None
    return {"pairs": len(y), "positives": pos, "negatives": neg, "accuracy": float(np.mean(selected == y)),
            "balanced_accuracy": (recall + specificity) / 2 if pos and neg else None,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": recall, "specificity": specificity,
            "selected_pairs": int(np.sum(selected)), "true_positive": tp, "false_positive": fp,
            "roc_auc": float(roc_auc_score(y, score)) if pos and neg else None,
            "brier": float(np.mean((score - y) ** 2))}


def bootstrap(y, scores, groups, n=2000) -> dict:
    rng, unique = np.random.default_rng(SEED), np.unique(groups)
    indices = [np.flatnonzero(groups == g) for g in unique]
    keys = ("accuracy", "balanced_accuracy", "precision", "recall", "brier")
    values = {k: [] for k in keys}
    for _ in range(n):
        sample = np.concatenate([indices[i] for i in rng.integers(0, len(indices), len(indices))])
        m = metrics(y[sample], scores[sample])
        for k in keys:
            if m[k] is not None:
                values[k].append(m[k])
    return {k: {"low": float(np.quantile(v, .025)), "high": float(np.quantile(v, .975)), "valid_replicates": len(v)} for k, v in values.items() if v}


def oof_predictions(name, x, y, splits):
    scores = np.full(len(y), np.nan)
    for train, test in splits:
        scores[test] = predict_matrix(fit_model(name, x[train], y[train]), x[test])
    return scores


def train_human(bank: Path, out: Path, profile: str = "original") -> dict:
    import sklearn
    if profile == "repaired" and out.resolve() == DEFAULT_OUT.resolve():
        raise ValueError("repaired human output must be separate from completed original artifacts")
    started = time.perf_counter()
    rows, labels = load_human(bank)
    fam, metadata, family_receipt = family_metadata(bank, ROOT / "data" / "raw" / "problems")
    held, exclusion_sources = protected_ids(bank, True)
    held_by_family = {}
    for item in held:
        held_by_family.setdefault(fam.get(item, item), []).append(item)
    exclusion_table = [{**r, "query_family": fam[r["qid"]], "candidate_family": fam[r["cid"]],
                        "matching_reserved_ids": sorted(set(held_by_family.get(fam[r["qid"]], []) + held_by_family.get(fam[r["cid"]], [])))}
                       for r in rows if fam[r["qid"]] in held_by_family or fam[r["cid"]] in held_by_family]
    rows, removed = filter_families(rows, fam, held)
    print(f"human resolved={len(rows)}, reserved-family removals={removed}", flush=True)
    features, feature_sources = load_features(bank, metadata, profile=profile)
    x, y = features.transform(rows), np.array([r["y"] for r in rows])
    splits, groups = grouped_folds(rows, fam)
    results, scores = {}, {}
    for name in MODELS:
        scores[name] = oof_predictions(name, x, y, splits)
        results[name] = metrics(y, scores[name])
        results[name]["group_bootstrap_95"] = bootstrap(y, scores[name], groups)
        print(name, json.dumps({k: v for k, v in results[name].items() if k != "group_bootstrap_95"}), flush=True)
    chosen = max(MODELS[1:], key=lambda name: (results[name]["balanced_accuracy"], -results[name]["brier"]))
    model = fit_model(chosen, x, y)
    manifest = {"label_sources": labels, "family_metadata": family_receipt, "feature_sources": feature_sources,
                "feature_profile": profile, "feature_profile_details": features.profile_details,
                "exclusion_sources": exclusion_sources, "excluded_pairs": removed,
                "excluded_pair_table": exclusion_table,
                "training_endpoints": sorted({r[k] for r in rows for k in ("qid", "cid")}),
                "training_families": sorted({fam[r[k]] for r in rows for k in ("qid", "cid")}),
                "status": "DEVELOPMENT_ONLY_USER_LABELS", "source_code": source(Path(__file__))}
    path = out / "human_model.joblib"
    save_model(path, model, manifest, chosen)
    before, after = predict_matrix(model, x), predict_matrix(load_model(path)["model"], x)
    if not np.array_equal(before, after):
        raise AssertionError("reloaded predictions differ")
    controls = []
    for seed in (101, 202, 303):
        shuffled = np.random.default_rng(seed).permutation(y)
        controls.append({"seed": seed, **metrics(shuffled, oof_predictions(chosen, x, shuffled, splits))})
    fold_of = {int(i): k for k, (_, test) in enumerate(splits) for i in test}
    fold_report = []
    for k, (tr, te) in enumerate(splits):
        fold_report.append({"fold": k, "train_pairs": len(tr), "test_pairs": len(te), "test_positive": int(y[te].sum()),
                            "train_families": sorted({fam[rows[i][e]] for i in tr for e in ("qid", "cid")}),
                            "test_families": sorted({fam[rows[i][e]] for i in te for e in ("qid", "cid")})})
    predictions = [{**r, "fold": fold_of[i], "group": str(groups[i]), "scores": {n: float(scores[n][i]) for n in MODELS}} for i, r in enumerate(rows)]
    report = {"status": "DEVELOPMENT_ONLY_NOT_FINAL_90_PERCENT_EVIDENCE", "selected_model": chosen,
              "versions": {"numpy": np.__version__, "polars": pl.__version__, "sklearn": sklearn.__version__},
              "configuration": {"seed": SEED, "folds": 5, "projection_dimensions": PROJECTION, "scalar_features": SCALARS, "threshold": .5, "models": list(MODELS), "threads": 2},
              "selection_rule": "maximum grouped OOF balanced accuracy among three fixed learned models; Brier tie-break; threshold 0.5",
              "selection_bias": "The selected model used these OOF scores for model selection. Even its OOF score is development evidence, not an independent final result.",
              "score_calibration": "Class-balanced training scores are not calibrated probabilities of teacher acceptance.",
              "all_source_answers": labels["total_answers"], "resolved_included": len(rows), "unresolved_review": labels["review_count"],
              "excluded_reserved_family_pairs": removed, "independent_pair_components": len(set(groups)),
              "models": results, "fitted_training_metrics": metrics(y, before), "shuffled_label_controls": controls,
              "reload_exact": True, "model_artifact": source(path), "manifest": manifest, "folds": fold_report,
              "limitations": ["Small, stratified human development sample; does not estimate whole-bank retrieval precision.",
                              "Input support remains unverified; the pinned feature profile identifies original versus repaired text/vectors.",
                              "One or few labelled candidates per query cannot estimate full top-5 quality, coverage, or unsupported-input prevalence.",
                              "True final/reserve labels were not read. Greater than 90% final acceptance remains unverified."],
              "elapsed_s": time.perf_counter() - started}
    write_json(out / "human_oof_predictions.json", predictions)
    write_json(out / "human_report.json", report)
    return report


def train_bulk(bank: Path, labels_path: Path, out: Path, name: str, max_pairs: int, allow_unvalidated: bool,
               raw_dir: Path | None = None, profile: str = "original") -> dict:
    import sklearn
    if not allow_unvalidated:
        raise ValueError("bulk labeler failed human validation; require explicit --allow-unvalidated experiment flag")
    frame = pl.read_parquet(labels_path, columns=["qid", "cid", "verdict"])
    if not set(frame["verdict"].unique().to_list()).issubset({"exact", "ok", "no", "review"}):
        raise ValueError("bulk source is not Idea A verdicts")
    if frame.select("qid", "cid").n_unique() != frame.height:
        raise ValueError("duplicate bulk directed pair")
    rows = [{**r, "y": int(r["verdict"] in {"exact", "ok"})} for r in frame.to_dicts() if r["verdict"] != "review"]
    fam, metadata, frec = family_metadata(bank, raw_dir or ROOT / "data" / "raw" / "problems")
    held, exclusion_sources = protected_ids(bank, False)
    rows, removed = filter_families(rows, fam, held)
    rows.sort(key=lambda r: hashlib.sha256((r["qid"] + "|" + r["cid"]).encode()).hexdigest())
    eligible = len(rows)
    rows = rows[:max_pairs]
    is_dev = lambda f: int(hashlib.sha256(("idea-a-cpu-dev|" + f).encode()).hexdigest()[:8], 16) % 5 == 0
    train = [r for r in rows if not is_dev(fam[r["qid"]]) and not is_dev(fam[r["cid"]])]
    dev = [r for r in rows if is_dev(fam[r["qid"]]) and is_dev(fam[r["cid"]])]
    if len(train) < 100 or len(dev) < 30:
        raise ValueError("bulk has too few family-disjoint train/dev pairs")
    tf = {fam[r[k]] for r in train for k in ("qid", "cid")}
    df = {fam[r[k]] for r in dev for k in ("qid", "cid")}
    if tf & df:
        raise AssertionError("bulk family leakage")
    store, feature_sources = load_features(bank, metadata, profile=profile)
    tx, dx = store.transform(train), store.transform(dev)
    ty, dy = np.array([r["y"] for r in train]), np.array([r["y"] for r in dev])
    candidates = MODELS[1:] if name == "auto" else (name,)
    fitted_models, dev_metrics = {}, {}
    for candidate in candidates:
        fitted_models[candidate] = fit_model(candidate, tx, ty)
        dev_metrics[candidate] = metrics(dy, predict_matrix(fitted_models[candidate], dx))
    name = max(candidates, key=lambda n: (dev_metrics[n]["balanced_accuracy"], -dev_metrics[n]["brier"]))
    fitted = fitted_models[name]
    manifest = {"status": "EXPERIMENTAL_UNVALIDATED_AUTOMATIC_LABELS", "labels": source(labels_path), "feature_sources": feature_sources,
                "feature_profile": profile, "feature_profile_details": store.profile_details,
                "family_metadata": frec, "exclusion_sources": exclusion_sources, "training_families": sorted(tf), "dev_families": sorted(df),
                "training_endpoints": sorted({r[k] for r in train for k in ("qid", "cid")}), "source_code": source(Path(__file__))}
    path = out / "bulk_model.joblib"
    save_model(path, fitted, manifest, name)
    scores = predict_matrix(fitted, dx)
    if not np.array_equal(scores, predict_matrix(load_model(path)["model"], dx)):
        raise AssertionError("bulk artifact reload failed")
    baseline = np.full(len(dev), float(ty.mean()))
    report = {"status": "EXPERIMENTAL_UNVALIDATED_AUTOMATIC_LABELS_NOT_HUMAN_ACCURACY", "model": name,
              "versions": {"numpy": np.__version__, "polars": pl.__version__, "sklearn": sklearn.__version__},
              "source_rows": frame.height, "source_review_count": int((frame["verdict"] == "review").sum()),
              "reserved_family_removed": removed, "eligible_pairs": eligible, "deterministic_pair_cap": max_pairs,
              "train_pairs": len(train), "dev_pairs": len(dev), "cross_split_pairs_removed": len(rows) - len(train) - len(dev),
              "dev_model_comparison": dev_metrics, "selection_rule": "maximum family-disjoint dev balanced accuracy, Brier tie-break; selected dev score is optimistic, not a final test",
              "dev_metrics": metrics(dy, scores), "dev_majority_baseline": metrics(dy, baseline),
              "reload_exact": True, "model_artifact": source(path), "manifest": manifest}
    write_json(out / "bulk_dev_predictions.json", [{**r, "score": float(s)} for r, s in zip(dev, scores)])
    write_json(out / "bulk_report.json", report)
    return report


def predict_file(bank: Path, model_path: Path, pairs_path: Path, output: Path, requested_profile: str | None = None) -> None:
    artifact = load_model(model_path)
    profile = artifact["manifest"].get("feature_profile", "original")
    if requested_profile is not None and requested_profile != profile:
        raise ValueError("requested feature profile differs from the fitted artifact")
    for entry in artifact["manifest"]["feature_sources"]:
        if digest(Path(entry["path"])) != entry["sha256"]:
            raise ValueError("feature source changed since model fitting; rebuild or use original snapshot")
    metadata = {r["id"]: r for r in pl.read_parquet(bank / "items.parquet").to_dicts()}
    store, feature_sources = load_features(bank, metadata, artifact["seed"], profile=profile)
    if feature_sources != artifact["manifest"]["feature_sources"]:
        raise ValueError("inference bank differs from model source")
    rows = json.loads(pairs_path.read_text(encoding="utf-8"))
    scores = predict_matrix(artifact["model"], store.transform(rows))
    write_json(output, {"model": source(model_path), "status": artifact["manifest"]["status"],
                        "feature_profile": profile,
                        "scores": [{"qid": r["qid"], "cid": r["cid"], "score": float(s), "accepted": bool(s >= .5)} for r, s in zip(rows, scores)]})


def main() -> None:
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("human", "bulk", "predict"))
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repaired", action="store_true", help="require source-aligned repaired text and vector overlays; never silently substitute")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--allow-unvalidated", action="store_true")
    parser.add_argument("--name", choices=("auto",) + MODELS[1:], default="auto")
    parser.add_argument("--max-pairs", type=int, default=50_000)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    profile = "repaired" if args.repaired else "original"
    out = DEFAULT_OUT / "repaired" if args.repaired and args.out == DEFAULT_OUT else args.out
    with threadpool_limits(limits=2):
        if args.mode == "human":
            r = train_human(args.bank, out, profile)
            print(json.dumps({k: r[k] for k in ("status", "selected_model", "resolved_included", "elapsed_s")}), flush=True)
        elif args.mode == "bulk":
            if args.labels is None or args.max_pairs <= 0:
                parser.error("bulk requires --labels and positive --max-pairs")
            r = train_bulk(args.bank, args.labels, out, args.name, args.max_pairs, args.allow_unvalidated, profile=profile)
            print(json.dumps({k: r[k] for k in ("status", "model", "train_pairs", "dev_pairs", "dev_metrics")}), flush=True)
        else:
            if any(v is None for v in (args.model, args.pairs, args.output)):
                parser.error("predict requires --model, --pairs and --output")
            predict_file(args.bank, args.model, args.pairs, args.output, requested_profile="repaired" if args.repaired else None)


if __name__ == "__main__":
    main()
