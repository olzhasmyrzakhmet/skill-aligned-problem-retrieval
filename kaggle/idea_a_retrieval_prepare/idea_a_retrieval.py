"""Self-contained offline directional projection retriever. NumPy CPU only.

Real input: validated prepared Idea A dataset + frozen semantic vectors NPZ
with unicode `ids` and float `vectors`. No model downloads or remote actions.
Real training is disabled unless --launch-real is supplied explicitly.
"""
import argparse
import hashlib
import json
from numbers import Real
from pathlib import Path

import numpy as np

BUCKETS = {"same_topic_different_central_skill", "same_surface_different_calculation", "cross_topic_shared_tool"}


def check_dataset(dataset):
    if dataset.get("schema") != "idea_a_retrieval_dataset_v1":
        raise ValueError("requires prepared new-schema Idea A dataset")
    val = dataset.get("validation") or {}
    report_bytes = val.get("report_bytes", "")
    if hashlib.sha256(report_bytes.encode("utf-8")).hexdigest() != val.get("report_sha256"):
        raise ValueError("validation provenance hash mismatch")
    report = json.loads(report_bytes)
    if report.get("passed") is not True or report.get("user_accepted") is not True or not val.get("user_acceptance_ref"):
        raise ValueError("labeler validation missing acceptance")
    if any(report.get(k) != val.get(k) or not val.get(k) for k in ("labeler_id", "rubric_sha256", "prompt_sha256")):
        raise ValueError("labeler validation identity mismatch")
    if not dataset.get("synthetic") and val.get("labeler_id") == "SYNTHETIC_ONLY":
        raise ValueError("synthetic validation cannot authorize real training")
    seen, families, endpoints, labels = {}, {}, {"train": set(), "dev": set()}, {}
    for p in dataset["pairs"]:
        split = p.get("split")
        if split not in endpoints or p.get("approved") is not True or p.get("verdict") not in {"точно", "допустимо", "нет"}:
            raise ValueError("unapproved or historical label in dataset")
        if p["verdict"] == "нет" and p.get("negative_reason_bucket") not in BUCKETS:
            raise ValueError("negative missing approved reason bucket")
        key = (p["qid"], p["cid"])
        if key in labels:
            raise ValueError("duplicate directional label")
        labels[key] = p
        for i in key:
            if i not in dataset["items"] or i in set(dataset.get("excluded_ids", [])):
                raise ValueError("missing or heldout endpoint in training dataset")
            if i in seen and seen[i] != split:
                raise ValueError("endpoint leakage across splits")
            family = dataset["items"][i]["family"]
            if family in families and families[family] != split:
                raise ValueError("family leakage across splits")
            seen[i], families[family] = split, split
            endpoints[split].add(i)
    if not all(endpoints.values()):
        raise ValueError("train/dev must both be nonempty")
    if {t.get("negative_reason_bucket") for t in dataset["triplets"]} != BUCKETS:
        raise ValueError("mandatory hard-negative buckets missing")
    for split in endpoints:
        triplets = [t for t in dataset["triplets"] if t.get("split") == split]
        if not triplets:
            raise ValueError(f"no {split} triplets")
        for t in triplets:
            positive = labels.get((t["qid"], t["positive_id"]))
            negative = labels.get((t["qid"], t["negative_id"]))
            if (not positive or positive["verdict"] not in {"точно", "допустимо"} or not negative or negative["verdict"] != "нет"
                    or positive["split"] != split or negative["split"] != split
                    or negative["negative_reason_bucket"] != t["negative_reason_bucket"]):
                raise ValueError("triplet contains unlabeled/contradictory negative or split")


def _triplet_arrays(dataset, vectors, split):
    rows = [t for t in dataset["triplets"] if t["split"] == split]
    if not rows:
        raise ValueError(f"no {split} triplets")
    arrays = [np.asarray([vectors[t[k]] for t in rows], dtype=np.float64) for k in ("qid", "positive_id", "negative_id")]
    for array in arrays:
        if array.ndim != 2 or not np.isfinite(array).all() or np.any(np.linalg.norm(array, axis=1) == 0):
            raise ValueError("embedding vectors must be finite and nonzero")
        array /= np.linalg.norm(array, axis=1, keepdims=True)
    if len({a.shape[1] for a in arrays}) != 1:
        raise ValueError("embedding dimensions differ")
    return arrays


def _loss_and_grad(model, q, p, n, temperature):
    query = q @ model["query"]
    delta = (n - p) @ model["candidate"]
    z = np.sum(query * delta, axis=1) / temperature
    loss = float(np.logaddexp(0, z).mean())
    sigmoid = np.exp(-np.logaddexp(0, -z)) / (len(q) * temperature)
    return loss, q.T @ (sigmoid[:, None] * delta), (n - p).T @ (sigmoid[:, None] * query)


def triplet_loss(model, dataset, vectors, split):
    q, p, n = _triplet_arrays(dataset, vectors, split)
    return _loss_and_grad(model, q, p, n, model["temperature"])[0]


def train_projection(dataset, vectors, *, steps=100, learning_rate=0.05, dimension=64, temperature=0.2, seed=17):
    """Optimize only explicit approved q/positive/negative triplets.

    Other batch members and bank candidates never enter the negative objective.
    The frozen semantic encoder is unchanged; Q/C heads preserve direction.
    """
    check_dataset(dataset)
    if (type(steps) is not int or steps < 1 or type(dimension) is not int or dimension < 1
            or any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0
                   for v in (learning_rate, temperature))):
        raise ValueError("invalid training configuration")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            q, p, n = _triplet_arrays(dataset, vectors, "train")
            rng = np.random.default_rng(seed)
            dimension = min(dimension, q.shape[1])
            base = rng.normal(scale=1 / np.sqrt(q.shape[1]), size=(q.shape[1], dimension))
            model = {"query": base.copy(), "candidate": base + rng.normal(scale=0.001, size=base.shape), "temperature": temperature}
            initial = triplet_loss(model, dataset, vectors, "train")
            for _ in range(steps):
                _, gq, gc = _loss_and_grad(model, q, p, n, temperature)
                model["query"] -= learning_rate * (gq + 1e-4 * model["query"])
                model["candidate"] -= learning_rate * (gc + 1e-4 * model["candidate"])
            final = triplet_loss(model, dataset, vectors, "train")
            dev = triplet_loss(model, dataset, vectors, "dev")
    except FloatingPointError as error:
        raise ValueError("nonfinite training arithmetic; no model artifacts emitted") from error
    if (not all(np.isfinite(v) for v in (initial, final, dev))
            or not all(np.isfinite(model[k]).all() for k in ("query", "candidate"))):
        raise ValueError("nonfinite projection or loss; no model artifacts emitted")
    return model, {"initial_train_loss": initial, "final_train_loss": final,
                   "dev_loss": dev, "steps": steps,
                   "negative_source": "explicit_approved_нет_only", "objective": "softplus((q_dot_negative-q_dot_positive)/temperature)",
                   "encoder_frozen": True, "projection_dimension": dimension,
                   "limitations": "Diagnostic agreement with approved labels only; no teacher usefulness or learning effect established."}


def rank_candidates(model, vectors, qid, *, excluded=(), limit=5):
    """Score the supplied full bank by directional projected inner product."""
    excluded = set(excluded) | {qid}
    ids = sorted(set(vectors) - excluded)
    if not ids:
        return []
    query = np.asarray(vectors[qid], dtype=float)
    query = query / np.linalg.norm(query)
    candidates = np.asarray([vectors[i] for i in ids], dtype=float)
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
    scores = (candidates @ model["candidate"]) @ (query @ model["query"])
    order = np.argsort(-scores, kind="stable")[:limit]
    return [{"id": ids[k], "score": float(scores[k])} for k in order]


def _synthetic_vectors(dataset, dimension=24):
    # Local random vectors exercise the SAME projection/loss/ranking code.
    # These are not semantic embeddings or measurements on real problems.
    return {i: np.random.default_rng(int(hashlib.sha256(i.encode()).hexdigest()[:8], 16)).normal(size=dimension)
            for i in dataset["items"]}


def _load_vectors(path):
    with np.load(path, allow_pickle=False) as archive:
        ids, matrix = archive["ids"], archive["vectors"]
        if ids.ndim != 1 or matrix.ndim != 2 or len(ids) != len(matrix) or len(set(ids.tolist())) != len(ids):
            raise ValueError("NPZ must have unique ids aligned with vectors")
        if ids.dtype.kind not in {"U", "S"} or not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
            raise ValueError("NPZ ids must be strings and vectors finite nonzero")
        return {str(i.decode() if isinstance(i, bytes) else i): row for i, row in zip(ids, matrix)}


def run(dataset_path, out_dir, *, synthetic=False, launch_real=False, embeddings_path=None, steps=100, dimension=64, learning_rate=0.05):
    if not synthetic and not launch_real:
        raise ValueError("real training disabled: explicit --launch-real is required")
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    if bool(dataset.get("synthetic")) != synthetic:
        raise ValueError("synthetic fixture cannot be used for real training or vice versa")
    check_dataset(dataset)
    if synthetic:
        vectors = _synthetic_vectors(dataset)
        encoder = "synthetic_random_local_vectors"
    else:
        if embeddings_path is None:
            raise ValueError("local frozen semantic embedding NPZ is required")
        vectors = _load_vectors(embeddings_path)
        encoder = "provided_frozen_semantic_embeddings"
    missing = set(dataset["items"]) - set(vectors)
    if missing:
        raise ValueError(f"missing embedding endpoints: {len(missing)}")
    model, training = train_projection(dataset, vectors, steps=steps, dimension=dimension, learning_rate=learning_rate)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "projection.npz", query=model["query"], candidate=model["candidate"], temperature=model["temperature"])
    rankings = {}
    excluded = set(dataset.get("excluded_ids", []))
    for qid in sorted({p["qid"] for p in dataset["pairs"] if p["split"] == "dev"}):
        rankings[qid] = rank_candidates(model, vectors, qid, excluded=excluded, limit=20)
    known = {(p["qid"], p["cid"]): p for p in dataset["pairs"]}
    top5 = [(qid, r["id"]) for qid, rows in rankings.items() for r in rows[:5]]
    labeled = [key for key in top5 if key in known]
    copies = sum(known[key].get("relation") == "числовая копия" for key in labeled)
    copy_audit = {"top5_slots": len(top5), "labeled_slots": len(labeled), "numeric_copy_slots": copies,
                  "numeric_copy_share_all_slots_lower_bound": copies / len(top5) if top5 else None,
                  "numeric_copy_share_among_labeled_slots": copies / len(labeled) if labeled else None,
                  "complete": len(labeled) == len(top5)}
    # Rank is diagnostic retrieval only. Unlabeled bank entries have NO grade.
    receipt = {"status": "prepared_not_launched" if synthetic else "trained_local_explicit_launch",
               "synthetic_smoke": synthetic, "real_training_launched": not synthetic, "device": "cpu", "encoder": encoder,
               "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
               "embedding_sha256": None if synthetic else hashlib.sha256(Path(embeddings_path).read_bytes()).hexdigest(),
               "training": training, "candidate_bank_size": len(vectors), "full_bank_ranking_count": len(rankings),
               "unlabeled_candidates_assumed_negative": False,
               "rankings_are_product_recommendations": False,
               "numeric_copy_audit": copy_audit,
               "numeric_copy_share_requires_fresh_approved_ranked_pair_audit": not copy_audit["complete"],
               "no_remote_jobs_submitted": True}
    (out / "rankings.json").write_text(json.dumps(rankings, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("idea_a_output"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--launch-real", action="store_true")
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()
    print(json.dumps(run(args.dataset, args.out, synthetic=args.synthetic, launch_real=args.launch_real,
                         embeddings_path=args.embeddings, steps=args.steps, dimension=args.dimension,
                         learning_rate=args.learning_rate), ensure_ascii=False))


if __name__ == "__main__":
    main()
