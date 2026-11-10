"""Offline Idea A list metrics from SOLUTION_BRAIN.md sections 6.4 and 6.8.

This module deliberately does not import the historical pilot metrics. nDCG uses
linear gains (2, 1, 0) and one shared ideal from the union of both actual top-5
lists for each query. It measures ranking within that observed, judged pool,
not the best possible ranking of the entire bank.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Real
import random


_GAINS = {"точно": 2, "допустимо": 1, "нет": 0}
_RELATIONS = {"числовая копия", "другой сюжет", "другое применение"}
_METRICS = ("mean_yes_at_5", "mean_noncopy_yes_at_5", "wrong_fraction", "coverage", "ndcg_at_5")
_COUNTS = ("shown_count", "yes_count", "noncopy_yes_count", "wrong_count", "numerical_copy_count")


def _identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _ids(value: object, name: str, limit: int | None = None) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of IDs")
    result = list(value if limit is None else value[:limit])
    for item in result:
        _identifier(item, name)
    return result


def _judgement(judgements: Mapping, query: str, candidate: str) -> tuple[str, str | None]:
    row = judgements.get((query, candidate))
    if not isinstance(row, Mapping):
        raise ValueError(f"Missing or malformed directed judgement for {(query, candidate)!r}")
    verdict = row.get("verdict")
    if not isinstance(verdict, str) or verdict not in _GAINS:
        raise ValueError(f"Unresolved or unknown verdict in judgement for {(query, candidate)!r}")
    relation = row.get("relation")
    if relation is None and verdict == "нет":
        return verdict, None
    if not isinstance(relation, str) or relation not in _RELATIONS:
        raise ValueError(f"Missing or unknown relation in judgement for {(query, candidate)!r}")
    return verdict, relation


def _dcg(gains: Sequence[int]) -> float:
    return sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains[:5]))


def _aggregate(rows: Sequence[dict]) -> dict:
    counts = {name: sum(row[name] for row in rows) for name in _COUNTS}
    n = len(rows)
    return {
        **counts,
        "query_count": n,
        "mean_yes_at_5": counts["yes_count"] / n,
        "mean_noncopy_yes_at_5": counts["noncopy_yes_count"] / n,
        # Convention for empty output, not a precision or quality claim.
        "wrong_fraction": counts["wrong_count"] / counts["shown_count"] if counts["shown_count"] else 0.0,
        "coverage": sum(row["yes_count"] > 0 for row in rows) / n,
        "ndcg_at_5": sum(row["ndcg_at_5"] for row in rows) / n,
    }


def _quantile(values: Sequence[float], probability: float) -> float:
    """Linear-interpolated percentile, including deterministic small samples."""
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def evaluate_systems(
    query_ids: Sequence[str],
    rankings: Mapping[str, Mapping[str, Sequence[str]]],
    judgements: Mapping[tuple[str, str], Mapping],
    *,
    baseline: str = "baseline",
    candidate: str = "candidate",
    canonical_groups: Mapping[str, str] | None = None,
    n_bootstrap: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict:
    """Evaluate exactly two systems and paired candidate-minus-baseline CIs.

    Each system must explicitly contain every predeclared query (use [] for an
    empty list). Only its first five slots are scored and pooled; rank 6 cannot
    replace a bad or invalid slot. Missing, unknown, or ``разбор`` judgements in
    either top-5 fail the evaluation. Labels are directed; reverse pairs never
    supply a missing label. Positive labels require an explicit relation; for a
    ``нет`` label the relation may be absent/None.

    Self-results and repeated task IDs are rejected, not silently removed. If
    canonical_groups is provided it must map every query and counted candidate
    to a nonempty group ID; it also detects task copies and deduplicates the
    pooled ideal across systems. Copies across systems must have consistent
    judgements. Without this map only literal ID duplicates can be detected.
    A numerical copy relation is distinct from a duplicate of the same task:
    it can count as yes, but not toward mean_noncopy_yes_at_5.

    All queries, including empty lists, are resampled together as paired blocks
    using random.Random(seed). Each draw uses identical query indices for both
    systems and all metrics. wrong_fraction is recomputed from summed wrong /
    summed shown counts; a zero denominator has convention 0 with explicit
    counts. CIs are two-sided percentile intervals, linearly interpolated.

    quality_gate reports only the three section 6.8 quality-improvement gates
    and cannot pass unless confidence is the contract's 0.95. Other confidence
    levels are diagnostic only. Representation roundoff at the two 5pp
    boundaries is tolerated up to 1e-12 (not an extra statistical margin).
    It is not full model acceptance: the copy-share cap is still undeclared,
    and freshness, judge independence, explanation correctness, latency, cost,
    and the separate cheaper-replacement rule are not established by this API.
    """
    queries = _ids(query_ids, "query_ids")
    if not queries or len(set(queries)) != len(queries):
        raise ValueError("query_ids must be nonempty and unique")
    _identifier(baseline, "baseline")
    _identifier(candidate, "candidate")
    if baseline == candidate:
        raise ValueError("baseline and candidate must be distinct")
    names = (baseline, candidate)
    if not isinstance(rankings, Mapping) or set(rankings) != set(names):
        raise ValueError("rankings must contain exactly the baseline and candidate systems")
    if not isinstance(judgements, Mapping):
        raise ValueError("judgements must be a mapping of directed pairs")
    if type(n_bootstrap) is not int or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if isinstance(confidence, bool) or not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise ValueError("confidence must be a number strictly between zero and one")
    if canonical_groups is not None and not isinstance(canonical_groups, Mapping):
        raise ValueError("canonical_groups must be a mapping")

    def group(task_id: str) -> str:
        if canonical_groups is None:
            return task_id
        value = canonical_groups.get(task_id)
        _identifier(value, f"canonical group for {task_id!r}")
        return value

    if len({group(q) for q in queries}) != len(queries):
        raise ValueError("Predeclared queries contain duplicate canonical tasks")

    top = {}
    labels = {}
    for name in names:
        system = rankings[name]
        if not isinstance(system, Mapping) or set(system) != set(queries):
            raise ValueError(f"{name!r} must explicitly contain exactly every predeclared query")
        top[name] = {}
        for query in queries:
            ids = _ids(system[query], f"ranking for {name!r}/{query!r}", limit=5)
            groups = [group(cid) for cid in ids]
            if group(query) in groups:
                raise ValueError(f"Self or duplicate-query task in {name!r}/{query!r}")
            if len(set(groups)) != len(groups):
                raise ValueError(f"Duplicate candidate task in {name!r}/{query!r}")
            top[name][query] = ids
            for cid in ids:
                labels[(query, cid)] = _judgement(judgements, query, cid)

    ideals = {}
    for query in queries:
        pool = {}
        for name in names:
            for cid in top[name][query]:
                gid = group(cid)
                if gid in pool:
                    if labels[(query, pool[gid])] != labels[(query, cid)]:
                        raise ValueError(f"conflicting judgements for canonical task {gid!r}/{query!r}")
                else:
                    pool[gid] = cid
        pool_ids = list(pool.values())
        gains = [_GAINS[labels[(query, cid)][0]] for cid in pool_ids]
        ideals[query] = {"candidate_ids": pool_ids, "idcg_at_5": _dcg(sorted(gains, reverse=True))}

    systems = {}
    rows = {}
    for name in names:
        per_query = {}
        for query in queries:
            ids = top[name][query]
            grades = [labels[(query, cid)] for cid in ids]
            yes = sum(_GAINS[verdict] > 0 for verdict, _ in grades)
            idcg = ideals[query]["idcg_at_5"]
            per_query[query] = {
                "candidate_ids": list(ids),
                "shown_count": len(ids),
                "yes_count": yes,
                "noncopy_yes_count": sum(_GAINS[v] > 0 and r != "числовая копия" for v, r in grades),
                "wrong_count": len(ids) - yes,
                "numerical_copy_count": sum(r == "числовая копия" for _, r in grades),
                "ndcg_at_5": _dcg([_GAINS[v] for v, _ in grades]) / idcg if idcg else 0.0,
            }
            # Keep count and metric names consistent at query and aggregate levels.
            per_query[query].update(_aggregate([per_query[query]]))
        rows[name] = list(per_query.values())
        systems[name] = {"aggregate": _aggregate(rows[name]), "per_query": per_query}

    draws = {metric: [] for metric in _METRICS}
    rng = random.Random(seed)
    for _ in range(n_bootstrap):
        indices = rng.choices(range(len(queries)), k=len(queries))
        sampled = {name: _aggregate([rows[name][i] for i in indices]) for name in names}
        for metric in _METRICS:
            draws[metric].append(sampled[candidate][metric] - sampled[baseline][metric])
    alpha = (1 - confidence) / 2
    comparisons = {
        metric: {
            "delta": systems[candidate]["aggregate"][metric] - systems[baseline]["aggregate"][metric],
            "ci_low": _quantile(draws[metric], alpha),
            "ci_high": _quantile(draws[metric], 1 - alpha),
        }
        for metric in _METRICS
    }
    checks = {
        "contract_confidence_is_95_percent": confidence == 0.95,
        "main_ci_low_gt_zero": comparisons["mean_yes_at_5"]["ci_low"] > 0,
        # Tolerance only corrects binary floating-point representation at the
        # declared 5pp limits; it is not an extra statistical allowance.
        "wrong_ci_high_le_0_05": comparisons["wrong_fraction"]["ci_high"] <= 0.05
        or math.isclose(comparisons["wrong_fraction"]["ci_high"], 0.05, rel_tol=0, abs_tol=1e-12),
        "coverage_ci_low_ge_minus_0_05": comparisons["coverage"]["ci_low"] >= -0.05
        or math.isclose(comparisons["coverage"]["ci_low"], -0.05, rel_tol=0, abs_tol=1e-12),
    }
    return {
        "query_ids": queries,
        "top_k": 5,
        "systems": systems,
        "shared_ideals": ideals,
        "comparison": {
            "baseline": baseline,
            "candidate": candidate,
            "confidence": float(confidence),
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "metrics": comparisons,
            "quality_gate": {**checks, "passes_metric_gates": all(checks.values()), "copy_share_cap": None,
                             "scope": "Section 6.8 quality-improvement metric gates only; copy cap and other requirements remain unverified."},
        },
        "notes": [
            "nDCG ideal is the judged union of both actual top-5 lists, not the entire bank ceiling.",
            "wrong_fraction=0 when shown_count=0 is a convention, not evidence of precision.",
            "Only literal task IDs are checked for copies unless canonical_groups is supplied.",
            "Synthetic or historical labels do not establish Idea A quality.",
        ],
    }
