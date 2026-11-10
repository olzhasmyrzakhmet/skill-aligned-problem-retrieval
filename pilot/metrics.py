"""Retrieval metrics (plan P5): nDCG@k, P@k, Judged@k, method-P@5, paired bootstrap."""
from typing import Mapping, Sequence

import numpy as np


def p_at_k(rels: Sequence[float], k: int = 5) -> float:
    """Share of the top-k slots that are relevant (rels > 0). Lists shorter than k count missing slots as non-relevant."""
    return sum(r > 0 for r in rels[:k]) / k


def ndcg_at_k(rels: Sequence[float], k: int = 5, n_relevant: int | None = None) -> float:
    """Binary-gain nDCG@k. n_relevant = number of relevant docs in the judged pool (ideal list); default = those in rels."""
    gains = [1.0 if r > 0 else 0.0 for r in rels[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    n_rel = int(sum(r > 0 for r in rels)) if n_relevant is None else n_relevant
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(k, n_rel)))
    return dcg / ideal if ideal > 0 else 0.0


def graded_ndcg_at_k(gains: Sequence[float], pool_gains: Sequence[float], k: int = 5) -> float:
    """Linear-gain nDCG@k (prereg v2): DCG of the system's top-k gains / IDCG of the top-k of ALL judged gains of the query.

    gains = gain per slot in system order (missing slots count 0); pool_gains = gains of every judged candidate of the query
    (same view). Returns 0.0 when the ideal is 0.
    """
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    top = np.zeros(k)
    g = np.asarray(list(gains)[:k], float)
    top[: len(g)] = g
    ideal = np.sort(np.asarray(pool_gains, float))[::-1][:k]
    idcg = float((ideal * disc[: len(ideal)]).sum())
    return float((top * disc).sum() / idcg) if idcg > 0 else 0.0


def judged_at_k(ranked: Sequence[str], judged: set, k: int = 5) -> float:
    top = list(ranked[:k])
    return sum(c in judged for c in top) / len(top) if top else 1.0


def method_p_at_5(ranked: Sequence[str], method_of: Mapping[str, str], q_method: str, k: int = 5) -> tuple[float, int]:
    """Plan section 6: same-method hits in the top-k *labelled* candidates of the (condensed) list / min(k, n_labelled).

    ranked = candidate ids in system order (eligible only); candidates without an entry in method_of are skipped.
    Returns (score, n_labelled_used). With no labelled candidate the score is 0.0 and n = 0.
    """
    lab = [c for c in ranked if c in method_of][:k]
    if not lab:
        return 0.0, 0
    return sum(method_of[c] == q_method for c in lab) / len(lab), len(lab)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 10000, seed: int = 0) -> dict:
    """Paired percentile bootstrap over queries of mean(a - b): delta, 95% CI, p(delta>0)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return {"delta": float(d.mean()), "ci_lo": float(np.percentile(m, 2.5)), "ci_hi": float(np.percentile(m, 97.5)),
            "p_gt0": float((m > 0).mean()), "n": int(len(d))}


def recall_at_n(ranked: Sequence[str], relevant: set, n: int = 24) -> float | None:
    """Share of `relevant` ids found in the first n of `ranked`; None when there is nothing relevant (query not scoreable)."""
    if not relevant:
        return None
    return len(relevant & set(ranked[:n])) / len(relevant)


def mdd_paired(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable mean difference of a two-sided paired t-test (exact, non-central t) for n pairs.

    Smallest delta with P(reject | true mean diff = delta) >= power, given the SD of the per-pair differences.
    """
    from scipy import stats
    from scipy.optimize import brentq
    df = n - 1
    tcrit = stats.t.ppf(1 - alpha / 2, df)

    def pw(delta: float) -> float:
        nc = delta / (sd_diff / np.sqrt(n))
        return float(stats.nct.sf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)) - power

    se = sd_diff / np.sqrt(n)
    return float(brentq(pw, 1e-9 * se, 7 * se))
