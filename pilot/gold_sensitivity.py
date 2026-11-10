"""Pre-declared report-only checks (deviations 72, 73, 75, 78). Never changes gate.json or gold_eval.json.
Same evaluate() as the frozen run, on variants of the grades: flags AND, figure pairs re-judged with images, independent judge G."""
import json
from pathlib import Path

import polars as pl

from pilot import config as C
from pilot.check_judgments import GOLD
from pilot.eval_gold import evaluate, final_grades, top_lists, weighted_kappa
from pilot.gate import decide
from pilot.judge_small import read_tsv
from pilot.pools import SYSTEMS, nbrs_path


def tsvs(folder: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in (GOLD / f"judgments_{folder}").glob("*.tsv"):
        out.update(read_tsv(f))
    return out


def brief(res: dict) -> dict:
    d = {v: res["delta"]["C_co"][v] for v in ("primary", "with_iso")}
    keep = ("delta", "ci_lo", "ci_hi", "p_gt0")
    return {"delta": {v: {k: d[v][k] for k in keep} for v in d},
            "ndcg_primary": {s: round(res["systems"][s]["ndcg_primary"], 4) for s in res["systems"]},
            "p5_primary": {s: round(res["systems"][s]["p5_primary"], 4) for s in ("L_txt", "C_co")},
            "iso_rate_top5": {s: round(res["systems"][s]["isomorph_rate_top5"], 3) for s in ("L_txt", "C_co", "M_gate", "Z_txt")}}


def main() -> None:
    cands = json.loads(C.GOLD_CANDS.read_text(encoding="utf-8"))["primary_36"]
    lists = {s: top_lists(pl.read_parquet(nbrs_path(s))) for s in SYSTEMS}
    base = final_grades(pl.read_parquet(GOLD / "gold_judgments.parquet"))
    run = lambda j: brief(evaluate(j, lists, cands)[0])
    out = {"frozen": run(base)}
    out["flags_and"] = run(base.with_columns(pl.col("iso_and").alias("isomorph"), pl.col("copy_and").alias("copy")))
    fa, fb = tsvs("fig_A"), tsvs("fig_B")
    fig = {p: (int(fa[p][1]) + int(fb[p][1])) / 2 for p in set(fa) & set(fb)}
    out["with_figures"] = run(base.with_columns(pl.struct("pair_id", "final").map_elements(lambda r: fig.get(r["pair_id"], r["final"]), return_dtype=pl.Float64).alias("final")))
    out["with_figures"]["n_pairs_replaced"] = len(fig)
    g = tsvs("G")
    jg = base.with_columns(pl.col("pair_id").map_elements(lambda p: float(g[p][1]), return_dtype=pl.Float64).alias("final"),
                           pl.col("pair_id").map_elements(lambda p: g[p][2] == "1", return_dtype=pl.Boolean).alias("isomorph"),
                           pl.col("pair_id").map_elements(lambda p: g[p][3] == "1", return_dtype=pl.Boolean).alias("copy"))
    out["judge_G"] = run(jg)
    dc, dg = out["frozen"]["delta"]["primary"]["delta"], out["judge_G"]["delta"]["primary"]["delta"]
    out["judge_G"]["depends_on_judge_family"] = bool((dc > 0) != (dg > 0) or dg < dc / 2)
    out["judge_G"]["kappa_with_final"] = weighted_kappa(jg["final"].to_numpy(), base["final"].to_numpy())
    d = out["frozen"]["delta"]["primary"]
    spot_p = C.RES_DIR / "spot_check.json"
    spot = json.loads(spot_p.read_text(encoding="utf-8")) if spot_p.exists() else None
    out["gate_if_sc3_false"] = decide(True, True, False, d["delta"], d["p_gt0"], out["frozen"]["p5_primary"]["L_txt"], out["frozen"]["p5_primary"]["C_co"], spot)["outcome"]
    Path(C.RES_DIR / "gold_sensitivity.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
