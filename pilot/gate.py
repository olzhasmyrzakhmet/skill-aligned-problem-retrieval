"""Go / no-go (plan P8, section 9 rule unchanged; prereg v2 decisions 1, 3, 5).

GO      : SC1, SC2, SC3 pass, Delta >= 0.05, p(Delta>0) >= 0.80, P@5(L*) >= P@5(C_co)
WEAK_GO : SC1 and SC2 pass, Delta > 0, and (SC3 passes or p >= 0.80)
NO_GO   : otherwise. Delta = nDCG@5(L*) - nDCG@5(C_co) over the 36 in-unit queries, graded gains, PRIMARY view (without
          isomorphs) is decisive; the with-isomorph outcome is reported next to it. P@5 uses the same view.
Caps (decision 3): user spot-check kappa < 0.4 or sign flip of Delta on the subset -> at most WEAK_GO. Spot-check missing -> outcome
is marked provisional. L* training failed (decision 5) -> NO_GO; shipped = best of M_gate / F_sol / Z_txt by primary nDCG@5.

python -m pilot.gate [--gold results/gold_eval.json] [--sc results/pilot/sc_status.json] [--spot results/pilot/spot_check.json]
sc_status.json: {"sc1": bool, "sc2": bool, "sc3": bool, "l_status": "ok"|"fail"}
"""
import argparse
import json
from pathlib import Path

from pilot import config as C

ALTERNATIVES = ("M_gate", "F_sol", "Z_txt")
ORDER = ["NO_GO", "WEAK_GO", "GO"]


def decide(sc1: bool, sc2: bool, sc3: bool, delta: float, p_gt0: float, p5_star: float, p5_base: float,
           spot: dict | None = None, l_status: str = "ok") -> dict:
    reasons: list[str] = []
    if l_status != "ok":
        return {"outcome": "NO_GO", "provisional": False, "reasons": [f"L* unavailable (l_status={l_status}): NO_GO by decision 5"]}
    go = sc1 and sc2 and sc3 and delta >= 0.05 and p_gt0 >= 0.80 and p5_star >= p5_base
    weak = sc1 and sc2 and delta > 0 and (sc3 or p_gt0 >= 0.80)
    outcome = "GO" if go else "WEAK_GO" if weak else "NO_GO"
    reasons.append(f"sc1={sc1} sc2={sc2} sc3={sc3} delta={delta:.4f} p={p_gt0:.3f} p5_star={p5_star:.3f} p5_base={p5_base:.3f} -> {outcome}")
    if outcome == "GO":
        pass
    else:
        if not (sc1 and sc2):
            reasons.append("SC1 or SC2 failed")
        if delta < 0.05:
            reasons.append(f"delta {delta:.4f} < 0.05")
        if p_gt0 < 0.80:
            reasons.append(f"p {p_gt0:.3f} < 0.80")
        if p5_star < p5_base:
            reasons.append("P@5(L*) < P@5(C_co)")
        if not sc3:
            reasons.append("SC3 failed")
    provisional = spot is None
    if spot is None:
        reasons.append("user spot-check missing: outcome PROVISIONAL (cap to WEAK_GO still possible)")
    elif spot.get("cap_weak_go") and outcome == "GO":
        outcome = "WEAK_GO"
        reasons.append(f"capped at WEAK_GO by spot-check (kappa={spot.get('kappa')}, sign_flip={spot.get('sign_flip')})")
    return {"outcome": outcome, "provisional": provisional, "reasons": reasons}


def ship_choice(systems: dict[str, dict]) -> dict:
    """Pre-registered alternative with the highest primary nDCG@5 (a post-hoc choice among pre-registered candidates)."""
    best = max(ALTERNATIVES, key=lambda s: systems[s]["ndcg_primary"])
    return {"system": best, "ndcg_primary": systems[best]["ndcg_primary"], "note": "post-hoc choice among pre-registered candidates"}


def run(gold: dict, sc: dict, spot: dict | None, star: str = "L_txt", base: str = "C_co") -> dict:
    out: dict = {"star": star, "baseline": base, "views": {}}
    for view in ("primary", "with_iso"):
        d = gold["delta"][base][view]
        out["views"][view] = decide(sc["sc1"], sc["sc2"], sc["sc3"], d["delta"], d["p_gt0"],
                                    gold["systems"][star][f"p5_{view}"], gold["systems"][base][f"p5_{view}"], spot, sc.get("l_status", "ok"))
        out["views"][view]["delta"] = d
    dec = out["views"]["primary"]
    out["outcome"], out["provisional"], out["reasons"] = dec["outcome"], dec["provisional"], dec["reasons"]
    out["decisive_view"] = "primary (without isomorphs)"
    out["spot_check"] = spot
    if out["outcome"] == "NO_GO":
        out["ship"] = ship_choice(gold["systems"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(C.ROOT / "results" / "gold_eval.json"))
    ap.add_argument("--sc", default=str(C.RES_DIR / "sc_status.json"))
    ap.add_argument("--spot", default=str(C.RES_DIR / "spot_check.json"))
    ap.add_argument("--out", default=str(C.RES_DIR / "gate.json"))
    a = ap.parse_args()
    gold = json.loads(Path(a.gold).read_text(encoding="utf-8"))
    sc = json.loads(Path(a.sc).read_text(encoding="utf-8"))
    spot = json.loads(Path(a.spot).read_text(encoding="utf-8")) if Path(a.spot).exists() else None
    res = run(gold, sc, spot)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(res["outcome"], "provisional" if res["provisional"] else "", "; ".join(res["reasons"]))


if __name__ == "__main__":
    main()
