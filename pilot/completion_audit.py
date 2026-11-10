"""Create a local evidence report; no API calls or changes to rankings."""
from pathlib import Path
import hashlib
import json
import statistics
from collections import Counter
import polars as pl
from bank.answer import build_index, display, latency_ms, percentile
from bank.neighbours import NEAR_COPY_J

def main():
    root=Path(__file__).resolve().parent.parent
    items={r["id"]:r for r in pl.read_parquet(root/"data/bank/items.parquet").select("id","sib_cluster","dup_group").to_dicts()}
    texts={r["id"]:"".join((r["text"] or "").split()) for r in pl.read_parquet(root/"data/bank/ocr_prob.parquet").to_dicts()}
    grams={i:{t[j:j+5] for j in range(max(0,len(t)-4))} for i,t in texts.items()}
    out={"date":"2026-11-03","scope":"current saved bank outputs; image/template equivalence is not implied by text checks","systems":{}}
    for name,fname in (("P","rerank_final.parquet"),("DT","rerank_dt.parquet"),("H","rerank_h.parquet")):
        path=root/"data/bank"/fname
        idx=build_index(pl.read_parquet(path))
        ls={q:[c["cid"] for c in display(rows,d1_only=True)["similar"][:5]] for q,rows in idx.items()}
        violations=Counter()
        for q,cs in ls.items():
            violations["repeated_candidate"]+=len(cs)-len(set(cs))
            for c in cs:
                violations["self"]+=q==c
                violations["same_sibling_cluster"]+=items[q]["sib_cluster"]==items[c]["sib_cluster"]
                violations["same_duplicate_group"]+=items[q]["dup_group"]==items[c]["dup_group"]
                violations["identical_whitespace_normalized_OCR"]+=bool(texts.get(q)) and texts.get(q)==texts.get(c)
                a,b=grams.get(q,set()),grams.get(c,set())
                violations["char5_jaccard_at_least_0.90"]+=bool(a|b) and len(a&b)/len(a|b)>=NEAR_COPY_J
        rec={"queries":len(idx),"shown_top5":sum(map(len,ls.values())),"empty_lists":sum(not x for x in ls.values()),
             "eligibility_violations":dict(violations),"ranking_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        if name=="P":
            ms=latency_ms(idx,d1_only=True)
            rec["lookup_ms"]={"p50":statistics.median(ms),"p99":percentile(ms,99)}
        out["systems"][name]=rec
        assert not any(violations.values()),(name,violations)
    e9=json.loads((root/"results/pilot/dna_eval9.json").read_text())
    out["eval9"]={"queries":80,"DT":e9["eval9_DT_vs_P"]["diff"],"DT_replicated":e9["REPLICATED"]["holds"],
                   "H":e9["c_HYBRID"]["diff"],"H_passed":e9["c_HYBRID"]["claim"]["holds"],"judging_usd":e9["spent_usd_eval9_judging"]}
    p=e9["c_HYBRID"]["systems"]["P"];h=e9["c_HYBRID"]["systems"]["H"]
    out["H_additions"]={k:h[k]-p[k] for k in ("shown","good","template","wrong")}
    out["decision"]="Keep P; DT superiority not replicated; H fails the predeclared good-share constraint."
    res=root/"results/pilot"
    (res/"technical_completion_audit.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))

if __name__ == "__main__":
    main()
