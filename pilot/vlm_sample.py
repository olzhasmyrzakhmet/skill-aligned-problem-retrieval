"""Collect VLM output for a small seeded sample of pilot pages, for comparison with PaddleOCR-VL. 2 at a time, 429 -> wait."""
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests

from pilot import config as C
from pilot.vlm import parse_page

OUT = C.PILOT_DIR / "vlm_test"
BASE = "https://partner-image-store.example/i/{i}/w/{w}/{k}/{p:04d}.webp"


def one(job: tuple[str, str, str, int]) -> dict:
    kind, inst, wb, page = job
    name = f"{kind}_{wb[:8]}_{page:04d}"
    img, js = OUT / f"{name}.webp", OUT / f"{name}.json"
    if js.exists():
        return {"page": name, "status": "cached"}
    try:
        img.write_bytes(urllib.request.urlopen(BASE.format(i=inst, w=wb, k=kind, p=page), timeout=60).read())
    except Exception as x:
        return {"page": name, "status": f"image {type(x).__name__}"}
    for wait in (0, 30, 60, 120):
        time.sleep(wait)
        try:
            j, s = parse_page(img)
            js.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
            return {"page": name, "status": "ok", "sec": round(s, 1), "regions": len(j["regions"]), "usage": j.get("usage")}
        except requests.HTTPError as x:
            if x.response.status_code != 429:
                return {"page": name, "status": f"http {x.response.status_code}"}
    return {"page": name, "status": "429 exhausted"}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    ids = pl.read_parquet(C.PILOT_DIR / "items.parquet")["id"].to_list()
    d = pl.read_parquet(C.ROOT / "data/processed/items_em.parquet").filter(pl.col("id").is_in(ids))
    prob = sorted(set(d.select("inst", "workbookId", "page").iter_rows()))
    sol = sorted(set(d.filter(pl.col("solPage").is_not_null()).select("inst", "workbookId", "solPage").iter_rows()))
    rng = random.Random(0)
    jobs = [("problems", *x) for x in rng.sample(prob, 20)] + [("solutions", i, w, int(p)) for i, w, p in rng.sample(sol, 20)]
    t = time.time()
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(one, jobs))
    (C.RES_DIR / "vlm_sample.json").write_text(json.dumps({"wall_s": round(time.time() - t), "results": res}, indent=1), encoding="utf-8")
    ok = [r for r in res if r["status"] == "ok"]
    print("ok", len(ok), "of", len(res), "wall_s", round(time.time() - t), "mean sec", round(sum(r["sec"] for r in ok) / max(len(ok), 1), 1), "other", [r["status"] for r in res if r["status"] != "ok"][:8])


if __name__ == "__main__":
    main()
