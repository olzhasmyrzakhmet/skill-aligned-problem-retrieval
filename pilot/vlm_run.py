"""Parse bank pages with the external VLM, resumable: one JSON per page under data/bank/vlm/.

python -m pilot.vlm_run --limit 16 --workers 8    throughput test
python -m pilot.vlm_run --workers N               all open pages
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests

from pilot import config as C
from pilot.vlm import parse_page

BANK = C.ROOT / "data" / "bank"
IMG = BANK / "pages"
OUT = BANK / "vlm"
URL = "https://partner-image-store.example/i/{i}/w/{w}/problems/{p:04d}.webp"


def name(w: str, p: int) -> str:
    return f"{w}_{p:04d}"


def fetch(inst: str, wb: str, page: int) -> Path:
    img = IMG / f"{name(wb, page)}.webp"
    if not img.exists():
        tmp = img.with_suffix(f".{wb[:6]}.part")
        tmp.write_bytes(urllib.request.urlopen(URL.format(i=inst, w=wb, p=page), timeout=60).read())
        tmp.replace(img)
    return img


def one(job: tuple[str, str, int]) -> dict:
    inst, wb, page = job
    js = OUT / f"{name(wb, page)}.json"
    if js.exists():
        return {"status": "cached"}
    try:
        img = fetch(inst, wb, page)
    except Exception as x:
        return {"status": f"image {type(x).__name__}", "page": name(wb, page)}
    for wait in (0, 20, 60, 120):
        time.sleep(wait)
        try:
            j, s = parse_page(img)
            tmp = js.with_suffix(".tmp")
            tmp.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
            tmp.replace(js)
            return {"status": "ok", "sec": s}
        except requests.HTTPError as x:
            if x.response.status_code != 429 and x.response.status_code < 500:
                return {"status": f"http {x.response.status_code}", "page": name(wb, page)}
        except requests.RequestException:
            pass
    return {"status": "retries exhausted", "page": name(wb, page)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    IMG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = pl.read_parquet(BANK / "pages.parquet").rows()
    todo = [j for j in jobs if not (OUT / f"{name(j[1], j[2])}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    t = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, todo))
    ok = [r for r in res if r["status"] == "ok"]
    wall = time.time() - t
    bad = [r for r in res if r["status"] not in ("ok", "cached")]
    print(f"pages {len(todo)} ok {len(ok)} wall_s {wall:.0f} sec_per_page {wall / max(len(ok), 1):.1f} latency {sum(r['sec'] for r in ok) / max(len(ok), 1):.1f} bad {bad[:6]} n_bad {len(bad)}")


if __name__ == "__main__":
    main()
