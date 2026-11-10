"""Fetch MVP-bank page images to data/bank/pages/{workbookId}_{page:04d}.webp (resumable, <=3 req/s, atomic).

python -m bank.fetch
"""
import os
import time
import urllib.request
from pathlib import Path

import polars as pl

from pilot import config as C

BANK = C.ROOT / "data" / "bank"
IMG = BANK / "pages"
URL = "https://partner-image-store.example/i/{i}/w/{w}/problems/{p:04d}.webp"
MAX_RPS = 3.0


def page_path(wb: str, page: int) -> Path:
    return IMG / f"{wb}_{page:04d}.webp"


def fetch_one(inst: str, wb: str, page: int) -> None:
    dst = page_path(wb, page)
    req = urllib.request.Request(URL.format(i=inst, w=wb, p=page), headers={"User-Agent": C.USER_AGENT})
    data = urllib.request.urlopen(req, timeout=60).read()
    if not data:
        raise ValueError("empty body")
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.fetch.part")
    tmp.write_bytes(data)
    tmp.replace(dst)


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    pages = pl.read_parquet(BANK / "pages.parquet").rows()  # (inst, workbookId, page)
    todo = [r for r in pages if not (page_path(r[1], r[2]).exists() and page_path(r[1], r[2]).stat().st_size > 0)]
    print(f"pages {len(pages)} missing {len(todo)}", flush=True)
    ok, bad, last = 0, [], 0.0
    for k, (inst, wb, page) in enumerate(todo):
        if page_path(wb, page).exists():  # fetched meanwhile by another process
            continue
        for attempt in range(3):
            wait = 1 / MAX_RPS - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            try:
                fetch_one(inst, wb, page)
                ok += 1
                break
            except Exception as x:
                if attempt == 2:
                    bad.append((wb, page, repr(x)[:80]))
                else:
                    time.sleep(2 ** attempt)
        if k % 200 == 0:
            print(k, len(todo), "ok", ok, "bad", len(bad), flush=True)
    print(f"done fetched {ok} failed {len(bad)} {bad[:10]}", flush=True)


if __name__ == "__main__":
    main()
