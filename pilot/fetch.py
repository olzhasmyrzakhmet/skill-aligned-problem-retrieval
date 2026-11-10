"""P1: polite, resumable download of exactly the pilot pages listed in data/pilot/pages.parquet. Never lists a bucket."""
import argparse
import json
import time
import urllib.error
import urllib.request
from collections import Counter

import polars as pl

from pilot import config as C


def fetch_one(url: str, dest, retries: int = 3) -> tuple[int, int]:
    """Download url to dest (via .part). Returns (status, bytes). 404 is final (no retry)."""
    req = urllib.request.Request(url, headers={"User-Agent": C.USER_AGENT})
    status, size = 0, 0
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
                status, size = r.status, len(data)
            if size > 0:
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_suffix(".part")
                part.write_bytes(data)
                part.replace(dest)
                return status, size
            status = 0
        except urllib.error.HTTPError as e:
            status = e.code
            if e.code in (403, 404):
                return status, 0
        except Exception:
            status = -1
        if attempt < retries:
            time.sleep(2 * 2 ** attempt)  # 2, 4, 8 s
    return status, 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    pages = pl.read_parquet(C.PAGES_OUT).to_dicts()
    if a.limit:
        pages = pages[: a.limit]
    t0, last = time.time(), 0.0
    stats: Counter = Counter()
    failed: list[dict] = []
    total_bytes = 0
    C.FETCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with C.FETCH_LOG.open("a", encoding="utf-8") as log:
        for i, p in enumerate(pages, 1):
            dest = C.ROOT / p["local_path"]
            if dest.exists() and dest.stat().st_size > 0:
                stats["cached"] += 1
                total_bytes += dest.stat().st_size
                continue
            wait = 1.0 / C.MAX_RPS - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            status, size = fetch_one(p["url"], dest)
            log.write(json.dumps({"url": p["url"], "status": status, "bytes": size}) + "\n")
            log.flush()
            if size > 0:
                stats["ok"] += 1
                total_bytes += size
            else:
                stats["404" if status == 404 else "failed"] += 1
                failed.append({"url": p["url"], "status": status, "wb": p["wb"], "kind": p["kind"]})
            if i % 100 == 0:
                print(f"{i}/{len(pages)} {dict(stats)} {time.time() - t0:.0f}s", flush=True)
    present = stats["ok"] + stats["cached"]
    out = {"requested": len(pages), "ok": stats["ok"], "cached": stats["cached"], "not_found_404": stats["404"],
           "failed_other": stats["failed"], "fetched_share": present / max(len(pages), 1),
           "total_mb": round(total_bytes / 1e6, 1), "wall_s": round(time.time() - t0, 1), "failures": failed}
    if not a.limit:
        C.RES_DIR.mkdir(parents=True, exist_ok=True)
        C.FETCH_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "failures"})


if __name__ == "__main__":
    main()
