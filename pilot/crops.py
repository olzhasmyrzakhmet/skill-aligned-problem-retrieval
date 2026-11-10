"""P1: crop problem boxes from cached pages, QC them, and freeze gold-candidate query ids."""
import hashlib
import json
import math

import numpy as np
import polars as pl
from PIL import Image

from pilot import config as C


def in_bounds(box: tuple[int, int, int, int], size: tuple[int, int]) -> bool:
    x1, y1, x2, y2 = box
    w, h = size
    return x2 <= w + 2 and y2 <= h + 2 and x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1


def make_crop(img: Image.Image, box: tuple[int, int, int, int]) -> tuple[Image.Image, dict]:
    """Clamp box to the page, cap pixels at PIXEL_CAP (bicubic), compute QC flags."""
    w, h = img.size
    x1, y1, x2, y2 = box
    ib = in_bounds(box, (w, h))
    cx1, cy1, cx2, cy2 = max(0, min(x1, w)), max(0, min(y1, h)), max(0, min(x2, w)), max(0, min(y2, h))
    area = max(0, cx2 - cx1) * max(0, cy2 - cy1)
    if area == 0:
        return Image.new("L", (1, 1)), {"in_bounds": False, "area": 0, "aspect": 0.0, "gray_std": 0.0,
                                         "qc_flag": True, "w": w, "h": h}
    crop = img.convert("RGB").crop((cx1, cy1, cx2, cy2))
    aspect = (cx2 - cx1) / (cy2 - cy1)
    std = float(np.asarray(crop.convert("L"), dtype=np.float32).std())
    if area > C.PIXEL_CAP:
        s = math.sqrt(C.PIXEL_CAP / area)
        crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BICUBIC)
    flag = area < C.QC_MIN_AREA or aspect > C.QC_MAX_ASPECT or aspect < 1 / C.QC_MAX_ASPECT or std < C.QC_MIN_STD
    return crop, {"in_bounds": ib, "area": area, "aspect": aspect, "gray_std": std, "qc_flag": bool(flag),
                  "w": w, "h": h}


def run() -> pl.DataFrame:
    items = pl.read_parquet(C.ITEMS_OUT)
    C.CROP_DIR.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Image.Image | None] = {}
    rows = []
    for r in items.iter_rows(named=True):
        path = C.IMG_DIR / r["inst"] / r["workbookId"] / "problems" / f"{r['page']:04d}.webp"
        key = str(path)
        if key not in cache:
            cache.clear()  # items are not sorted by page; keep it simple, one page in memory
            cache[key] = Image.open(path) if path.exists() and path.stat().st_size > 0 else None
            if cache[key] is not None:
                cache[key].load()
        img = cache[key]
        base = {"id": r["id"], "workbookId": r["workbookId"], "role": r["role"]}
        if img is None or r["x1"] is None:
            rows.append({**base, "in_bounds": False, "area": 0, "aspect": 0.0, "gray_std": 0.0, "qc_flag": True,
                         "w": 0, "h": 0, "page_missing": img is None})
            continue
        crop, qc = make_crop(img, (r["x1"], r["y1"], r["x2"], r["y2"]))
        if qc["area"] > 0:
            crop.save(C.CROP_DIR / f"{r['id']}.webp", "WEBP", quality=90)
        rows.append({**base, **qc, "page_missing": False})
    return pl.DataFrame(rows)


def _prio(i: str) -> str:
    return hashlib.md5(f"{i}||{C.SEED_TAG}".encode()).hexdigest()


def freeze_gold_candidates(items: pl.DataFrame, qc: pl.DataFrame) -> dict:
    """47 in-unit held-out candidates: 1.3x the 22/13/1 allocation, hash order, <=1 per segment, crop QC pass."""
    ok = qc.filter(pl.col("in_bounds") & ~pl.col("qc_flag")).select("id")
    pool = (items.filter((pl.col("role") == "heldout") & ~pl.col("cross_copy")).join(ok, on="id")
            .with_columns(p=pl.Series([_prio(i) for i in items.filter((pl.col("role") == "heldout") & ~pl.col("cross_copy"))
                                       .join(ok, on="id")["id"]])).sort("p"))
    chosen: list[str] = []
    per_wb: dict[str, list[str]] = {}
    used_seg: set[int] = set()
    quotas = {k: math.ceil(v * 1.3) if v > 1 else v for k, v in C.GOLD_ALLOC.items()}  # 29/17/1 = 47
    for r in pool.iter_rows(named=True):
        pref = next((k for k in quotas if r["workbookId"].startswith(k)), None)
        if pref is None or r["segment"] in used_seg or len(per_wb.setdefault(pref, [])) >= quotas[pref]:
            continue
        per_wb[pref].append(r["id"])
        used_seg.add(r["segment"])
        chosen.append(r["id"])
    probes = items.filter(pl.col("role") == "probe")["id"].to_list()
    return {"seed": C.SEED_TAG, "quotas": quotas, "n_in_unit": len(chosen), "in_unit": chosen,
            "primary_36": [i for k in C.GOLD_ALLOC for i in per_wb[k][: C.GOLD_ALLOC[k]]],
            "probes": probes}


def main() -> None:
    qc = run()
    qc.write_parquet(C.CROP_QC)
    items = pl.read_parquet(C.ITEMS_OUT)
    g = freeze_gold_candidates(items, qc)
    C.GOLD_CANDS.parent.mkdir(parents=True, exist_ok=True)
    C.GOLD_CANDS.write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    print(qc.group_by("role").agg(n=pl.len(), inb=pl.col("in_bounds").mean(), flagged=pl.col("qc_flag").sum()))
    print("gold candidates:", g["n_in_unit"], "primary36:", len(g["primary_36"]), "probes:", len(g["probes"]))


if __name__ == "__main__":
    main()
