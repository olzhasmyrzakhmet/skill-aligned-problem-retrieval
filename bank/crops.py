"""Crop bank items with the pilot recipe (pilot.crops.make_crop) -> data/bank/crops/{id}.webp, QC -> data/bank/crop_qc.parquet.

python -m bank.crops
"""
import polars as pl
from PIL import Image

from bank.fetch import BANK, page_path
from pilot.crops import make_crop

CROPS = BANK / "crops"
OVERLAP_FRAC = 0.20  # intersection / smaller box area


def overlapping_ids(boxes: list[tuple[str, int, int, int, int]], frac: float = OVERLAP_FRAC) -> set[str]:
    """ids whose box overlaps another box on the same page by > frac of the smaller box's area."""
    out: set[str] = set()
    for a in range(len(boxes)):
        ia, ax1, ay1, ax2, ay2 = boxes[a]
        for b in range(a + 1, len(boxes)):
            ib, bx1, by1, bx2, by2 = boxes[b]
            iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
            if iw <= 0 or ih <= 0:
                continue
            small = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
            if small > 0 and iw * ih / small > frac:
                out.update((ia, ib))
    return out


def main() -> None:
    items = pl.read_parquet(BANK / "items.parquet")
    CROPS.mkdir(parents=True, exist_ok=True)
    rows = []
    for (wb, page), g in items.group_by(["workbookId", "page"], maintain_order=True):
        p = page_path(wb, page)
        img = None
        if p.exists() and p.stat().st_size > 0:
            try:
                img = Image.open(p)
                img.load()
            except Exception:
                img = None
        for r in g.iter_rows(named=True):
            base = {"id": r["id"]}
            if img is None or r["x1"] is None:
                rows.append({**base, "in_bounds": False, "area": 0, "aspect": 0.0, "gray_std": 0.0, "qc_flag": True,
                             "w": 0, "h": 0, "page_missing": img is None})
                continue
            crop, qc = make_crop(img, (r["x1"], r["y1"], r["x2"], r["y2"]))
            if qc["area"] > 0:
                tmp = CROPS / f"{r['id']}.tmp.webp"
                crop.save(tmp, "WEBP", quality=90)
                tmp.replace(CROPS / f"{r['id']}.webp")
            rows.append({**base, **qc, "page_missing": False})
    qc = pl.DataFrame(rows)
    ov: set[str] = set()
    for _, g in items.group_by(["workbookId", "page"]):
        ov |= overlapping_ids([(r["id"], r["x1"], r["y1"], r["x2"], r["y2"]) for r in g.iter_rows(named=True)])
    qc = qc.with_columns(overlap=pl.col("id").is_in(list(ov)))
    qc.write_parquet(BANK / "crop_qc.parquet")
    n_crops = sum(1 for _ in CROPS.glob("*.webp"))
    print(f"items {items.height} crops_written {n_crops} page_missing {qc['page_missing'].sum()} "
          f"not_in_bounds {(~qc['in_bounds']).sum()} area0 {(qc['area'] == 0).sum()} qc_flag {qc['qc_flag'].sum()} "
          f"overlapping_items {len(ov)}")


if __name__ == "__main__":
    main()
