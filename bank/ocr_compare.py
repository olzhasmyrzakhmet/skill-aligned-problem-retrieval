"""POST HOC, EXPLORATORY: external VLM text vs PaddleOCR-VL text, blind-judged against the problem crop.

python -m bank.ocr_compare          sample, submit the batch (resumable), report -> results/pilot/ocr_compare.json

Not pre-registered and not part of any gate; the numbers describe ~150 hash-chosen items on pages the VLM had finished when run.
VLM text = regions (data/bank/vlm/*.json, bbox 0-1000 of the page image) whose area lies >= 50% inside the item's pixel bbox,
header/footer dropped, read in y-then-x order. Item bboxes are pixels of the page image; the real image size is read from the file.
Judge: claude-sonnet-5-5 via Message Batches, sees the crop and the two texts as X and Y in random (per-id hash) order.
The batch helper `run_batch` is shared with bank.acceptance_set (same pattern as pilot.judge_fig).
"""
import base64
import glob
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import polars as pl
from PIL import Image

from bank.fetch import BANK, page_path
from pilot import config as C
from pilot.judge_api import load_key

OUT_DIR = BANK / "ocr_compare"
SPEND = OUT_DIR / "spend.jsonl"
RESULT = C.RES_DIR / "ocr_compare.json"
MODEL = "claude-sonnet-5-5"
PRICE = (1.0, 5.0)  # batch $/1M input, output
N_TOTAL, PER_SEM = 150, 25
MIN_OVERLAP = 0.5
DROP_CATS = {"header", "footer"}
BUDGET_USD = 1.2  # this task's share of the $3 total
SEED = "ocr_compare_v1"

PROMPT = """You are comparing two OCR transcriptions of the same Korean middle-school math problem. The image is the ground truth.
Text X and text Y were produced by two different systems; you do not know which is which.

Judge only the CONTENT against the image (words, numbers, symbols, formulas, answer choices). Ignore formatting: LaTeX delimiters ($, \\( \\)), line breaks, spacing, \\frac vs a/b notation, circled digits vs (1). Figures, graphs and tables are drawings: a transcription is not expected to reproduce them, but it must not invent content, and text visible inside them or missing problem text counts.

For each text give:
- faithfulness 0-3: 3 = every word, number and formula matches the image; 2 = minor slips that do not change the problem; 1 = errors that could change the answer or missing pieces; 0 = mostly wrong, empty or a different problem.
- math_ok: 1 if every formula and number in the text matches the image, 0 if any is wrong or missing, NA if the problem has no maths or numbers.
Then pick the better text for a student-facing search index: X, Y or TIE (TIE only if they are equally faithful).

Return exactly one line and nothing else:
RESULT<TAB>X_faith<TAB>Y_faith<TAB>X_math_ok<TAB>Y_math_ok<TAB>winner<TAB>reason in English, max 15 words, no tabs

TEXT X:
{x}

TEXT Y:
{y}
"""
LINE = re.compile(r"^RESULT\t([0-3])\t([0-3])\t(0|1|NA)\t(0|1|NA)\t(X|Y|TIE)\t(.*)$")


# ---------- pure functions ----------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def bbox_px(bbox: list[float], size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Region bbox normalized 0-1000 -> pixels of an image of the given (width, height)."""
    w, h = size
    return (bbox[0] * w / 1000, bbox[1] * h / 1000, bbox[2] * w / 1000, bbox[3] * h / 1000)


def inside_frac(region: tuple[float, float, float, float], box: tuple[float, float, float, float]) -> float:
    """Share of the region's area that lies inside box."""
    iw = min(region[2], box[2]) - max(region[0], box[0])
    ih = min(region[3], box[3]) - max(region[1], box[1])
    area = (region[2] - region[0]) * (region[3] - region[1])
    return 0.0 if iw <= 0 or ih <= 0 or area <= 0 else iw * ih / area


def vlm_text(regions: list[dict], box: tuple[int, int, int, int], size: tuple[int, int]) -> str | None:
    """Text of the regions mostly inside the item's pixel box; None when nothing with text maps to it."""
    hit = []
    for r in regions:
        if r.get("category") in DROP_CATS or not (r.get("text") or "").strip():
            continue
        px = bbox_px(r["bbox"], size)
        if inside_frac(px, box) >= MIN_OVERLAP:
            hit.append((round(px[1] / 8), px[0], r["text"].strip()))  # y in 8px bands so one line reads left to right
    hit.sort(key=lambda t: (t[0], t[1]))
    return "\n".join(t[2] for t in hit) or None


def h(i: str, tag: str = SEED) -> str:
    return hashlib.md5(f"{i}||{tag}".encode()).hexdigest()


def pick_sample(rows: list[dict], n_total: int = N_TOTAL, per_sem: int = PER_SEM) -> list[dict]:
    """Up to per_sem items per semester in hash order, then topped up to n_total from the rest in hash order."""
    rows = sorted(rows, key=lambda r: h(r["id"]))
    taken: list[dict] = []
    count: dict[str, int] = {}
    for r in rows:
        if count.get(r["sem"], 0) < per_sem:
            count[r["sem"]] = count.get(r["sem"], 0) + 1
            taken.append(r)
    ids = {r["id"] for r in taken}
    taken += [r for r in rows if r["id"] not in ids][: max(0, n_total - len(taken))]
    return sorted(taken[:n_total], key=lambda r: h(r["id"]))


def x_is_vlm(i: str) -> bool:
    return int(h(i, SEED + "_order")[:2], 16) % 2 == 0


def parse_verdict(text: str) -> dict | None:
    for ln in text.splitlines():
        m = LINE.match(ln.strip())
        if m:
            return {"faith": [int(m[1]), int(m[2])], "math_ok": [m[3], m[4]], "winner": m[5], "reason": m[6]}
    return None


def outcome(verdict: dict, vlm_is_x: bool) -> dict:
    """Map X/Y back to systems: vlm/paddle faithfulness and VLM win/tie/loss."""
    fx, fy = verdict["faith"]
    mx, my = verdict["math_ok"]
    w = verdict["winner"]
    res = "tie" if w == "TIE" else ("win" if (w == "X") == vlm_is_x else "loss")
    return {"result": res, "vlm_faith": fx if vlm_is_x else fy, "paddle_faith": fy if vlm_is_x else fx,
            "vlm_math_ok": mx if vlm_is_x else my, "paddle_math_ok": my if vlm_is_x else mx}


def tally(results: list[str]) -> dict:
    n = len(results)
    out = {"n": n}
    for k in ("win", "tie", "loss"):
        c = results.count(k)
        lo, hi = wilson(c, n)
        out[k] = c
        out[f"{k}_rate"] = round(c / n, 3) if n else None
        out[f"{k}_ci95"] = [round(lo, 3), round(hi, 3)]
    d = out["win"] + out["loss"]
    lo, hi = wilson(out["win"], d)
    out["win_of_decisive"] = {"n": d, "rate": round(out["win"] / d, 3) if d else None, "ci95": [round(lo, 3), round(hi, 3)]}
    return out


# ---------- batch helper (shared) ----------
def image_block(path: Path) -> dict:
    mt = "image/webp" if path.suffix == ".webp" else "image/png"
    return {"type": "image", "source": {"type": "base64", "media_type": mt, "data": base64.standard_b64encode(path.read_bytes()).decode()}}


def spent() -> float:
    if not SPEND.exists():
        return 0.0
    return sum(json.loads(ln)["usd"] for ln in SPEND.read_text(encoding="utf-8").splitlines() if ln.strip())


def run_batch(requests: list[dict], prices: dict[str, tuple[float, float]], raw: Path, cap_usd: float, valid=None) -> dict[str, str]:
    """Submit requests (custom_id, params) not yet in `raw` (jsonl custom_id -> text), wait, store, return all texts.
    prices maps model -> batch $/1M (in, out). Spend is logged in SPEND; refuses to start when it would pass cap_usd."""
    import anthropic
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    have = {}
    if raw.exists():
        for ln in raw.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                have[d["id"]] = d["text"]
    todo = [r for r in requests if r["custom_id"] not in have or (valid and not valid(have[r["custom_id"]]))]  # unparsable answers are retried
    if todo:
        load_key()
        client = anthropic.Anthropic()
        est = 0.0
        for r in todo[:3]:  # price a few with the free token counter, extrapolate
            p = r["params"]
            est += client.messages.count_tokens(model=p["model"], messages=p["messages"]).input_tokens * prices[p["model"]][0] / 1e6
        est_in = est / min(3, len(todo)) * len(todo)
        print(f"{len(todo)} requests, input ~${est_in:.3f}, spent so far ${spent():.3f}, cap ${cap_usd}", flush=True)
        if spent() + est_in > cap_usd:
            raise SystemExit("budget cap would be exceeded by the input alone")
        b = client.messages.batches.create(requests=todo)
        print("batch", b.id, flush=True)
        while client.messages.batches.retrieve(b.id).processing_status != "ended":
            time.sleep(30)
        with raw.open("a", encoding="utf-8") as f, SPEND.open("a", encoding="utf-8") as s:
            for r in client.messages.batches.results(b.id):
                if r.result.type != "succeeded":
                    print("failed", r.custom_id, r.result.type)
                    continue
                m = r.result.message
                i, o = prices[m.model] if m.model in prices else prices[next(iter(prices))]
                usd = (m.usage.input_tokens * i + m.usage.output_tokens * o) / 1e6
                text = "".join(x.text for x in m.content if x.type == "text")
                have[r.custom_id] = text
                f.write(json.dumps({"id": r.custom_id, "text": text, "stop": m.stop_reason}, ensure_ascii=False) + "\n")
                s.write(json.dumps({"id": r.custom_id, "model": m.model, "in": m.usage.input_tokens, "out": m.usage.output_tokens, "usd": round(usd, 5)}) + "\n")
        print(f"total spent ${spent():.3f}", flush=True)
    return have


# ---------- pipeline ----------
def vlm_progress() -> dict:
    fs = [Path(p) for p in glob.glob(str(BANK / "vlm" / "*.json"))]
    total = pl.read_parquet(BANK / "pages.parquet").height
    mt = sorted(p.stat().st_mtime for p in fs)
    now = time.time()
    out = {"pages_done": len(fs), "pages_total": total, "share": round(len(fs) / total, 3), "seconds_since_last_file": round(now - mt[-1])}
    for label, win in (("last_15min", 900), ("last_hour", 3600)):
        n = sum(1 for t in mt if t >= now - win)
        out[f"pages_per_min_{label}"] = round(n / (win / 60), 2)
    out["pages_per_min_overall"] = round((len(mt) - 1) / ((mt[-1] - mt[0]) / 60), 2)
    rate = out["pages_per_min_last_hour"] or out["pages_per_min_overall"]
    out["eta_hours_at_last_hour_rate"] = round((total - len(fs)) / rate / 60, 1) if rate else None
    out["first_file"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(mt[0]))
    out["last_file"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(mt[-1]))
    return out


def load_complete_pages() -> dict[str, dict]:
    pages = {}
    for p in glob.glob(str(BANK / "vlm" / "*.json")):
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue  # still being written
        if isinstance(d.get("regions"), list):
            pages[Path(p).stem] = d
    return pages


def build_rows(pages: dict[str, dict]) -> tuple[list[dict], dict]:
    items = pl.read_parquet(BANK / "items.parquet").with_columns(key=pl.col("workbookId") + "_" + pl.col("page").cast(pl.Utf8).str.zfill(4))
    items = items.filter(pl.col("key").is_in(list(pages)))
    ocr = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    fig = dict(pl.read_parquet(BANK / "figures.parquet").select("id", "has_figure").iter_rows())
    sizes: dict[str, tuple[int, int]] = {}
    rows, skipped = [], {"no_paddle_text": 0, "no_crop": 0, "box_outside_image": 0}
    for r in items.iter_rows(named=True):
        if not (ocr.get(r["id"]) or "").strip():
            skipped["no_paddle_text"] += 1
            continue
        if not (BANK / "crops" / f"{r['id']}.webp").exists():
            skipped["no_crop"] += 1
            continue
        if r["key"] not in sizes:
            with Image.open(page_path(r["workbookId"], r["page"])) as im:
                sizes[r["key"]] = im.size
        size = sizes[r["key"]]
        box = (r["x1"], r["y1"], r["x2"], r["y2"])
        if box[2] > size[0] + 2 or box[3] > size[1] + 2:
            skipped["box_outside_image"] += 1
            continue
        rows.append({"id": r["id"], "sem": r["majorUnit"], "figure": bool(fig.get(r["id"])), "paddle": ocr[r["id"]],
                     "vlm": vlm_text(pages[r["key"]]["regions"], box, size), "page_size": list(size)})
    return rows, skipped


def request(row: dict) -> dict:
    vx = x_is_vlm(row["id"])
    x, y = (row["vlm"], row["paddle"]) if vx else (row["paddle"], row["vlm"])
    content = [{"type": "text", "text": "Problem image:"}, image_block(BANK / "crops" / f"{row['id']}.webp"),
               {"type": "text", "text": PROMPT.format(x=x, y=y)}]
    return {"custom_id": row["id"], "params": {"model": MODEL, "max_tokens": 4000, "output_config": {"effort": "low"},
                                               "messages": [{"role": "user", "content": content}]}}


def by(rows: list[dict], key) -> dict:
    groups: dict[str, list[str]] = {}
    for r in rows:
        groups.setdefault(str(key(r)), []).append(r["result"])
    return {k: tally(v) for k, v in sorted(groups.items())}


def main() -> None:
    progress = vlm_progress()
    pages = load_complete_pages()
    rows, skipped = build_rows(pages)
    mapped_all = [r for r in rows if r["vlm"]]
    sample = pick_sample(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    judged_in = [r for r in sample if r["vlm"]]
    raw = run_batch([request(r) for r in judged_in], {MODEL: PRICE}, OUT_DIR / "raw.jsonl", BUDGET_USD, valid=lambda t: parse_verdict(t) is not None)
    done, bad = [], []
    for r in judged_in:
        v = parse_verdict(raw.get(r["id"], ""))
        if v is None:
            bad.append(r["id"])
            continue
        done.append({**r, **outcome(v, x_is_vlm(r["id"])), "reason": v["reason"]})
    ex = {k: [{"id": d["id"], "sem": d["sem"], "figure": d["figure"], "vlm": d["vlm"][:300], "paddle": d["paddle"][:300],
               "vlm_faith": d["vlm_faith"], "paddle_faith": d["paddle_faith"], "reason": d["reason"]}
              for d in done if d["result"] == k][:3] for k in ("win", "tie", "loss")}
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731
    mathcount = lambda k: {v: sum(1 for d in done if d[k] == v) for v in ("1", "0", "NA")}  # noqa: E731
    out = {
        "status": "POST HOC, EXPLORATORY: not pre-registered, ~150 hash-chosen items from pages finished at run time, not a gate",
        "judge": MODEL, "vlm_progress": progress,
        "eligible_items_on_finished_pages": len(rows), "skipped_before_sampling": skipped,
        "vlm_unmapped_share_all_eligible": round(1 - len(mapped_all) / len(rows), 3),
        "sample": {"size": len(sample), "unmapped": len(sample) - len(judged_in),
                   "unmapped_share": round(1 - len(judged_in) / len(sample), 3), "judged": len(done), "judge_unparsed": bad,
                   "per_semester": {s: sum(1 for r in sample if r["sem"] == s) for s in sorted({r["sem"] for r in sample})}},
        "overall": tally([d["result"] for d in done]),
        "by_figure": by(done, lambda d: "figure" if d["figure"] else "no_figure"),
        "by_semester": by(done, lambda d: d["sem"]),
        "mean_faithfulness": {"vlm": mean([d["vlm_faith"] for d in done]), "paddle": mean([d["paddle_faith"] for d in done])},
        "math_ok_counts": {"vlm": mathcount("vlm_math_ok"), "paddle": mathcount("paddle_math_ok")},
        "unmapped_by_figure_in_sample": {k: sum(1 for r in sample if not r["vlm"] and r["figure"] == (k == "figure")) for k in ("figure", "no_figure")},
        "examples": ex, "spent_usd": round(spent(), 3),
        "caveats": ["win = VLM judged better, loss = PaddleOCR-VL judged better", "single LLM judge, one pass, no human check",
                    "VLM region-to-bbox mapping (>=50% of region area inside item box) is a heuristic; unmapped items are excluded from win/tie/loss",
                    "crops of items with overlapping boxes may show neighbouring problems"],
    }
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("sample", "overall", "by_figure", "by_semester", "mean_faithfulness", "math_ok_counts", "vlm_unmapped_share_all_eligible", "spent_usd")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
