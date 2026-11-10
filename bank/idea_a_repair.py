"""Repair problem inputs for Idea A. OCR cannot fix these: it reads only what is inside the box.

Defects found by the user on the check set: a box that cuts through the problem, and an item whose instruction is printed elsewhere on the page.
The old crops and data/bank/ocr_prob.parquet are never changed; every output is new.

python -m bank.idea_a_repair flag           data/bank/idea_a/repair_flags.parquet (no network)
python -m bank.idea_a_repair crops          data/bank/crops_a/{id}.webp, boxes that cut ink are widened inside the item's extended box (no network)
python -m bank.idea_a_repair probe N        N pages directly, projects the cost
python -m bank.idea_a_repair run --yes      one vision request per flagged page through the Batches API, resumable, stops at CAP_USD
python -m bank.idea_a_repair merge          data/bank/idea_a/text_a.parquet: id, text, stem, status, changed
"""
import base64
import io
import json
import re
import sys
import time

import numpy as np
import polars as pl
from PIL import Image, ImageDraw, ImageFont

from bank import idea_a as I
from bank.fetch import BANK, page_path

OUT = I.OUT
FLAGS = OUT / "repair_flags.parquet"
RAW = OUT / "repair_raw.jsonl"
STATE = OUT / "repair_state.json"
TEXT_A = OUT / "text_a.parquet"
CROPS_A = BANK / "crops_a"
MODEL = I.MODELS["sonnet"]
BATCH_PRICE = (1.0, 5.0)  # half of the list price in idea_a.PRICE
CAP_USD = 6.0
DARK = 110
PAD = 3
CUT_MIN = 3  # dark columns or rows crossing the edge
GAP = 14  # a blank strip this high ends a box widened downward or upward
GAP_X = 70  # answer options sit far apart, so sideways only a wide blank strip or a ruled line ends the box
RULE = 0.8  # a column this dark over the box height is a ruled line
MAX_GROW_X = 260
MAX_GROW_Y = 160
SHORT = 60
MAX_SIDE = 1568
MAX_BATCH_BYTES = 80_000_000
ASK = re.compile(r"구하|값은|값을|것은|것을|고르|시오|하여라|하라|\?|쓰시오|나타내|계산|간단히|풀어|인수분해|전개|몇|얼마|옳|알맞|채우|완성|그리|찾")
STATUSES = ("complete", "stem", "cut", "missing")

PROMPT = """This is one page of a Korean school maths workbook. Red rectangles with a label such as [3] mark problems. A rectangle may be faulty: it may cut through its problem, or the problem may rely on an instruction printed elsewhere on the page, for example a line above a group of items that says what to do with all of them.

For each label return one line with four fields separated by a TAB:
label<TAB>STATUS<TAB>STEM<TAB>BODY

STATUS:
complete = the rectangle alone shows what is asked and all its data. STEM and BODY are -.
stem = the rectangle's content is whole, but what to do is stated in a shared instruction visible on this page. STEM is that instruction, copied exactly. BODY is -.
cut = the rectangle cuts off part of this problem's text, formula, answer options or figure. BODY is the whole problem in Korean exactly as printed, including the part outside the rectangle. If a figure lies outside the rectangle, end BODY with [그림: one line with its labels and values]. STEM is the shared instruction if there is one, otherwise -.
missing = what is asked is not on this page, or the rectangle is not a problem at all (a reference chart, an answer, a worked example). STEM and BODY are -.

Rules: formulas in LaTeX or plain text, keep every number. Never solve anything and never copy from a worked example's solution. A problem's own sub-question labels stay as printed. Keep each field on one line, use " / " for a line break. Output only these lines: no reasoning, no remarks.

Labels on this page: {labels}"""


def crossings(g: np.ndarray, box: tuple[int, int, int, int]) -> dict[str, int]:
    """For each side, how many rows or columns have ink both just inside and just outside the edge, that is, ink the edge cuts through."""
    h, w = g.shape
    x1, y1, x2, y2 = box
    dark = g < DARK
    out = {"right": 0, "left": 0, "bottom": 0, "top": 0}
    if y2 <= y1 or x2 <= x1:
        return out
    if x2 + PAD < w and x2 - PAD >= 0:
        out["right"] = int((dark[y1:y2, x2 - PAD:x2].any(1) & dark[y1:y2, x2:x2 + PAD].any(1)).sum())
    if x1 - PAD >= 0:
        out["left"] = int((dark[y1:y2, x1:x1 + PAD].any(1) & dark[y1:y2, x1 - PAD:x1].any(1)).sum())
    if y2 + PAD < h and y2 - PAD >= 0:
        out["bottom"] = int((dark[y2 - PAD:y2, x1:x2].any(0) & dark[y2:y2 + PAD, x1:x2].any(0)).sum())
    if y1 - PAD >= 0:
        out["top"] = int((dark[y1:y1 + PAD, x1:x2].any(0) & dark[y1 - PAD:y1, x1:x2].any(0)).sum())
    return out


def widen(g: np.ndarray, box: tuple[int, int, int, int], limit: tuple[int, int, int, int], others: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    """Move each cut edge outward until a blank strip of GAP pixels, the extended box, or another item's box. A page's ruled line stops nothing by itself,
    so growth is capped below."""
    h, w = g.shape
    dark = g < DARK
    x1, y1, x2, y2 = box
    # the extended box from the data is too narrow on some pages, so it limits only the vertical edges
    lx1, ly1, lx2, ly2 = 0, max(0, min(limit[1], y1)), w, min(h, max(limit[3], y2))
    c = crossings(g, box)

    def stop_x(start: int, step: int, end: int) -> int:
        x, blank, last = start, 0, start
        while (x < end if step > 0 else x > end) and blank < GAP_X:
            if any(ay1 < y2 and y1 < ay2 and ax1 <= x < ax2 for ax1, ay1, ax2, ay2 in others) or dark[y1:y2, x].mean() >= RULE:
                break
            if dark[y1:y2, x].any():
                last, blank = x, 0
            else:
                blank += 1
            x += step
        return last

    def stop_y(start: int, step: int, end: int, xa: int, xb: int) -> int:
        y, blank, last = start, 0, start
        while (y < end if step > 0 else y > end) and blank < GAP:
            if any(ax1 < xb and xa < ax2 and ay1 <= y < ay2 for ax1, ay1, ax2, ay2 in others):
                break
            if dark[y, xa:xb].any():
                last, blank = y, 0
            else:
                blank += 1
            y += step
        return last

    nx1, nx2, ny1, ny2 = x1, x2, y1, y2
    if c["right"] >= CUT_MIN:
        nx2 = stop_x(x2, 1, lx2) + 1
    if c["left"] >= CUT_MIN:
        nx1 = stop_x(x1 - 1, -1, lx1)
    if c["bottom"] >= CUT_MIN:
        ny2 = stop_y(y2, 1, ly2, nx1, nx2) + 1
    if c["top"] >= CUT_MIN:
        ny1 = stop_y(y1 - 1, -1, ly1, nx1, nx2)
    # a long run means a ruled line or a page frame, not a cut problem: keep the original edge
    if nx2 - x2 > MAX_GROW_X:
        nx2 = x2
    if x1 - nx1 > MAX_GROW_X:
        nx1 = x1
    if ny2 - y2 > MAX_GROW_Y:
        ny2 = y2
    if y1 - ny1 > MAX_GROW_Y:
        ny1 = y1
    return nx1, ny1, nx2, ny2


def pages_of(items: pl.DataFrame):
    for (wb, page), g in items.group_by(["workbookId", "page"], maintain_order=True):
        p = page_path(wb, page)
        if p.exists() and p.stat().st_size > 0:
            yield wb, page, p, g


def flag() -> None:
    items = pl.read_parquet(BANK / "items.parquet")
    text = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    rows = []
    for wb, page, p, g in pages_of(items):
        with Image.open(p) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
        for r in g.iter_rows(named=True):
            c = crossings(arr, (r["x1"], r["y1"], r["x2"], r["y2"]))
            t = text.get(r["id"]) or ""
            rows.append({"id": r["id"], "workbookId": wb, "page": page, "cut": max(c.values()) >= CUT_MIN, "no_ask": not ASK.search(t), "short": len(t) < SHORT, **{f"c_{k}": v for k, v in c.items()}})
    d = pl.DataFrame(rows).with_columns((pl.col("cut") | pl.col("no_ask") | pl.col("short")).alias("flagged"))
    d.write_parquet(FLAGS)
    print("items", d.height, "cut", d["cut"].sum(), "no_ask", d["no_ask"].sum(), "short", d["short"].sum(), "flagged", d["flagged"].sum(), "pages", d.filter("flagged").select("workbookId", "page").unique().height)


def crops() -> None:
    items = pl.read_parquet(BANK / "items.parquet")
    cut = set(pl.read_parquet(FLAGS).filter("cut")["id"].to_list())
    CROPS_A.mkdir(parents=True, exist_ok=True)
    n = changed = 0
    rows = []
    for wb, page, p, g in pages_of(items.filter(pl.col("workbookId").is_in(pl.read_parquet(FLAGS).filter("cut")["workbookId"].unique().to_list()))):
        rs = list(g.iter_rows(named=True))
        if not any(r["id"] in cut for r in rs):
            continue
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        arr = np.asarray(rgb.convert("L"), dtype=np.uint8)
        for r in rs:
            if r["id"] not in cut:
                continue
            n += 1
            box = (r["x1"], r["y1"], r["x2"], r["y2"])
            others = [(o["x1"], o["y1"], o["x2"], o["y2"]) for o in rs if o["id"] != r["id"]]
            new = widen(arr, box, (r["ex1"], r["ey1"], r["ex2"], r["ey2"]), others)
            if new != box:
                changed += 1
                rgb.crop(new).save(CROPS_A / f"{r['id']}.webp", "WEBP", quality=90)
            rows.append({"id": r["id"], "x1": new[0], "y1": new[1], "x2": new[2], "y2": new[3], "changed": new != box})
    pl.DataFrame(rows).write_parquet(OUT / "crops_a.parquet")
    print("cut items", n, "widened", changed)


def page_image(p, rs: list[dict]) -> tuple[bytes, dict[int, str]]:
    with Image.open(p) as im:
        rgb = im.convert("RGB")
    d = ImageDraw.Draw(rgb)
    font = ImageFont.load_default(size=26)
    labels = {}
    for k, r in enumerate(rs, 1):
        labels[k] = r["id"]
        d.rectangle((r["x1"], r["y1"], r["x2"], r["y2"]), outline=(230, 0, 0), width=3)
        tag = f"[{k}]"
        bx = d.textbbox((0, 0), tag, font=font)
        tx, ty = r["x1"], max(0, r["y1"] - (bx[3] - bx[1]) - 8)
        d.rectangle((tx, ty, tx + bx[2] + 6, ty + bx[3] + 6), fill=(230, 0, 0))
        d.text((tx + 3, ty + 1), tag, fill=(255, 255, 255), font=font)
    rgb.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    rgb.save(buf, "WEBP", quality=82)
    return buf.getvalue(), labels


def page_requests() -> list[dict]:
    """Sorted page descriptors: key, source path and the flagged rows."""
    items = pl.read_parquet(BANK / "items.parquet").select("id", "workbookId", "page", "x1", "y1", "x2", "y2")
    fl = pl.read_parquet(FLAGS).filter("flagged").select("id")
    out = []
    for wb, page, p, g in pages_of(items.join(fl, on="id", how="semi").sort(["workbookId", "page", "y1", "x1"])):
        out.append({"key": f"{wb}_{page:04d}", "path": p, "rows": list(g.iter_rows(named=True))})
    return sorted(out, key=lambda x: x["key"])


def params(data: bytes, n: int) -> dict:
    return {"model": MODEL, "max_tokens": 6000, "output_config": {"effort": "low"}, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": base64.standard_b64encode(data).decode()}},
        {"type": "text", "text": PROMPT.format(labels=", ".join(f"[{k}]" for k in range(1, n + 1)))}]}]}


def parse(text: str, n: int) -> dict[int, dict] | None:
    out: dict[int, dict] = {}
    for line in text.strip().splitlines():
        f = line.replace("<TAB>", "\t").split("\t")
        if len(f) < 4:
            continue
        m = re.fullmatch(r"\[?(\d+)\]?", f[0].strip())
        st = f[1].strip().lower()
        if m and st in STATUSES:
            stem, body = f[2].strip(), "\t".join(f[3:]).strip()
            out[int(m.group(1))] = {"status": st, "stem": "" if stem in ("-", "") else stem, "body": "" if body in ("-", "") else body}
    return out if set(out) == set(range(1, n + 1)) else None


def probe(n: int) -> None:
    pages = sorted(page_requests(), key=lambda x: I.hkey("repair", x["key"]))[:n]
    cl = I.client()
    ti = to = 0
    for x in pages:
        data, labels = page_image(x["path"], x["rows"])
        m = cl.messages.create(**params(data, len(labels)))
        I.log_usage("repair_probe", MODEL, m.usage)
        ti += m.usage.input_tokens
        to += m.usage.output_tokens
        t = I.text_of(m)
        got = parse(t, len(labels))
        print(x["key"], "items", len(labels), "bytes", len(data), "in", m.usage.input_tokens, "out", m.usage.output_tokens, "parsed", got is not None)
        print(t[:900])
    all_pages = len(page_requests())
    per = (ti * BATCH_PRICE[0] + to * BATCH_PRICE[1]) / 1e6 / n
    print("pages", all_pages, "projected batch USD", round(per * all_pages, 2))


def load_raw() -> list[dict]:
    return [json.loads(x) for x in RAW.read_text(encoding="utf-8").splitlines() if x.strip()] if RAW.exists() else []


def batch_spent() -> float:
    return sum((r.get("in", 0) * BATCH_PRICE[0] + r.get("out", 0) * BATCH_PRICE[1]) / 1e6 for r in load_raw())


def ingest(cl, bid: str, n_of: dict[str, int]) -> None:
    with RAW.open("a", encoding="utf-8") as f:
        for r in cl.messages.batches.results(bid):
            rec = {"key": r.custom_id, "batch": bid, "ok": False, "text": "", "in": 0, "out": 0}
            if r.result.type == "succeeded":
                m = r.result.message
                t = "".join(b.text for b in m.content if b.type == "text")
                rec |= {"text": t, "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
                rec["ok"] = m.stop_reason != "max_tokens" and parse(t, n_of[r.custom_id]) is not None
            else:
                rec["error"] = r.result.type
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def wait_and_ingest(cl, bid: str, n_of: dict[str, int], state: dict) -> None:
    while (st := cl.messages.batches.retrieve(bid)).processing_status != "ended":
        time.sleep(30)
    print("ended", bid, st.request_counts.to_dict(), flush=True)
    ingest(cl, bid, n_of)
    state["open"].remove(bid)
    STATE.write_text(json.dumps(state), encoding="utf-8")


def run() -> None:
    if "--yes" not in sys.argv:
        sys.exit("refusing without --yes: announce the cap in COORDINATION.md first")
    pages = page_requests()
    n_of = {x["key"]: len(x["rows"]) for x in pages}
    cl = I.client()
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"open": []}
    for bid in list(state["open"]):
        wait_and_ingest(cl, bid, n_of, state)
    for attempt in range(3):
        done = {r["key"] for r in load_raw() if r.get("ok")}
        todo = [x for x in pages if x["key"] not in done]
        print("attempt", attempt, "todo", len(todo), "spent", round(batch_spent(), 2), flush=True)
        if not todo:
            break
        reqs, size = [], 0
        for k, x in enumerate(todo):
            data, labels = page_image(x["path"], x["rows"])
            reqs.append({"custom_id": x["key"], "params": params(data, len(labels))})
            size += len(data) * 4 // 3 + 1500
            if size >= MAX_BATCH_BYTES or k == len(todo) - 1:
                if batch_spent() >= CAP_USD:
                    sys.exit("cap reached")
                b = cl.messages.batches.create(requests=reqs)
                state["open"].append(b.id)
                STATE.write_text(json.dumps(state), encoding="utf-8")
                print("submitted", b.id, len(reqs), flush=True)
                reqs, size = [], 0
                wait_and_ingest(cl, b.id, n_of, state)
    print("spent", round(batch_spent(), 2))


def clean(s: str) -> str:
    return s.replace(" / ", "\n").strip()


def merge() -> None:
    import hashlib
    from pathlib import Path
    from pilot import config as C

    ocr = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    items = pl.read_parquet(BANK / "items.parquet")["id"].to_list()
    flagged = set(pl.read_parquet(FLAGS).filter("flagged")["id"].to_list())
    pages = page_requests()
    page_of = {r["id"]: p["key"] for p in pages for r in p["rows"]}
    good = {}
    for r in load_raw():
        if r.get("ok"):
            good[r["key"]] = r
    res: dict[str, dict] = {}
    for x in pages:
        r = good.get(x["key"])
        if r is None:
            continue
        got = parse(r["text"], len(x["rows"]))
        if got is None:
            continue
        for k, row in enumerate(x["rows"], 1):
            res[row["id"]] = got[k]
    manual = {}
    manual_path = OUT / "repair_manual.json"
    if manual_path.exists():
        doc = json.loads(manual_path.read_text(encoding="utf-8"))
        if doc.get("schema") != "idea_a_manual_repair_v1":
            raise ValueError("unknown manual repair schema")
        for r in doc["records"]:
            i = r["id"]
            if i not in items or i in manual or page_of.get(i) != r["page_key"]:
                raise ValueError("manual repair item/page mismatch or duplicate")
            if r["status"] not in STATUSES or not r.get("verified_by") or not isinstance(r.get("replace_body"), bool):
                raise ValueError("manual repair needs status, verification and replacement flag")
            for kind, expected_name in (("source", r["page_key"] + ".webp"), ("crop", i + ".webp")):
                path = (C.ROOT / Path(r[kind + "_path"])).resolve()
                if not path.is_relative_to(C.ROOT.resolve()) or path.name != expected_name:
                    raise ValueError("manual repair source must match its page/crop in the workspace")
                if hashlib.sha256(path.read_bytes()).hexdigest() != r[kind + "_sha256"]:
                    raise ValueError("manual repair source hash mismatch")
            if r["replace_body"] and r["status"] != "missing" and not r.get("body", "").strip():
                raise ValueError("manual replacement body is empty")
            manual[i] = r
            res[i] = r
    rows = []
    for i in items:
        t = ocr.get(i) or ""
        g = res.get(i)
        status = g["status"] if g else ("unresolved" if i in flagged else "not_flagged")
        stem = (clean(g["stem"]) if g else "") or ""
        body = clean(g["body"]) if g and (g["status"] == "cut" or g.get("replace_body")) and g["body"] else t
        new = f"{stem}\n{body}".strip() if stem else body
        rows.append({"id": i, "text": new, "stem": stem, "status": status, "changed": new != t,
                     "repair_source": "manual" if i in manual else ("model" if g else "original"),
                     "manual_provenance": json.dumps(manual[i], ensure_ascii=False) if i in manual else ""})
    d = pl.DataFrame(rows)
    d.write_parquet(TEXT_A)
    unresolved = sorted(r["id"] for r in rows if r["status"] == "unresolved")
    report = {"ready": not unresolved, "unresolved_ids": unresolved, "manual_ids": sorted(manual),
              "flagged_count": len(flagged), "requested_pages": len(pages),
              "machine_pages_without_valid_result": sum(x["key"] not in good for x in pages),
              "status_counts": d["status"].value_counts().sort("count", descending=True).to_dicts(),
              "text_sha256": hashlib.sha256(TEXT_A.read_bytes()).hexdigest(),
              "scope": "Repair-stage readiness only, not proof of semantic input completeness or human labels."}
    (OUT / "merge_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["status_counts"], "changed", d["changed"].sum(), "unresolved", len(unresolved))
    if unresolved:
        sys.exit(f"repair merge not ready: {len(unresolved)} unresolved flagged inputs; see merge_report.json")


def emb_push() -> None:
    """Z_txt for the items whose text changed: same kernel, model and instruction as the bank embedding."""
    import shutil
    from pilot import config as C
    from pilot import kjob as K
    job = "ideaembed"
    d = pl.read_parquet(TEXT_A).filter("changed")
    indir = K.DATA / f"{job}_in"
    shutil.rmtree(indir, ignore_errors=True)
    indir.mkdir(parents=True)
    (indir / "job.json").write_text(json.dumps({"mode": "embed", "systems": ["Z_txt"], "ids": d["id"].to_list(), "texts": d["text"].to_list(), "crops": [], "instruction": K.INSTRUCTION}, ensure_ascii=False), encoding="utf-8")
    for f in list((C.ROOT / "pilot" / "kernels").glob("*.py")) + [C.ROOT / "bank" / "kernels" / "bankemb.py"]:
        shutil.copy2(f, indir / f.name)
    ds = f"{K.USER}/spr-{job}-in"
    (indir / "dataset-metadata.json").write_text(json.dumps({"title": f"spr {job} in", "id": ds, "licenses": [{"name": "other"}], "isPrivate": True}), encoding="utf-8")
    exists = K.kaggle("datasets", "status", ds)
    r = K.kaggle("datasets", "version", "-p", str(indir), "-m", job, "--dir-mode", "zip") if "ready" in (exists.stdout + exists.stderr).lower() else K.kaggle("datasets", "create", "-p", str(indir), "--dir-mode", "zip")
    print(r.stdout[-300:], r.stderr[-300:])
    if r.returncode:
        sys.exit("dataset upload failed")
    time.sleep(10)
    K._wait_dataset(ds)
    kd = K.KDIR / job
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "kernel.py").write_text(K.KERNEL_SRC.format(job="bankemb"), encoding="utf-8")
    (kd / "kernel-metadata.json").write_text(json.dumps({"id": f"{K.USER}/spr-{job}", "title": f"spr-{job}", "code_file": "kernel.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [ds]}, indent=1), encoding="utf-8")
    r = K.kaggle("kernels", "push", "-p", str(kd), "--accelerator", "NvidiaTeslaT4")
    print(r.stdout[-300:], r.stderr[-300:])
    if r.returncode:
        sys.exit("kernel push failed")
    print("pushed", job, d.height, "texts")


def emb_pull() -> None:
    import shutil
    from pilot import kjob as K
    job = "ideaembed"
    out = K.DATA / f"{job}_out"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    r = K.kaggle("kernels", "output", f"{K.USER}/spr-{job}", "-p", str(out))
    print(r.stdout[-300:], r.stderr[-300:])
    run_json = next(out.rglob("run.json"), None)
    if run_json is None:
        sys.exit("no run.json: not finished or failed")
    rj = json.loads(run_json.read_text(encoding="utf-8"))
    fix = BANK / "emb" / "repair"
    fix.mkdir(parents=True, exist_ok=True)
    for f in list(run_json.parent.glob("*.npy")) + [run_json.parent / "ids.txt"]:
        shutil.copy2(f, fix / f.name)
    with K.LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"host": "kaggle-T4", "job": job, "wall_h": round(rj["wall_total_s"] / 3600, 3), "ts": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    print("pulled", fix, "wall_s", rj["wall_total_s"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "flag":
        flag()
    elif c == "crops":
        crops()
    elif c == "probe":
        probe(int(sys.argv[2]))
    elif c == "run":
        run()
    elif c == "merge":
        merge()
    elif c == "emb_push":
        emb_push()
    elif c == "emb_pull":
        emb_pull()
    else:
        sys.exit(__doc__)
