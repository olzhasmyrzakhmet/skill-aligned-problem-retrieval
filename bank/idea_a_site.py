"""Homework Finder site with an input box: stored lists for the whole labeled bank, split into small files.

python -m bank.idea_a_site OUT_DIR     index.html, config.js, data/index.json, data/s/XX.json, p/N.bin

Same labels and order as bank.idea_a_demo: the frozen rule's order, yes only, one problem per family, at most five. Evaluation queries are not offered as queries. No key and no model call.
"""
import io
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
from PIL import Image

from bank import idea_a as I
from bank import idea_a_bank as B
from bank.idea_a_demo import NOTE, order
from bank.idea_a_eval import families

PACKS = 512
WIDTH = 620
SPLIT = {"m/Xenova/siglip-base-patch16-224/onnx/vision_model_q4.onnx": 5, "lib/ort-wasm-simd-threaded.jsep.wasm": 2}  # files above the host size limit, cut into 15 MB parts
IMG_CUT = 0.95  # results/idea_a_v2/image_match_onnx.json: passes 99% of screenshots, 57% of scans, 8% of unlisted problems
TEMPLATE = Path(__file__).parent / "idea_a_site.html"


def smaller(i: str) -> bytes:
    im = Image.open(I.crop_path(i)).convert("RGB")
    if im.width > WIDTH:
        im = im.resize((WIDTH, max(1, round(im.height * WIDTH / im.width))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=72, method=4)
    return buf.getvalue()


def build(out: Path) -> dict:
    ctx = I.load_ctx()
    ta = {r["id"]: r for r in pl.read_parquet(I.TEXT_A).select("id", "text", "stem", "status").iter_rows(named=True)}
    fam, held = families(), B.held_query_ids()
    by: dict[str, list[dict]] = defaultdict(list)
    for r in pl.read_parquet(B.RES).iter_rows(named=True):
        if ta[r["cid"]]["status"] != "missing":
            by[r["qid"]].append(r)
    shards: dict[str, dict] = defaultdict(dict)
    index = []
    for q, rows in by.items():
        if q in held or ta[q]["status"] == "missing" or not I.crop_path(q).exists():
            continue
        shown = [r for r in order(rows, fam) if I.crop_path(r["cid"]).exists()]
        items = [{"id": r["cid"], "v": r["verdict"], "rel": r["relation"], "d": r["difficulty"], "why": r["reason"], "sem": ctx["sem"][r["cid"]], "stem": ta[r["cid"]]["stem"], "text": (ta[r["cid"]]["text"] or "")[:1200]} for r in shown]
        skill = rows[0]["skill"]
        shards[q[:2]][q] = {"stem": ta[q]["stem"], "skill": skill, "r": items}
        index.append({"id": q, "s": ctx["sem"][q], "u": ctx["minor"][q], "t": (ta[q]["text"] or "")[:300], "k": skill, "e": sum(r["verdict"] == "exact" for r in shown), "a": len(shown)})
    # examples first: problems with at least two very close results, in a fixed mixed order
    index.sort(key=lambda x: (x["e"] < 2, I.hkey("site", x["id"])))
    (out / "data" / "s").mkdir(parents=True, exist_ok=True)
    (out / "data" / "index.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for k, v in shards.items():
        (out / "data" / "s" / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    # the host limits both the number of files and the total size, so one binary pack per bucket and smaller pictures
    wanted = {q["id"] for q in index} | {r["id"] for s in shards.values() for x in s.values() for r in x["r"]}
    packs: dict[int, list[tuple[str, bytes]]] = defaultdict(list)
    with ThreadPoolExecutor(4) as ex:
        for i, blob in ex.map(lambda i: (i, smaller(i)), sorted(wanted)):
            packs[int(i[:3], 16) % PACKS].append((i, blob))
    (out / "p").mkdir(exist_ok=True)
    for f in (out / "p").iterdir():
        f.unlink()
    for n, items_ in packs.items():
        offs, pos = {}, 0
        for i, blob in items_:
            offs[i] = [pos, len(blob)]
            pos += len(blob)
        head = json.dumps(offs, separators=(",", ":")).encode()
        (out / "p" / f"{n}.bin").write_bytes(len(head).to_bytes(4, "little") + head + b"".join(b for _, b in items_))
    copied = sum(map(len, packs.values()))
    (out / "index.html").write_text(TEMPLATE.read_text(encoding="utf-8").replace("__NOTE__", NOTE).replace("__SEMS__", json.dumps(I.SEMESTERS, ensure_ascii=False)).replace("__IMG_CUT__", str(IMG_CUT)).replace("__SPLIT__", json.dumps(SPLIT)), encoding="utf-8")
    cfg = out / "config.js"
    if not cfg.exists():
        cfg.write_text('window.HF_CONFIG={api:""};\n', encoding="utf-8")
    return {"queries": len(index), "with_exact": sum(x["e"] > 0 for x in index), "images": copied, "pack_files": len(packs), "image_mb": round(sum(f.stat().st_size for f in (out / "p").iterdir()) / 1e6, 1), "index_mb": round((out / "data" / "index.json").stat().st_size / 1e6, 2)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(build(Path(sys.argv[1])))
