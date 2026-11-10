"""Describe the figure in every bank crop with Haiku (Message Batches, effort low).

python -m bank.figures [--limit N]

Resumable by id: every result is appended to data/bank/figures_raw.jsonl; ids already there with a valid answer are skipped.
Open batch ids are kept in data/bank/figures_state.json, so a rerun collects them first. A failed id is retried once
(second round). Output: data/bank/figures.parquet (id, has_figure, description), results/pilot/bank_figures_usage.json.
"""
import argparse
import base64
import json
import os
import random
import sys
import time

import polars as pl

from bank.fetch import BANK
from pilot import config as C

MODEL = "claude-haiku-5-5"
BATCH_PRICE = (0.05, 0.25)  # $/1M input, output (50% of list 0.10/0.50)
MAX_USD = 6.0
MAX_BYTES = 150_000_000  # of base64 payload per batch (API limit 256 MB)
MAX_REQ = 5000
PROMPT = ("이 이미지는 수학 문제 한 개를 잘라낸 것입니다. 그림이 있으면, 그림의 수학적 내용만 한국어로 설명하세요: "
          "도형의 종류와 꼭짓점 이름, 주어진 길이와 각도, 색칠한 부분, 좌표축과 그래프(점, 직선, 곡선, 교점). "
          "문제를 풀거나 답을 말하거나 문제 본문을 옮겨 적지 마세요. 설명은 간결하게 쓰세요. "
          "그림이 전혀 없으면(글과 식만 있으면) 정확히 NO_FIGURE 라고만 답하세요.")
CROPS = BANK / "crops"
RAW = BANK / "figures_raw.jsonl"
STATE = BANK / "figures_state.json"
OUT = BANK / "figures.parquet"
USAGE = C.RES_DIR / "bank_figures_usage.json"
POLL_S = 30


def parse_answer(text: str) -> tuple[bool, str] | None:
    """(has_figure, description) or None when the reply is unusable (empty)."""
    t = (text or "").strip()
    if not t:
        return None
    if t.strip("`*. ").upper() == "NO_FIGURE":
        return False, ""
    return True, t


def params(cid: str) -> dict:
    data = base64.standard_b64encode((CROPS / f"{cid}.webp").read_bytes()).decode()
    return {"model": MODEL, "max_tokens": 1500, "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": data}},
                {"type": "text", "text": PROMPT}]}]}


def usd(i: int, o: int, price: tuple[float, float]) -> float:
    return (i * price[0] + o * price[1]) / 1e6


def load_raw() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if RAW.exists():
        for ln in RAW.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[r["id"]] = r  # later lines win
    return out


def good_ids(raw: dict[str, dict]) -> set[str]:
    return {k for k, r in raw.items() if r.get("ok")}


def ingest(client, bid: str) -> int:
    n = 0
    with RAW.open("a", encoding="utf-8") as f:
        for r in client.messages.batches.results(bid):
            rec = {"id": r.custom_id, "batch": bid, "ok": False, "in": 0, "out": 0}
            if r.result.type == "succeeded":
                m = r.result.message
                text = "".join(b.text for b in m.content if b.type == "text")
                p = parse_answer(text)
                rec |= {"in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
                if p and m.stop_reason != "max_tokens":
                    rec |= {"ok": True, "has_figure": p[0], "description": p[1]}
            else:
                rec["error"] = r.result.type
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def chunks(ids: list[str]) -> list[list[str]]:
    out, cur, size = [], [], 0
    for i in ids:
        s = (CROPS / f"{i}.webp").stat().st_size * 4 // 3 + 1500
        if cur and (size + s > MAX_BYTES or len(cur) >= MAX_REQ):
            out.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += s
    return out + ([cur] if cur else [])


def probe_cost(client, ids: list[str]) -> float:
    """Sync calls on a few random crops at full price; returns projected batch dollars for all ids."""
    sample = random.Random(0).sample(ids, min(12, len(ids)))
    i = o = 0
    for cid in sample:
        m = client.messages.create(**params(cid))
        i += m.usage.input_tokens
        o += m.usage.output_tokens
    proj = usd(i, o, BATCH_PRICE) / len(sample) * len(ids)
    print(f"probe {len(sample)} crops: {i / len(sample):.0f} in, {o / len(sample):.0f} out per crop -> projected ${proj:.2f}", flush=True)
    return proj


def wait(client, bid: str) -> None:
    while (b := client.messages.batches.retrieve(bid)).processing_status != "ended":
        time.sleep(POLL_S)
    print("batch", bid, b.request_counts.to_dict(), flush=True)


def run_round(client, ids: list[str]) -> None:
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"open": []}
    for bid in list(state["open"]):
        wait(client, bid)
        ingest(client, bid)
        state["open"].remove(bid)
        STATE.write_text(json.dumps(state), encoding="utf-8")
    todo = [i for i in ids if i not in good_ids(load_raw())]
    for part in chunks(todo):
        b = client.messages.batches.create(requests=[{"custom_id": i, "params": params(i)} for i in part])
        state["open"].append(b.id)
        STATE.write_text(json.dumps(state), encoding="utf-8")
        print("submitted", b.id, len(part), flush=True)
        wait(client, b.id)
        ingest(client, b.id)
        state["open"].remove(b.id)
        STATE.write_text(json.dumps(state), encoding="utf-8")


def finish(ids: list[str]) -> None:
    raw = load_raw()
    rows = [{"id": i, "has_figure": raw[i]["has_figure"], "description": raw[i]["description"]} for i in ids if i in raw and raw[i].get("ok")]
    pl.DataFrame(rows, schema={"id": pl.String, "has_figure": pl.Boolean, "description": pl.String}).write_parquet(OUT)
    lines = [json.loads(x) for x in RAW.read_text(encoding="utf-8").splitlines() if x.strip()]
    i_tok, o_tok = sum(r["in"] for r in lines), sum(r["out"] for r in lines)
    rep = {"model": MODEL, "requests_billed": len(lines), "ids_ok": len(rows), "ids_failed": len(ids) - len(rows),
           "input_tokens": i_tok, "output_tokens": o_tok, "usd": round(usd(i_tok, o_tok, BATCH_PRICE), 4)}
    USAGE.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(rep)
    items = pl.read_parquet(BANK / "items.parquet").select("id", "majorUnit")
    print(pl.read_parquet(OUT).join(items, on="id").group_by("majorUnit").agg(
        pl.len().alias("n"), pl.col("has_figure").sum().alias("has_figure"),
        pl.col("has_figure").mean().round(3).alias("share")).sort("majorUnit"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--skip-probe", action="store_true")
    a = ap.parse_args()
    from pilot.env_keys import env_vars
    os.environ.setdefault("ANTHROPIC_API_KEY", env_vars("ANTHROPIC_API_KEY")["ANTHROPIC_API_KEY"])
    import anthropic
    client = anthropic.Anthropic()
    ids = sorted(p.stem for p in CROPS.glob("*.webp"))
    if a.limit:
        ids = ids[:a.limit]
    todo = [i for i in ids if i not in good_ids(load_raw())]
    print(f"crops {len(ids)}, to do {len(todo)}", flush=True)
    if todo and not a.skip_probe:
        proj = probe_cost(client, todo)
        if proj > MAX_USD:
            sys.exit(f"projected ${proj:.2f} > ${MAX_USD}: stop")
    for rnd in (1, 2):
        run_round(client, ids)
        left = [i for i in ids if i not in good_ids(load_raw())]
        print(f"round {rnd}: failed {len(left)}", flush=True)
        if not left:
            break
    finish(ids)


if __name__ == "__main__":
    main()
