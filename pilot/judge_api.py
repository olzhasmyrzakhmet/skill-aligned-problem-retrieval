"""Run gold judge packets through the Claude Message Batches API (same packet text as the agent judges).

python -m pilot.judge_api --dry    list jobs and count input tokens, spends nothing on generation
python -m pilot.judge_api          submit, wait, validate, write TSVs (a valid existing TSV is never redone)

Only ANTHROPIC_API_KEY is taken from .env; the key is never printed. A result that fails validation goes to
<name>.invalid and the job stays open: rerun to resubmit it. Exit code 1 if any job is still open.
"""
import argparse
import json
import os
import sys
import time

import anthropic

from pilot import config as C
from pilot.check_judgments import GOLD, LINE, check, packet_ids

MODELS = {"A": "claude-sonnet-5-5", "B": "claude-opus-5-5"}
PRICE = {"A": (1.0, 5.0), "B": (2.0, 10.0)}  # batch $/1M input, output (50% of list, claude-api skill, cached 2026-10-06)
SUFFIX = ("\n\n---\nReturn your judgments as the required output only, one tab-separated line per pair_id: "
          "pair_id<TAB>grade<TAB>isomorph(0/1)<TAB>copy(0/1)<TAB>short reason in English (max 15 words, no tabs).")
STATE = C.RES_DIR / "judge_api_batch.json"
USAGE = C.RES_DIR / "judge_api_usage.jsonl"
POLL_S = 30


def jobs() -> list[dict]:
    """A = g16-g23, B = same, H and adv by A, adv also by B, g01 by A and B for the route check (agent vs API)."""
    out = []
    def add(judge, sub, stem, folder):
        out.append({"id": f"{folder}__{stem}", "judge": judge, "packet": GOLD / sub / f"{stem}.md", "out": GOLD / f"judgments_{folder}" / f"{stem}.tsv"})
    for i in range(16, 24):
        add("A", "packets", f"g{i:02d}", "A")
        add("B", "packets", f"g{i:02d}", "B")
    for i in range(1, 6):
        add("A", "packets_h", f"h{i:02d}", "H")
    add("A", "packets", "adv", "adv")
    add("B", "packets", "adv", "adv_B")
    add("A", "packets", "g01", "route_A")
    add("B", "packets", "g01", "route_B")
    return out


def is_done(job: dict) -> bool:
    return not check(job["out"], packet_ids(job["packet"]))


def parse_output(text: str) -> list[str]:
    """Keep only well-formed judgment lines (drops code fences and stray prose); check() then decides completeness."""
    return [ln.strip() for ln in text.splitlines() if LINE.match(ln.strip())]


def load_key() -> None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    env = C.ROOT / ".env"
    if env.exists():
        for ln in env.read_text(encoding="utf-8").splitlines():
            if ln.strip().startswith("ANTHROPIC_API_KEY="):
                os.environ["ANTHROPIC_API_KEY"] = ln.split("=", 1)[1].strip().strip("'\"")
                return
    sys.exit("ANTHROPIC_API_KEY not found")


def params(job: dict) -> dict:
    return {"model": MODELS[job["judge"]], "max_tokens": 32000, "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": job["packet"].read_text(encoding="utf-8") + SUFFIX}]}


def ingest(client, batch_id: str, by_id: dict) -> float:
    """Validate and write each result; returns the dollars spent in this batch."""
    cost = 0.0
    for r in client.messages.batches.results(batch_id):
        job = by_id.get(r.custom_id)
        if job is None:
            continue
        if r.result.type != "succeeded":
            print(f"{r.custom_id}: {r.result.type}")
            continue
        m = r.result.message
        i, o = PRICE[job["judge"]]
        c = (m.usage.input_tokens * i + m.usage.output_tokens * o) / 1e6
        cost += c
        with USAGE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r.custom_id, "model": m.model, "batch": batch_id, "in": m.usage.input_tokens,
                                "out": m.usage.output_tokens, "stop": m.stop_reason, "usd": round(c, 4)}) + "\n")
        lines = parse_output("".join(b.text for b in m.content if b.type == "text"))
        job["out"].parent.mkdir(exist_ok=True)
        tmp = job["out"].with_suffix(".invalid")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        errs = check(tmp, packet_ids(job["packet"]))
        if errs:
            print(f"{r.custom_id}: INVALID stop={m.stop_reason}: {'; '.join(errs)}")
        else:
            tmp.replace(job["out"])
    return cost


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    load_key()
    client = anthropic.Anthropic()
    every = jobs()
    by_id = {j["id"]: j for j in every}
    todo = [j for j in every if not is_done(j)]
    print(f"jobs {len(every)}, open {len(todo)}")
    if a.dry:
        total = {"A": 0, "B": 0}
        for j in todo:
            p = params(j)
            total[j["judge"]] += client.messages.count_tokens(model=p["model"], messages=p["messages"]).input_tokens
        print("input tokens", total, "input usd", round(sum(total[k] * PRICE[k][0] for k in total) / 1e6, 2))
        return
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    if not state.get("open_batch"):
        if not todo:
            print("nothing to do")
            return
        batch = client.messages.batches.create(requests=[{"custom_id": j["id"], "params": params(j)} for j in todo])
        state = {"open_batch": batch.id}
        STATE.write_text(json.dumps(state), encoding="utf-8")
    bid = state["open_batch"]
    print("batch", bid, flush=True)
    while (b := client.messages.batches.retrieve(bid)).processing_status != "ended":
        time.sleep(POLL_S)
    print("counts", b.request_counts.to_dict())
    cost = ingest(client, bid, by_id)
    STATE.write_text(json.dumps({"open_batch": None, "last_batch": bid}), encoding="utf-8")
    left = [j["id"] for j in every if not is_done(j)]
    print(f"batch usd {cost:.2f}; open after ingest: {left}")
    sys.exit(1 if left else 0)


if __name__ == "__main__":
    main()
