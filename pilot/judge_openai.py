"""Independent judge G (deviations 75-76): main gold packets via OpenRouter. Report only, never used in the gate.

python -m pilot.judge_openai g24      test one packet
python -m pilot.judge_openai          all open packets (a valid TSV is never redone; up to 3 tries per packet)

Only OPENROUTER_APY_KEY is read from .env; never printed. Stops starting new requests at SPEND_STOP dollars.
"""
import concurrent.futures as cf
import json
import sys

from openai import OpenAI

from pilot import config as C
from pilot.check_judgments import GOLD, check, packet_ids
from pilot.env_keys import env_vars
from pilot.judge_api import SUFFIX, parse_output

MODEL = "openai/gpt-6.1-sol"
USD_IN, USD_OUT = 2.0, 10.0  # $/1M, OpenRouter models API, 2026-11-02; used if the response carries no cost
SPEND_STOP = 4.5
OUT = GOLD / "judgments_G"
USAGE = C.RES_DIR / "judge_openai_usage.jsonl"
EXTRA = {"provider": {"data_collection": "deny", "allow_fallbacks": False}, "reasoning": {"effort": "high"}, "usage": {"include": True}}


def spent() -> float:
    return sum(json.loads(l)["usd"] for l in USAGE.read_text(encoding="utf-8").splitlines()) if USAGE.exists() else 0.0


def run_packet(client: OpenAI, pkt) -> tuple[str, list[str]]:
    ids = packet_ids(pkt)
    target = OUT / f"{pkt.stem}.tsv"
    errs = ["not run: spend stop"]
    for attempt in range(3):
        if spent() >= SPEND_STOP:
            return pkt.stem, ["spend stop"]
        r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": pkt.read_text(encoding="utf-8") + SUFFIX}], extra_body=EXTRA)
        u = r.usage
        cost = getattr(u, "cost", None)
        usd = float(cost) if cost is not None else (u.prompt_tokens * USD_IN + u.completion_tokens * USD_OUT) / 1e6
        with USAGE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"packet": pkt.stem, "attempt": attempt, "model": r.model, "in": u.prompt_tokens, "out": u.completion_tokens, "usd": round(usd, 4)}) + "\n")
        tmp = target.with_suffix(".invalid")
        tmp.write_text("\n".join(parse_output(r.choices[0].message.content or "")) + "\n", encoding="utf-8")
        errs = check(tmp, ids)
        if not errs:
            tmp.replace(target)
            return pkt.stem, []
    return pkt.stem, errs


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pkts = sorted((GOLD / "packets").glob("g*.md"))
    if len(sys.argv) > 1:
        pkts = [p for p in pkts if p.stem in sys.argv[1:]]
    todo = [p for p in pkts if check(OUT / f"{p.stem}.tsv", packet_ids(p))]
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=env_vars("OPENROUTER_APY_KEY")["OPENROUTER_APY_KEY"], max_retries=5, timeout=900)
    with cf.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda p: run_packet(client, p), todo))
    bad = {s: e for s, e in res if e}
    print(f"done {len(res) - len(bad)}/{len(res)}; total usd so far {spent():.2f}; bad {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
