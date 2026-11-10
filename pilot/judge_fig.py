"""Report-only sensitivity (deviation 78): re-judge gold pairs whose text mentions a figure, with the problem crops attached."""
import base64
import sys
import time

import anthropic
import polars as pl

from pilot import config as C
from pilot.check_judgments import GOLD
from pilot.judge_api import MODELS, SUFFIX, load_key, parse_output
from pilot.judge_small import packet

FIG = r"그림|도형|색칠|어두운 부분|빗금|그래프|표는|다음 표"


def figure_pairs() -> list[tuple[str, str, str]]:
    o = pl.read_parquet(C.PILOT_DIR / "ocr_prob.parquet")
    ids = o.filter(pl.col("text").fill_null("").str.contains(FIG))["id"].to_list()
    t = pl.read_parquet(GOLD / "tasks_gold.parquet")
    return t.filter(pl.col("query_id").is_in(ids) | pl.col("cand_id").is_in(ids)).select("pair_id", "query_id", "cand_id").sort("pair_id").rows()


def image(i: str) -> dict:
    data = base64.standard_b64encode((C.PILOT_DIR / "crops" / f"{i}.webp").read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": data}}


def request(judge: str, pid: str, q: str, c: str) -> dict:
    text = packet([pid], "fig") + SUFFIX + "\nThe original problem images follow; use them, including any figure, together with the text above."
    return {"custom_id": f"{judge}__{pid}", "params": {"model": MODELS[judge], "max_tokens": 16000, "output_config": {"effort": "high"}, "messages": [{"role": "user", "content": [
        {"type": "text", "text": text}, {"type": "text", "text": "QUERY image:"}, image(q), {"type": "text", "text": "CANDIDATE image:"}, image(c)]}]}}


def main() -> None:
    load_key()
    client = anthropic.Anthropic()
    pairs = figure_pairs()
    print("pairs", len(pairs), flush=True)
    b = client.messages.batches.create(requests=[request(j, *p) for j in "AB" for p in pairs])
    while (s := client.messages.batches.retrieve(b.id)).processing_status != "ended":
        time.sleep(30)
    out: dict[str, list[str]] = {"A": [], "B": []}
    bad = []
    usd = 0.0
    for r in client.messages.batches.results(b.id):
        j, pid = r.custom_id.split("__")
        if r.result.type != "succeeded":
            bad.append(r.custom_id)
            continue
        m = r.result.message
        i, o = (1.0, 5.0) if j == "A" else (2.0, 10.0)
        usd += (m.usage.input_tokens * i + m.usage.output_tokens * o) / 1e6
        lines = parse_output("".join(x.text for x in m.content if x.type == "text"))
        if len(lines) == 1 and lines[0].startswith(pid + "\t"):
            out[j].append(lines[0])
        else:
            bad.append(r.custom_id)
    for j, lines in out.items():
        d = GOLD / f"judgments_fig_{j}"
        d.mkdir(exist_ok=True)
        (d / "fig.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"A {len(out['A'])} B {len(out['B'])} bad {bad} usd {usd:.2f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
