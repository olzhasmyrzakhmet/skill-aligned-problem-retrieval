"""Local LLM on the server's L4, same prompt and queries as the Haiku baseline. No API, no labels.

python local_llm_run.py MODEL_ID OUT_DIR     OUT_DIR/{arm}.jsonl, OUT_DIR/{arm}.json

Arms: thinking off and thinking on. Records every reply and the measured time. Scoring against Haiku happens elsewhere with the project's parser.
"""
import json
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def main() -> None:
    repo, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path("local_llm_prompts.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(repo)
    llm = LLM(model=repo, dtype="float16", max_model_len=24000, gpu_memory_utilization=0.93, max_num_seqs=8, limit_mm_per_prompt={"image": 0, "video": 0}, enforce_eager=False)
    for arm, think, cap in (("off", False, 3000), ("on", True, 9000)):
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=think) for r in rows]
        t = time.time()
        res = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=cap))
        s = time.time() - t
        n_in = sum(len(x.prompt_token_ids) for x in res)
        n_out = sum(len(x.outputs[0].token_ids) for x in res)
        with (out / f"{arm}.jsonl").open("w", encoding="utf-8") as f:
            for r, x in zip(rows, res):
                f.write(json.dumps({"id": r["id"], "text": x.outputs[0].text, "out": len(x.outputs[0].token_ids), "stop": x.outputs[0].finish_reason}, ensure_ascii=False) + "\n")
        rep = {"arm": arm, "model": repo, "queries": len(rows), "seconds": round(s, 1), "seconds_per_query": round(s / len(rows), 2), "tokens_in": n_in, "tokens_out": n_out, "out_per_second": round(n_out / s, 1)}
        (out / f"{arm}.json").write_text(json.dumps(rep), encoding="utf-8")
        print(rep, flush=True)


if __name__ == "__main__":
    main()
