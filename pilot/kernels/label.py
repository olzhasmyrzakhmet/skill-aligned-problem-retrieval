"""Method-label job (plan P4). Qwen3-4B-Instruct-2507 on vLLM (fp16, T4); transformers fp16 fallback if vLLM fails.

job.json: {"pass": "A"|"B", "items": [{"id","prob","block","steps"}], "catalogue": [names]  (pass B only),
           "entries": [{"name","line"}], "priority": "<tie-break text>", "other_line": "..."  (pass B, v3: definitions shown)}
Pass A -> out/free_labels.json {id: {"method", "steps", "raw"}}
Pass B -> out/labels_b.json {"0": {id: method}, "1": {id: method}}  (two prompts, catalogue shuffled with seed 0 / 1;
          unparseable answers are stored as UNPARSED, not as 기타, and counted: parse_fail = no JSON, no_match = JSON but unknown name)
Always writes out/run.json.
"""
import json
import os
import random
import re
import subprocess
import sys
import time

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PROB_CH, BLOCK_CH = 600, 1500
OTHER = "기타"
UNPARSED = "__UNPARSED__"


def ctx(it: dict) -> str:
    s = f"[문제]\n{it['prob'][:PROB_CH]}\n\n[풀이]\n{it['block'][:BLOCK_CH]}\n"
    if it.get("steps"):
        s += "\n[채점 기준 단계 힌트]\n" + "\n".join(f"- {x}" for x in it["steps"]) + "\n"
    return s


def prompt_a(it: dict, strict: bool = False) -> str:
    q = ("이 풀이의 핵심 풀이 방법(주된 원리)을 15자 이내 명사구로 답하라. 채점 기준 단계가 있으면 그것을 근거로 하라. "
         'JSON: {"method":…,"steps":[…≤4]}')
    return ctx(it) + "\n" + q + ("\nJSON만 출력." if strict else "")


def prompt_b(it: dict, names: list[str], variant: int, defs: dict | None = None) -> str:
    """defs (v3): {"lines": {name: one-line definition}, "priority": str, "other_line": str}. Without defs: names only (v1)."""
    if defs:
        opts = "\n".join(f"{i + 1}. {n}: {defs['lines'][n]}" for i, n in enumerate(names))
        opts += f"\n{len(names) + 1}. {OTHER}: {defs['other_line']}"
        rule = f"\n[선택 규칙]\n{defs['priority']}\n"
    else:
        opts, rule = "\n".join(f"{i + 1}. {n}" for i, n in enumerate(names)), ""
    if variant == 0:
        q = (f"다음은 풀이 방법 목록이다.\n{opts}\n{rule}\n이 풀이의 주된 풀이 방법으로 가장 맞는 하나를 목록에서 고르라. "
             f'맞는 것이 없으면 "{OTHER}". 이름만 JSON으로 출력: {{"method": "이름"}}')
    else:
        q = (f"풀이 방법 후보:\n{opts}\n{rule}\n위 풀이는 어떤 방법으로 푼 것인가? 후보 중 가장 알맞은 하나의 이름을 그대로 답하라. "
             f'해당 없으면 "{OTHER}". JSON만 출력: {{"method": "<이름>"}}')
    return ctx(it) + "\n" + q


def build_defs(job: dict) -> dict | None:
    """Prompt definitions from job.json (v3 catalogue). None for a names-only (v1) job."""
    if not job.get("entries"):
        return None
    return {"lines": {e["name"]: e["line"] for e in job["entries"]}, "priority": job["priority"],
            "other_line": job.get("other_line", "")}


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def match_name(raw: str, names: list[str]) -> str | None:
    """Class name for a model answer; OTHER only if the model said it; None = no recognisable name (counted by the caller)."""
    raw = (raw or "").strip()
    if raw in names or raw == OTHER:
        return raw
    raw_n = re.sub(r"^\d+\.\s*", "", raw)
    if raw_n in names or raw_n == OTHER:
        return raw_n
    hits = [n for n in names if n in raw]  # model answered in free text / numbered
    if hits:
        return max(hits, key=len)
    return OTHER if OTHER in raw else None


class Gen:
    """chat(list[str]) -> list[str]; vLLM first, transformers fallback."""

    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.backend = "vllm"
        try:
            from vllm import LLM, SamplingParams
            self.sp = SamplingParams(temperature=0, max_tokens=max_tokens)
            self.llm = LLM(model=MODEL, dtype="half", max_model_len=6144, gpu_memory_utilization=0.9)
        except Exception as e:  # plan P4 fallback
            print("vLLM failed, falling back to transformers:", repr(e)[:400], flush=True)
            self.backend = "transformers"
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda")

    def set_max(self, n: int) -> None:
        self.max_tokens = n
        if self.backend == "vllm":
            self.sp.max_tokens = n

    def chat(self, prompts: list[str]) -> list[str]:
        if self.backend == "vllm":
            outs = self.llm.chat([[{"role": "user", "content": p}] for p in prompts], self.sp)
            return [o.outputs[0].text for o in outs]
        import torch
        res = []
        for i in range(0, len(prompts), 16):
            texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True) for p in prompts[i:i + 16]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=self.max_tokens, do_sample=False)
            res += self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"hf {len(res)}/{len(prompts)}", flush=True)
        return res


def pass_a(g: Gen, items: list[dict]) -> dict:
    g.set_max(120)
    raw = g.chat([prompt_a(it) for it in items])
    parsed = [parse_json(r) for r in raw]
    retry = [i for i, p in enumerate(parsed) if not p or not isinstance(p.get("method"), str)]
    if retry:
        raw2 = g.chat([prompt_a(items[i], strict=True) for i in retry])
        for i, r in zip(retry, raw2):
            raw[i] = r
            parsed[i] = parse_json(r)
    out, bad = {}, 0
    for it, r, p in zip(items, raw, parsed):
        ok = bool(p) and isinstance(p.get("method"), str) and p["method"].strip()
        bad += not ok
        out[it["id"]] = {"method": p["method"].strip() if ok else None,
                         "steps": (p.get("steps") if ok and isinstance(p.get("steps"), list) else [])[:4], "raw": r}
    print("pass A parse failures:", bad, "retried:", len(retry), flush=True)
    return {"labels": out, "parse_fail": bad, "retried": len(retry)}


def pass_b(g: Gen, items: list[dict], names: list[str], defs: dict | None = None) -> dict:
    g.set_max(60)
    res, fails, nomatch, rawd = {}, {}, {}, {}
    for v in (0, 1):
        order = names[:]
        random.Random(v).shuffle(order)
        raw = g.chat([prompt_b(it, order, v, defs) for it in items])
        d, bad, nm = {}, 0, 0
        for it, r in zip(items, raw):
            p = parse_json(r)
            if not p:
                bad += 1
            m = p.get("method") if p and isinstance(p.get("method"), str) else None
            lab = match_name(m if m is not None else r, names)
            if lab is None:
                nm += 1 if p else 0
                lab = UNPARSED
            d[it["id"]] = lab
            rawd[f"{v}:{it['id']}"] = r
        res[str(v)] = d
        fails[str(v)] = bad
        nomatch[str(v)] = nm
        print(f"pass B prompt {v}: parse failures {bad}, unknown-name {nm}, unparsed total "
              f"{sum(x == UNPARSED for x in d.values())}", flush=True)
    return {"labels": res, "parse_fail": fails, "no_match": nomatch, "raw": rawd}


def main() -> None:
    t0 = time.time()
    from common_k import OUT, input_dir, write_run
    d = input_dir()
    os.makedirs(OUT, exist_ok=True)
    job = json.load(open(f"{d}/job.json", encoding="utf-8"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.32.0"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"])
    import torch
    g = Gen(120)
    t1 = time.time()
    if job["pass"] == "A":
        r = pass_a(g, job["items"])
        json.dump(r["labels"], open(f"{OUT}/free_labels.json", "w", encoding="utf-8"), ensure_ascii=False)
    else:
        r = pass_b(g, job["items"], job["catalogue"], build_defs(job))
        json.dump(r["labels"], open(f"{OUT}/labels_b.json", "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(r["raw"], open(f"{OUT}/raw_b.json", "w", encoding="utf-8"), ensure_ascii=False)
    write_run(t0=t0, gpu=torch.cuda.get_device_name(0), backend=g.backend, model=MODEL, **{"pass": job["pass"]},
              tag=f"label{job['pass']}{job.get('tag', '')}", n_items=len(job["items"]), gen_s=round(time.time() - t1, 1),
              parse_fail=r["parse_fail"], no_match=r.get("no_match"))


if __name__ == "__main__":
    main()
