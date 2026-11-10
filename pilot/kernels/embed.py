"""Embedding / rerank job (plan P5). Env "st": sentence-transformers 6.2.0 / transformers 5.22.1.

job.json: {"mode": "embed", "ids": [...], "texts": [...], "crops": [{"id","path"}], "instruction": str, "systems": [...]}
       or {"mode": "rerank", "pairs": [[qid, cid], ...], "texts": {id: text}, "instruction": str}
embed  -> out/{Z_img,Z_txt,Z_txt.q,Z_txt06,Z_txt06.q}.npy (float32, L2-normalised; row order = job ids / crops order),
          out/ids_img.txt, out/ids.txt, out/run.json (dims, throughput, peak VRAM per system)
rerank -> out/rerank.json {"qid|cid": prob_yes}, out/run.json
"""
import json
import os
import subprocess
import sys
import time

TXT_MODELS = {"Z_txt": "Qwen/Qwen3-Embedding-4B", "Z_txt06": "Qwen/Qwen3-Embedding-0.6B"}
IMG_MODEL = "Qwen/Qwen3-VL-Embedding-2B"
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"


def pip() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers==6.2.0",
                    "transformers==5.22.1", "peft==0.21.2", "datasets==5.1.0"], check=True)


def vram_reset():
    import torch
    torch.cuda.reset_peak_memory_stats()


def vram_peak() -> float:
    import torch
    return round(torch.cuda.max_memory_allocated() / 1e9, 2)


def free() -> None:
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def do_embed(d: str, job: dict, out: str, info: dict) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    ids, texts = job["ids"], [t if t.strip() else " " for t in job["texts"]]
    open(f"{out}/ids.txt", "w", encoding="utf-8").write("\n".join(ids))
    want = job.get("systems", ["Z_img", "Z_txt", "Z_txt06"])

    def save(name, arr):
        np.save(f"{out}/{name}.npy", arr.astype(np.float32))

    if "Z_img" in want:
        crops = job["crops"]
        open(f"{out}/ids_img.txt", "w", encoding="utf-8").write("\n".join(c["id"] for c in crops))
        try:
            m = SentenceTransformer(IMG_MODEL, device="cuda",
                                    model_kwargs={"dtype": torch.float16, "attn_implementation": "sdpa"})
            vram_reset()
            t = time.time()
            embs = []
            for i in range(0, len(crops), 256):
                ims = [Image.open(f"{d}/{c['path']}").convert("RGB") for c in crops[i:i + 256]]
                embs.append(m.encode(ims, batch_size=16, normalize_embeddings=True, convert_to_numpy=True))
                print("img", i + len(ims), len(crops), f"{time.time() - t:.0f}s", flush=True)
            e = np.concatenate(embs)
            dt = time.time() - t
            save("Z_img", e)
            info["Z_img"] = {"model": IMG_MODEL, "dim": int(e.shape[1]), "n": int(e.shape[0]), "s": round(dt, 1),
                             "per_s": round(len(crops) / dt, 2), "peak_gb": vram_peak(),
                             "nan": int(np.isnan(e).sum())}
        except Exception as ex:  # report, keep going with text systems
            info["Z_img"] = {"error": repr(ex)[:500]}
            print("Z_img FAILED", repr(ex), flush=True)
        m = None
        free()

    for name, hf in TXT_MODELS.items():
        if name not in want:
            continue
        m = SentenceTransformer(hf, device="cuda", model_kwargs={"dtype": torch.float16},
                                tokenizer_kwargs={"padding_side": "left"})
        m.max_seq_length = 512
        vram_reset()
        t = time.time()
        docs = m.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
        q = m.encode([job["instruction"] + x for x in texts], batch_size=32, normalize_embeddings=True,
                     convert_to_numpy=True)
        dt = time.time() - t
        save(name, docs)
        save(name + ".q", q)
        info[name] = {"model": hf, "dim": int(docs.shape[1]), "n": len(texts), "s": round(dt, 1),
                      "per_s": round(2 * len(texts) / dt, 2), "peak_gb": vram_peak(),
                      "nan": int(np.isnan(docs).sum() + np.isnan(q).sum())}
        print(name, info[name], flush=True)
        m = None
        free()


def do_solemb(d: str, job: dict, out: str, info: dict) -> None:
    """S_sol: document-side Qwen3-Embedding-4B embeddings of linked solution block texts (same convention as Z_txt docs:
    no instruction, max_seq_length 512, fp16, left padding). Output names differ from Z_txt (S_sol.npy, ids_sol.txt)."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    ids, texts = job["ids"], [t if t.strip() else " " for t in job["texts"]]
    open(f"{out}/ids_sol.txt", "w", encoding="utf-8").write(chr(10).join(ids))
    m = SentenceTransformer(TXT_MODELS["Z_txt"], device="cuda", model_kwargs={"dtype": torch.float16},
                            tokenizer_kwargs={"padding_side": "left"})
    m.max_seq_length = 512
    vram_reset()
    t = time.time()
    e = m.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    dt = time.time() - t
    np.save(f"{out}/S_sol.npy", e.astype(np.float32))
    info["S_sol"] = {"model": TXT_MODELS["Z_txt"], "dim": int(e.shape[1]), "n": len(texts), "s": round(dt, 1),
                     "per_s": round(len(texts) / dt, 2), "peak_gb": vram_peak(), "nan": int(np.isnan(e).sum())}
    print("S_sol", info["S_sol"], flush=True)


def do_rerank(d: str, job: dict, out: str, info: dict) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(RERANK_MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(RERANK_MODEL, torch_dtype=torch.float16).cuda().eval()
    f_id, t_id = tok.convert_tokens_to_ids("no"), tok.convert_tokens_to_ids("yes")
    prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    pre, suf = tok.encode(prefix, add_special_tokens=False), tok.encode(suffix, add_special_tokens=False)
    max_len = 1024
    texts = job["texts"]
    pairs = job["pairs"]
    strs = [f"<Instruct>: {job['instruction']}\n<Query>: {texts[q][:700]}\n<Document>: {texts[c][:700]}"
            for q, c in pairs]
    order = sorted(range(len(strs)), key=lambda i: len(strs[i]))
    res: dict[str, float] = {}
    vram_reset()
    t = time.time()
    bs = 32
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([strs[i] for i in idx], padding=False, truncation="longest_first", return_attention_mask=False,
                  max_length=max_len - len(pre) - len(suf))
        enc["input_ids"] = [pre + x + suf for x in enc["input_ids"]]
        enc = tok.pad(enc, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            lg = model(**enc, logits_to_keep=1).logits[:, -1, :]
        sc = torch.log_softmax(torch.stack([lg[:, f_id], lg[:, t_id]], 1).float(), 1)[:, 1].exp().tolist()
        for i, s in zip(idx, sc):
            res[f"{pairs[i][0]}|{pairs[i][1]}"] = s
        if (b // bs) % 50 == 0:
            print("rerank", b + len(idx), len(order), f"{time.time() - t:.0f}s", flush=True)
    dt = time.time() - t
    json.dump(res, open(f"{out}/rerank.json", "w"))
    vals = list(res.values())
    info["rerank"] = {"model": RERANK_MODEL, "n_pairs": len(pairs), "s": round(dt, 1), "pairs_per_s": round(len(pairs) / dt, 1),
                      "peak_gb": vram_peak(), "mean_p": round(sum(vals) / len(vals), 4),
                      "frac_gt_half": round(sum(v > 0.5 for v in vals) / len(vals), 4)}


def run(mode: str | None = None) -> None:
    t0 = time.time()
    from common_k import OUT, input_dir, write_run
    d = input_dir()
    os.makedirs(OUT, exist_ok=True)
    job = json.load(open(f"{d}/job.json", encoding="utf-8"))
    mode = mode or job["mode"]
    pip()
    import torch
    info: dict = {}
    try:
        {"embed": do_embed, "rerank": do_rerank, "solemb": do_solemb}[mode](d, job, OUT, info)
    finally:
        write_run(t0=t0, tag=mode, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, info=info)


def main() -> None:
    run()
