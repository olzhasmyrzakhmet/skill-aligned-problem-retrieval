"""L2 training kernel (deviations 98 and 101): LoRA on Qwen3-Embedding-4B, InfoNCE with explicit hard negatives plus a margin that puts the
positive above the template negative. Same recipe as L_txt (pilot/kernels/train.py): LoRA r16 / alpha32 / dropout 0.05 on q,k,v,o, fp16, gradient
checkpointing, max_seq_length 512, one GPU per process. Two variants run at the same time, one per T4 (validation picks between them).

job.json: {"mode": "l2", "train": [{"anchor","positive","neg_a","neg_b","flag"}], "val": [{"q", "cands": [{"text","gain","z_rank"}]}],
           "ids", "texts" (every bank item), "q_ids", "q_texts" (queries to encode, with the instruction), "variants": [{"name","margin","mweight","lr"}],
           "batch_size", "steps", "train_budget_s", "scale"}
Outputs (per variant, out/<name>/): result.json, lora_state.pt, ids.txt, L2.npy (documents), L2.q.npy (queries of q_ids).
"""
import json
import math
import os
import subprocess
import sys
import time

MODEL = os.environ.get("L2_MODEL", "Qwen/Qwen3-Embedding-4B")


def pip() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers==6.2.0", "transformers==5.22.1",
                    "peft==0.21.2", "datasets==5.1.0"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # peft 0.21 rejects the image's torchao


# ----------------------------------------------------------------------------- pure parts (tested in tests/test_train_l2.py)
def l2_loss(a, p, na, nb, flag, scale: float = 20.0, margin: float = 0.1, mweight: float = 10.0):
    """a, p, na, nb: L2-normalised embeddings [B, d] (anchor, positive, negative A, negative B); flag [B] = 1 where negative A is a template.
    InfoNCE over the batch (every positive and negative of the batch is a candidate for each anchor) + mweight * mean hinge
    relu(margin - (cos(a, p) - cos(a, na))) over the flagged rows. Returns (loss, nce, hinge)."""
    import torch
    import torch.nn.functional as F
    docs = torch.cat([p, na, nb])
    logits = scale * a @ docs.T
    nce = F.cross_entropy(logits, torch.arange(a.shape[0], device=a.device))
    gap = (a * p).sum(-1) - (a * na).sum(-1)
    flag = flag.to(a.dtype)
    hinge = (torch.relu(margin - gap) * flag).sum() / flag.sum().clamp(min=1.0)
    return nce + mweight * hinge, nce, hinge


def lr_at(step: int, steps: int, lr: float, warm: float = 0.05) -> float:
    """Linear warm-up over the first `warm` share of the steps, then linear decay to 0 (the HF default schedule)."""
    w = max(1, int(round(warm * steps)))
    return lr * (step + 1) / w if step < w else lr * max(0.0, (steps - step) / max(1, steps - w))


def ndcg5(order_gains: list[float], all_gains: list[float]) -> float:
    """nDCG@5 of a ranked list of gains against the ideal order of all gains of the pool (0 when the pool has no gain)."""
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(order_gains[:5]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(all_gains, reverse=True)[:5]))
    return dcg / idcg if idcg > 0 else 0.0


# ----------------------------------------------------------------------------- worker
def worker(vname: str) -> None:
    import numpy as np
    import torch
    from peft import LoraConfig, TaskType
    from sentence_transformers import SentenceTransformer
    from common_k import OUT, input_dir

    d = input_dir()
    job = json.load(open(f"{d}/job.json", encoding="utf-8"))
    var = next(v for v in job["variants"] if v["name"] == vname)
    out = f"{OUT}/{vname}"
    os.makedirs(out, exist_ok=True)
    res: dict = {"variant": var, "status": "started"}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    half = dev == "cuda"
    try:
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        model = SentenceTransformer(MODEL, device=dev, model_kwargs={"dtype": torch.float16 if half else torch.float32},
                                    tokenizer_kwargs={"padding_side": "left"})
        model.max_seq_length = 512
        model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False, r=16, lora_alpha=32, lora_dropout=0.05,
                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        hf = model[0].auto_model
        params = [p for p in hf.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()  # the GradScaler cannot unscale fp16 gradients
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hf.enable_input_require_grads()
        opt = torch.optim.AdamW(params, lr=var["lr"], weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda") if half else None
        ex = job["train"]
        bs, steps, budget = job["batch_size"], job["steps"], job["train_budget_s"]
        trunc = sum(len(x) > 512 for x in model.tokenizer([t for e in ex for t in (e["anchor"], e["positive"], e["neg_a"], e["neg_b"])],
                                                          add_special_tokens=True)["input_ids"])

        def embed(texts: list[str]):
            pre = getattr(model, "preprocess", None) or model.tokenize
            f = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in pre(texts).items()}
            with torch.autocast(dev, dtype=torch.float16, enabled=half):
                e = model(f)["sentence_embedding"]
            return torch.nn.functional.normalize(e.float(), dim=-1)

        model.train()
        order = np.concatenate([rng.permutation(len(ex)) for _ in range(math.ceil(steps * bs / len(ex)))])
        log, t0, stopped = [], time.time(), "steps_done"
        torch.cuda.reset_peak_memory_stats() if half else None
        for s in range(steps):
            if time.time() - t0 > budget:
                stopped = "time_budget"
                break
            b = [ex[i] for i in order[s * bs:(s + 1) * bs]]
            for g in opt.param_groups:
                g["lr"] = lr_at(s, steps, var["lr"])
            a, p, na, nb = (embed([e[k] for e in b]) for k in ("anchor", "positive", "neg_a", "neg_b"))
            flag = torch.tensor([float(e["flag"]) for e in b], device=dev)
            loss, nce, hinge = l2_loss(a, p, na, nb, flag, job["scale"], var["margin"], var["mweight"])
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            log.append({"step": s, "t": round(time.time() - t0, 1), "loss": float(loss), "nce": float(nce), "hinge": float(hinge)})
            if s % 10 == 0:
                print(vname, log[-1], flush=True)
        res |= {"steps_done": len(log), "steps_planned": steps, "stopped": stopped, "train_s": round(time.time() - t0, 1),
                "s_per_step": round((log[-1]["t"] - log[0]["t"]) / max(1, len(log) - 1), 2) if log else None, "log": log,
                "n_train_texts_truncated_512": int(trunc), "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if half else None,
                "n_examples_available": len(ex)}
        model.eval()
        lora = {k: v.detach().cpu() for k, v in hf.state_dict().items() if "lora_" in k}
        torch.save(lora, f"{out}/lora_state.pt")
        res["val"] = validate(model, job["val"], job["instruction"])
        json.dump(res, open(f"{out}/result.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        t1 = time.time()
        with torch.no_grad():
            texts = [x if x.strip() else " " for x in job["texts"]]
            docs = model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
            qs = model.encode([job["instruction"] + x for x in job["q_texts"]], batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
        open(f"{out}/ids.txt", "w", encoding="utf-8").write("\n".join(job["ids"]))
        open(f"{out}/q_ids.txt", "w", encoding="utf-8").write("\n".join(job["q_ids"]))
        np.save(f"{out}/L2.npy", docs.astype(np.float32))
        np.save(f"{out}/L2.q.npy", qs.astype(np.float32))
        res |= {"export_s": round(time.time() - t1, 1), "nan": int(np.isnan(docs).sum() + np.isnan(qs).sum()), "n_docs": int(docs.shape[0]),
                "status": "ok"}
    except Exception as ex_:
        import traceback
        res |= {"status": "error", "error": repr(ex_)[:500], "tb": traceback.format_exc()[-2000:]}
    json.dump(res, open(f"{out}/result.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def validate(model, val: list[dict], instruction: str) -> dict:
    """Mean nDCG@5 over the validation queries when their candidate pool is re-ordered by cosine (query with instruction vs document), against the
    order of the Z_txt rank stored with the pool. gain = Haiku grade, 0 for template. Documents and queries are those of validation workbooks only."""
    import numpy as np
    import torch
    qs = [instruction + v["q"] for v in val]
    docs = sorted({c["text"] for v in val for c in v["cands"]})
    with torch.no_grad():
        Q = model.encode(qs, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
        D = model.encode(docs, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    pos = {t: i for i, t in enumerate(docs)}
    new, base = [], []
    for k, v in enumerate(val):
        gains = [c["gain"] for c in v["cands"]]
        sc = [float(Q[k] @ D[pos[c["text"]]]) for c in v["cands"]]
        by_new = np.argsort([-x for x in sc], kind="stable")
        by_z = np.argsort([c["z_rank"] for c in v["cands"]], kind="stable")
        new.append(ndcg5([gains[i] for i in by_new], gains))
        base.append(ndcg5([gains[i] for i in by_z], gains))
    return {"n_queries": len(val), "ndcg5_L2": float(np.mean(new)), "ndcg5_Z_txt": float(np.mean(base)), "delta": float(np.mean(new) - np.mean(base)),
            "per_query_delta": [round(a - b, 4) for a, b in zip(new, base)]}


def main() -> None:
    t0 = time.time()
    from common_k import OUT, input_dir, write_run
    d = input_dir()
    os.makedirs(OUT, exist_ok=True)
    pip()
    import torch
    job = json.load(open(f"{d}/job.json", encoding="utf-8"))
    n_gpu = torch.cuda.device_count()
    info: dict = {"n_gpu": n_gpu, "variants": [v["name"] for v in job["variants"]]}
    try:
        if n_gpu >= len(job["variants"]):
            procs = [subprocess.Popen([sys.executable, f"{d}/l2train.py", "worker", v["name"]], cwd=d,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}) for k, v in enumerate(job["variants"])]
            info["exit"] = [p.wait() for p in procs]
        else:  # one visible GPU: run one after the other with a smaller step count
            info["exit"] = [subprocess.run([sys.executable, f"{d}/l2train.py", "worker", v["name"]], cwd=d).returncode for v in job["variants"]]
        for v in job["variants"]:
            f = f"{OUT}/{v['name']}/result.json"
            info[v["name"]] = {k: x for k, x in json.load(open(f)).items() if k not in ("log", "val")} if os.path.exists(f) else "missing"
    finally:
        write_run(t0=t0, tag="l2train", gpu=torch.cuda.get_device_name(0) if n_gpu else "none", torch=torch.__version__, n_gpu=n_gpu, info=info)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
    else:
        main()
