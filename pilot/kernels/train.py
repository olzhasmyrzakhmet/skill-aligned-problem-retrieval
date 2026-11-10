"""LoRA training job (plan P5b smoke / P6). Env "st": sentence-transformers 6.2.0 / transformers 5.22.1 / peft 0.21.2.

job.json (smoke): {"mode": "smoke", "triplets": [{"anchor","positive","negative","method"}...], "n_steps": 60, "batch_size": 15, ...}
Output: out/train_smoke.json (+ out/run.json). The recipe is the plan's, unchanged: MultipleNegativesRankingLoss(scale=20), LoRA r16 / alpha32 /
dropout 0.05 on q,k,v,o, lr 1e-4, warmup_ratio 0.05, fp16, seed 0, <= 1 anchor per method per batch, max_seq_length 512.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # Kaggle shows 2 x T4: the HF Trainer would wrap the model in DataParallel (replicates 8 GB, OOM)
import gc
import json
import time

MODEL = "Qwen/Qwen3-Embedding-4B"


def pip() -> None:
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers==6.2.0",
                    "transformers==5.22.1", "peft==0.21.2", "datasets==5.1.0"], check=True)
    # Kaggle image ships torchao 0.10 which peft 0.21 rejects (is_torchao_available raises); the LoRA path does not need it
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])


def load_losscls():
    try:
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
    except ImportError:
        from sentence_transformers.losses import MultipleNegativesRankingLoss
    return MultipleNegativesRankingLoss


def attempt(job: dict, grad_ckpt: bool, out: str) -> dict:
    import numpy as np
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from transformers import TrainerCallback
    from sampler import make_sampler_factory, plan_batches

    torch.manual_seed(0)
    trip = job["triplets"]
    methods = [t["method"] for t in trip]
    ds = Dataset.from_dict({k: [t[k] for t in trip] for k in ("anchor", "positive", "negative")})
    bs = job["batch_size"]
    model = SentenceTransformer(MODEL, device="cuda", model_kwargs={"dtype": torch.float16},
                                tokenizer_kwargs={"padding_side": "left"})
    model.max_seq_length = 512
    texts_all = [t[k] for t in trip for k in ("anchor", "positive", "negative")]
    n_trunc = sum(len(x) > 512 for x in model.tokenizer(texts_all, add_special_tokens=True)["input_ids"])
    model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False, r=16, lora_alpha=32,
                                 lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    hf = model[0].auto_model
    dtypes_before = sorted({str(p.dtype) for p in hf.parameters() if p.requires_grad})
    for p in hf.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # GradScaler cannot unscale fp16 gradients
    n_train = sum(p.numel() for p in hf.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in hf.parameters())
    if grad_ckpt:
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hf.enable_input_require_grads()
    loss = load_losscls()(model, scale=20.0)

    class Timer(TrainerCallback):
        def __init__(self):
            self.t = []

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self.t.append(time.time())

    timer = Timer()
    args = SentenceTransformerTrainingArguments(
        output_dir=f"{out}/ckpt", max_steps=job["n_steps"], per_device_train_batch_size=bs, learning_rate=1e-4,
        warmup_ratio=0.05, fp16=True, logging_steps=1, save_strategy="no", report_to="none", seed=0,
        batch_sampler=make_sampler_factory(methods), dataloader_num_workers=0, disable_tqdm=True)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss, callbacks=[timer])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    timer.t.append(t0)
    trainer.train()
    wall = time.time() - t0
    log = [h for h in trainer.state.log_history if "loss" in h]
    losses = [float(h["loss"]) for h in log]
    sizes = [len(b) for b in plan_batches(methods, bs, np.random.default_rng(0))]
    n_batches = len(sizes)
    k = max(1, min(n_batches, len(losses) // 4))
    init, final = float(np.mean(losses[:k])), float(np.mean(losses[-k:]))
    dts = np.diff(timer.t)
    res = {"grad_checkpointing": grad_ckpt, "batch_size": bs, "n_triplets": len(trip), "n_steps": len(losses),
           "n_batches_per_epoch": n_batches, "batch_sizes_epoch0": sizes, "min_batch": min(sizes),
           "loss_first": losses[0], "loss_init_mean": init, "loss_final_mean": final, "k_window": k,
           "loss_ratio": final / init, "overfit_ok": bool(final < 0.2 * init), "losses": [round(x, 4) for x in losses],
           "all_finite": bool(np.isfinite(losses).all()), "grad_norm_max": max((h.get("grad_norm", 0.0) for h in log), default=None),
           "step_s_mean": float(dts[3:].mean()) if len(dts) > 4 else float(dts.mean()), "step_s_first": float(dts[0]),
           "wall_s": round(wall, 1), "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2), "trainable_dtype_before_cast": dtypes_before,
           "trainable_dtype_after_cast": sorted({str(p.dtype) for p in hf.parameters() if p.requires_grad}),
           "trainable_params": n_train, "all_params": n_all, "fp16_gradscaler_ok": True,
           "max_seq_length": 512, "n_train_texts": len(texts_all), "n_train_texts_truncated_512": int(n_trunc)}
    model.eval()
    with torch.no_grad():
        e = model.encode([trip[0]["anchor"], trip[0]["positive"], trip[0]["negative"]], normalize_embeddings=True)
    res["embed_finite_after_train"] = bool(np.isfinite(e).all())
    res["cos_anchor_pos_neg_after"] = [round(float(e[0] @ e[1]), 3), round(float(e[0] @ e[2]), 3)]
    if job.get("export"):
        try:
            res["export"] = export_all(model, hf, job, out)
        except Exception as ex:  # adapter is saved first; report instead of losing the training result
            res["export"] = {"error": repr(ex)[:400]}
    del trainer, model, loss, hf
    gc.collect()
    torch.cuda.empty_cache()
    return res


def export_all(model, hf, job: dict, out: str) -> dict:
    """P6: save the LoRA weights and embed every pilot item with the trained model (documents: no instruction, queries: instruction)."""
    import numpy as np
    import torch
    t = time.time()
    lora = {k: v.detach().cpu() for k, v in hf.state_dict().items() if "lora_" in k}
    os.makedirs(f"{out}/adapter", exist_ok=True)
    torch.save(lora, f"{out}/adapter/lora_state.pt")
    try:
        hf.save_pretrained(f"{out}/adapter")
    except Exception as ex:  # lora_state.pt is the authoritative copy
        print("save_pretrained failed", repr(ex)[:200], flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    ids, texts = job["ids"], [x if x.strip() else " " for x in job["texts"]]
    n_trunc = sum(len(x) > 512 for x in model.tokenizer(texts, add_special_tokens=True)["input_ids"])
    open(f"{out}/ids.txt", "w", encoding="utf-8").write(chr(10).join(ids))
    docs = model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    np.save(f"{out}/L_txt.npy", docs.astype(np.float32))
    gc.collect()
    torch.cuda.empty_cache()
    qs = model.encode([job["instruction"] + x for x in texts], batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    np.save(f"{out}/L_txt.q.npy", qs.astype(np.float32))
    return {"n_lora_tensors": len(lora), "n_items": len(ids), "dim": int(docs.shape[1]), "s": round(time.time() - t, 1),
            "nan": int(np.isnan(docs).sum() + np.isnan(qs).sum()), "n_items_truncated_512": int(n_trunc)}


def worker_full(bs: int) -> None:
    """One full L_txt run at batch `bs` in THIS (fresh) process: train + export. Writes out/worker_bs{bs}.json (status ok|oom|error|export_failed)."""
    import numpy as np
    import torch
    from common_k import OUT, input_dir
    from sampler import plan_batches
    d = input_dir()
    os.makedirs(OUT, exist_ok=True)
    job = json.load(open(f"{d}/job.json", encoding="utf-8"))
    methods = [t["method"] for t in job["triplets"]]
    n_batches = len(plan_batches(methods, bs, np.random.default_rng(0)))
    res: dict
    try:
        res = attempt({**job, "n_steps": job["epochs"] * n_batches, "batch_size": bs, "export": True}, True, OUT)
        res.update(role="train", epochs=job["epochs"], n_batches=n_batches)
        exp = res.get("export", {})
        res["status"] = "ok" if exp.get("nan") == 0 and exp.get("n_items") == len(job["ids"]) else "export_failed"
    except torch.cuda.OutOfMemoryError as ex:
        res = {"batch_size": bs, "status": "oom", "error": "OOM " + str(ex)[:300]}
    except Exception as ex:
        import traceback
        res = {"batch_size": bs, "status": "error", "error": repr(ex)[:500], "tb": traceback.format_exc()[-1500:]}
    json.dump(res, open(f"{OUT}/worker_bs{bs}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def main_full() -> None:
    """P6 (v2): no in-kernel overfit guard (P5b passed; the first P6 run's guard also passed). Full L_txt run (epochs x deterministic
    batches, gradient checkpointing, max_seq_length 512) at job['batch_size'] (8) in a FRESH subprocess; on OOM retry at batch 4 in another
    fresh subprocess. Adapter + embeddings are exported inside the worker right after training."""
    t0 = time.time()
    import subprocess
    import sys
    from common_k import OUT, input_dir, write_run
    d = input_dir()
    os.makedirs(OUT, exist_ok=True)
    pip()
    import torch
    out: dict = {"attempts": [], "status": "started",
                 "guard": "skipped: P5b passed (loss ratio 0.083); first P6 run's in-kernel guard passed at bs15 (ratio 0.105)"}
    try:
        job = json.load(open(f"{d}/job.json", encoding="utf-8"))
        for bs in dict.fromkeys([job["batch_size"], 4]):
            r = subprocess.run([sys.executable, f"{d}/train.py", "worker", str(bs)], cwd=d)
            wf = f"{OUT}/worker_bs{bs}.json"
            res = json.load(open(wf, encoding="utf-8")) if os.path.exists(wf) else {
                "batch_size": bs, "status": "no_result", "error": f"worker exit code {r.returncode}"}
            out["attempts"].append(res)
            out["status"] = res["status"]
            if res["status"] != "oom":
                break
    except Exception as ex:
        import traceback
        out["status"] = "error"
        out["attempts"].append({"error": repr(ex)[:500], "tb": traceback.format_exc()[-1500:]})
    finally:
        json.dump(out, open(f"{OUT}/train_full.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        write_run(t0=t0, tag="p6_train", gpu=torch.cuda.get_device_name(0), torch=torch.__version__, info={"status": out["status"]})


def main() -> None:
    t0 = time.time()
    from common_k import OUT, input_dir, write_run
    d = input_dir()
    os.makedirs(OUT, exist_ok=True)
    job = json.load(open(f"{d}/job.json", encoding="utf-8"))
    pip()
    import torch
    out: dict = {"attempts": []}
    # Plan: batch min(32, n_methods) with gradient checkpointing (4B fp16 weights = 8 GB; no-GC activations of 3 x 15 sequences cannot fit a T4);
    # fallback batch 8 on OOM. A no-GC attempt is NOT made (measured OOM in the first smoke run, see deviations).
    configs = [(True, job["batch_size"])] + ([(True, 8)] if job["batch_size"] > 8 else [])
    try:
        for gc_flag, bs in configs:
            err = None
            try:
                out["attempts"].append(attempt({**job, "batch_size": bs}, gc_flag, OUT))
            except torch.cuda.OutOfMemoryError as ex:
                err = {"grad_checkpointing": gc_flag, "batch_size": bs, "error": "OOM " + str(ex)[:300]}
            except Exception as ex:  # not a memory problem: report, no retry
                import traceback
                err = {"grad_checkpointing": gc_flag, "batch_size": bs, "error": repr(ex)[:500], "tb": traceback.format_exc()[-1500:]}
                out["attempts"].append(err)
                break
            if err is None:
                break
            out["attempts"].append(err)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        json.dump(out, open(f"{OUT}/train_smoke.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        write_run(t0=t0, tag="train_smoke", gpu=torch.cuda.get_device_name(0), torch=torch.__version__, info={"attempts": len(out["attempts"])})


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker_full(int(sys.argv[2]))
    else:
        main()
