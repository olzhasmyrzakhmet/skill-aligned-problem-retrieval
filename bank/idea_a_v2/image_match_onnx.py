"""Does the small browser model find the same problems? Runs on the GPU server. No paid call.

python image_match_onnx.py ~/hf/site ~/hf/index ~/hf/model/vision_model_q4.onnx

Bank vectors are recomputed with the same ONNX file the browser will load, so query and bank agree. Search covers only problems with a stored list. Problems without a list are the negatives that set the cut for 'not in the bank'.
"""
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from image_match_eval import distort

N = 300


def prep(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("RGB").resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0
    return ((a - 0.5) / 0.5).transpose(2, 0, 1)


def main() -> None:
    site, out, onnx = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser()
    opts = ort.SessionOptions()
    s = ort.InferenceSession(str(onnx), opts, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    outs = [o.name for o in s.get_outputs()]
    print(name, outs, flush=True)
    pooled = outs.index("pooler_output") if "pooler_output" in outs else -1

    def enc(arrs: list[np.ndarray]) -> np.ndarray:
        v = s.run(None, {name: np.stack(arrs)})[pooled]
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    index = json.loads((site / "data" / "index.json").read_text(encoding="utf-8"))
    qids = [q["id"] for q in index]
    known = set(qids)
    others = [p.stem for p in (site / "img").glob("*.webp") if p.stem not in known]
    t = time.time()
    cache = out / "q4_vectors.npy"
    if cache.exists():
        D = np.load(cache)
    else:
        parts = []
        for a in range(0, len(qids), 16):
            parts.append(enc([prep(Image.open(site / "img" / f"{i}.webp")) for i in qids[a:a + 16]]))
            if a % 1600 == 0:
                print("encoded", a, round(time.time() - t), flush=True)
        D = np.concatenate(parts).astype(np.float32)
        np.save(cache, D)
    print("bank", D.shape, round(time.time() - t), "s", flush=True)
    Di = np.round(D * 127).astype(np.int8)  # what the page downloads
    rng = random.Random(1)
    test = rng.sample(range(len(qids)), N)
    negatives = rng.sample(others, min(N, len(others)))
    rep: dict = {"bank": len(qids), "kind": "Simulated distortions on the browser's model file, int8 vectors. Real photos may differ."}
    tops: dict[str, dict] = {}
    for kind in ("screenshot", "scan", "photo"):
        hit1 = hit5 = 0
        scores_right, ms = [], []
        for i in test:
            im = distort(Image.open(site / "img" / f"{qids[i]}.webp").convert("RGB"), kind, rng)
            t0 = time.time()
            v = enc([prep(im)])[0]
            ms.append((time.time() - t0) * 1000)
            sc = Di.astype(np.float32) @ v / 127
            top = np.argsort(-sc)[:5]
            hit1 += top[0] == i
            hit5 += i in top
            if top[0] == i:
                scores_right.append(float(sc[top[0]]))
        neg = []
        for c in negatives:
            v = enc([prep(distort(Image.open(site / "img" / f"{c}.webp").convert("RGB"), kind, rng))])[0]
            neg.append(float((Di.astype(np.float32) @ v / 127).max()))
        tops[kind] = {"right": scores_right, "neg": neg}
        rep[kind] = {"top1": round(hit1 / N, 3), "top5": round(hit5 / N, 3), "cpu_ms": round(sorted(ms)[len(ms) // 2]),
                     "right_p05": round(float(np.percentile(scores_right, 5)), 3), "right_p50": round(float(np.median(scores_right)), 3), "neg_p50": round(float(np.median(neg)), 3), "neg_p95": round(float(np.percentile(neg, 95)), 3)}
        print(kind, rep[kind], flush=True)
    all_neg = np.array([x for k in tops for x in tops[k]["neg"]])
    rep["cuts"] = {str(c): {"negatives_passing": round(float((all_neg >= c).mean()), 3), **{k: round(float((np.array(tops[k]["right"]) >= c).sum() / N), 3) for k in tops}} for c in (0.7, 0.75, 0.8, 0.85, 0.9, 0.95)}
    (out / "onnx_report.json").write_text(json.dumps(rep, indent=1))
    (out / "vectors_int8.bin").write_bytes(Di.tobytes())
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
