"""OCR job: solution half-pages (max_tokens 4096) then problem crops (max_tokens 1024), PaddleOCR-VL-1.6 on vLLM.
Settings follow the solcheck kernel that worked. Output: /kaggle/working/out/{ocr_sol.json,ocr_prob.json,run.json}.
"""
import base64
import io
import json
import os
import subprocess
import sys
import time

CHUNK = 96


def main() -> None:
    t0 = time.time()
    from common_k import OUT, input_dir, write_run
    d = input_dir()
    os.makedirs(OUT, exist_ok=True)
    job = json.load(open(f"{d}/job.json", encoding="utf-8"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.32.0"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"])
    from PIL import Image
    from vllm import LLM, SamplingParams
    import torch

    llm = LLM(model=job.get("model", "PaddlePaddle/PaddleOCR-VL-1.6"), trust_remote_code=True, dtype="half",
              max_model_len=8192, gpu_memory_utilization=0.9, limit_mm_per_prompt={"image": 1},
              max_num_batched_tokens=job.get("max_num_batched_tokens", 16384))

    def data_url(im) -> str:
        b = io.BytesIO()
        im.save(b, format="PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

    def run(items, sp, label):
        """items: list of (key, PIL image) -> list of text; chunked to bound memory."""
        res, t = [], time.time()
        for i in range(0, len(items), CHUNK):
            convs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(im)}},
                                                   {"type": "text", "text": "OCR:"}]}] for _, im in items[i:i + CHUNK]]
            res += [o.outputs[0].text for o in llm.chat(convs, sp)]
            print(f"{label} {len(res)}/{len(items)} {time.time() - t:.0f}s", flush=True)
        return res, time.time() - t

    # phase 1: solution halves
    halves, keys, failed_sol = [], [], []
    for s in job["sol"]:
        try:
            im = Image.open(f"{d}/{s['path']}").convert("RGB")
        except Exception as e:
            print("open failed", s["path"], e)
            failed_sol.append(s["url"])
            continue
        w, h = im.size
        for side, box in (("L", (0, 0, w // 2 + 10, h)), ("R", (w // 2 - 10, 0, w, h))):
            halves.append((s["url"], im.crop(box)))
            keys.append((s["url"], side))
    texts, sol_s = run(halves, SamplingParams(temperature=0, max_tokens=4096), "sol")
    sol = {}
    for (u, side), tx in zip(keys, texts):
        sol.setdefault(u, {})[side] = tx
    json.dump(sol, open(f"{OUT}/ocr_sol.json", "w", encoding="utf-8"), ensure_ascii=False)
    del halves

    # phase 2: problem crops
    crops, failed_prob = [], []
    for c in job["crops"]:
        try:
            crops.append((c["id"], Image.open(f"{d}/{c['path']}").convert("RGB")))
        except Exception as e:
            print("open failed", c["path"], e)
            failed_prob.append(c["id"])
    texts, prob_s = run(crops, SamplingParams(temperature=0, max_tokens=1024), "prob")
    json.dump({k: tx for (k, _), tx in zip(crops, texts)}, open(f"{OUT}/ocr_prob.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    import vllm
    write_run(t0=t0, gpu=torch.cuda.get_device_name(0), vllm=vllm.__version__, n_pages=len(job["sol"]),
              n_halves=len(keys), n_crops=len(crops), sol_s=round(sol_s, 1), prob_s=round(prob_s, 1),
              halves_per_s=round(len(keys) / sol_s, 3), crops_per_s=round(len(crops) / prob_s, 3),
              failed_sol=failed_sol, failed_prob=failed_prob, args=job)


if __name__ == "__main__":
    main()
