"""Bank OCR kernel: PaddleOCR-VL-1.6 on vLLM, problem crops only, same settings as pilot/kernels/ocr.py phase 2
(max_tokens 1024, temperature 0, prompt "OCR:", PNG data URLs, chunks of 96). Differences: shards + wall-time guard.
job.json: {"crops": [{"id","path"}], "budget_s": float, "shard": int}
Output: out/shards/prob_{k:04d}.json ({id: text}), out/run.json (complete flag, wall_total_s).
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
    os.makedirs(f"{OUT}/shards", exist_ok=True)
    job = json.load(open(f"{d}/job.json", encoding="utf-8"))
    budget_s, shard = job["budget_s"], job.get("shard", 1056)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.32.0"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"])
    from PIL import Image
    from vllm import LLM, SamplingParams
    import torch
    import vllm

    llm = LLM(model="PaddlePaddle/PaddleOCR-VL-1.6", trust_remote_code=True, dtype="half", max_model_len=8192,
              gpu_memory_utilization=0.9, limit_mm_per_prompt={"image": 1}, max_num_batched_tokens=16384)
    sp = SamplingParams(temperature=0, max_tokens=1024)

    def data_url(im) -> str:
        b = io.BytesIO()
        im.save(b, format="PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

    crops, failed, done, stopped = job["crops"], [], 0, False
    t1 = time.time()
    for k in range(0, len(crops), shard):
        path = f"{OUT}/shards/prob_{k // shard:04d}.json"
        if os.path.exists(path):
            done += len(json.load(open(path, encoding="utf-8")))
            continue
        if time.time() - t0 > budget_s:  # guard: never run past the T4-hour budget
            stopped = True
            print("BUDGET GUARD: stopping before shard", k // shard, flush=True)
            break
        res = {}
        part = crops[k:k + shard]
        for i in range(0, len(part), CHUNK):
            ims, keys = [], []
            for c in part[i:i + CHUNK]:
                try:
                    ims.append(Image.open(f"{d}/{c['path']}").convert("RGB"))
                    keys.append(c["id"])
                except Exception as e:
                    print("open failed", c["path"], e)
                    failed.append(c["id"])
            convs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(im)}},
                                                   {"type": "text", "text": "OCR:"}]}] for im in ims]
            res.update({key: o.outputs[0].text for key, o in zip(keys, llm.chat(convs, sp))})
            print(f"shard {k // shard} {len(res)}/{len(part)} total {done + len(res)}/{len(crops)} {time.time() - t1:.0f}s",
                  flush=True)
        json.dump(res, open(path + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(path + ".tmp", path)
        done += len(res)
    write_run(t0=t0, tag="bankocr", gpu=torch.cuda.get_device_name(0), vllm=vllm.__version__, n_crops=len(crops),
              n_done=done, complete=(not stopped and done + len(failed) >= len(crops)), failed_prob=failed,
              budget_s=budget_s, prob_s=round(time.time() - t1, 1))


if __name__ == "__main__":
    main()
