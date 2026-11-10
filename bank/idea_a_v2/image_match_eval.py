"""Can an uploaded picture of a problem be found in the bank? Runs on the GPU server. No paid call, no labels.

python image_match_eval.py ~/hf/site/img ~/hf/index

Encodes every bank picture with each model, then searches with distorted copies of 300 of them. Distortions imitate a screenshot, a scan and a phone photo; they are simulated, so real photos may do worse.
"""
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from transformers import AutoImageProcessor, AutoModel

MODELS = {"dinov2_base": "facebook/dinov2-base", "siglip_base": "google/siglip-base-patch16-224"}
BATCH = 64
N_TEST = 300


def load(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")


def distort(im: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    w, h = im.size
    if kind == "screenshot":  # another size, light recompression
        im = im.resize((max(32, int(w * rng.uniform(0.7, 1.4))), max(32, int(h * rng.uniform(0.7, 1.4)))))
    elif kind == "scan":  # small tilt, margins, slight blur
        canvas = Image.new("RGB", (int(w * 1.1), int(h * 1.1)), "white")
        canvas.paste(im, (int(w * 0.05), int(h * 0.05)))
        im = canvas.rotate(rng.uniform(-3, 3), fillcolor="white").filter(ImageFilter.GaussianBlur(0.6))
    else:  # photo: tilt, dim light, blur, tight crop, heavy compression
        im = im.rotate(rng.uniform(-6, 6), fillcolor=(235, 230, 220))
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.75, 1.05))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.75, 1.0))
        d = rng.uniform(0, 0.04)
        im = im.crop((int(w * d), int(h * d), int(w * (1 - d)), int(h * (1 - d)))).filter(ImageFilter.GaussianBlur(1.0))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=70 if kind == "photo" else 88)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


@torch.inference_mode()
def encode(model, proc, images: list[Image.Image]) -> np.ndarray:
    x = proc(images=images, return_tensors="pt").to(model.device)
    x["pixel_values"] = x["pixel_values"].to(model.dtype)
    if hasattr(model, "get_image_features"):
        v = model.get_image_features(**x)
    else:
        v = model(**x).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy()


def main() -> None:
    folder, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(folder.glob("*.webp"))
    ids = [p.stem for p in paths]
    (out / "ids.json").write_text(json.dumps(ids))
    rng = random.Random(0)
    test = rng.sample(range(len(paths)), N_TEST)
    rep: dict = {"bank": len(paths), "test": N_TEST, "kind": "Simulated distortions, not real photos."}
    for name, repo in MODELS.items():
        proc = AutoImageProcessor.from_pretrained(repo)
        model = AutoModel.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
        t = time.time()
        parts = []
        for a in range(0, len(paths), BATCH):
            parts.append(encode(model, proc, [load(p) for p in paths[a:a + BATCH]]))
        D = np.concatenate(parts)
        np.save(out / f"{name}.npy", D)
        rep[name] = {"encode_s": round(time.time() - t, 1), "dim": int(D.shape[1])}
        for kind in ("screenshot", "scan", "photo"):
            hit1 = hit5 = 0
            ms: list[float] = []
            margins = []
            for i in test:
                im = distort(load(paths[i]), kind, rng)
                t0 = time.time()
                v = encode(model, proc, [im])[0]
                s = D @ v
                ms.append((time.time() - t0) * 1000)
                top = np.argsort(-s)[:5]
                hit1 += top[0] == i
                hit5 += i in top
                margins.append(float(s[top[0]] - s[top[1]]))
            rep[name][kind] = {"top1": round(hit1 / N_TEST, 3), "top5": round(hit5 / N_TEST, 3), "median_ms": round(sorted(ms)[len(ms) // 2], 1)}
        print(name, rep[name], flush=True)
        del model
        torch.cuda.empty_cache()
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
