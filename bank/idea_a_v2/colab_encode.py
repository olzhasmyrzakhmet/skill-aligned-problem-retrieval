"""Package model B and the new query texts for Colab, and read back the vectors. No labels and no answers travel; only the problem texts and the adapter.

python -m bank.idea_a_v2.colab_encode pack              data/colab/encode_b.zip
python -m bank.idea_a_v2.colab_encode ingest FILE       checks the returned npz against the packed ids -> data/bank/idea_a_v2/b_query_vectors.npz

The notebook cell that encodes is in the master plan's M6 step; its source is RUNNER below, printed by `runner`.
"""
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from bank import idea_a as I
from bank.fetch import BANK
from pilot import config as C

MODEL = C.ROOT / "data" / "kaggle" / "idea_a_lora_out" / "out" / "B"
ZIP = C.ROOT / "data" / "colab" / "encode_b.zip"
SETS = ("eval19_v2_dev", "eval19_v2_cal", "eval19_v2_final")
OUT = BANK / "idea_a_v2"
SKIP = {"L2.npy", "L2.q.npy", "ids.txt", "q_ids.txt"}  # every file listed in artifact.json must travel: the loader checks their hashes

RUNNER = r'''
import json, zipfile, subprocess, sys, time, hashlib, numpy as np, torch
from pathlib import Path
from google.colab import files
assert torch.cuda.is_available(), "switch the runtime to T4 first"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers==6.2.0", "transformers==5.22.1", "peft==0.21.2", "huggingface-hub==2.4.0"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])  # peft 0.21 rejects it, as on Kaggle
up = files.upload()
name = next(iter(up))
Path("/content/b").mkdir(exist_ok=True)
zipfile.ZipFile(name).extractall("/content/b")
sys.path.insert(0, "/content/b")
smoke = subprocess.run([sys.executable, "/content/b/idea_a_model.py", "verify", "/content/b", "--device", "cuda", "--allow-download"], capture_output=True, text=True)
print("reload check exit", smoke.returncode, smoke.stdout[-400:], smoke.stderr[-300:])
assert smoke.returncode == 0, "the adapter does not reproduce the training-process vectors"
from idea_a_model import load_model
model, meta = load_model(Path("/content/b"), device="cuda", local_files_only=False)
job = json.load(open("/content/b/queries.json", encoding="utf-8"))
t0 = time.time()
with torch.no_grad():
    v = model.encode([meta["instruction"] + t for t in job["texts"]], batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
print("encoded", v.shape, "seconds", round(time.time() - t0), "nan", int(np.isnan(v).sum()), "norm", float(np.linalg.norm(v[0])))
np.savez_compressed("/content/b_query_vectors.npz", ids=np.array(job["ids"]), v=v.astype(np.float32), artifact=np.array(meta.get("artifact_sha256", "")), base=np.array(str(meta.get("base_revision", ""))))
files.download("/content/b_query_vectors.npz")
'''


def pack() -> None:
    text = dict(pl.read_parquet(I.TEXT_A).select("id", "text").iter_rows())
    ids: list[str] = []
    for s in SETS:
        ids += json.loads((BANK / s / "queries.json").read_text(encoding="utf-8"))
    if len(set(ids)) != len(ids):
        sys.exit("repeated query across sets")
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in MODEL.rglob("*"):
            if f.is_file() and f.name not in SKIP:
                z.write(f, f.relative_to(MODEL).as_posix())
        z.writestr("queries.json", json.dumps({"ids": ids, "texts": [text[i] for i in ids]}, ensure_ascii=False))
    print(ZIP, round(ZIP.stat().st_size / 1e6, 1), "MB", len(ids), "queries", sorted(zipfile.ZipFile(ZIP).namelist())[:14])


def ingest(path: str) -> None:
    d = np.load(path, allow_pickle=False)
    ids = [str(x) for x in d["ids"]]
    want: list[str] = []
    for s in SETS:
        want += json.loads((BANK / s / "queries.json").read_text(encoding="utf-8"))
    v = d["v"]
    if ids != want:
        sys.exit("returned ids differ from the packed queries")
    if not np.isfinite(v).all() or abs(float(np.linalg.norm(v, axis=1).mean()) - 1) > 1e-3:
        sys.exit("vectors are not finite and normalized")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, OUT / "b_query_vectors.npz")
    print("ok", v.shape, str(d["base"]), hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "pack":
        pack()
    elif c == "ingest":
        ingest(sys.argv[2])
    elif c == "runner":
        print(RUNNER)
    else:
        sys.exit(__doc__)
