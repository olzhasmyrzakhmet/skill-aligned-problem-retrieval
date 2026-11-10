"""Shared helpers for Kaggle job scripts: locate the input dir, write out/run.json."""
import glob
import json
import os
import platform
import sys
import time

OUT = "/kaggle/working/out"


def input_dir() -> str:
    hits = glob.glob("/kaggle/input/**/job.json", recursive=True)
    if not hits:
        raise SystemExit("job.json not found under /kaggle/input")
    d = os.path.dirname(hits[0])
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


def write_run(**kw) -> None:
    os.makedirs(OUT, exist_ok=True)
    kw.setdefault("python", platform.python_version())
    kw["wall_total_s"] = round(time.time() - kw.pop("t0"), 1)
    with open(f"{OUT}/run.json", "w") as f:
        json.dump(kw, f, indent=1)
