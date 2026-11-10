"""Pilot package: selection, fetch, crops, ... (see plans/2026-10-31-similar-problem-retrieval/plan.md)."""
import os
import sys

os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
os.environ.setdefault("PYTHONUTF8", "1")
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8")
