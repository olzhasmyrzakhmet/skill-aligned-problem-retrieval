"""Read named variables from .env without loading the rest. Values are never printed by callers."""
import re

from pilot import config as C


def env_vars(*names: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in (C.ROOT / ".env").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*([A-Za-z0-9_]+)\s*=\s*(.*)", ln)
        if m and m.group(1) in names:
            out[m.group(1)] = m.group(2).strip().strip("'\"")
    return out
