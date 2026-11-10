"""Pre-registration of the gold comparison (plan P7 'prereg_ok'; prereg v2, 2026-11-02, before any gold judgement).

python -m pilot.prereg verify   # PASS/FAIL for results/pilot/prereg.json (v2). v1 is results/pilot/prereg_v1_superseded.json.

`results/pilot/prereg_v2_draft.json` is the editable draft (NO hashes). `freeze()` copies it to `prereg.json` and adds SHA-256
hashes of: prereg_v2_decisions.md, judge_protocol_v2_1.md, pools.py, eval_gold.py, gate.py, metrics.py, plan.md,
labels_claude.parquet, gold_candidates.json and the prereg body (canonical JSON without `hashes`). freeze() refuses to overwrite.
`prereg_ok` = every hash still matches (content, NOT mtime) and status == FROZEN.
"""
import hashlib
import json
import sys
from pathlib import Path

from pilot import config as C

PLAN = C.ROOT / "plans" / "2026-10-31-similar-problem-retrieval" / "plan.md"
LABELS_CLAUDE = C.PILOT_DIR / "labels_claude.parquet"  # P6 training labels
JUDGE_PROTOCOL = C.ROOT / "data" / "gold" / "judge_protocol_v2_1.md"
PREREG = C.RES_DIR / "prereg.json"
DRAFT = C.RES_DIR / "prereg_v2_draft.json"


HASHED = {"prereg_v2_decisions_md": C.RES_DIR / "prereg_v2_decisions.md", "judge_protocol_v2_1_md": JUDGE_PROTOCOL,
          "pools_py": C.ROOT / "pilot" / "pools.py", "eval_gold_py": C.ROOT / "pilot" / "eval_gold.py",
          "gate_py": C.ROOT / "pilot" / "gate.py", "metrics_py": C.ROOT / "pilot" / "metrics.py",
          "plan_md": PLAN, "labels_claude_parquet": LABELS_CLAUDE, "gold_candidates_json": C.GOLD_CANDS}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def body_hash(doc: dict) -> str:
    body = {k: v for k, v in doc.items() if k != "hashes"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def file_hashes() -> dict[str, str]:
    return {k: sha256_file(p) for k, p in HASHED.items()}


def freeze(draft: Path = DRAFT, out: Path = PREREG) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists: a frozen pre-registration is never overwritten")
    doc = json.loads(draft.read_text(encoding="utf-8"))
    assert doc.pop("status", "").startswith("DRAFT"), "draft must carry status DRAFT"
    doc["status"] = "FROZEN"
    doc["hashes"] = {**file_hashes(), "prereg_body_sha256": body_hash(doc)}
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc["hashes"]


def verify(prereg: Path = PREREG, files: dict[str, Path] | None = None) -> tuple[bool, list[str]]:
    """(prereg_ok, problems): all file hashes and the body hash still match the frozen values (no mtime logic)."""
    if not prereg.exists():
        return False, ["prereg.json missing"]
    doc = json.loads(prereg.read_text(encoding="utf-8"))
    h = doc.get("hashes", {})
    paths = files or HASHED
    bad = [f"{k} changed since pre-registration" for k, p in paths.items() if h.get(k) != sha256_file(p)]
    if h.get("prereg_body_sha256") != body_hash(doc):
        bad.append("prereg body changed since freezing")
    if doc.get("status") != "FROZEN":
        bad.append("status != FROZEN")
    return not bad, bad


if __name__ == "__main__":
    ok, why = verify()
    print(f"prereg_ok={ok}", "; ".join(why))
    sys.exit(0 if ok else 1)
