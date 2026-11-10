"""Solution-linking check, step 3/3: find each sampled problem's solution block in the OCR'd solution pages
(solPage-1, solPage, solPage+1) by its problem number, and verify it with the DB answer.

    .venv/Scripts/python.exe solcheck_eval.py
Inputs: kaggle/solcheck/sample.json, results/solcheck/ocr.json. Output: printed summary + results/solcheck/blocks.md
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
BASE = "https://partner-image-store.example/i/{i}/w/{w}/solutions/{n:04d}.webp"
CIRCLED = {c: str(k) for k, c in enumerate("①②③④⑤⑥⑦⑧⑨", 1)}
NUM_LINE = re.compile(r"^\s*(?:\[?\s*)?(\d{1,3}(?:\s*-\s*\d{1,2})?)\s*(?:[.)\]]|번|\s|$)")


def norm(s: str) -> str:
    s = "".join(CIRCLED.get(c, c) for c in s)
    for _ in range(3):  # \frac{a}{b} / \dfrac{a}{b} -> a/b (nested up to 3 levels)
        s = re.sub(r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"\\(left|right|cdot|times)", lambda m: {"cdot": "*", "times": "*"}.get(m.group(1), ""), s)
    s = re.sub(r"\\[a-zA-Z]+|[\s{}$\\,()^]|\[정답\]|정답|답", "", s)
    return s.replace("−", "-").lower()


def split_blocks(text: str) -> list[tuple[str, str]]:
    """(number, block text) for every line that starts with a problem number."""
    lines, out, cur, buf = text.splitlines(), [], None, []
    for ln in lines:
        m = NUM_LINE.match(ln)
        if m:
            if cur is not None:
                out.append((cur, "\n".join(buf)))
            cur, buf = re.sub(r"\s", "", m.group(1)).lstrip("0") or "0", [ln]
        elif cur is not None:
            buf.append(ln)
    if cur is not None:
        out.append((cur, "\n".join(buf)))
    return out


def main() -> None:
    sample = json.loads((ROOT / "kaggle/solcheck/sample.json").read_text(encoding="utf-8"))
    ocr = json.loads((ROOT / "results/solcheck/ocr.json").read_text(encoding="utf-8"))
    stats, offsets, md = Counter(), Counter(), ["# Solution blocks found per problem\n"]
    for s in sample:
        num = re.sub(r"\s", "", s["number"]).lstrip("0") or "0"
        ans = norm(s["answer"])
        hits = []  # (offset, block, answer_in_block)
        for off in (-1, 0, 1):
            page = ocr.get(BASE.format(i=s["inst"], w=s["wb"], n=s["sol"] + off), {})
            for side in ("L", "R"):
                for n, block in split_blocks(page.get(side, "")):
                    if n == num:
                        hits.append((off, block, len(ans) > 0 and ans in norm(block)))
        good = [h for h in hits if h[2]]
        stats["problems"] += 1
        stats["any_block"] += bool(hits)
        stats["answer_verified"] += bool(good)
        stats["unique_verified"] += len(good) == 1
        stats["ambiguous_same_number"] += len(hits) > 1
        for h in good:
            offsets[h[0]] += 1
        md.append(f"\n## #{s['number']} (wb {s['wb'][:8]}, solPage {s['sol']}) answer `{s['answer']}` — "
                  f"{len(hits)} block(s), {len(good)} with answer\n")
        best = good[0] if good else (hits[0] if hits else None)
        if best:
            md.append(f"offset {best[0]:+d}\n```\n{best[1][:600]}\n```\n")
    n = stats["problems"]
    print(f"problems: {n}")
    for k in ("any_block", "answer_verified", "unique_verified", "ambiguous_same_number"):
        print(f"  {k:<24} {stats[k]:>3}  ({stats[k] / n:.0%})")
    print("  verified block offset vs solPage:", dict(offsets))
    (ROOT / "results/solcheck/blocks.md").write_text("".join(md), encoding="utf-8")
    print("details -> results/solcheck/blocks.md")


if __name__ == "__main__":
    main()
