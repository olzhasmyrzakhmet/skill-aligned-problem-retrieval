"""Judge a few named pairs in a small blind packet (same header as the main packets), synchronous API call.

fix_g21: judge A could not produce a clean g21 in 3 batch runs (same id repeated, another dropped); only the disputed pairs are re-judged.
third:   third pass C (claude-opus-5-5, fresh context) for pairs with |A-B| >= 2 (protocol v2.1). Written to judgments_C/c01.tsv.
"""
import re
import sys
from collections import Counter

import anthropic

from pilot.check_judgments import GOLD, LINE, check
from pilot.judge_api import load_key, parse_output

SPLIT = "\n---\n\n## "


def read_tsv(path) -> dict[str, list[str]]:
    return {ln.split("\t")[0]: ln.split("\t") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}


def all_sections() -> dict[str, str]:
    out = {}
    for p in sorted((GOLD / "packets").glob("g*.md")):
        for sec in p.read_text(encoding="utf-8").split(SPLIT)[1:]:
            out[sec.split("\n", 1)[0].strip()] = sec.rstrip().rstrip("-").rstrip()
    return out


def header() -> str:
    h = (GOLD / "packets" / "g01.md").read_text(encoding="utf-8").split(SPLIT)[0]
    return h


def packet(ids: list[str], title: str) -> str:
    secs = all_sections()
    h = re.sub(r"Write exactly \d+ lines", f"Write exactly {len(ids)} lines", header()).replace("# Judge packet g01", f"# Judge packet {title}")
    return h + "".join(SPLIT + secs[i] for i in ids) + "\n"


def call(model: str, text: str, ids: list[str]) -> list[str]:
    load_key()
    msg = anthropic.Anthropic().messages.create(model=model, max_tokens=8000, output_config={"effort": "high"},
                                                messages=[{"role": "user", "content": text}])
    lines = parse_output("".join(b.text for b in msg.content if b.type == "text"))
    got = [ln.split("\t")[0] for ln in lines]
    if sorted(got) != sorted(ids):
        sys.exit(f"bad output ids: {got} != {ids}")
    return lines


def fix_g21() -> None:
    inv = GOLD / "judgments_A" / "g21.invalid"
    pkt = GOLD / "packets" / "g21.md"
    from pilot.check_judgments import packet_ids
    ids = packet_ids(pkt)
    rows = [ln for ln in inv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cnt = Counter(ln.split("\t")[0] for ln in rows)
    disputed = [i for i in ids if cnt[i] != 1]
    print("disputed", disputed)
    new = call("claude-sonnet-5-5", packet(disputed, "g21fix"), disputed)
    keep = [ln for ln in rows if cnt[ln.split("\t")[0]] == 1 and ln.split("\t")[0] in ids]
    out = GOLD / "judgments_A" / "g21.tsv"
    out.write_text("\n".join(keep + new) + "\n", encoding="utf-8")
    errs = check(out, ids)
    if errs:
        sys.exit(f"g21 still invalid: {errs}")
    print("g21 ok,", len(keep), "kept +", len(new), "re-judged")


def third() -> None:
    a, b = {}, {}
    for f in (GOLD / "judgments_A").glob("g*.tsv"):
        a.update(read_tsv(f))
    for f in (GOLD / "judgments_B").glob("g*.tsv"):
        b.update(read_tsv(f))
    gaps = sorted(k for k in a if abs(int(a[k][1]) - int(b[k][1])) >= 2)
    print("gaps", gaps)
    if not gaps:
        return
    (GOLD / "judgments_C").mkdir(exist_ok=True)
    (GOLD / "judgments_C" / "c01.tsv").write_text("\n".join(call("claude-opus-5-5", packet(gaps, "c01"), gaps)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"fix_g21": fix_g21, "third": third}[sys.argv[1]]()
