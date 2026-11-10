"""Validate judge TSV outputs against their packets: python -m pilot.check_judgments [--dirs A B H adv]
Line format: pair_id<TAB>grade(0-3)<TAB>isomorph(0/1)<TAB>copy(0/1)<TAB>reason. Read-only; prints one status line per packet."""
import argparse
import re

from pilot import config as C

GOLD = C.ROOT / "data" / "gold"
PID = re.compile(r"^## ([PA][0-9a-f]+)\s*$", re.M)  # P = gold pair, A = adversarial pair
LINE = re.compile(r"^([PA][0-9a-f]+)\t([0-3])\t([01])\t([01])\t\S.*$")


def packet_ids(path) -> list[str]:
    return PID.findall(path.read_text(encoding="utf-8"))


def check(tsv, ids: list[str]) -> list[str]:
    """Problems found in one output file (empty = valid)."""
    if not tsv.exists():
        return ["missing"]
    got, errs = [], []
    for n, raw in enumerate(tsv.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        m = LINE.match(raw)
        if not m:
            errs.append(f"bad line {n}")
        else:
            got.append(m.group(1))
    if len(got) != len(set(got)):
        errs.append("duplicate pair_id")
    miss, extra = set(ids) - set(got), set(got) - set(ids)
    if miss:
        errs.append(f"{len(miss)} pairs missing")
    if extra:
        errs.append(f"{len(extra)} unknown pairs")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["A", "B", "H", "adv", "adv_B"])
    a = ap.parse_args()
    srcs = {"A": ("packets", "g*.md"), "B": ("packets", "g*.md"), "H": ("packets_h", "h*.md"), "adv": ("packets", "adv.md"), "adv_B": ("packets", "adv.md")}
    for d in a.dirs:
        sub, pat = srcs[d]
        ok = done = 0
        pkts = sorted((GOLD / sub).glob(pat))
        for p in pkts:
            errs = check(GOLD / f"judgments_{d}" / f"{p.stem}.tsv", packet_ids(p))
            if errs != ["missing"]:
                done += 1
                ok += not errs
                if errs:
                    print(f"{d}/{p.stem}: {'; '.join(errs)}")
        print(f"{d}: {ok} valid of {done} written, {len(pkts)} packets")


if __name__ == "__main__":
    main()
