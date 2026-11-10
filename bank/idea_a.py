"""Idea A labeling pipeline. Norm: SOLUTION_BRAIN.md section 6.

python -m bank.idea_a select             fixes the tune / check / reserve pairs once (refuses to overwrite)
python -m bank.idea_a translate SET      Russian translations (Haiku, image + OCR), resumable
python -m bank.idea_a label SET MODEL    blind labeler on the set; MODEL = haiku | sonnet; resumable
python -m bank.idea_a page SET           demo/idea_a_<SET>.html for the user; carries no strata, no old grades, no labeler output
python -m bank.idea_a score SET FILE     compares the user's answers with the labeler

Old grades pick strata only, so the sets contain positives, negatives and borders. They are never shown.
"""
import base64
import hashlib
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from bank import rerank
from bank.fetch import BANK
from pilot import config as C

OUT = BANK / "idea_a"
USAGE = OUT / "usage.jsonl"
CROPS_A = BANK / "crops_a"
TEXT_A = OUT / "text_a.parquet"
SETS = {"tune": ("eval14_a_tune", 30), "check": ("eval15_a_check", 70), "reserve": ("eval16_a_reserve", 50)}
STRATA = {"flagged_good": 0.20, "clean3": 0.25, "grade2": 0.30, "grade1": 0.20, "grade0": 0.05}
SEMESTERS = ["중1-1", "중1-2", "중2-1", "중2-2", "중3-1", "중3-2"]
MODELS = {"haiku_low": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
EFFORT = {"sonnet": "medium", "haiku_low": "low"}
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0)}
CAP_USD = 6.0
MIN_TEXT = 30
VERDICTS = ("exact", "ok", "no", "review")
RELATIONS = ("copy", "story", "apply", "none")
DIFFS = ("easier", "same", "slight", "much", "none")
YES = {"exact", "ok"}

PROMPT = """You label practice problems for a Korean middle-school maths teacher.

PURPOSE. The teacher has just taught the topic of the QUERY and wants problems for homework or the end of the lesson, so that students apply and consolidate what they learned. This is consolidation, not a stretch task. Judge the direction QUERY -> CANDIDATE only.

ASSUMED STUDENT. Knows everything up to and including the QUERY's semester and has just been taught the QUERY's topic.

FIRST name the QUERY's central skill: what the problem is meant to practise, its intention and the principle behind it, not a tool it merely uses. Example: a sequence-limit problem that uses the sum and product of roots is first of all a limit problem.

THEN for each CANDIDATE stop at the first failed step:
5 INTENTION. Do both problems ask the student to do the same kind of thing with the same kind of concept? A different topic is "no" even when the method is identical: a limit problem and a quadratic-equation problem; minimum of an expression and solving an inequality, although both complete the square. The curriculum unit is only a hint and does not decide: a linear and a quadratic function can share the intention when both ask for a constant from a given function value.
6 PRINCIPLE. Can you name precisely a substantive shared principle? These alone do NOT count: same story or objects, similar-looking formula, same unit or page, an incidental shared step such as "both subtract".
7 CENTRAL SKILL. Does the candidate consolidate the same central skill, with everything else being already-mastered background? A new step is background if it rests on the same principle as the central skill. If it needs its own separate relation, it is a new skill, so "no". A background action that becomes the main obstacle also means "no".

These do NOT prevent similarity: another story with the same relation between quantities; another technique under the same principle; a different part of the solution when the intention and a substantial fragment are shared; different difficulty. A pure change of numbers is NOT a reason for "no": judge it by the skill and mark relation=copy.
A candidate that is the same problem with the same numbers, printed in another book, is "no" with failed=5: it gives the student nothing new.

CALIBRATION
handshakes among 6 people -> segments between 6 points: exact, story (unordered pairs)
2x+3=11 -> 5x+4=19: exact, copy
rectangle minus corner 6*4-2*2 -> sum of parts 4*3+2*2: exact or ok, apply (parts and whole)
2x+3=11 -> 2x+3=x+7: ok, apply (same equal operations on both sides, now on an expression)
two pipes 6h and 3h together -> worker 1 works alone for one hour, then both, total time: no (remaining work and summed durations are a new relation)
speed = distance / time -> water per minute = volume / time: exact, story
speed and time on a bicycle -> adding morning and afternoon distances on a bicycle: no (same story, other calculation)
speed * time -> area of a rectangle: no (only the form "multiply two numbers")
quadratic f(x)=ax^2+3x-7 with f(3)=-7, find a -> linear f(x)=x/3+a with f(-3)=-5, f(b)=11, find a+b: exact, apply (substitute a function value to find a constant, done twice)
sum of 8 numbers in a table of even numbers gives an equation -> 3x3 table with equal line sums, find A: exact, apply (write table cells with a letter and form an equation from a sum condition)
incentre with a parallel line, find the false statement -> incentre with tangent lengths and the radius, find a length: ok, apply (same concept, another of its properties)
relative frequency ratios in statements -> relative frequency graph of two groups: exact, apply (same relation frequency / total)
fill in the missing monomial in a multiplication and division -> simplify products and quotients of monomials: exact, apply (same exponent rules, the reversed setup is background)
scheme whose cells are differences, form and solve a linear equation -> scheme with equal sums along each side: exact, apply (turn a rule on a diagram into a linear equation)
pairs with at least one girl among 7 -> choose one boy and two girls: exact, story (unordered selections from groups)
parameter from comparing the roots of two equations -> solve one decimal linear equation and substitute: ok, apply (a simpler related computation without the central comparison)
angles with a tangent and two circles -> exterior angle of a cyclic quadrilateral and a central angle: ok, apply (same topic, another property)
mean from a frequency table -> table with mean, variance and standard deviation: no (the mean is only a sub-step of the candidate)
statements on several kinds of solids, lines and rays -> count vertices and edges of one box: no (repeats one fragment of the query)
table and ranks with relative frequencies -> equation from the sum of frequencies and a ratio of two groups: no (another central action in the same chapter)

VERDICT: exact = the same central skill, usable as direct consolidation, even when one is easier or takes more steps. ok = suitable, but less close: the same concept of the same topic, exercising another of its properties or a different computation. no = failed a step. review = only when the problem itself is unusable: its condition is missing or cut off, so that you cannot tell what it asks. A QUERY that is only numbers or a label without a stated question is review, whatever the candidate is: do not guess the question. Do not use review for hard decisions or for an imprecise figure description: judge by the principle.
RELATION (for exact or ok, otherwise none): copy = same plan, only numbers or trivial wording change. story = same plan in another story or context. apply = same principle, but the application or technique changes.
DIFFICULTY of the candidate for this student (for exact or ok, otherwise none): easier, same, slight (slightly harder), much (much harder).
FAILED: the step number 5, 6 or 7 for no, otherwise 0.

Return exactly these lines and nothing else.
First line: SKILL<TAB>short Korean phrase naming the QUERY's central skill
Then one line per candidate: number<TAB>verdict<TAB>relation<TAB>difficulty<TAB>failed<TAB>short Korean reason naming the shared principle and what changed, or why it failed

QUERY (semester {qs}):
{q}

{c}"""

TRANSLATE = """Translate this Korean school maths problem into Russian for a reader who reads no Korean.
OCR text (may contain errors, the image below is the truth):
{t}

Rules: keep every number, formula and answer option. Write formulas in plain text. Do not solve it and add no hints. Trust the image over the OCR for every number. No remarks about the OCR. If there is a figure, describe it in one bracketed line, with its labels and values. If the problem refers to something missing from the image, add [нет: what is missing]. Output the translation only."""

_lock = threading.Lock()


def crop_path(i: str) -> Path:
    """The widened crop if the box cut through the problem, otherwise the original."""
    p = CROPS_A / f"{i}.webp"
    return p if p.exists() else BANK / "crops" / f"{i}.webp"


def hkey(*x: str) -> str:
    return hashlib.sha256("|".join(("idea-a",) + x).encode()).hexdigest()


def load_ctx() -> dict:
    items = pl.read_parquet(BANK / "items.parquet")
    ocr = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    status: dict[str, str] = {}
    if TEXT_A.exists():  # repaired text from bank.idea_a_repair: shared instruction added, cut problems re-read from the page
        ta = pl.read_parquet(TEXT_A)
        ocr |= dict(ta.select("id", "text").iter_rows())
        status = dict(ta.select("id", "status").iter_rows())
    fig = {i: d for i, h, d in pl.read_parquet(BANK / "figures.parquet").select("id", "has_figure", "description").iter_rows() if h}
    return {"sem": dict(items.select("id", "majorUnit").iter_rows()), "minor": dict(items.select("id", "minorUnit").iter_rows()),
            "wb": dict(items.select("id", "workbookId").iter_rows()), "text": ocr, "fig": fig, "status": status}


def used_uuids() -> set[str]:
    from bank.dna import all_eval_uuids
    return all_eval_uuids()


def stratum(grade: int, template: int, t2: int) -> str | None:
    if grade >= 2 and (template or t2):
        return "flagged_good"
    return {3: "clean3", 2: "grade2", 1: "grade1", 0: "grade0"}.get(grade)


def select() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for _, (d, _n) in SETS.items():
        if (BANK / d / "queries.json").exists():
            sys.exit(f"{d} exists: the sets are fixed")
    ctx, used = load_ctx(), used_uuids()
    rr = pl.read_parquet(BANK / "rerank_final.parquet").select("qid", "cid", "grade", "template", "t2", "z_rank")
    def ok(i: str) -> bool:
        return len(ctx["text"].get(i) or "") >= MIN_TEXT and (BANK / "crops" / f"{i}.webp").exists()
    by: dict[str, list[dict]] = {s: [] for s in STRATA}
    for r in rr.iter_rows(named=True):
        q, c = r["qid"], r["cid"]
        if q in used or not ok(q) or not ok(c) or ctx["sem"][c] > ctx["sem"][q] or ctx["wb"][c] == ctx["wb"][q]:
            continue
        s = stratum(r["grade"], r["template"], r["t2"])
        if s:
            by[s].append({"qid": q, "cid": c, "s": s, "sem": ctx["sem"][q], "minor": ctx["minor"][q]})
    for s in by:
        by[s].sort(key=lambda p: hkey(p["qid"], p["cid"]))
    taken: set[str] = set()
    minor_n: dict[tuple[str, str], int] = {}
    for name, (d, n) in SETS.items():
        chosen: list[dict] = []
        for s, share in STRATA.items():
            need = max(1, round(n * share))
            got = 0
            sem_i = 0
            pool = by[s]
            while got < need and pool:
                sem = SEMESTERS[sem_i % 6]
                sem_i += 1
                for k, p in enumerate(pool):
                    key = (name, p["minor"])
                    if p["sem"] == sem and p["qid"] not in taken and minor_n.get(key, 0) < max(3, n // 8):
                        chosen.append(pool.pop(k))
                        taken.add(p["qid"])
                        minor_n[key] = minor_n.get(key, 0) + 1
                        got += 1
                        break
                if sem_i > 600:
                    break
        chosen = sorted(chosen, key=lambda p: hkey("order", p["qid"]))[:n]
        (BANK / d).mkdir(parents=True, exist_ok=True)
        (BANK / d / "queries.json").write_text(json.dumps([p["qid"] for p in chosen], ensure_ascii=False, indent=0), encoding="utf-8")
        pairs = [{"pid": f"{name[0].upper()}{i + 1:03d}", "qid": p["qid"], "cid": p["cid"]} for i, p in enumerate(chosen)]
        (OUT / f"{name}_pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=0), encoding="utf-8")
        (OUT / f"{name}_strata.json").write_text(json.dumps({p["qid"] + "|" + p["cid"]: p["s"] for p in chosen}), encoding="utf-8")
        print(name, len(chosen), {s: sum(p["s"] == s for p in chosen) for s in STRATA}, {x: sum(p["sem"] == x for p in chosen) for x in SEMESTERS},
              "minor units", len({p["minor"] for p in chosen}))


def client():
    from pilot.judge_api import load_key
    import anthropic
    load_key()
    return anthropic.Anthropic(max_retries=4)


def spent() -> float:
    if not USAGE.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in USAGE.read_text(encoding="utf-8").splitlines() if x.strip())


def log_usage(kind: str, model: str, u) -> None:
    p = PRICE[model]
    usd = (u.input_tokens * p[0] + u.output_tokens * p[1]) / 1e6
    with _lock:
        with USAGE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "model": model, "in": u.input_tokens, "out": u.output_tokens, "usd": usd}) + "\n")


def text_of(m) -> str:
    return "\n".join(b.text for b in m.content if getattr(b, "type", "") == "text").strip()


def pairs_of(name: str) -> list[dict]:
    return json.loads((OUT / f"{name}_pairs.json").read_text(encoding="utf-8"))


def translate(name: str) -> None:
    f = OUT / "translations.jsonl"
    # Haiku at low effort kept an OCR misread in the tune set (T006), so later sets use Sonnet; the page takes the last line per id
    have = {r["id"] for r in map(json.loads, filter(str.strip, f.read_text(encoding="utf-8").splitlines())) if r.get("model") == MODELS["sonnet"]} if f.exists() else set()
    ctx = load_ctx()
    ids = sorted({i for p in pairs_of(name) for i in (p["qid"], p["cid"])} - have)
    print("to translate", len(ids))
    cl = client()

    def one(i: str) -> None:
        data = base64.standard_b64encode(crop_path(i).read_bytes()).decode()
        m = cl.messages.create(model=MODELS["sonnet"], max_tokens=3000, output_config={"effort": "medium"}, messages=[{"role": "user", "content": [
            {"type": "text", "text": TRANSLATE.format(t=ctx["text"].get(i) or "")},
            {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": data}}]}])
        log_usage("translate", MODELS["sonnet"], m.usage)
        t = text_of(m)
        if not t:
            raise RuntimeError(f"empty translation {i}")
        with _lock:
            with f.open("a", encoding="utf-8") as o:
                o.write(json.dumps({"id": i, "ru": t, "model": MODELS["sonnet"]}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, ids))
    print("spent", round(spent(), 4))


def problem(ctx: dict, i: str) -> str:
    return rerank.problem_text(ctx["text"].get(i), ctx["fig"].get(i))


def parse_reply(text: str, n: int) -> dict | None:
    lines = [x for x in text.replace("<TAB>", "	").splitlines() if x.strip()]
    if n == 1:
        # Sonnet at medium effort sometimes reasons around the two required lines. With one candidate its final lines are unambiguous.
        skills = [x for x in lines if x.startswith("SKILL\t")]
        rows = [x for x in lines if len(x.split("\t")) >= 6 and x.split("\t")[0].strip().isdigit()]
        lines = skills[-1:] + rows[-1:]
    if not lines or not lines[0].startswith("SKILL\t"):
        return None
    out = {"skill": lines[0].split("\t", 1)[1].strip(), "rows": {}}
    for x in lines[1:]:
        p = x.split("\t")
        if len(p) < 6 or not p[0].strip().isdigit():
            return None
        k, v, r, d, fl = int(p[0]), p[1].strip(), p[2].strip(), p[3].strip(), p[4].strip()
        r, d, fl = r if r != "-" else "none", d if d != "-" else "none", fl if fl != "-" else "0"
        if v not in VERDICTS or r not in RELATIONS or d not in DIFFS or fl not in ("0", "5", "6", "7"):
            return None
        if k in out["rows"]:  # a repeated number means the rows no longer identify their candidates
            return None
        out["rows"][k] = {"verdict": v, "relation": r, "difficulty": d, "failed": int(fl), "reason": "\t".join(p[5:]).strip()}
    if set(out["rows"]) == set(range(1, n + 1)):
        return out
    # the model sometimes copies the printed problem number; with one candidate the row is unambiguous, with several its binding would be a guess
    keys = list(out["rows"])
    if n == 1 and len(keys) == 1 and len(lines) == 2:
        out["rows"] = {i + 1: out["rows"][k] for i, k in enumerate(keys)}
        return out
    return None


def label(name: str, model_key: str) -> None:
    model = MODELS[model_key]
    f = OUT / f"{name}_label_{model_key}.jsonl"
    have = {json.loads(x)["pid"] for x in f.read_text(encoding="utf-8").splitlines() if x.strip()} if f.exists() else set()
    ctx = load_ctx()
    todo = [p for p in pairs_of(name) if p["pid"] not in have]
    if spent() >= CAP_USD:
        sys.exit("cap reached")
    print("to label", len(todo), model)
    cl = client()

    def one(p: dict) -> None:
        body = f"CANDIDATE 1 (semester {ctx['sem'][p['cid']]}):\n{problem(ctx, p['cid'])}"
        prompt = PROMPT.format(qs=ctx["sem"][p["qid"]], q=problem(ctx, p["qid"]), c=body)
        got = None
        for _ in range(3):
            m = cl.messages.create(model=model, max_tokens=4000, output_config={"effort": EFFORT[model_key]}, messages=[{"role": "user", "content": prompt}])
            log_usage(f"label_{name}", model, m.usage)
            got = parse_reply(text_of(m), 1)
            if got:
                break
        row = {"pid": p["pid"], **(got["rows"][1] if got else {"verdict": "review", "relation": "none", "difficulty": "none", "failed": 0, "reason": "PARSE_FAIL"}),
               "skill": got["skill"] if got else "", "parse_ok": bool(got)}
        with _lock:
            with f.open("a", encoding="utf-8") as o:
                o.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, todo))
    print("spent", round(spent(), 4))


PAGE = (Path(__file__).parent / "idea_a_page.html")


def page(name: str) -> None:
    ctx = load_ctx()
    tr = {}
    for x in (OUT / "translations.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            tr[r["id"]] = r["ru"]
    items = []
    for p in pairs_of(name):
        def side(i: str) -> dict:
            return {"img": base64.b64encode(crop_path(i).read_bytes()).decode(), "ru": tr[i], "sem": ctx["sem"][i], "unit": ctx["minor"][i]}
        items.append({"pid": p["pid"], "q": side(p["qid"]), "c": side(p["cid"])})
    html = PAGE.read_text(encoding="utf-8").replace("__SET__", name).replace("__DATA__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    out = C.ROOT / "demo" / f"idea_a_{name}.html"
    out.write_text(html, encoding="utf-8")
    print(out, round(out.stat().st_size / 1e6, 2), "MB", len(items), "pairs")


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(name: str, path: str) -> None:
    ans = json.loads(Path(path).read_text(encoding="utf-8"))
    ans = {a["pid"]: a for a in (ans["answers"] if isinstance(ans, dict) else ans)}
    pairs = {p["pid"]: p for p in pairs_of(name)}
    missing = sorted(set(pairs) - set(ans))
    print("user answers", len(ans), "missing", len(missing), missing[:10])
    res: dict = {"set": name, "n_user": len(ans)}
    user = {k: v for k, v in ans.items() if v.get("verdict") in VERDICTS}
    res["user_verdicts"] = {v: sum(a["verdict"] == v for a in user.values()) for v in VERDICTS}
    res["user_relations"] = {r: sum(a.get("relation") == r for a in user.values()) for r in RELATIONS}
    for mk in MODELS:
        f = OUT / f"{name}_label_{mk}.jsonl"
        if not f.exists():
            continue
        lab = {json.loads(x)["pid"]: json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()}
        ids = [k for k, v in user.items() if v["verdict"] != "review" and k in lab]  # the user's own review is settled by the user, not scored
        ua = [user[k]["verdict"] in YES for k in ids]
        # the labeler's review counts as disagreement: it scores the opposite of the user's answer
        la = [(lab[k]["verdict"] in YES) if lab[k]["verdict"] != "review" else (user[k]["verdict"] not in YES) for k in ids]
        ue = [user[k]["verdict"] == "exact" for k in ids]
        le = [lab[k]["verdict"] == "exact" for k in ids]
        false_yes = [k for k in ids if lab[k]["verdict"] in YES and user[k]["verdict"] not in YES]
        false_no = [k for k in ids if lab[k]["verdict"] == "no" and user[k]["verdict"] in YES]
        rv = [k for k in ids if lab[k]["verdict"] == "review"]
        res[mk] = {"n": len(ids), "kappa_yes_no": round(kappa(ua, la), 3), "kappa_exact": round(kappa(ue, le), 3), "user_yes_share": round(sum(ua) / max(1, len(ids)), 3), "labeler_yes_share": round(sum(la) / max(1, len(ids)), 3), "agree": round(sum(x == y for x, y in zip(ua, la)) / max(1, len(ids)), 3), "labeler_review_share": round(len(rv) / max(1, len(ids)), 3),
                   "false_yes": [{"pid": k, "user": user[k]["verdict"], "lab": lab[k]["verdict"], "reason": lab[k]["reason"], "skill": lab[k]["skill"], "comment": user[k].get("comment", "")} for k in false_yes],
                   "false_no": [{"pid": k, "user": user[k]["verdict"], "failed": lab[k]["failed"], "reason": lab[k]["reason"], "skill": lab[k]["skill"], "comment": user[k].get("comment", "")} for k in false_no],
                   "review": rv}
        print(mk, {k: res[mk][k] for k in ("n", "kappa_yes_no", "kappa_exact", "agree", "user_yes_share", "labeler_yes_share", "labeler_review_share")}, "false_yes", len(false_yes), "false_no", len(false_no))
    out = C.RES_DIR / f"idea_a_score_{name}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(res["user_verdicts"], res["user_relations"], out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "select":
        select()
    elif cmd == "translate":
        translate(sys.argv[2])
    elif cmd == "label":
        label(sys.argv[2], sys.argv[3])
    elif cmd == "page":
        page(sys.argv[2])
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
