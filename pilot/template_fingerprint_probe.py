"""Old-dev conditional clone probe with deterministic OCR syntax fingerprints.

python -m pilot.template_fingerprint_probe
Syntax features only; no equivalence/certificate, API/GPU or eval10/eval11.
"""
from collections import Counter
import csv
from difflib import SequenceMatcher
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

from pilot import strictqwen_report as E

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/bank"
SPEC = ROOT / "research/2026-11-04-template-fingerprint-spec.md"
OUT = ROOT / "results/pilot/template_fingerprint_probe"
BASE = ["move", "intent", "plan", "surface", "z", "jac", "same_ans", "ddiff"]
EXTRA = ["math_token3_jaccard", "math_sequence_ratio", "span_count_similarity", "operator_multiset_jaccard",
         "goal_tail_char3_jaccard", "full_statement_char5_jaccard", "query_math_unknown", "candidate_math_unknown"]
THRESHOLDS = [.3, .5, .7, .8, .9, .95]
DELIMITER = re.compile(r"\$\$?|\\[()\[\]]")
NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)")
GREEK = dict(zip(["alpha", "beta", "gamma", "delta", "theta", "lambda", "mu", "phi", "omega"], "αβγδθλμφω"))
FUNCTIONS = {"sqrt", "sin", "cos", "tan", "log", "ln"}
OPERATORS = {"+", "-", "*", "/", "=", "<", ">", "<=", ">=", "!=", "+-", "-+", "^", "_", "(", ")", "{", "}", "[", "]", ",", ":", "%", "|", "'"}


def normalize_source(text):
    superscripts = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^{" + m[0].translate(superscripts) + "}", text or "")
    text = unicodedata.normalize("NFKC", text).replace("\\\\", "\\")
    return text.translate(str.maketrans({"−": "-", "–": "-", "×": "*", "÷": "/", "·": "*", "≤": "<=", "≥": ">=", "≠": "!=", "√": "\\sqrt", "π": "\\pi"}))


def erase_numbers(text):
    return re.sub(r"\s+", " ", NUMBER.sub("NUM", text.lower())).strip()


def extract_spans(text):
    spans, outside = [], []
    cursor = 0
    closing = {"$": "$", "$$": "$$", "\\(": "\\)", "\\[": "\\]"}
    while match := DELIMITER.search(text, cursor):
        outside.append(text[cursor:match.start()])
        opener = match[0]
        if opener not in closing:
            return [], text, "unmatched_closing_delimiter"
        end = DELIMITER.search(text, match.end())
        if end is None or end[0] != closing[opener]:
            return [], text, "missing_or_mismatched_math_delimiter"
        content = text[match.end():end.start()]
        if not content.strip():
            return [], text, "empty_math_span"
        spans.append(content)
        cursor = end.end()
    outside.append(text[cursor:])
    remainder = " ".join(outside)
    if not spans:
        return [], remainder, "no_delimited_math"
    if "=" in remainder:
        return spans, remainder, "unparsed_equality_outside_math"
    return spans, remainder, None


def canonical_math(spans):
    variables, tokens = {}, []
    def variable(name):
        if name not in variables:
            variables[name] = f"V{len(variables)}"
        return variables[name]
    commands = {"dfrac": "frac", "tfrac": "frac", "times": "*", "cdot": "*", "div": "/",
                "le": "<=", "leq": "<=", "ge": ">=", "geq": ">=", "ne": "!=", "neq": "!=", "pm": "+-", "mp": "-+"}
    for span_index, span in enumerate(spans):
        if span_index:
            tokens.append("SPAN")
        before = len(tokens)
        i, stack = 0, []
        while i < len(span):
            char = span[i]
            if char.isspace():
                i += 1; continue
            if char == "^":
                exponent = re.match(r"\^\s*(?:\{\s*([+-]?\d+)\s*\}|([+-]?\d+))(?![\d.])", span[i:])
                if exponent is None:
                    return None, "unsupported_exponent"
                tokens.extend(["^", "EXP:" + str(int(exponent[1] or exponent[2]))])
                i += exponent.end(); continue
            if char == "_":
                return None, "unsupported_subscript_identifier"
            if char == "\\":
                command = re.match(r"\\([A-Za-z]+|[,;! ])", span[i:])
                if command is None:
                    return None, "unsupported_command"
                name = command[1]; i += command.end()
                if name in {"left", "right", ",", ";", "!", " ", "quad", "qquad"}:
                    continue
                name = commands.get(name, name)
                if name in GREEK:
                    tokens.append(variable(GREEK[name]))
                elif name in FUNCTIONS or name == "frac":
                    if name == "sqrt" and span[i:].lstrip().startswith("["):
                        return None, "unsupported_root_index"
                    tokens.append("OP:" + name)
                elif name in {"pi", "infty", "circ"}:
                    tokens.append("CONST:" + name)
                elif name in OPERATORS:
                    tokens.append(name)
                else:
                    return None, "unsupported_command:" + name
                continue
            number = NUMBER.match(span, i)
            if number:
                value = number[0]
                tokens.append("NUM:ZERO" if not value.strip("0.") else "NUM:NONZERO")
                i = number.end(); continue
            if re.match(r"[A-Za-zα-ωΑ-Ω]", char):
                word = re.match(r"[A-Za-zα-ωΑ-Ω]+", span[i:])[0]
                if word in FUNCTIONS:
                    if word == "sqrt" and span[i+len(word):].lstrip().startswith("["):
                        return None, "unsupported_root_index"
                    tokens.append("OP:" + word)
                else:
                    tokens.extend(variable(letter) for letter in word)
                i += len(word); continue
            operator = next((op for op in ("<=", ">=", "!=", "+-", "-+") if span.startswith(op, i)), char)
            if operator not in OPERATORS:
                return None, "unsupported_character"
            if operator in "({[":
                stack.append(operator)
            elif operator in ")}]":
                if not stack or "({["[")}]".index(operator)] != stack.pop():
                    return None, "unbalanced_grouping"
            tokens.append(operator); i += len(operator)
        if stack:
            return None, "unbalanced_grouping"
        if len(tokens) == before:
            return None, "formatting_only_math_span"
    return tokens, None


def fingerprint(text):
    normalized = normalize_source(text)
    spans, remainder, reason = extract_spans(normalized)
    tokens = None
    if reason is None:
        tokens, reason = canonical_math(spans)
    return {"math_tokens": tokens, "math_reason": reason or "supported_syntax",
            "span_count": len(spans), "goal_context": erase_numbers(remainder)[-160:],
            "statement": erase_numbers(normalized)}


def grams(sequence, n):
    return {tuple(sequence[i:i+n]) for i in range(len(sequence) - n + 1)}


def jac(left, right):
    if not left or not right:
        return None
    return len(left & right) / len(left | right)


def pair_features(query, candidate):
    q, c = query["math_tokens"], candidate["math_tokens"]
    math_features = [None] * 4
    if q is not None and c is not None:
        qop = Counter(t for t in q if t in OPERATORS or t.startswith("OP:"))
        cop = Counter(t for t in c if t in OPERATORS or t.startswith("OP:"))
        union = sum((qop | cop).values())
        math_features = [jac(grams(q, 3), grams(c, 3)), SequenceMatcher(None, q, c, autojunk=False).ratio(),
                         min(query["span_count"], candidate["span_count"]) / max(query["span_count"], candidate["span_count"]),
                         sum((qop & cop).values()) / union if union else None]
    return math_features + [jac(grams(query["goal_context"], 3), grams(candidate["goal_context"], 3)),
                            jac(grams(query["statement"], 5), grams(candidate["statement"], 5)),
                            float(q is None), float(c is None)]


def clone_metrics(rows, scores, known_mask=None):
    groups = {"all": [True] * len(rows), "final_ge2": [r["final"] >= 2 for r in rows],
              "final_eq3": [r["final"] == 3 for r in rows]}
    if known_mask is not None:
        groups.update({name + "_math_known": [keep and known for keep, known in zip(mask, known_mask)] for name, mask in list(groups.items())})
    result = {}
    for name, mask in groups.items():
        ys = [r["template"] for r, keep in zip(rows, mask) if keep]
        ss = [float(s) for s, keep in zip(scores, mask) if keep]
        result[name] = {"n": len(ys), "clone_positives": sum(ys), **E.discrimination(ys, ss)}
    return result


def main():
    os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
    sys.modules["charset_normalizer"] = None
    import numpy as np
    import polars as pl
    import sklearn
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from pilot.precision_frontier import features

    submitted = E.verify_submission(ROOT, E.SUBMISSION)
    job, probe, score_paths = E.load_probe(E.JOB, E.OUTPUT)
    if probe is None or not probe["whole_job_complete"]:
        raise ValueError("cached Qwen controls incomplete")
    labels, systems, queries, label_paths = E.read_old_labels(BANK, job)
    test = [{"qid": p["qid"], "cid": p["cid"], "pair_id": p["pair_id"], **labels[p["pair_id"]]} for p in job["pairs"]]
    all_dev = pl.read_parquet(BANK / "dna/dev_pairs.parquet").to_dicts()
    qset = set(queries)
    dev = [r for r in all_dev if r["qid"] not in qset and r["cid"] not in qset]
    train = [r for r in dev if r["final"] >= 2]
    if (len(all_dev), len(dev), len(test), len(queries)) != (1425, 1413, 564, 80):
        raise ValueError("old snapshot changed")
    if {r[k] for r in train for k in ("qid", "cid")} & qset:
        raise AssertionError("held-out query endpoint leaked")
    if any(type(r["flag"]) is not bool for r in train):
        raise ValueError("unknown training clone target")
    text = dict(pl.read_parquet(BANK / "ocr_prob.parquet").select("id", "text").iter_rows())
    wanted = {r[k] for r in train + test for k in ("qid", "cid")}
    fingerprints = {i: fingerprint(text.get(i) or "") for i in wanted}
    def extra(rows):
        return np.array([[float(v) if v is not None else np.nan for v in pair_features(fingerprints[r["qid"]], fingerprints[r["cid"]])] for r in rows])
    x_train = np.column_stack([np.array([[r[f] for f in BASE] for r in train]), extra(train)])
    x_test = np.column_stack([features(test)[:, :8], extra(test)])
    y = [r["flag"] for r in train]
    if len(set(y)) != 2:
        raise ValueError("conditional clone training lacks two classes; unknown, not constant zero")
    print(f"Fitting two frozen conditional clone models: {len(train)} relevant train rows, {sum(y)} clones", flush=True)
    scores, model_details = {}, {}
    for name, width in (("baseline8", 8), ("fingerprint16", 16)):
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(),
                              LogisticRegression(C=.1, max_iter=2000, random_state=17))
        model.fit(x_train[:, :width], y)
        scores[name] = model.predict_proba(x_test[:, :width])[:, 1].tolist()
        model_details[name] = {"features": (BASE + EXTRA)[:width], "iterations": model[-1].n_iter_.tolist(),
                              "standardized_coefficients": model[-1].coef_[0].tolist(),
                              "missing_indicator_features": model[0].indicator_.features_.tolist()}
    known = [fingerprints[r["qid"]]["math_tokens"] is not None and fingerprints[r["cid"]]["math_tokens"] is not None for r in test]
    baseline = E.selection_metrics(job["pairs"], labels, systems["P"])
    results = {name: clone_metrics(test, score, known) for name, score in scores.items()}
    controls = {mode: clone_metrics(test, [probe["arms"][mode + "/clone"][r["pair_id"]]["score"] for r in test], known) for mode in E.MODES}
    index = {(r["qid"], r["cid"]): i for i, r in enumerate(test)}
    policies = []
    for model, score in scores.items():
        for threshold in THRESHOLDS:
            lists = {q: [c for c in cs if score[index[q, c]] < threshold] for q, cs in systems["P"].items()}
            removed = [index[q, c] for q, cs in systems["P"].items() for c in cs if c not in lists[q]]
            met = E.selection_metrics(job["pairs"], labels, lists)
            policies.append({"model": model, "clone_reject_threshold": threshold, **met,
                "removed_templates": sum(test[i]["template"] for i in removed),
                "removed_nontemplates": sum(not test[i]["template"] for i in removed),
                "removed_strict": sum(test[i]["strict"] for i in removed), "removed_broad": sum(test[i]["broad"] for i in removed),
                "shown_volume_retention": met["shown"] / baseline["shown"],
                "kept_pairs_math_unknown": sum(not known[index[q, c]] for q, cs in lists.items() for c in cs),
                "point90_strict_and_preserves_P_volume": met["strict_precision"] is not None and met["strict_precision"] >= .9 and met["shown"] >= baseline["shown"]})
    final3_improves = results["fingerprint16"]["final_eq3"]["auc"] > results["baseline8"]["final_eq3"]["auc"]
    relevant_improves = results["fingerprint16"]["final_ge2"]["auc"] > results["baseline8"]["final_ge2"]["auc"]
    report = {"status": "retrospective_conditional_clone_syntax_probe_no_adoption", "promoted": False,
              "human_accuracy_verified": False, "new_API_calls": 0, "new_GPU_jobs": 0,
              "train_all_dev": len(all_dev), "train_after_endpoint_exclusion": len(dev), "train_conditional_relevant": len(train),
              "train_clone_positives": sum(y), "test_pairs": len(test), "test_queries": len(queries),
              "target": "OR-template conditional on final>=2; complement is estimated not-clone given relevance",
              "training_query_endpoint_exclusion_asserted": True, "features": BASE + EXTRA, "models": model_details,
              "source_syntax_coverage": {"unique_endpoint_ids": len(wanted),
                  "reason_counts": dict(Counter(f["math_reason"] for f in fingerprints.values())),
                  "test_both_math_known": sum(known), "test_either_math_unknown": len(known) - sum(known),
                  "test_math_known_final3": sum(k and r["final"] == 3 for r, k in zip(test, known)),
                  "conditional_train_both_math_known": sum(fingerprints[r["qid"]]["math_tokens"] is not None and fingerprints[r["cid"]]["math_tokens"] is not None for r in train)},
              "clone_discrimination": results, "raw_Qwen_clone_controls": controls,
              "relevant_clone_AUC_improved": relevant_improves, "final3_clone_AUC_improved": final3_improves,
              "improvement_flags_are_sample_point_comparisons": True,
              "interpretation": "mixed small point result: no relevant AUC gain; final3 AUC rises modestly but remains below raw Qwen statement-clone control; narrow math coverage and no demonstrated 90% path",
              "baseline_P": baseline, "thresholds": THRESHOLDS, "P_only_filter_policies": policies,
              "submitted_source_provenance": submitted,
              "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "polars": pl.__version__, "sklearn": sklearn.__version__},
              "limits": ["Syntax fingerprints are not mathematical equivalence or certificates.",
                         "Unsupported/absent math is missing with indicators, not a negative match.",
                         "Training excludes either endpoint matching any eval9 query, but shared candidates/families may remain.",
                         "All-pair clone metrics are outside the model's final>=2 training condition.",
                         "Selected old dev/eval9 automatic labels and prior adaptation do not establish fresh or human accuracy.",
                         "P-only filtering preserves order and never fills removed slots; no unchanged-volume 90% claim."],
              "source_sha256": {}}
    paths = [Path(__file__), SPEC, ROOT / "tests/test_template_fingerprint_probe.py", Path(E.__file__), E.JOB, E.SUBMISSION,
             *[ROOT / p for p in E.SUBMITTED_FILES], *score_paths, *label_paths, BANK / "dna/dev_pairs.parquet", BANK / "ocr_prob.parquet",
             ROOT / "pilot/precision_frontier.py", ROOT / "bank/dna.py", ROOT / "pilot/fix_probe.py",
             BANK / "dna/dna.parquet", BANK / "dna/dna_ids.txt", BANK / "dna/dna_Z_txt.npy",
             BANK / "emb/ids.txt", BANK / "emb/Z_txt.q.npy", BANK / "emb/Z_txt.npy"]
    report["source_sha256"] = {str(p.relative_to(ROOT)).replace("\\", "/"): E.file_hash(p) for p in paths}
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    data = [{**r, "both_math_known": known[i], "query_math_reason": fingerprints[r["qid"]]["math_reason"],
             "candidate_math_reason": fingerprints[r["cid"]]["math_reason"],
             **{f: (float(v) if math.isfinite(v) else None) for f, v in zip(BASE + EXTRA, x_test[i])},
             **{name: pred[i] for name, pred in scores.items()}} for i, r in enumerate(test)]
    with OUT.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    lines = ["# Template fingerprints: conditional clone probe", "",
        "Ретроспективный CPU spike; синтаксические признаки не являются математической эквивалентностью или сертификатом. Нового inference, API/GPU и adoption нет.", "",
        f"Train: {len(all_dev)} старых dev пар → {len(dev)} после исключения eval9 query IDs на любом конце → {len(train)} relevant(final>=2), из них {sum(y)} OR-template. Eval: 564 старые пары / 80 запросов. Ровно две logistic модели C=.1; отдельного clone-all fit нет.", "",
        f"Source coverage: обе math skeletons известны у {sum(known)}/564 пар; неизвестны у {len(known)-sum(known)}. Unknown не заменяет label negative: similarities=NaN, indicators+training-only imputation. Полные причины и subset counts в JSON.", "",
        "## Clone AP / AUC", "", "| Model/control | All AP/AUC | Relevant>=2 AP/AUC | Final3 AP/AUC |", "|---|---:|---:|---:|"]
    for name, groups in {**results, **{"Qwen_" + k: v for k, v in controls.items()}}.items():
        cells = [f"{groups[g]['ap']:.4f} / {groups[g]['auc']:.4f}" if groups[g]["ap"] is not None and groups[g]["auc"] is not None else "unknown" for g in ("all", "final_ge2", "final_eq3")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"Fingerprint AUC improvement: relevant={relevant_improves}, final3={final3_improves}. Это только point comparisons на старом наборе. Итог смешанный: relevant AUC не вырос, небольшой final3 gain остаётся ниже raw Qwen statement-clone AUC; math coverage узок. Общий успех retrieval или путь к 90% не продемонстрирован. All-pair metric применяется вне условия обучения и отмечен как диагностический.", "",
        "## Только фильтр P, исходный порядок сохранён", "",
        "| Model | Reject clone>= | Shown | Strict | Broad | Removed template | Removed non-template | C1 | Unknown kept |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in policies:
        lines.append(f"| {p['model']} | {p['clone_reject_threshold']} | {p['shown']} | {p['strict']} | {p['broad']} | {p['removed_templates']} | {p['removed_nontemplates']} | {p['query_coverage']:.1%} | {p['kept_pairs_math_unknown']} |")
    lines += ["", "Baseline P: strict69/300, broad213/300. Фильтр не пополняет удалённые места; сохранение300 показов возможно только без удаления. Ни порог, ни модель не принимаются; 90% человеческой precision не подтверждены, исходная цель остаётся открытой.", "",
        "## Воспроизведение", "", "`python -m pilot.template_fingerprint_probe`", "",
        "Использованы только старые dev/eval9/OCR, cached Qwen controls и mmap rows для нужных DNA features. Нет eval10/eval11 labels. JSON содержит классы, coverage, provenance и source hashes; CSV содержит564 predictions, признаки и unknown reasons. Targeted tests выполняет этот spike; общий suite интегрирует root.", ""]
    OUT.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "both_math_known": sum(known), "relevant_AUC_improved": relevant_improves,
                      "final3_AUC_improved": final3_improves, "clone_discrimination": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
