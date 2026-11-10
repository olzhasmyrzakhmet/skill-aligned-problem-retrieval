"""Conservative OCR-to-algebra development spike; unsupported is unknown.

python -m pilot.algebra_source_parser
No model, API, answers, judgments, or production writes.
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import sympy as sp

from pilot.algebra_certificate_spike import MAX_AST_NODES, MAX_DEGREE, MAX_EXPRESSION_LENGTH
from pilot.algebra_certificate_spike import bounded_polynomial as bounded
from pilot.rational_certificate import derive_parsed_rational_certificate

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "research/2026-11-04-source-formalization-spec.md"
SPAN = re.compile(r"\$(.*?)\$|\\\((.*?)\\\)", re.S)
GOAL = re.compile(r"값(?:을구하시오|을구하여라|은[?？]|을구하면|을구하라)")
TOKEN = re.compile(r"\d+(?:\.\d+)?|alpha|beta|[a-zA-Z]|\*\*|[+\-*/()]")
PREFIX = re.compile(r"(?:\d+[.:]?|문제|이차방정식|방정식)*")
NUMERIC_OPTION = r"[+-]?\d+(?:\.\d+)?"
SUFFIX = re.compile(
    r"(?:의)?값(?:을구하시오|을구하여라|은[?？]|을구하면|을구하라)[.?!？]?"
    r"(?:\[\d+점\])?"
    + r"(?:" + "".join(mark + NUMERIC_OPTION for mark in "①②③④⑤") + r")?[.?!？]?"
)


def closed_prose_stem(text: str, spans: list) -> str:
    """Reject every prose fragment outside the explicitly supported stem."""
    compact = lambda part: re.sub(r"\s+", "", part)
    prefix = compact(text[:spans[0].start()])
    suffix = compact(text[spans[-1].end():])
    if not PREFIX.fullmatch(prefix) or not SUFFIX.fullmatch(suffix):
        raise ValueError("unparsed_prose")
    if len(spans) == 2:
        links = [compact(text[spans[0].end():spans[1].start()])]
        allowed = [re.fullmatch(r"일때,?", links[0])]
    else:
        links = [compact(text[spans[i].end():spans[i+1].start()]) for i in (0, 1)]
        allowed = [re.fullmatch(r"의한근(?:을|이)", links[0]),
                   re.fullmatch(r"(?:라(?:고)?할때|일때),?", links[1])]
    if not all(allowed):
        raise ValueError("unparsed_prose")
    return prefix


def _latex(text: str) -> str:
    if not isinstance(text, str) or len(text) > MAX_EXPRESSION_LENGTH:
        raise ValueError("expression_length_limit")
    text = text.replace("α", "alpha").replace("β", "beta").replace("−", "-")
    for old, new in ((r"\alpha", "alpha"), (r"\beta", "beta"),
                     (r"\left", ""), (r"\right", ""), (r"\times", "*"),
                     (r"\cdot", "*"), (r"\div", "/")):
        text = text.replace(old, new)

    def group(pos):
        if pos >= len(text) or text[pos] != "{":
            raise ValueError("malformed_math")
        depth, start = 1, pos + 1
        pos += 1
        while pos < len(text) and depth:
            depth += (text[pos] == "{") - (text[pos] == "}")
            pos += 1
        if depth:
            raise ValueError("malformed_math")
        return text[start:pos-1], pos

    # Recursive bounded replacement retains every explicit fraction.
    while match := re.search(r"\\(?:dfrac|tfrac|frac)", text):
        left, end = group(match.end())
        right, end = group(end)
        replacement = "((" + _latex(left) + ")/(" + _latex(right) + "))"
        text = text[:match.start()] + replacement + text[end:]
    text = text.replace("^", "**").replace("{", "(").replace("}", ")")
    text = re.sub(r"\s+", "", text)
    tokens = TOKEN.findall(text)
    if "".join(tokens) != text or not tokens:
        raise ValueError("unsupported_latex")
    expanded = []
    for token in tokens:
        if "." in token:
            whole, fractional = token.split(".")
            token = f"({int(whole + fractional)}/{10**len(fractional)})"
        if expanded:
            previous = expanded[-1]
            left_atom = previous[-1].isalnum() or previous[-1] == ")"
            right_atom = token[0].isalnum() or token[0] == "("
            if left_atom and right_atom:
                expanded.append("*")
        expanded.append(token)
    return "".join(expanded)


def parse_rational_latex(text: str, variable: str) -> tuple[sp.Poly, sp.Poly]:
    """Parse QQ rational arithmetic, retaining domains before cancellation."""
    if variable not in {"alpha", "beta"} and not re.fullmatch(r"[a-zA-Z]", variable):
        raise ValueError("unsupported_variable")
    try:
        tree = ast.parse(_latex(text), mode="eval")
    except SyntaxError as exc:
        raise ValueError("malformed_math") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError("expression_node_limit")
    x = sp.Symbol(variable)
    one = sp.Poly(1, x, domain=sp.QQ)

    def multiply(*factors):
        value = one
        for factor in factors:
            if value.total_degree() + factor.total_degree() > MAX_DEGREE:
                raise ValueError("polynomial_degree_limit")
            value = bounded(value * factor)
        return value

    def power(value, exponent):
        if value.total_degree() * exponent > MAX_DEGREE:
            raise ValueError("polynomial_degree_limit")
        return bounded(value**exponent)

    def pair(n, d):
        n, d = bounded(n), bounded(d)
        if d.is_zero:
            raise ValueError("zero_denominator")
        return n, d

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**9:
            return sp.Poly(node.value, x, domain=sp.QQ), one
        if isinstance(node, ast.Name):
            if node.id != variable:
                raise ValueError("ambiguous_variable_binding")
            return sp.Poly(x, x, domain=sp.QQ), one
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            n, d = visit(node.operand)
            return (n, d) if isinstance(node.op, ast.UAdd) else (-n, d)
        if not isinstance(node, ast.BinOp):
            raise ValueError("unsupported_rational_node")
        n1, d1 = visit(node.left)
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            sign = 1
            if isinstance(exponent, ast.UnaryOp) and isinstance(exponent.op, ast.USub):
                sign, exponent = -1, exponent.operand
            if not isinstance(exponent, ast.Constant) or type(exponent.value) is not int:
                raise ValueError("unsupported_exponent")
            e = sign * exponent.value
            if not -MAX_DEGREE <= e <= MAX_DEGREE:
                raise ValueError("polynomial_degree_limit")
            if e == 0:
                if not n1.is_ground or n1.is_zero:
                    raise ValueError("unsupported_zero_power")
                return pair(d1, d1)
            if e < 0:
                # Extra d1 retains the domain of the base before reciprocal.
                return pair(power(d1, -e+1), multiply(power(n1, -e), d1))
            return pair(power(n1, e), power(d1, e))
        n2, d2 = visit(node.right)
        if isinstance(node.op, ast.Add):
            return pair(bounded(multiply(n1, d2) + multiply(n2, d1)), multiply(d1, d2))
        if isinstance(node.op, ast.Sub):
            return pair(bounded(multiply(n1, d2) - multiply(n2, d1)), multiply(d1, d2))
        if isinstance(node.op, ast.Mult):
            return pair(multiply(n1, n2), multiply(d1, d2))
        if isinstance(node.op, ast.Div):
            # d2 remains in the final denominator: nested undefinedness survives.
            return pair(multiply(n1, d2, d2), multiply(d1, n2, d2))
        raise ValueError("unsupported_rational_operation")
    return visit(tree.body)


def certify_parsed(variable: str, constraint: str, target: tuple[sp.Poly, sp.Poly]) -> dict:
    f, denominator = parse_rational_latex(constraint, variable)
    if not denominator.is_ground:
        raise ValueError("constraint_must_be_polynomial")
    f = bounded(f.mul_ground(1 / denominator.as_expr()))
    return derive_parsed_rational_certificate(f, *target)


def formalize_ocr(text: str) -> dict:
    """Recognize only the frozen explicit one-equation/value-goal grammar."""
    result = {"status": "unsupported", "reason": None, "source_semantics_verified": False,
              "human_relevance_verified": False, "context_completeness": "unverified"}
    try:
        compact = re.sub(r"\s+", "", text)
        if re.search(r"옳|거짓|참인|아닌|않은|맞는", compact):
            raise ValueError("unsupported_option_goal")
        if not GOAL.search(compact):
            raise ValueError("missing_explicit_value_goal")
        spans = list(SPAN.finditer(text))
        if len(spans) not in (2, 3):
            raise ValueError("multiple_or_ambiguous_equations")
        expressions = [m.group(1) if m.group(1) is not None else m.group(2) for m in spans]
        if any(expr.count("{") != expr.count("}") for expr in expressions):
            raise ValueError("malformed_math")
        # No extra math delimiters may be silently ignored.
        remainder = SPAN.sub("", text)
        if "$" in remainder or r"\(" in remainder or r"\)" in remainder:
            raise ValueError("malformed_math")
        if re.search(r"[=＝<>≤≥≠]", remainder):
            raise ValueError("multiple_or_ambiguous_equations")
        if expressions[0].count("=") != 1 or "=" in expressions[-1]:
            raise ValueError("multiple_or_ambiguous_equations")
        if re.search(r"허수|복소|두근|근의합|근의차", compact):
            raise ValueError("unsupported_goal_or_domain")
        left, right = expressions[0].split("=")
        left_names = set(re.findall(r"alpha|beta|[a-zA-Z]", _latex(left)))
        right_names = set(re.findall(r"alpha|beta|[a-zA-Z]", _latex(right)))
        variables = left_names | right_names
        if len(variables) != 1:
            raise ValueError("ambiguous_variable_binding")
        source_var = next(iter(variables)); variable = source_var
        constraint = f"({left})-({right})"
        between = re.sub(r"\s+", "", text[spans[0].end():spans[-1].start()])
        suffix = re.sub(r"\s+", "", text[spans[-1].end():])
        if not GOAL.search(suffix):
            raise ValueError("missing_explicit_value_goal")
        if len(spans) == 3:
            binder = re.sub(r"\s+", "", expressions[1])
            binder = binder.replace(r"\alpha", "alpha").replace(r"\beta", "beta").replace("α", "alpha").replace("β", "beta")
            match = re.fullmatch(r"([a-zA-Z]|alpha|beta)=([a-zA-Z]|alpha|beta)", binder)
            if not match or match[1] != source_var or "한근" not in compact:
                raise ValueError("multiple_or_ambiguous_equations")
            variable = match[2]
            f_n, f_d = parse_rational_latex(constraint, source_var)
            new_symbol = sp.Symbol(variable)
            f_n = sp.Poly.from_dict(f_n.as_dict(), new_symbol, domain=sp.QQ)
            f_d = sp.Poly.from_dict(f_d.as_dict(), new_symbol, domain=sp.QQ)
        else:
            if "근" in between or "일때" not in between:
                raise ValueError("ambiguous_variable_binding")
            f_n, f_d = parse_rational_latex(constraint, variable)
        prefix = closed_prose_stem(text, spans)
        if not f_d.is_ground:
            raise ValueError("constraint_must_be_polynomial")
        f = bounded(f_n.mul_ground(1 / f_d.as_expr()))
        if "이차방정식" in prefix and f.total_degree() != 2:
            raise ValueError("declared_quadratic_degree_mismatch")
        n, d = parse_rational_latex(expressions[-1], variable)
        certificate = derive_parsed_rational_certificate(f, n, d)
        result.update(status="formalized", reason="frozen_explicit_grammar", variable=variable,
                      constraint=str(f.as_expr()), target_numerator=str(n.as_expr()),
                      target_denominator=str(d.as_expr()), target_kind="polynomial" if d.is_ground else "rational",
                      certificate=certificate)
    except (ValueError, TypeError) as exc:
        result["reason"] = str(exc)
    return result


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_reservation_snapshot(root: Path, reserved_ids_factory):
    """Keep this development cohort fixed when newly inspected IDs are reserved."""
    snapshot = root / "results/pilot/source_formalization_reservations.json"
    if not snapshot.exists():
        paths = sorted((root / "data/bank").glob("eval*/queries.json"))
        ids = sorted(reserved_ids_factory())
        fixed = [root / name for name in ("data/bank/items.parquet", "data/bank/ocr_prob.parquet", "bank/reserved.py", "bank/dna.py")]
        body = {"schema_version": 1, "query_ids": ids,
                "query_ids_sha256": hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest(),
                "source_query_sha256": {p.relative_to(root).as_posix(): _sha(p) for p in paths},
                "fixed_scope_sha256": {p.relative_to(root).as_posix(): _sha(p) for p in fixed if p.is_file()},
                "scope_note": "Initial development cohort; later query reservation files do not alter this replay. Future fresh-query selection still uses all current reservation files."}
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open("x", encoding="utf-8") as stream:
            json.dump(body, stream, ensure_ascii=False, indent=2)
    body = json.loads(snapshot.read_text(encoding="utf-8"))
    ids = body.get("query_ids")
    if body.get("schema_version") != 1 or not isinstance(ids, list) or any(not isinstance(i, str) for i in ids) or ids != sorted(set(ids)):
        raise ValueError("invalid frozen reservation identifiers")
    if hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest() != body.get("query_ids_sha256"):
        raise ValueError("frozen reservation identifiers changed")
    query_hashes = body.get("source_query_sha256", {})
    for name in query_hashes:
        parts = Path(name).parts
        if len(parts) != 4 or parts[:2] != ("data", "bank") or not parts[2].startswith("eval") or parts[3] != "queries.json":
            raise ValueError("invalid reservation input path")
    for name, expected in {**query_hashes, **body.get("fixed_scope_sha256", {})}.items():
        path = root / name
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"frozen reservation input changed: {name}")
    return set(ids), [snapshot, *[root / name for name in query_hashes]]


def main() -> None:
    # Optional native charset extension crashes on this Windows ARM64 host.
    # This process-local import choice does not modify any installed package.
    import os
    import sys
    sys.modules["charset_normalizer"] = None
    os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
    import polars as pl
    from bank.dna import all_eval_uuids
    from bank.reserved import reserved_workbooks
    from bank.source_context import context_bundle

    bank = ROOT / "data/bank"
    ocr_path, items_path = bank / "ocr_prob.parquet", bank / "items.parquet"
    audit_path = ROOT / "results/pilot/certificate_candidate_audit.json"
    ocr = dict(pl.read_parquet(ocr_path, columns=["id", "text"]).iter_rows())
    items = pl.read_parquet(items_path, columns=["id", "workbookId", "page", "number", "majorUnit", "minorUnit"]).to_dicts()
    by_id = {item["id"]: item for item in items}
    if len(by_id) != len(items) or len(ocr) != pl.read_parquet(ocr_path, columns=["id"]).height:
        raise ValueError("duplicate bank or OCR identifiers")
    reserved_queries, reservation_sources = frozen_reservation_snapshot(ROOT, all_eval_uuids)
    reserved_wb = reserved_workbooks([item["workbookId"] for item in items])
    # This audit is already development evidence, not a new query holdout.
    development_ids = [case["id"] for case in json.loads(audit_path.read_text(encoding="utf-8"))["observed_cases"]]
    fixtures = [{"id": pid, **formalize_ocr(ocr.get(pid) or "")} for pid in development_ids]
    excluded_query = excluded_wb = missing_ocr = 0
    records, reasons, certificate_reasons = [], Counter(), Counter()
    for item in sorted(items, key=lambda i: i["id"]):
        pid = item["id"]
        if pid in reserved_queries:
            excluded_query += 1
            continue
        if item["workbookId"] in reserved_wb:
            excluded_wb += 1
            continue
        text = ocr.get(pid)
        if not text:
            missing_ocr += 1
            continue
        result = formalize_ocr(text)
        reasons[result["reason"]] += 1
        if result["status"] == "formalized":
            certificate_reasons[result["certificate"]["reason"]] += 1
            records.append({"id": pid, "ocr_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                            "majorUnit": item["majorUnit"], "minorUnit": item["minorUnit"], **result})
    verified = [r for r in records if r["certificate"]["status"] == "verified"]
    selected = sorted(verified, key=lambda r: hashlib.sha256(f"source-formalization-v1|{r['id']}".encode()).hexdigest())[:8]
    samples = []
    for row in selected:
        bundle = context_bundle(by_id[row["id"]], bank)
        samples.append({**row, "audit_selection_key": hashlib.sha256(f"source-formalization-v1|{row['id']}".encode()).hexdigest(),
                        "source_bundle": bundle, "ocr": ocr[row["id"]], "visual_audit_status": "awaiting_root_audit"})
    evaluated = sum(reasons.values())
    sources = [ocr_path, items_path, audit_path, SPEC, Path(__file__), ROOT / "pilot/rational_certificate.py",
               ROOT / "pilot/algebra_certificate_spike.py", ROOT / "tests/test_rational_certificate.py",
               ROOT / "tests/test_algebra_source_parser.py", ROOT / "bank/source_context.py",
               ROOT / "bank/dna.py", ROOT / "bank/reserved.py", *reservation_sources]
    report = {"status": "development_candidate_syntax_recognition_not_retrieval_evaluation", "grammar_version": "source-formalization-v1-closed-prose-narrowing",
              "bank_items": len(items), "excluded_reserved_query_ids": excluded_query,
              "excluded_reserved_workbook_items_after_queries": excluded_wb, "missing_ocr_after_exclusions": missing_ocr,
              "evaluated_ocr_items": evaluated, "formalized": len(records), "constant_certificates": len(verified),
              "candidate_syntax_recognition_rate": len(records) / evaluated if evaluated else None,
              "parsed_object_certificate_rate": len(verified) / evaluated if evaluated else None,
              "formalization_reason_counts": dict(reasons), "certificate_reason_counts": dict(certificate_reasons),
              "target_kind_counts": dict(Counter(r["target_kind"] for r in records)),
              "verified_target_kind_counts": dict(Counter(r["target_kind"] for r in verified)),
              "development_fixture_results": fixtures, "records": records, "visual_audit_samples": samples,
              "new_API_calls": 0, "new_GPU_jobs": 0, "answer_keys_used": False, "judgments_used": False,
              "source_semantics_verified": False, "human_relevance_verified": False, "production_changed": False,
              "recognition_scope": "Candidate syntax only; closed prose grammar narrows the initial development pass after counterexamples, not a fresh validation. Source correctness remains a separate visual audit.",
              "reservation_scope": "Initial query/workbook/OCR cohort frozen in source_formalization_reservations.json; later development reservations do not alter this historical experiment.",
              "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): _sha(p) for p in sources},
              "limits": ["Formal verification certifies the parsed object, not OCR correctness or intended strategy.",
                         "Unrecognized and nonconstant cases remain unknown; they are not incorrect or irrelevant.",
                         "Literal grammar rejects OCR repairs, missing inherited goals and multi-constraint tasks.",
                         "QQ quotient-ring constant certificates are sufficient, not complete, for root-wise constant values.",
                         "Every nested division domain is retained conservatively, reducing recognition coverage.",
                         "Fresh reserved query IDs/workbooks are excluded; no eval10/eval11 judgments were accessed.",
                         "Up to eight deterministic source crops require a separate visual audit by root; parser status always remains source-unverified.",
                         "No conclusion about retrieval precision, clone boundary or90% follows."]}
    out = ROOT / "results/pilot/source_formalization"
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with out.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "majorUnit", "minorUnit", "variable", "constraint", "target_numerator", "target_denominator", "target_kind", "certificate_status", "certificate_reason", "value"])
        writer.writeheader()
        for row in records:
            writer.writerow({**{key: row[key] for key in writer.fieldnames if key in row},
                             "certificate_status": row["certificate"]["status"], "certificate_reason": row["certificate"]["reason"],
                             "value": row["certificate"]["value"]})
    lines = ["# Проверка автоматической формализации исходных задач", "",
             "Фиксированная консервативная грамматика OCR; точные рациональные сертификаты. Это development spike, не оценка retrieval или человеческой полезности.", "",
             f"Банк: {len(items)}; исключено {excluded_query} reserved query IDs, затем {excluded_wb} задач reserved workbooks. После исключений без OCR: {missing_ocr}. Проверено {evaluated} OCR.", "",
             f"Кандидатная синтаксическая грамматика распознала {len(records)}/{evaluated} OCR; для их распознанных математических объектов получено {len(verified)} сертификатов постоянного значения. Этот счётчик не подтверждает верность чтения исходных условий; отдельный визуальный аудит принадлежит root.", "",
             "После контрпримеров грамматика сужена: весь текст вне формул должен принадлежать закрытому шаблону, любое иное условие словами возвращает unsupported. Это исправление после development-прогона, не новая независимая валидация.", "",
             f"Типы распознанных целей: {dict(Counter(r['target_kind'] for r in records))}. Типы сертифицированных: {dict(Counter(r['target_kind'] for r in verified))}.", "",
             "## Причины остановки/распознавания", "", *[f"- {k}: {v}" for k, v in sorted(reasons.items())], "",
             "## Сертификаты", "", *[f"- {k}: {v}" for k, v in sorted(certificate_reasons.items())], "",
             "## Двенадцать ранее просмотренных development-источников", "",
             "| ID | OCR-формализация | Причина | Математический сертификат |", "|---|---|---|---|"]
    for row in fixtures:
        cert = row.get("certificate", {})
        lines.append(f"| {row['id']} | {row['status']} | {row['reason']} | {cert.get('status', 'unknown')} / {cert.get('value')} |")
    lines += ["", "## Детерминированные источники для отдельного визуального аудита", "", "Отбор не более восьми: ascending SHA256(source-formalization-v1|id), только constant-certified OCR. Root проверяет crop/page в отдельном артефакте; замены по удобству не допускаются. После narrowing остаётся подмножество прежней development-выборки.", ""]
    for row in samples:
        lines.append(f"- {row['id']}: parsed ({row['target_numerator']}) / ({row['target_denominator']}) при {row['constraint']}=0; value={row['certificate']['value']}; **source unverified**.")
    lines += ["", "## Ограничения", "", *[f"- {s}" for s in report["limits"]], "",
              "Воспроизведение: `.venv-ml/Scripts/python.exe -X utf8 -m pilot.algebra_source_parser`. Исходные исключения зафиксированы в source_formalization_reservations.json: последующая резервация просмотренных примеров не меняет этот исторический cohort. Метки, ответы и production не используются и не изменяются. Source SHA256 и полные сертификаты записаны в JSON.", ""]
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("evaluated_ocr_items", "formalized", "constant_certificates", "target_kind_counts", "verified_target_kind_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
