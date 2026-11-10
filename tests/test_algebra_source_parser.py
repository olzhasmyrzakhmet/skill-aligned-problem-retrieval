import importlib
import json

import pytest


def parser():
    return importlib.import_module("pilot.algebra_source_parser")


@pytest.mark.parametrize("text", [
    r"x=0이고 $x^{2}-3x+1=0$일 때 $x^{2}+\frac{1}{x^{2}}$의 값을 구하시오.",
    r"$x^{2}-3x+1=0$이고 x=0일 때 $x^{2}+\frac{1}{x^{2}}$의 값을 구하시오.",
    r"$x^{2}-3x+1=0$의 한 근을 $x=a$라 하고 a=0일 때 $a^{2}+\frac{1}{a^{2}}$의 값을 구하시오.",
    r"$x^{2}-3x+1=0$이고 x＝0일 때 $x^{2}+\frac{1}{x^{2}}$의 값을 구하시오.",
    r"$x^{2}-3x+1=0$이고 x<0일 때 $x^{2}+\frac{1}{x^{2}}$의 값을 구하시오.",
])
def test_unparsed_extra_relation_cannot_be_silently_discarded(text):
    result = parser().formalize_ocr(text)
    assert result["status"] == "unsupported"
    assert result["reason"] == "multiple_or_ambiguous_equations"


def test_later_query_reservation_does_not_change_frozen_cohort(tmp_path):
    original = tmp_path / "data/bank/eval1/queries.json"
    original.parent.mkdir(parents=True)
    original.write_text('{"queries":["old-query"]}', encoding="utf-8")
    module = parser()
    ids, sources = module.frozen_reservation_snapshot(tmp_path, lambda: {"old-query"})
    assert ids == {"old-query"}
    later = tmp_path / "data/bank/eval12_dev/queries.json"
    later.parent.mkdir(parents=True)
    later.write_text('{"queries":["new-seen-query"]}', encoding="utf-8")
    ids2, sources2 = module.frozen_reservation_snapshot(tmp_path, lambda: pytest.fail("must use frozen IDs"))
    assert ids2 == ids and sources2 == sources


def test_changed_original_query_input_invalidates_snapshot(tmp_path):
    original = tmp_path / "data/bank/eval1/queries.json"
    original.parent.mkdir(parents=True)
    original.write_text('{"queries":["old-query"]}', encoding="utf-8")
    module = parser()
    module.frozen_reservation_snapshot(tmp_path, lambda: {"old-query"})
    original.write_text('{"queries":["altered-query"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="reservation input"):
        module.frozen_reservation_snapshot(tmp_path, lambda: set())


def test_corrupted_frozen_identifier_list_is_rejected(tmp_path):
    module = parser()
    module.frozen_reservation_snapshot(tmp_path, lambda: {"old-query"})
    path = tmp_path / "results/pilot/source_formalization_reservations.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["query_ids"] = ["changed-query"]
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="reservation identifiers"):
        module.frozen_reservation_snapshot(tmp_path, lambda: set())


def test_literal_given_equation_and_value_goal():
    r = parser().formalize_ocr(r"문제 $x^{2}-3x-5=0$ 일 때, $3x^{2}-9x$의 값을 구하시오.")
    assert r["status"] == "formalized"
    assert r["certificate"]["status"] == "verified"
    assert r["certificate"]["value"] == "15"
    assert r["source_semantics_verified"] is False


def test_explicit_root_binding_and_rational_target():
    r = parser().formalize_ocr(r"이차방정식 $x^{2}+x-6=0$의 한 근을 $x=a$라고 할 때, $a^{2}+2a-\frac{6}{a}$의 값을 구하시오.")
    assert r["status"] == "formalized"
    assert r["certificate"]["value"] == "5"


@pytest.mark.parametrize("prefix,between,suffix", [
    ("x is greater than 5 ", "일 때,", "의 값을 구하시오."),
    ("x는 오보다 크다 ", "일 때,", "의 값을 구하시오."),
    ("", "일 때, x is greater than 5 ", "의 값을 구하시오."),
    ("", "일 때, x는 오보다 크다 ", "의 값을 구하시오."),
    ("", "일 때,", "의 값을 구하시오. x is greater than 5"),
    ("", "일 때,", "의 값을 구하시오. 단 x는 오보다 크다"),
    ("Not the equation ", "일 때,", "의 값을 구하시오."),
    ("다음은 성립하지 않는 식이다 ", "일 때,", "의 값을 구하시오."),
    ("이차방정식 ", "일 때를 제외하고,", "의 값을 구하시오."),
    ("0695쌍중서술형 ", "일 때,", "의 값을 구하시오."),
])
def test_unparsed_prose_is_unknown_in_every_source_position(prefix, between, suffix):
    text = prefix + r"$x^{2}-3x-5=0$" + between + r"$3x^{2}-9x$" + suffix
    result = parser().formalize_ocr(text)
    assert result["status"] == "unsupported"
    assert result["reason"] == "unparsed_prose"


@pytest.mark.parametrize("stem", [
    "의 한 근을", "의 한 근이 양수이고 그 근을", "의 한 근을 단 양수인"
])
def test_plain_prose_cannot_be_discarded_around_root_binding(stem):
    text = r"이차방정식 $x^{2}-3x-5=0$" + stem + r"$x=a$라 할 때 x is greater than 5 $3a^{2}-9a$의 값을 구하시오."
    assert parser().formalize_ocr(text)["status"] == "unsupported"


@pytest.mark.parametrize("suffix", [
    "의 값을 구하시오. [4점]", "의 값은? ①10 ②11 ③12 ④13 ⑤15"
])
def test_closed_goal_allows_only_nonsemantic_score_or_numeric_options(suffix):
    text = r"12 이차방정식 $x^{2}-3x-5=0$일 때, $3x^{2}-9x$" + suffix
    result = parser().formalize_ocr(text)
    assert result["status"] == "formalized"
    assert result["certificate"]["value"] == "15"


def test_declared_quadratic_must_really_have_degree_two():
    text = r"이차방정식 $x-2=0$일 때 $x^{2}$의 값을 구하시오."
    result = parser().formalize_ocr(text)
    assert result["status"] == "unsupported"
    assert result["reason"] == "declared_quadratic_degree_mismatch"


@pytest.mark.parametrize("text,reason", [
    (r"$x^{2}+x-6=0$의 한 근을 $x=\alpha$라 할 때 $a^{2}+2a-\frac{6}{a}$의 값을 구하시오.", "ambiguous_variable_binding"),
    (r"$x^{2}-1=0$", "missing_explicit_value_goal"),
    (r"$x^{2}-1=0$의 두 근을 구하시오.", "missing_explicit_value_goal"),
    (r"$x^{2}-1=0$일 때 $x^{2}$와 같은 것으로 옳지 않은 것은?", "unsupported_option_goal"),
    (r"$x=1$이고 $y=2$일 때 $x+y$의 값을 구하시오.", "multiple_or_ambiguous_equations"),
    (r"$x^{2}-1=0$일 때 $x^{2$의 값을 구하시오.", "malformed_math"),
    (r"$x^{2}-1=0$일 때 $x^{2}=0$의 값을 구하시오.", "multiple_or_ambiguous_equations"),
])
def test_ambiguous_sources_are_unknown_without_repairs(text, reason):
    r = parser().formalize_ocr(text)
    assert r["status"] == "unsupported"
    assert r["reason"] == reason


def test_nested_division_keeps_the_original_domain():
    p = parser().parse_rational_latex("x/(1/x)", "x")
    r = parser().certify_parsed("x", "x", p)
    assert r["status"] != "verified"
    assert r["value"] is None


@pytest.mark.parametrize("expr", ["0*(1/x)", "(1/x)**0", "x/(1/x)"])
def test_zero_and_power_cancellation_cannot_erase_an_undefined_subexpression(expr):
    p = parser().parse_rational_latex(expr, "x")
    assert parser().certify_parsed("x", "x", p)["status"] != "verified"


def test_only_some_roots_with_defined_target_are_insufficient():
    p = parser().parse_rational_latex("(x-1)/(x-1)", "x")
    assert parser().certify_parsed("x", "x**2-1", p)["status"] != "verified"


def test_negative_power_retains_nonzero_requirement():
    p = parser().parse_rational_latex(r"x^{-2}", "x")
    assert parser().certify_parsed("x", "x-2", p)["value"] == "1/4"
    assert parser().certify_parsed("x", "x", p)["status"] != "verified"


@pytest.mark.parametrize("text", [
    r"224 대표문제 이차방정식 $x^{2}+x-6=0$ 얻근을 $x=\alpha$ 라고 할 때, $a^{2}+2a-\frac{6}{a}$의값을구하시오.",
    r"이차방정식 $x^{2}-3x-5=0$의 한 근을 $x=a$ 이차방정식 $2x^{2}+5x-6=0$의 한 근을 $x=\beta$라고 할 때, $3\alpha^{2}+4\beta^{2}-9\alpha+10\beta$의 값을 구하시오.",
    r"이차방정식 $2x^{2}-7x+4=0$의한근을 $x=a$,이차방정식 $3x^{2}-2x-2=0$의한근을 $x=b$라할때, $4a^{2}+3b^{2}-14a-2b=0$ 값을 구하시오.",
])
def test_actual_development_ocr_corruptions_are_never_repaired(text):
    assert parser().formalize_ocr(text)["status"] == "unsupported"


def test_exact_decimals_and_negative_power():
    p = parser().parse_rational_latex(r"0.5x+\frac{1}{x^{2}}", "x")
    r = parser().certify_parsed("x", "x-2", p)
    assert r["status"] == "verified"
    assert r["value"] == "5/4"


@pytest.mark.parametrize("expr", [r"\sqrt{x}", "__import__('os')", "x**10000", r"\frac{x}{", "x/0"])
def test_unsupported_latex_is_bounded(expr):
    with pytest.raises(ValueError):
        parser().parse_rational_latex(expr, "x")
