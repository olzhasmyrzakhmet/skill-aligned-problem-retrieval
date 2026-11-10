import importlib
import importlib.util

import pytest


def module():
    assert importlib.util.find_spec("pilot.template_fingerprint_probe") is not None, "fingerprint implementation absent"
    return importlib.import_module("pilot.template_fingerprint_probe")


def test_positive_coefficients_and_variable_names_are_invariant():
    m = module()
    a = m.fingerprint(r"Solve \\(2x^{2}+3y=5\\).")
    b = m.fingerprint(r"Solve $7a^2+8b=9$.")
    assert a["math_tokens"] == b["math_tokens"]
    assert a["math_tokens"] is not None


def test_integer_exponent_change_is_visible_and_zero_is_not_nonzero():
    m = module()
    square = m.fingerprint(r"$x^2+0=0$")
    cube = m.fingerprint(r"$x^3+1=1$")
    assert "EXP:2" in square["math_tokens"]
    assert "EXP:3" in cube["math_tokens"]
    assert "NUM:ZERO" in square["math_tokens"]
    assert square["math_tokens"] != cube["math_tokens"]


def test_variable_coreference_is_shared_across_occurrences_and_spans():
    m = module()
    same = m.fingerprint(r"$x+x$ then $x=2$")
    renamed = m.fingerprint(r"$a+a$ then $a=7$")
    different = m.fingerprint(r"$x+y$ then $y=2$")
    assert same["math_tokens"] == renamed["math_tokens"]
    assert same["math_tokens"] != different["math_tokens"]
    assert same["math_tokens"].count("V0") == 3
    assert "V1" not in same["math_tokens"]


def test_same_math_with_different_goal_keeps_a_lexical_difference():
    m = module()
    a = m.fingerprint(r"$x^2+2x+1=0$ solve the roots")
    b = m.fingerprint(r"$x^2+2x+1=0$ count the roots")
    assert a["math_tokens"] == b["math_tokens"]
    assert a["goal_context"] != b["goal_context"]
    assert m.pair_features(a, b)[4] < 1


@pytest.mark.parametrize("text", ["No delimited mathematics", r"\\(x+2", r"$\\unknown{x}$", r"$x^{2+1}$", r"$x+1=0$ and x=0", r"$x+1=0$ and x＝0", r"$x_1+x_2$", r"$\\sqrt[3]{x}$", r"$\\quad$"])
def test_missing_or_unsupported_math_is_unknown_not_negative_similarity(text):
    m = module()
    unknown = m.fingerprint(text)
    known = m.fingerprint(r"$x+2=0$")
    assert unknown["math_tokens"] is None
    result = m.pair_features(unknown, known)
    assert result[:4] == [None, None, None, None]
    assert result[-2:] == [1., 0.]


def test_greek_command_and_unicode_share_the_same_variable_reference():
    tokens = module().fingerprint(r"$\\alpha+α=2$")["math_tokens"]
    assert tokens.count("V0") == 2
    assert "V1" not in tokens


def test_frac_grouping_operators_and_unary_signs_are_preserved():
    m = module()
    a = m.fingerprint(r"$\\frac{x+2}{y-3}=0$")
    b = m.fingerprint(r"$\\dfrac{a+7}{b-8}=0$")
    c = m.fingerprint(r"$\\frac{x-2}{y+3}=0$")
    assert a["math_tokens"] == b["math_tokens"]
    assert a["math_tokens"] != c["math_tokens"]
    assert "OP:frac" in a["math_tokens"]
