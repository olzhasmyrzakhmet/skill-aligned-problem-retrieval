import importlib

import pytest


def kernel():
    return importlib.import_module("pilot.rational_certificate")


@pytest.mark.parametrize("f,n,d,value", [
    ("a**2+a-6", "a**3+2*a**2-6", "a", "5"),
    ("a**2-4*a-1", "a**4-4*a**3+4*a+1", "a**2", "2"),
    ("a**2-2", "2*a", "a", "2"),
])
def test_exact_constant_rational_reduction(f, n, d, value):
    r = kernel().derive_rational_certificate("a", f, n, d)
    assert r["status"] == "verified"
    assert r["value"] == value
    assert r["reduction_valid"] and r["denominator_valid"]
    assert r["source_semantics_verified"] is False


@pytest.mark.parametrize("f,n,d", [("a**2-1", "a-1", "a-1"), ("a", "0", "a"), ("a**2-1", "1", "0")])
def test_undefined_or_noninvertible_denominator_stays_unknown(f, n, d):
    r = kernel().derive_rational_certificate("a", f, n, d)
    assert r["status"] != "verified"
    assert r["value"] is None


def test_nonconstant_value_does_not_select_a_root_branch():
    r = kernel().derive_rational_certificate("a", "a**2-2", "a", "1")
    assert r["status"] == "unsupported"
    assert r["reason"] == "nonconstant_residue"


def test_repeated_constraint_roots_keep_the_bezout_contract():
    r = kernel().derive_rational_certificate("a", "(a-1)**2", "2*a", "a")
    assert r["status"] == "verified"
    assert r["value"] == "2"


def test_real_nonexistence_and_invalid_domain_are_not_vacuous_success():
    for domain in ("real", "unknown", None, []):
        r = kernel().derive_rational_certificate("a", "a**2+1", "2", "1", domain)
        assert r["status"] != "verified"


def test_forged_reduction_is_rejected_even_with_right_answer():
    r = kernel().check_rational_certificate("a", "a**2-2", "2*a", "a", "2", "1", "a/2", "-1/2")
    assert r["status"] == "rejected"
    assert not r["reduction_valid"]


def test_forged_bezout_witness_is_rejected_even_with_valid_reduction():
    r = kernel().check_rational_certificate("a", "a**2-2", "2*a", "a", "2", "0", "0", "0")
    assert r["status"] == "rejected"
    assert not r["denominator_valid"]


@pytest.mark.parametrize("text", ["__import__('os')", "a**1000000", "(1/0)*a"])
def test_bad_polynomial_input_is_bounded_and_unknown(text):
    assert kernel().derive_rational_certificate("a", text, "1", "1")["status"] != "verified"
