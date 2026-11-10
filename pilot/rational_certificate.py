"""Bounded exact rational-value witnesses; no OCR or relevance inference."""
from __future__ import annotations

import sympy as sp

from pilot.algebra_certificate_spike import bounded_polynomial as bounded
from pilot.algebra_certificate_spike import parse_polynomial


def _base() -> dict:
    return {"status": "unsupported", "reason": None, "value": None,
            "reduction_valid": False, "denominator_valid": False,
            "source_semantics_verified": False, "strategy_relevance_verified": False}


def _preconditions(f: sp.Poly, d: sp.Poly, root_domain: str) -> None:
    if not isinstance(root_domain, str) or root_domain not in {"real", "complex"}:
        raise ValueError("unsupported_root_domain")
    if f.is_ground:
        raise ValueError("constraint_must_be_nonconstant")
    if d.is_zero:
        raise ValueError("zero_denominator")
    if root_domain == "real" and not f.count_roots(-sp.oo, sp.oo):
        raise ValueError("inconsistent_real_constraint")


def _check(f: sp.Poly, n: sp.Poly, d: sp.Poly, r: sp.Poly, h: sp.Poly,
           u: sp.Poly, v: sp.Poly, root_domain: str) -> dict:
    result = _base()
    try:
        _preconditions(f, d, root_domain)
        if not r.is_ground:
            raise ValueError("nonconstant_residue")
        reduction = bounded(bounded(n - bounded(r * d)) - bounded(h * f))
        bezout = bounded(bounded(d * u) + bounded(f * v) - f.one)
        result.update(reduction_valid=bool(reduction.is_zero), denominator_valid=bool(bezout.is_zero))
        result["witness"] = {"constraint": str(f.as_expr()), "numerator": str(n.as_expr()),
                             "denominator": str(d.as_expr()), "constant": str(r.as_expr()),
                             "multiplier": str(h.as_expr()), "inverse": str(u.as_expr()),
                             "bezout_constraint_multiplier": str(v.as_expr()),
                             "reduction_residual": str(reduction.as_expr()),
                             "bezout_residual": str(bezout.as_expr()), "root_domain": root_domain}
        if reduction.is_zero and bezout.is_zero:
            result.update(status="verified", reason="exact_constant_and_invertible_denominator", value=str(r.as_expr()))
        else:
            result.update(status="rejected", reason="invalid_reduction_or_bezout_witness")
    except ValueError as exc:
        result["reason"] = str(exc)
    return result


def check_rational_certificate(variable: str, constraint: str, numerator: str, denominator: str,
                               constant: str, multiplier: str, inverse: str,
                               bezout_constraint_multiplier: str, root_domain: str = "real") -> dict:
    """Check supplied exact witnesses without trusting a claimed answer."""
    try:
        parsed = [parse_polynomial(t, variable) for t in
                  (constraint, numerator, denominator, constant, multiplier, inverse, bezout_constraint_multiplier)]
        return _check(*parsed, root_domain)
    except ValueError as exc:
        return dict(_base(), reason=str(exc))


def derive_parsed_rational_certificate(f: sp.Poly, n: sp.Poly, d: sp.Poly,
                                       root_domain: str = "real") -> dict:
    """Find a bounded certificate by quotient-ring arithmetic, never solving roots."""
    try:
        f, n, d = [bounded(p) for p in (f, n, d)]
        _preconditions(f, d, root_domain)
        u, v, gcd = sp.gcdex(d, f)
        if not gcd.is_ground or gcd.is_zero:
            raise ValueError("denominator_not_invertible_mod_constraint")
        u = bounded(u.mul_ground(1 / gcd.as_expr()))
        v = bounded(v.mul_ground(1 / gcd.as_expr()))
        r = bounded(bounded(n * u).rem(f))
        if not r.is_ground:
            raise ValueError("nonconstant_residue")
        h, residual = sp.div(bounded(n - bounded(r * d)), f)
        h, residual = bounded(h), bounded(residual)
        if not residual.is_zero:
            raise ValueError("derived_nonzero_residual")
        return _check(f, n, d, r, h, u, v, root_domain)
    except ValueError as exc:
        return dict(_base(), reason=str(exc))


def derive_rational_certificate(variable: str, constraint: str, numerator: str, denominator: str,
                                root_domain: str = "real") -> dict:
    """Parse bounded QQ polynomials and derive an exact constant certificate."""
    try:
        f, n, d = [parse_polynomial(t, variable) for t in (constraint, numerator, denominator)]
        return derive_parsed_rational_certificate(f, n, d, root_domain)
    except ValueError as exc:
        return dict(_base(), reason=str(exc))
