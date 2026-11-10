"""CPU-only, bounded proof-certificate experiment for observed problem 514.

Run from the repository root with .venv-ml/Scripts/python.exe.
Only the two algebra_certificate_spike result artifacts are written.
No retrieval labels, image recognition, API, training, or root values are inferred.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

import sympy as sp


MAX_DEGREE = 8
MAX_AST_NODES = 96
MAX_EXPRESSION_LENGTH = 256
MAX_COEFFICIENT_BITS = 4096


def bounded_polynomial(poly: sp.Poly) -> sp.Poly:
    """Bound outputs of each exposed polynomial operation before reuse."""
    if poly.total_degree() > MAX_DEGREE:
        raise ValueError("polynomial_degree_limit")
    for coefficient in poly.coeffs():
        if max(abs(int(coefficient.p)).bit_length(), int(coefficient.q).bit_length()) > MAX_COEFFICIENT_BITS:
            raise ValueError("coefficient_bit_limit")
    return poly


def parse_polynomial(text: str, variable: str) -> sp.Poly:
    """Parse a small QQ polynomial without eval/sympify on input strings."""
    return parse_goal_polynomial(text, (variable,))


def parse_goal_polynomial(text: str, variables) -> sp.Poly:
    """Same bounded syntax; at most two named variables bind the full goal."""
    if not isinstance(variables, (tuple, list)) or not 1 <= len(variables) <= 2:
        raise ValueError("unsupported_goal_variables")
    if any(not isinstance(variable, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,15}", variable)
           for variable in variables):
        raise ValueError("unsupported_variable")
    if len(set(variables)) != len(variables):
        raise ValueError("unsupported_goal_variables")
    if not isinstance(text, str) or len(text) > MAX_EXPRESSION_LENGTH:
        raise ValueError("expression_length_limit")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError("unsupported_expression_syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError("expression_node_limit")
    symbols = tuple(sp.Symbol(variable) for variable in variables)
    by_name = {str(symbol): symbol for symbol in symbols}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            if abs(node.value) > 10**9:
                raise ValueError("integer_literal_limit")
            return bounded_polynomial(sp.Poly(node.value, *symbols, domain=sp.QQ))
        if isinstance(node, ast.Name) and node.id in by_name:
            return bounded_polynomial(sp.Poly(by_name[node.id], *symbols, domain=sp.QQ))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else bounded_polynomial(-value)
        if not isinstance(node, ast.BinOp):
            raise ValueError("unsupported_polynomial_node")
        left = visit(node.left)
        if isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or type(node.right.value) is not int:
                raise ValueError("unsupported_exponent")
            exponent = node.right.value
            if not 0 <= exponent <= MAX_DEGREE or left.total_degree() * exponent > MAX_DEGREE:
                raise ValueError("polynomial_degree_limit")
            result = left**exponent
        else:
            right = visit(node.right)
            if isinstance(node.op, ast.Add):
                result = left + right
            elif isinstance(node.op, ast.Sub):
                result = left - right
            elif isinstance(node.op, ast.Mult):
                if left.total_degree() + right.total_degree() > MAX_DEGREE:
                    raise ValueError("polynomial_degree_limit")
                result = left * right
            elif isinstance(node.op, ast.Div) and right.is_ground and not right.is_zero:
                result = left.mul_ground(1 / right.as_expr())
            else:
                raise ValueError("unsupported_polynomial_operation")
        return bounded_polynomial(result)

    return visit(tree.body)


def compose_polynomials(operands, operator):
    """Compose exact values or audited target fragments with the same bounds."""
    arity = {"identity": 1, "multiply": 2, "add": 2}.get(operator)
    if arity is None or len(operands) != arity:
        raise ValueError("unsupported_goal_arity_or_operator")
    if operator == "identity":
        return bounded_polynomial(operands[0])
    left, right = operands
    return bounded_polynomial(left + right if operator == "add" else left * right)


def check_parsed_reduction(variable, f, g, h, r, root_domain):
    """Check already bounded polynomials without reparsing generated text."""
    result = {
        "status": "unsupported", "identity_valid": False,
        "action": "reduce_by_constraint_multiple",
        "preconditions": {"coefficient_domain": "QQ", "root_domain": root_domain},
        "effect": {"kind": "constant_value", "value": None},
    }
    try:
        if not isinstance(root_domain, str) or root_domain not in {"real", "complex"}:
            raise ValueError("unsupported_root_domain")
        if f.is_ground:
            raise ValueError("constraint_must_be_nonconstant")
        result["preconditions"]["nonconstant_constraint"] = True
        if root_domain == "real":
            # Exact existence test; root values/branches are never computed.
            real_root_count = int(f.count_roots(-sp.oo, sp.oo))
            result["preconditions"]["distinct_real_root_count"] = real_root_count
            if not real_root_count:
                raise ValueError("inconsistent_real_constraint")
        multiple = bounded_polynomial(h * f)
        difference = bounded_polynomial(g - multiple)
        residual = bounded_polynomial(difference - r)
        result["witness"] = {
            "variable": variable, "constraint": str(f.as_expr()),
            "target": str(g.as_expr()), "multiplier": str(h.as_expr()),
            "remainder": str(r.as_expr()), "residual": str(residual.as_expr()),
            "multiplier_is_constant": bool(h.is_ground), "multiplier_is_zero": bool(h.is_zero),
            "identity": "target = multiplier * constraint + remainder",
            "residual_terms": [
                {"powers": list(powers), "coefficient": str(coefficient)}
                for powers, coefficient in residual.terms() if coefficient != 0
            ],
        }
        result["identity_valid"] = bool(residual.is_zero)
        if r.is_ground:
            result["effect"]["value"] = str(r.as_expr())
        if not residual.is_zero:
            result.update(status="rejected", reason="polynomial_identity_does_not_hold")
        elif not r.is_ground:
            result["reason"] = "remainder_not_constant_no_root_branch_selected"
        else:
            result.update(status="verified", reason="exact_identity_and_constant_remainder")
    except ValueError as exc:
        result["reason"] = str(exc)
    return result


def check_reduction(variable, constraint, target, multiplier, remainder, root_domain="real"):
    """Check exact g=h*f+r and its constant effect; rejection is witness-local."""
    try:
        f, g, h, r = [parse_polynomial(text, variable)
                      for text in (constraint, target, multiplier, remainder)]
    except ValueError as exc:
        return {"status": "unsupported", "identity_valid": False, "reason": str(exc),
                "action": "reduce_by_constraint_multiple",
                "preconditions": {"coefficient_domain": "QQ", "root_domain": root_domain},
                "effect": {"kind": "constant_value", "value": None}}
    return check_parsed_reduction(variable, f, g, h, r, root_domain)


def derive_reduction(variable, constraint, target, root_domain="real"):
    """Bounded witness search by Euclidean polynomial division, not root solving."""
    try:
        f = parse_polynomial(constraint, variable)
        g = parse_polynomial(target, variable)
        if f.is_ground:
            raise ValueError("constraint_must_be_nonconstant")
        h, r = sp.div(g, f)
        h, r = bounded_polynomial(h), bounded_polynomial(r)
    except ValueError as exc:
        return {"status": "unsupported", "identity_valid": False, "reason": str(exc)}
    return check_parsed_reduction(variable, f, g, h, r, root_domain)


def certify_case(case):
    """Verify direct values or a bounded sum/product of independent values."""
    result = {"id": case["id"], "origin": case["origin"], "role": case["role"],
              "status": "unsupported", "transitions": [],
              "strategy_intention_inferred": False, "repair_search_performed": False,
              "new_strategic_operators": 0}
    if case["role"] != "evaluate_from_constraints":
        return dict(result, reason="unsupported_goal_role")
    reductions = case["reductions"]
    operator = case["goal"]["operator"]
    arity = {"identity": 1, "multiply": 2, "add": 2}.get(operator)
    if arity is None:
        return dict(result, reason="unsupported_goal_operator")
    if len(reductions) != arity:
        return dict(result, reason="unsupported_goal_arity")
    if len({r["variable"] for r in reductions}) != arity:
        return dict(result, reason="requires_independent_variables")
    result["goal_action"] = operator
    transitions = [check_reduction(**reduction) for reduction in reductions]
    result["transitions"] = transitions
    result["first_invalid_transition"] = next(
        (i for i, step in enumerate(transitions) if step["status"] == "rejected"), None)
    values = [step["effect"]["value"] for step in transitions]
    result["goal_expression_binding"] = {"provided": "expression" in case["goal"], "identity_valid": None}
    if "expression" in case["goal"]:
        try:
            variables = tuple(step["variable"] for step in reductions)
            goal = parse_goal_polynomial(case["goal"]["expression"], variables)
            fragments = [parse_goal_polynomial(step["target"], variables) for step in reductions]
            composed = compose_polynomials(fragments, operator)
            residual = bounded_polynomial(goal - composed)
            result["goal_expression_binding"] = {
                "provided": True, "expression": str(goal.as_expr()),
                "composed_fragment_expression": str(composed.as_expr()),
                "residual": str(residual.as_expr()), "identity_valid": bool(residual.is_zero),
            }
            if not residual.is_zero:
                return dict(result, status="rejected", reason="combiner_does_not_match_full_goal_expression")
        except ValueError as exc:
            return dict(result, reason=str(exc))
    try:
        expected = parse_polynomial(case["goal"].get("expected"), "z")
    except ValueError as exc:
        return dict(result, reason="unsupported_expected_answer", expected_error=str(exc))
    if not expected.is_ground:
        return dict(result, reason="expected_answer_must_be_constant")
    result["expected_goal_value"] = str(expected.as_expr())
    if all(value is not None for value in values):
        try:
            scalars = []
            for value in values:
                # Values are canonical rationals emitted by the checked kernel,
                # not external expressions subject to the input text-length cap.
                scalar = bounded_polynomial(sp.Poly(sp.Rational(value), sp.Symbol("z"), domain=sp.QQ))
                scalars.append(scalar)
            claimed_poly = compose_polynomials(scalars, operator)
            claimed = claimed_poly.as_expr()
        except ValueError as exc:
            return dict(result, reason=str(exc))
        result["claimed_goal_value"] = str(claimed)
        result["answer_matches"] = bool(claimed == expected.as_expr())
    else:
        result.update(claimed_goal_value=None, answer_matches=False)
    if any(step["status"] == "rejected" for step in transitions):
        result.update(status="rejected", reason="invalid_transition_even_if_answer_matches")
    elif any(step["status"] != "verified" for step in transitions):
        result["reason"] = "unsupported_transition"
    elif not result["answer_matches"]:
        result.update(status="rejected", reason="goal_value_mismatch")
    else:
        result.update(status="verified", reason="all_transitions_and_goal_checked")
    return result


def transplant_step(source_case, target_case, source_index=0, target_index=0):
    """Reuse a source fragment with its constant multiplier unchanged.

    This intentionally narrow transfer contract changes variable/coefficients
    and the constant effect. It does not transfer the source's entire goal plan
    and does not infer pedagogical relatedness.
    """
    result = {
        "source_id": source_case["id"], "target_id": target_case["id"],
        "source_transition_index": source_index, "target_transition_index": target_index,
        "contract": "literal_constant_multiplier",
        "status": "unsupported", "full_plan_transfer": False,
        "strategy_intention_inferred": False, "human_pair_label": None,
    }
    if source_case["role"] != "evaluate_from_constraints" or target_case["role"] != "evaluate_from_constraints":
        return dict(result, reason="unsupported_goal_role")
    source = source_case["reductions"][source_index]
    target = target_case["reductions"][target_index]
    source_certificate = check_reduction(**source)
    if source_certificate["status"] != "verified":
        return dict(result, reason="source_transition_not_verified")
    certificate = derive_reduction(target["variable"], target["constraint"], target["target"],
                                   target["root_domain"])
    result["target_certificate"] = certificate
    result["variable_mapping"] = {source["variable"]: target["variable"]}
    target_multiplier = certificate.get("witness", {}).get("multiplier")
    source_multiplier = parse_polynomial(source["multiplier"], source["variable"])
    compatible = source_multiplier.is_ground and str(source_multiplier.as_expr()) == target_multiplier
    result["source_action_compatible"] = bool(compatible)
    result["source_multiplier"] = str(source_multiplier.as_expr())
    if certificate["status"] != "verified":
        return dict(result, reason="target_not_certified_by_bounded_reduction")
    if not compatible:
        return dict(result, reason="source_multiplier_not_reused_target_only_independently_certified")
    return dict(result, status="verified", reused_action="reduce_by_constraint_multiple",
                reason="source_fragment_replayed_with_checked_target_witness")


def transplant_constant_multiplier_step(source_case, target_case, source_index=0, target_index=0):
    """Parameterized motif: h may change; both checked quotients must be constants != 0.

    This is fragment compatibility under a supplied action/role contract. It is
    not an inferred human strategy label, a clone gate, or full-plan transfer.
    """
    result = {
        "source_id": source_case["id"], "target_id": target_case["id"],
        "source_transition_index": source_index, "target_transition_index": target_index,
        "contract": "parameterized_nonzero_constant_multiplier",
        "status": "unsupported", "source_action_compatible": False,
        "multiplier_parameter_may_change": True, "full_plan_transfer": False,
        "strategy_intention_inferred": False, "human_pair_label": None,
    }
    if source_case["role"] != "evaluate_from_constraints" or target_case["role"] != "evaluate_from_constraints":
        return dict(result, status="rejected", reason="incompatible_supplied_goal_role")
    source = source_case["reductions"][source_index]
    target = target_case["reductions"][target_index]
    source_certificate = check_reduction(**source)
    result["source_certificate"] = source_certificate
    if source_certificate["status"] != "verified":
        return dict(result, status=source_certificate["status"], reason="source_transition_not_verified")
    target_certificate = derive_reduction(target["variable"], target["constraint"], target["target"],
                                          target["root_domain"])
    result["target_certificate"] = target_certificate
    if target_certificate["status"] != "verified":
        return dict(result, status=target_certificate["status"], reason="target_transition_not_verified")
    source_witness, target_witness = source_certificate["witness"], target_certificate["witness"]
    result["source_multiplier"] = source_witness["multiplier"]
    result["target_multiplier"] = target_witness["multiplier"]
    result["variable_mapping"] = {source["variable"]: target["variable"]}
    if any(not w["multiplier_is_constant"] or w["multiplier_is_zero"]
           for w in (source_witness, target_witness)):
        return dict(result, reason="requires_nonzero_constant_quotients")
    return dict(result, status="verified", source_action_compatible=True,
                multiplier_parameter_changed=source_witness["multiplier"] != target_witness["multiplier"],
                reused_action="reduce_by_constraint_multiple",
                reason="checked_constant_multiplier_action_preserved_with_parameter_adaptation")


def transplant_complete_reductions(source_case, target_case, source_indices=None):
    """Cover every target fragment and check its full goal, recording combiner edits.

    source_indices[target_index] is a bijection over all source fragments. A
    complete adapted target proof is distinct from unchanged-plan isomorphism.
    """
    source_combiner = source_case["goal"]["operator"]
    target_combiner = target_case["goal"]["operator"]
    changed = source_combiner != target_combiner
    result = {
        "source_id": source_case["id"], "target_id": target_case["id"],
        "contract": "complete_parameterized_reductions_with_checked_goal_adaptation",
        "status": "unsupported", "complete_target_proof": False, "fragment_transfers": [],
        "source_combiner": source_combiner, "target_combiner": target_combiner,
        "combiner_changed": changed, "full_plan_isomorphism": False if changed else None,
        "full_plan_isomorphism_claimed": False, "strategy_intention_inferred": False,
        "human_pair_label": None,
    }
    source_certificate, target_certificate = certify_case(source_case), certify_case(target_case)
    result.update(source_certificate=source_certificate, target_certificate=target_certificate)
    for name, certificate in (("source", source_certificate), ("target", target_certificate)):
        if certificate["status"] != "verified":
            return dict(result, status=certificate["status"], reason=f"{name}_complete_certificate_not_verified")
        if certificate["goal_expression_binding"]["identity_valid"] is not True:
            return dict(result, reason=f"{name}_full_goal_expression_not_bound")
    count = len(source_case["reductions"])
    indices = list(range(count)) if source_indices is None else source_indices
    if (len(target_case["reductions"]) != count or not isinstance(indices, (tuple, list))
            or len(indices) != count or any(type(index) is not int for index in indices)
            or set(indices) != set(range(count))):
        return dict(result, reason="complete_bijective_fragment_mapping_required")
    transfers = [transplant_constant_multiplier_step(source_case, target_case, source_index, target_index)
                 for target_index, source_index in enumerate(indices)]
    result["fragment_transfers"] = transfers
    if any(transfer["status"] != "verified" for transfer in transfers):
        status = "rejected" if any(transfer["status"] == "rejected" for transfer in transfers) else "unsupported"
        return dict(result, status=status, reason="not_all_mapped_fragments_verified")
    return dict(result, status="verified", complete_target_proof=True,
                reused_reduction_fragments=len(transfers),
                adaptation_actions=([{"kind": "replace_goal_combiner", "from": source_combiner,
                                      "to": target_combiner}] if changed else []),
                reason="all_fragments_reused_and_adapted_target_goal_exactly_checked")


def observed_case():
    """Manual transcription checked against both original local source images."""
    return {
        "id": "real-514", "origin": "observed_source", "role": "evaluate_from_constraints",
        "reductions": [
            {"variable": "p", "constraint": "2*p**2+p-3", "target": "2*p**2+p+1",
             "multiplier": "1", "remainder": "4", "root_domain": "real"},
            {"variable": "q", "constraint": "q**2-5*q+1", "target": "-2*q**2+10*q+3",
             "multiplier": "-2", "remainder": "5", "root_domain": "real"},
        ], "goal": {"operator": "multiply", "expected": "20",
                    "expression": "(2*p**2+p+1)*(-2*q**2+10*q+3)"},
    }


def observed_bank_case():
    """Entire bank problem crop visually checked; no human pair label inferred."""
    return {
        "id": "bank-6fe72efd-3af4-301e-354d-8016dfe5dfe8",
        "origin": "observed_bank_source", "role": "evaluate_from_constraints",
        "reductions": [
            {"variable": "a", "constraint": "a**2+3*a-7", "target": "a**2+3*a",
             "multiplier": "1", "remainder": "7", "root_domain": "real"},
        ], "goal": {"operator": "identity", "expected": "7", "expression": "a**2+3*a"},
    }


def observed_additive_bank_cases():
    """Full original crops visually checked; answers check rather than prove effects."""
    return [
        {
            "id": "bank-5d1791c4-9ae0-3803-4e71-fef61925500d",
            "origin": "observed_bank_additive_source", "role": "evaluate_from_constraints",
            "audited_goal_role": "evaluate_sum_of_independent_root_expressions",
            "source_path": "data/bank/crops/5d1791c4-9ae0-3803-4e71-fef61925500d.webp",
            "audit_manifest": "results/pilot/certificate_candidate_audit.json",
            "reductions": [
                {"variable": "a", "constraint": "2*a**2-7*a+4", "target": "4*a**2-14*a",
                 "multiplier": "2", "remainder": "-8", "root_domain": "real"},
                {"variable": "b", "constraint": "3*b**2-2*b-2", "target": "3*b**2-2*b",
                 "multiplier": "1", "remainder": "2", "root_domain": "real"},
            ], "goal": {"operator": "add", "expected": "-6",
                        "expression": "4*a**2+3*b**2-14*a-2*b"},
            "stored_db_answer_is_proof": False,
            "supplied_solution_image_observed": False, "human_pair_label": None,
        },
        {
            "id": "bank-b3f12276-18a2-5b2c-e5df-de4c9aef0e19",
            "origin": "observed_bank_additive_source", "role": "evaluate_from_constraints",
            "audited_goal_role": "evaluate_sum_of_independent_root_expressions",
            "source_path": "data/bank/crops/b3f12276-18a2-5b2c-e5df-de4c9aef0e19.webp",
            "audit_manifest": "results/pilot/certificate_candidate_audit.json",
            "reductions": [
                {"variable": "alpha", "constraint": "alpha**2-3*alpha-5", "target": "3*alpha**2-9*alpha",
                 "multiplier": "3", "remainder": "15", "root_domain": "real"},
                {"variable": "beta", "constraint": "2*beta**2+5*beta-6", "target": "4*beta**2+10*beta",
                 "multiplier": "2", "remainder": "12", "root_domain": "real"},
            ], "goal": {"operator": "add", "expected": "27",
                        "expression": "3*alpha**2+4*beta**2-9*alpha+10*beta"},
            "stored_db_answer_is_proof": False,
            "supplied_solution_image_observed": False, "human_pair_label": None,
        },
    ]


def generated_controls():
    """Known numerical clones by construction; these are not human pair labels."""
    clones, forged = [], []
    p, q = sp.symbols("p q")
    for i in range(1, 25):
        fp = (i % 3 + 1) * p**2 + (i % 5 + 1) * p - (i + 2)
        fq = q**2 - (i + 5) * q + 1
        rp, rq = 2 * (i + 2) + 1, i + 5
        clone = {
            "id": f"generated-clone-{i:02d}", "origin": "generated_number_clone",
            "role": "evaluate_from_constraints",
            "reductions": [
                {"variable": "p", "constraint": str(fp), "target": str(sp.expand(fp + rp)),
                 "multiplier": "1", "remainder": str(rp), "root_domain": "real"},
                {"variable": "q", "constraint": str(fq), "target": str(sp.expand(-2 * fq + rq)),
                 "multiplier": "-2", "remainder": str(rq), "root_domain": "real"},
            ], "goal": {"operator": "multiply", "expected": str(rp * rq)},
        }
        clones.append(clone)
        wrong = deepcopy(clone)
        wrong.update(id=f"generated-forged-{i:02d}", origin="generated_forged_same_answer")
        wrong["reductions"][0]["remainder"] = str(-rp)
        wrong["reductions"][1]["remainder"] = str(-rq)
        forged.append(wrong)
    return {"number_clones": clones, "forged_same_answer": forged}


def run_spike(root):
    root = Path(root)
    controls = generated_controls()
    additive_cases = observed_additive_bank_cases()
    role_case = observed_case()
    role_case.update(id="generated-root-role", origin="generated_goal_role_control", role="solve_roots")
    groups = {"observed_source": [observed_case()], "observed_bank_source": [observed_bank_case()],
              "observed_bank_additive_sources": additive_cases,
              **controls, "goal_role_control": [role_case]}
    results = {name: [certify_case(case) for case in cases] for name, cases in groups.items()}
    transfers = {
        "real_source_fragment_to_bank": transplant_step(observed_case(), observed_bank_case()),
        "different_source_fragment_control": transplant_step(observed_case(), observed_bank_case(), source_index=1),
        "number_clone_steps": [transplant_step(observed_case(), case, index, index)
                               for case in controls["number_clones"] for index in (0, 1)],
    }
    polynomial_target = observed_bank_case()
    polynomial_target.update(id="generated-polynomial-quotient", origin="generated_contract_control")
    polynomial_target["reductions"][0].update(
        constraint="a**2-2", target="a**3-a**2-2*a+5", multiplier="a-1", remainder="3")
    polynomial_target["goal"]["expected"] = "3"
    zero_target = observed_bank_case()
    zero_target.update(id="generated-zero-quotient", origin="generated_contract_control")
    zero_target["reductions"][0].update(target="7", multiplier="0", remainder="7")
    invalid_source = observed_case()
    invalid_source.update(id="generated-invalid-source", origin="generated_contract_control")
    invalid_source["reductions"][0]["remainder"] = "-4"
    incompatible_role = observed_bank_case()
    incompatible_role.update(id="generated-incompatible-role", origin="generated_contract_control", role="solve_roots")
    parameterized_inputs = {
        "same_multiplier_real_fragment": (observed_case(), observed_bank_case(), 0),
        "changed_multiplier_real_fragment": (observed_case(), observed_bank_case(), 1),
        "polynomial_quotient_control": (observed_case(), polynomial_target, 0),
        "zero_quotient_control": (observed_case(), zero_target, 0),
        "invalid_source_control": (invalid_source, observed_bank_case(), 0),
        "incompatible_role_control": (observed_case(), incompatible_role, 0),
    }
    parameterized_transfers = {
        name: transplant_constant_multiplier_step(source, target, source_index=index)
        for name, (source, target, index) in parameterized_inputs.items()
    }
    cross_multiplier_clones = [
        transplant_constant_multiplier_step(observed_case(), case, source_index=1-index, target_index=index)
        for case in controls["number_clones"] for index in (0, 1)
    ]
    complete_reuse = {
        "default_mapping": [transplant_complete_reductions(observed_case(), target) for target in additive_cases],
        "permuted_mapping": [transplant_complete_reductions(observed_case(), target, [1, 0])
                             for target in additive_cases],
        "distinct_source_target_pairs": 2,
        "mapping_attempts_are_independent_examples": False,
    }
    wrong_combiner = deepcopy(additive_cases[0])
    wrong_combiner.update(id="generated-wrong-sum-combiner", origin="generated_complete_proof_control")
    wrong_combiner["goal"].update(operator="multiply", expected="-16")
    missing_fragment = deepcopy(additive_cases[0])
    missing_fragment.update(id="generated-missing-sum-fragment", origin="generated_complete_proof_control")
    missing_fragment["reductions"].pop()
    invalid_target = deepcopy(additive_cases[1])
    invalid_target.update(id="generated-invalid-sum-witness", origin="generated_complete_proof_control")
    invalid_target["reductions"][1]["remainder"] = "0"
    complete_reuse["control_inputs"] = {
        "wrong_combiner_with_matching_edited_answer": wrong_combiner,
        "missing_target_fragment": missing_fragment,
        "invalid_target_witness": invalid_target,
        "partial_mapping": {"target": additive_cases[0], "source_indices": [0]},
    }
    complete_reuse["controls"] = {
        name: transplant_complete_reductions(observed_case(), target)
        for name, target in (("wrong_combiner_with_matching_edited_answer", wrong_combiner),
                             ("missing_target_fragment", missing_fragment),
                             ("invalid_target_witness", invalid_target))
    }
    complete_reuse["controls"]["partial_mapping"] = transplant_complete_reductions(
        observed_case(), additive_cases[0], [0])
    summary = {
        name: {"n": len(rows), "verified": sum(r["status"] == "verified" for r in rows),
               "rejected": sum(r["status"] == "rejected" for r in rows),
               "unsupported": sum(r["status"] == "unsupported" for r in rows),
               "answer_matches": sum(r.get("answer_matches", False) for r in rows)}
        for name, rows in results.items()
    }
    paths = ["learning/img/problem_514.png", "learning/img/solution_514.png",
             "data/bank/crops/6fe72efd-3af4-301e-354d-8016dfe5dfe8.webp",
             *(case["source_path"] for case in additive_cases),
             "pilot/algebra_certificate_spike.py"]
    hashes = {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}
    return {
        "schema_version": 1,
        "scope": "Four manually observed algebra problems (three bank items) plus separately generated controls; no retrieval evaluation",
        "environment": {"python": sys.version.split()[0], "sympy": sp.__version__, "device": "CPU"},
        "bounds": {"max_degree": MAX_DEGREE, "max_ast_nodes": MAX_AST_NODES,
                   "max_expression_length": MAX_EXPRESSION_LENGTH, "coefficient_domain": "QQ",
                   "max_rational_numerator_denominator_bits": MAX_COEFFICIENT_BITS,
                   "scope": "Outputs checked after each exposed polynomial operation; backend internal root-count/division algorithms are not instrumented"},
        "source": {"problem_number": 514, "item_id": "d16f8ca7-82be-3756-3321-6fb3f816a697",
                   "workbook_id": "c8130f4a-444a-2d52-5c15-af4088c5cd89", "page": 88,
                   "solution_page": 71, "answer": "20", "transcription": "manually visually checked",
                   "sha256": hashes, "private_10k_bank_used_for_retrieval_evaluation": False},
        "additional_bank_source": {
            "item_id": "6fe72efd-3af4-301e-354d-8016dfe5dfe8", "answer": "7",
            "transcription": "entire problem crop visually checked; target and equation exact",
            "supplied_solution_image_observed": False,
            "pedagogical_pair_relatedness": "unlabelled; certificate reuse does not establish human similarity",
        },
        "additional_additive_bank_sources": [
            {"item_id": case["id"].removeprefix("bank-"), "source_path": case["source_path"],
             "full_problem_crop_visually_checked": True, "audit_manifest": case["audit_manifest"],
             "stored_db_answer_is_proof": False, "supplied_solution_image_observed": False,
             "human_pair_label": None} for case in additive_cases
        ],
        "summary": summary, "inputs": groups, "results": results, "transfers": transfers,
        "complete_reduction_reuse": complete_reuse,
        "parameterized_contract": {
            "name": "parameterized_nonzero_constant_multiplier",
            "definition": "Both fragments have exact constant-effect certificates, compatible supplied goal roles, and nonzero constant quotients; the value of h may change",
            "inputs": {name: {"source": source, "target": target, "source_index": index}
                       for name, (source, target, index) in parameterized_inputs.items()},
            "results": parameterized_transfers,
            "number_clone_cross_multiplier_steps": cross_multiplier_clones,
            "human_method_or_clone_boundary_inferred": False,
        },
        "known_incompleteness": derive_reduction("p", "p**2", "p"),
        "interpretation": {
            "number_clone_gate": "Required separately: all generated number clones receive valid certificates",
            "human_template_boundary": "Not inferred or validated",
            "strategy_intention": "Goal role supplied by hand; no intended-strategy classification",
            "retrieval_precision": None, "confidence_interval": None,
            "source_ablation": "Not measured; a solver restricted to the source action alone would make ablation tautological",
            "scope_limits": "Univariate constraint reduction plus at-most-two-variable goal binding; ideal membership is sufficient, not complete, for semantic consequence; no geometry or OCR automation",
        },
    }


def render_report(result):
    lines = [
        "# Algebra certificate spike", "",
        "Four visually checked real problems (problem 514 and three bank items), with generated controls reported separately. "
        "CPU only; no API, GPU, training, bank reranking, or eval10 use.", "",
        "The supplied goal role is evaluation from constraints. Root-solving requests remain unsupported. "
        "The kernel checks an exact identity `g = h*f + r` over QQ, a nonconstant constraint, "
        "existence of a real root, constant `r`, and the final identity/sum/product. It never selects root values. "
        "Observed full goal expressions are also bound algebraically to the composed fragments with the same bounded parser.", "",
        "## Observed source", "",
        "- `f_p=2p^2+p-3=0`; `g_p=2p^2+p+1 = 1*f_p+4`.",
        "- `f_q=q^2-5q+1=0`; `g_q=-2q^2+10q+3 = -2*f_q+5`.",
        "- Both identity residuals are exactly zero; checked product `4*5=20`.", "",
        "- Bank item `6fe72efd-3af4-301e-354d-8016dfe5dfe8`: `a^2+3a-7=0`, target `a^2+3a`. "
        "Exact witness `g=1*f+7`; value `7`. The entire problem crop was visually checked; "
        "its original supplied solution image was not observed. Pair relatedness remains unlabelled.", "",
        "- Literal partial transplant: map source factor `p` to bank variable `a`, reuse multiplier `1`, "
        "and independently derive/check the new remainder `7`. This reuses one source transition; "
        "it does not transfer the two-factor product plan. Trying the source `q` transition's multiplier `-2` "
        "fails this narrow compatibility contract even though the target is independently certifiable. "
        "The compatibility rule is a bounded operational choice, not a human similarity boundary.", "",
        "## Phase 2: parameterized constant-multiplier contract", "",
        "The separate `transplant_constant_multiplier_step` contract requires exact source and target fragment "
        "certificates, compatible supplied evaluation roles, and nonzero constant quotients. "
        "The multiplier `h` is now an adaptable parameter: source `-2` to target `1` preserves the checked "
        "constraint-reduction action. The existing literal contract is retained separately.", "",
        "| Control | Parameterized contract result |",
        "|---|---|",
    ]
    lines += [f"| {name} | {row['status']} |"
              for name, row in result["parameterized_contract"]["results"].items()]
    lines += [
        "", "Polynomial quotients of positive degree and zero quotients remain unsupported by the constant motif. "
        "Invalid source witnesses and incompatible supplied roles are rejected by this contract. "
        "Its acceptance means compatibility with this explicit action schema; it does not infer a human method, "
        "establish full-plan transfer, or exclude clones.", "",
        f"Cross-multiplier generated clone steps: "
        f"{sum(t['status'] == 'verified' for t in result['parameterized_contract']['number_clone_cross_multiplier_steps'])}/"
        f"{len(result['parameterized_contract']['number_clone_cross_multiplier_steps'])} verified. "
        "Every mapped coefficient changes between `1` and `-2`; these are still generated numerical clones, "
        "so parameter invariance does not solve clone exclusion.", "",
        "## Phase 3: complete target proofs with a changed combiner", "",
        "The original two-fragment product is adapted to two newly observed bank sums. "
        "Both nonzero constant-multiplier reductions are reused, and the new full target expression and its "
        "addition are independently checked. This is a complete adapted target proof; the changed "
        "combiner makes it distinct from unchanged-plan isomorphism.", "",
        "| Target | Exact reduction constants | Complete target value | Combiner edit |",
        "|---|---|---:|---|",
        "| 5d1791c4-9ae0-3803-4e71-fef61925500d | `g_a=2*f_a-8`, `g_b=1*f_b+2` | -6 | multiply → add |",
        "| b3f12276-18a2-5b2c-e5df-de4c9aef0e19 | `g_alpha=3*f_alpha+15`, `g_beta=2*f_beta+12` | 27 | multiply → add |", "",
        "Both default and swapped source-fragment mappings verify. These are two distinct real source-target "
        "pairs, with four mapping attempts; permutations are not additional independent examples. "
        "The full crops were visually checked against the read-only candidate audit. Stored database answers "
        "are comparison checks, not proof premises; original supplied solution images were not observed for these bank items.", "",
        "| Complete-proof control | Result |",
        "|---|---|",
    ]
    lines += [f"| {name} | {row['status']} |"
              for name, row in result["complete_reduction_reuse"]["controls"].items()]
    lines += [
        "", "Changing addition to multiplication is rejected even after editing the expected answer to `-16`, "
        "because the composed expression no longer equals the audited full target. Missing fragments and "
        "partial/nonbijective source mappings cannot receive complete status. A false supplied target witness "
        "cannot be concealed by deriving a replacement fragment.", "",
        "The operator tree changes from product to sum, so this is more than changing numbers in a fixed "
        "operator-preserving template. A broader human clone policy and pedagogical relatedness remain unlabelled. "
        "No human method label or retrieval-precision estimate is inferred.", "",
        "## Results", "",
        "| Group | n | Verified | Rejected | Unsupported | Final answer matches |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in result["summary"].items():
        lines.append(f"| {name} | {row['n']} | {row['verified']} | {row['rejected']} | "
                     f"{row['unsupported']} | {row['answer_matches']} |")
    lines += [
        "", "## What this establishes", "",
        "Numerical clones reuse the supplied two-reduction/product plan without new operators. "
        "Transfer certification alone therefore accepts every generated clone; a separate clone gate is mandatory. "
        "No human duplicate boundary has been learned.", "",
        f"The explicit source-fragment transplant verifies "
        f"{sum(t['status'] == 'verified' for t in result['transfers']['number_clone_steps'])}/"
        f"{len(result['transfers']['number_clone_steps'])} generated clone steps.", "",
        "The forged controls negate both claimed remainders, preserving their final product. "
        "Every final answer still matches, but the exact transition identities fail. "
        "This rejects the supplied forged witnesses; it does not say their underlying target problems lack valid proofs.", "",
        "## Falsification and limits", "",
        "The kernel now checks a 4,096-bit numerator/denominator limit after every exposed bounded polynomial "
        "operation, in addition to degree 8, input-length, AST-node, and exponent bounds. "
        "Intermediate overflow is unsupported even if later subtraction would cancel it. "
        "Malformed expected answers and non-string root domains return unsupported. "
        "Internal steps of SymPy's root-count and polynomial-division algorithms are not individually instrumented.", "",
        "The identity kernel rejects final-answer-only verification as a sufficient certificate on these controls. "
        "It does not establish retrieval precision, the intended strategy of unseen problems, or any 90% school-problem result. "
        "The real sample count is four, including three items from the bank; generated controls are not independent corpus examples.", "",
        "The witness search is deliberately incomplete: from `p^2=0`, `p=0` is semantically true, "
        "but Euclidean reduction leaves remainder `p`; the spike returns unsupported. "
        "No geometry, root-branch reasoning, inequalities, multiple shared-variable constraints, "
        "or automatic image formalization is supported. An exact proof of a bad transcription would still be wrong for the image.", "",
        "Goal roles are hand supplied. No causal source-use advantage was measured: removing the only reduction "
        "operator from a restricted solver would produce a tautological ablation. "
        "A next bank experiment needs independent alternative operators, matched candidate pools, and existing held-out judgments.", "",
        "## Reproduce", "", "```powershell",
        "$env:POLARS_SKIP_CPU_CHECK='1'",
        ".\\.venv-ml\\Scripts\\python.exe -m pytest -q tests/test_algebra_certificate_spike.py -p no:cacheprovider",
        ".\\.venv-ml\\Scripts\\python.exe pilot/algebra_certificate_spike.py", "```", "",
        "SymPy is already present in `.venv-ml`; no environment installation is performed. "
        "JSON includes all inputs, witnesses, residual coefficient terms, bounds, runtime versions, "
        "and SHA-256 hashes of the original problem image, solution image, and executable.", "",
        "## Source hashes", "",
    ]
    lines += [f"- `{path}`: `{digest}`" for path, digest in result["source"]["sha256"].items()]
    return "\n".join(lines) + "\n"


def main():
    root = Path(__file__).resolve().parents[1]
    result = run_spike(root)
    output = root / "results" / "pilot"
    output.mkdir(parents=True, exist_ok=True)
    (output / "algebra_certificate_spike.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "algebra_certificate_spike.md").write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
