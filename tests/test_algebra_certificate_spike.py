"""Behavioral checks for the bounded polynomial certificate, not retrieval labels."""

import importlib

import pytest


def kernel():
    try:
        return importlib.import_module("pilot.algebra_certificate_spike")
    except ModuleNotFoundError as exc:
        if exc.name == "pilot.algebra_certificate_spike":
            pytest.fail("The algebra certificate kernel has not been implemented")
        raise


def reduction(**changes):
    values = dict(
        variable="p", constraint="2*p**2+p-3", target="2*p**2+p+1",
        multiplier="1", remainder="4", root_domain="real",
    )
    values.update(changes)
    return kernel().check_reduction(**values)


def test_observed_problem_has_two_exact_witnesses_and_value_twenty():
    result = kernel().certify_case(kernel().observed_case())
    assert result["status"] == "verified"
    assert result["claimed_goal_value"] == "20"
    assert result["answer_matches"] is True
    assert [w["witness"]["multiplier"] for w in result["transitions"]] == ["1", "-2"]
    assert [w["witness"]["remainder"] for w in result["transitions"]] == ["4", "5"]
    assert all(w["witness"]["residual"] == "0" for w in result["transitions"])


def test_wrong_multiplier_is_rejected_despite_correct_constant_effect():
    result = reduction(multiplier="-1")
    assert result["status"] == "rejected"
    assert result["identity_valid"] is False
    assert result["witness"]["residual"] != "0"


def test_two_wrong_remainders_cannot_hide_behind_matching_final_product():
    case = kernel().observed_case()
    case["reductions"][0]["remainder"] = "-4"
    case["reductions"][1]["remainder"] = "-5"
    result = kernel().certify_case(case)
    assert result["claimed_goal_value"] == "20"
    assert result["answer_matches"] is True
    assert result["status"] == "rejected"
    assert result["first_invalid_transition"] == 0


def test_nonconstant_remainder_is_unknown_instead_of_a_selected_root():
    result = reduction(target="p+1", multiplier="0", remainder="p+1")
    assert result["identity_valid"] is True
    assert result["status"] == "unsupported"
    assert result["effect"]["value"] is None


def test_root_solving_role_cannot_be_relabelled_expression_evaluation():
    case = kernel().observed_case()
    case["role"] = "solve_roots"
    result = kernel().certify_case(case)
    assert result["status"] == "unsupported"
    assert result["reason"] == "unsupported_goal_role"


@pytest.mark.parametrize("constraint", ["0", "2", "p**2+1"])
def test_vacuous_or_inconsistent_real_premises_are_unsupported(constraint):
    result = reduction(constraint=constraint)
    assert result["status"] == "unsupported"


def test_rational_coefficients_have_an_exact_constant_witness():
    result = reduction(
        variable="x", constraint="x**2-2", target="x**2/2+1/3",
        multiplier="1/2", remainder="4/3",
    )
    assert result["status"] == "verified"
    assert result["effect"]["value"] == "4/3"


@pytest.mark.parametrize("expression", [
    "__import__('os').getcwd()", "sin(p)", "q+1", "1/p", "p**-1", "p**1000000", "0.1*p",
])
def test_nonpolynomial_or_unbounded_input_is_not_executed(expression):
    result = reduction(target=expression)
    assert result["status"] == "unsupported"


def test_square_constraint_exposes_incomplete_but_sound_certificate_search():
    # p=0 follows from p**2=0 over the reals, but p is not in the ideal (p**2).
    result = kernel().derive_reduction("p", "p**2", "p", root_domain="real")
    assert result["identity_valid"] is True
    assert result["status"] == "unsupported"
    assert result["witness"]["remainder"] == "p"


def test_generated_number_clones_reuse_the_source_action_without_repairs():
    cases = kernel().generated_controls()["number_clones"]
    assert len(cases) == 24
    results = [kernel().certify_case(case) for case in cases]
    assert all(result["status"] == "verified" for result in results)
    assert all(result["new_strategic_operators"] == 0 for result in results)


def test_generated_forged_certificates_keep_answer_but_fail_transition_check():
    cases = kernel().generated_controls()["forged_same_answer"]
    results = [kernel().certify_case(case) for case in cases]
    assert len(results) == 24
    assert all(result["answer_matches"] for result in results)
    assert all(result["status"] == "rejected" for result in results)


def test_observed_bank_problem_has_a_direct_constraint_witness():
    result = kernel().certify_case(kernel().observed_bank_case())
    assert result["status"] == "verified"
    assert result["claimed_goal_value"] == "7"
    assert result["transitions"][0]["witness"]["multiplier"] == "1"
    assert result["transitions"][0]["witness"]["remainder"] == "7"


def test_individually_consistent_shared_variable_constraints_are_not_assumed_independent():
    case = kernel().observed_case()
    case["reductions"][1] = dict(case["reductions"][0])
    result = kernel().certify_case(case)
    assert result["status"] == "unsupported"


def test_correct_transitions_cannot_certify_the_wrong_requested_answer():
    case = kernel().observed_case()
    case["goal"]["expected"] = "21"
    result = kernel().certify_case(case)
    assert result["status"] == "rejected"
    assert result["answer_matches"] is False
    assert all(step["status"] == "verified" for step in result["transitions"])


def test_polynomial_multiplier_can_certify_a_nontrivial_exact_rewrite():
    result = kernel().derive_reduction("x", "x**2-2", "x**3-x**2-2*x+5")
    assert result["status"] == "verified"
    assert result["witness"]["multiplier"] == "x - 1"
    assert result["effect"]["value"] == "3"


def test_real_source_factor_transplants_to_bank_target_with_explicit_role_map():
    result = kernel().transplant_step(kernel().observed_case(), kernel().observed_bank_case())
    assert result["status"] == "verified"
    assert result["variable_mapping"] == {"p": "a"}
    assert result["target_certificate"]["effect"]["value"] == "7"
    assert result["full_plan_transfer"] is False


def test_independently_solvable_target_does_not_prove_source_step_reuse():
    result = kernel().transplant_step(
        kernel().observed_case(), kernel().observed_bank_case(), source_index=1)
    assert result["target_certificate"]["status"] == "verified"
    assert result["status"] == "unsupported"
    assert result["source_action_compatible"] is False


def test_transfer_does_not_override_target_root_solving_role():
    target = kernel().observed_bank_case()
    target["role"] = "solve_roots"
    result = kernel().transplant_step(kernel().observed_case(), target)
    assert result["status"] == "unsupported"


def test_parameterized_constant_contract_preserves_action_when_minus_two_becomes_one():
    result = kernel().transplant_constant_multiplier_step(
        kernel().observed_case(), kernel().observed_bank_case(), source_index=1)
    assert result["status"] == "verified"
    assert result["source_action_compatible"] is True
    assert result["source_multiplier"] == "-2"
    assert result["target_multiplier"] == "1"
    assert result["multiplier_parameter_changed"] is True
    assert result["source_certificate"]["identity_valid"] is True
    assert result["target_certificate"]["identity_valid"] is True


@pytest.mark.parametrize("which", ["source", "target"])
def test_parameterized_constant_contract_excludes_polynomial_quotients(which):
    polynomial_case = kernel().observed_bank_case()
    polynomial_case["reductions"][0].update(
        constraint="a**2-2", target="a**3-a**2-2*a+5", multiplier="a-1", remainder="3")
    polynomial_case["goal"]["expected"] = "3"
    source = polynomial_case if which == "source" else kernel().observed_case()
    target = polynomial_case if which == "target" else kernel().observed_bank_case()
    result = kernel().transplant_constant_multiplier_step(source, target)
    assert result["status"] == "unsupported"
    assert result["source_action_compatible"] is False


@pytest.mark.parametrize("which", ["source", "target"])
def test_parameterized_constant_contract_excludes_zero_quotient(which):
    constant_case = kernel().observed_bank_case()
    constant_case["reductions"][0].update(target="7", multiplier="0", remainder="7")
    source = constant_case if which == "source" else kernel().observed_case()
    target = constant_case if which == "target" else kernel().observed_bank_case()
    result = kernel().transplant_constant_multiplier_step(source, target)
    assert result["status"] == "unsupported"
    assert result["source_action_compatible"] is False


def test_parameterized_constant_contract_rejects_an_invalid_source_witness():
    source = kernel().observed_case()
    source["reductions"][0]["remainder"] = "-4"
    result = kernel().transplant_constant_multiplier_step(source, kernel().observed_bank_case())
    assert result["status"] == "rejected"
    assert result["source_certificate"]["identity_valid"] is False


@pytest.mark.parametrize("which", ["source", "target"])
def test_parameterized_contract_rejects_incompatible_supplied_goal_role(which):
    source, target = kernel().observed_case(), kernel().observed_bank_case()
    (source if which == "source" else target)["role"] = "solve_roots"
    result = kernel().transplant_constant_multiplier_step(source, target)
    assert result["status"] == "rejected"


@pytest.mark.parametrize("root_domain", [["real"], {"domain": "real"}, None, 42])
def test_malformed_root_domain_is_unsupported_instead_of_crashing(root_domain):
    assert reduction(root_domain=root_domain)["status"] == "unsupported"


@pytest.mark.parametrize("expected", [None, [], {}, "sin(z)", "1/z", "0.1", "z+1"])
def test_malformed_expected_goal_is_unsupported_instead_of_crashing(expected):
    case = kernel().observed_case()
    case["goal"]["expected"] = expected
    assert kernel().certify_case(case)["status"] == "unsupported"


def test_missing_expected_goal_is_unsupported_instead_of_crashing():
    case = kernel().observed_case()
    del case["goal"]["expected"]
    assert kernel().certify_case(case)["status"] == "unsupported"


@pytest.mark.parametrize("expression", [
    "((1000000000**8)**8)**8",
    "(((1/1000000000)**8)**8)**8",
    "((1000000000**8)**8)**8-((1000000000**8)**8)**8",
])
def test_coefficient_budget_applies_before_final_cancellation(expression):
    result = reduction(target=expression)
    assert result["status"] == "unsupported"
    assert result["reason"] == "coefficient_bit_limit"


def test_polynomial_division_cannot_emit_unbounded_witness_coefficients():
    result = kernel().derive_reduction(
        "x", "x**2+((1000000000**8)**8)*x+1", "x**8")
    assert result["status"] == "unsupported"
    assert result["reason"] == "coefficient_bit_limit"


def test_witness_product_is_bounded_before_residual_subtraction():
    coefficient = "((1000000000**8)**8)*(1000000000**8)"
    result = reduction(constraint=f"({coefficient})*p+1", target="0",
                       multiplier=coefficient, remainder="0")
    assert result["status"] == "unsupported"
    assert result["reason"] == "coefficient_bit_limit"


def test_goal_composition_cannot_exceed_the_rational_coefficient_budget():
    coefficient = "((1000000000**8)**8)*(1000000000**8)"
    case = kernel().observed_case()
    for step in case["reductions"]:
        step["target"] = f"({step['multiplier']})*({step['constraint']})+({coefficient})"
        step["remainder"] = coefficient
    case["goal"]["expected"] = "0"
    result = kernel().certify_case(case)
    assert result["status"] == "unsupported"
    assert result["reason"] == "coefficient_bit_limit"


@pytest.mark.parametrize("index,want,multipliers,remainders", [
    (0, "-6", ["2", "1"], ["-8", "2"]),
    (1, "27", ["3", "2"], ["15", "12"]),
])
def test_observed_additive_bank_goals_have_complete_exact_certificates(index, want, multipliers, remainders):
    case = kernel().observed_additive_bank_cases()[index]
    result = kernel().certify_case(case)
    assert result["status"] == "verified"
    assert result["claimed_goal_value"] == want
    assert result["goal_expression_binding"]["identity_valid"] is True
    assert [step["witness"]["multiplier"] for step in result["transitions"]] == multipliers
    assert [step["witness"]["remainder"] for step in result["transitions"]] == remainders


def test_wrong_combiner_cannot_certify_the_observed_sum_even_with_matching_edited_answer():
    case = kernel().observed_additive_bank_cases()[0]
    case["goal"].update(operator="multiply", expected="-16")
    result = kernel().certify_case(case)
    assert result["status"] == "rejected"
    assert result["goal_expression_binding"]["identity_valid"] is False


@pytest.mark.parametrize("index,want", [(0, "-6"), (1, "27")])
def test_product_to_sum_reuses_both_fragments_and_records_combiner_adaptation(index, want):
    result = kernel().transplant_complete_reductions(
        kernel().observed_case(), kernel().observed_additive_bank_cases()[index])
    assert result["status"] == "verified"
    assert result["complete_target_proof"] is True
    assert result["target_certificate"]["claimed_goal_value"] == want
    assert result["combiner_changed"] is True
    assert result["source_combiner"] == "multiply"
    assert result["target_combiner"] == "add"
    assert result["full_plan_isomorphism"] is False
    assert len(result["fragment_transfers"]) == 2
    assert all(row["status"] == "verified" for row in result["fragment_transfers"])


def test_constant_motif_fragments_can_be_permuted_without_changing_sum_proof():
    result = kernel().transplant_complete_reductions(
        kernel().observed_case(), kernel().observed_additive_bank_cases()[0], source_indices=[1, 0])
    assert result["status"] == "verified"
    assert [row["source_transition_index"] for row in result["fragment_transfers"]] == [1, 0]
    assert [row["target_transition_index"] for row in result["fragment_transfers"]] == [0, 1]
    assert result["target_certificate"]["claimed_goal_value"] == "-6"


@pytest.mark.parametrize("mapping", [[0], [0, 0], [0, 2]])
def test_partial_or_nonbijective_fragment_map_cannot_pretend_complete(mapping):
    result = kernel().transplant_complete_reductions(
        kernel().observed_case(), kernel().observed_additive_bank_cases()[0], source_indices=mapping)
    assert result["status"] == "unsupported"
    assert result["complete_target_proof"] is False


def test_missing_target_fragment_cannot_pretend_complete():
    target = kernel().observed_additive_bank_cases()[0]
    target["reductions"].pop()
    result = kernel().transplant_complete_reductions(kernel().observed_case(), target)
    assert result["status"] == "unsupported"
    assert result["complete_target_proof"] is False


def test_invalid_target_witness_cannot_be_hidden_by_deriving_a_replacement_fragment():
    target = kernel().observed_additive_bank_cases()[0]
    target["reductions"][1]["remainder"] = "7"
    result = kernel().transplant_complete_reductions(kernel().observed_case(), target)
    assert result["status"] == "rejected"
    assert result["complete_target_proof"] is False


def test_complete_proof_requires_goal_expression_binding_not_just_a_matching_answer():
    target = kernel().observed_additive_bank_cases()[0]
    del target["goal"]["expression"]
    result = kernel().transplant_complete_reductions(kernel().observed_case(), target)
    assert result["status"] == "unsupported"
    assert result["complete_target_proof"] is False


def test_addition_respects_the_coefficient_budget():
    sp = importlib.import_module("sympy")
    operand = sp.Poly(2**4095, sp.Symbol("z"), domain=sp.QQ)
    with pytest.raises(ValueError, match="coefficient_bit_limit"):
        kernel().compose_polynomials([operand, operand], "add")
