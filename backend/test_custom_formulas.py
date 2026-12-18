from __future__ import annotations

import pytest

from calc import CalcError
from custom_formulas import (
    detect_custom_formula_variables,
    solve_custom_formula,
    solve_for_variable,
)


def test_custom_formula_detects_variables_and_substitutes_values():
    equation = "V = pi * r^2 * h"
    assert detect_custom_formula_variables(equation) == ["h", "r", "V"]

    result = solve_custom_formula(equation, {"V": "", "r": "2", "h": "5"})
    assert result.ok is True
    assert result.solved_variable == "V"
    assert len(result.solutions) == 1
    assert abs(float(result.solutions[0]) - 20 * 3.141592653589793) < 1e-12
    assert any("Substitute" in step.description for step in result.steps)


def test_custom_formula_can_solve_for_each_variable_and_reports_all_roots():
    equation = "a = b * c"
    for target, values, expected in (
        ("a", {"a": "", "b": "3", "c": "4"}, "12"),
        ("b", {"a": "12", "b": "", "c": "3"}, "4"),
        ("c", {"a": "12", "b": "3", "c": ""}, "4"),
    ):
        result = solve_custom_formula(equation, values)
        assert result.ok is True
        assert result.solved_variable == target
        assert result.solutions == [expected]

    roots = solve_custom_formula("y = x^2", {"y": "4", "x": ""})
    assert roots.ok is True
    assert roots.solved_variable == "x"
    assert roots.solutions == ["-2", "2"]


def test_custom_formula_emi_example():
    result = solve_custom_formula(
        "E = P*r*(1+r)^n / ((1+r)^n - 1)",
        {"E": "", "P": "10000", "r": "0.01", "n": "12"},
    )
    assert result.ok is True
    assert abs(float(result.solutions[0]) - 888.487886783416) < 1e-9


def test_custom_formula_trigonometry_respects_angle_mode():
    degrees = solve_custom_formula("y = sin(x)", {"y": "1", "x": ""}, "DEG")
    radians = solve_custom_formula("y = sin(x)", {"y": "1", "x": ""}, "RAD")
    gradians = solve_custom_formula("y = sin(x)", {"y": "1", "x": ""}, "GRA")
    assert degrees.ok is True
    assert radians.ok is True
    assert gradians.ok is True
    assert abs(float(degrees.solutions[0]) - 90) < 1e-12
    assert abs(float(radians.solutions[0]) - 1.5707963267948966) < 1e-12
    assert abs(float(gradians.solutions[0]) - 100) < 1e-12


def test_equation_solver_uses_initial_guess_and_supports_calculator_multiplication():
    linear = solve_for_variable("3X + 5 = 20", "X", "0")
    assert linear.ok is True
    assert linear.solutions == ["5"]
    assert linear.residual == "0"

    negative_root = solve_for_variable("X^2 = 9", "X", "-10")
    positive_root = solve_for_variable("X^2 = 9", "X", "10")
    assert negative_root.ok is True
    assert positive_root.ok is True
    assert negative_root.solutions == ["-3"]
    assert positive_root.solutions == ["3"]


def test_equation_solver_substitutes_memory_values_and_rejects_bad_equations():
    result = solve_for_variable("A*X = 10", "X", "0", {"A": "2"})
    assert result.ok is True
    assert result.solutions == ["5"]

    missing_value = solve_for_variable("A*X = 10", "X", "0")
    assert missing_value.ok is False
    assert "store values for a" in missing_value.error.lower()

    malicious = solve_for_variable(
        "X = __import__('os').system('echo hacked')", "X", "0"
    )
    assert malicious.ok is False
    assert malicious.error


def test_custom_formula_validation_errors_are_clear():
    with pytest.raises(CalcError, match="exactly one"):
        detect_custom_formula_variables("x + 1")

    with pytest.raises(CalcError, match="Unknown function"):
        detect_custom_formula_variables("y = mystery(x)")

    with pytest.raises(CalcError, match="reserved"):
        detect_custom_formula_variables("sin = x + 1")
    with pytest.raises(CalcError, match="Exponents above 20"):
        detect_custom_formula_variables("y = x^-21")

    assert detect_custom_formula_variables("result = rate*time") == [
        "rate",
        "result",
        "time",
    ]

def test_custom_formula_rejects_bad_and_malicious_input():
    bad_formula = solve_custom_formula("y = 2r", {"y": "", "r": "3"})
    assert bad_formula.ok is False
    assert "use * between values" in bad_formula.error.lower()

    malicious = solve_custom_formula(
        "x = __import__('os').system('echo hacked')",
        {"x": ""},
    )
    assert malicious.ok is False
    assert malicious.error
    assert "function" in malicious.error.lower() or "only" in malicious.error.lower()

    missing = solve_custom_formula("y = x + 1", {"y": "", "x": ""})
    assert missing.ok is False
    assert "exactly 1" in missing.error.lower()

    no_roots = solve_custom_formula("y = sqrt(x)", {"y": "-1", "x": ""})
    assert no_roots.ok is False
    assert "no real solutions" in no_roots.error.lower()

    divide_by_zero = solve_custom_formula("y = x / rate", {"y": "", "x": "3", "rate": "0"})
    assert divide_by_zero.ok is False
    assert "divide by zero" in divide_by_zero.error.lower()
