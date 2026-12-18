"""Safe validation and solving for user-defined formulas."""

from __future__ import annotations

import ast
import math
import re
import tokenize
from dataclasses import dataclass, field
from decimal import Decimal, DecimalException, InvalidOperation
from io import StringIO
from typing import Any

import sympy

from calc import (
    ALLOWED_CONSTANTS,
    ALLOWED_FUNCTIONS,
    MAX_AST_DEPTH,
    CalcError,
    CalcStep,
    _SafeEvaluator,
    _insert_implicit_multiplication,
    _rewrite_postfix_factorial,
    _wrap_numbers,
    calculate,
    format_decimal,
)

MAX_CUSTOM_FORMULA_LENGTH = 300
MAX_CUSTOM_FORMULA_VARIABLES = 8
MAX_CUSTOM_FORMULA_OPERATIONS = 500
MAX_CUSTOM_SOLUTIONS = 20

_RESERVED_NAMES = set(ALLOWED_CONSTANTS) | ALLOWED_FUNCTIONS
_SYMPY_FUNCTIONS = {
    "sqrt": sympy.sqrt,
    "ln": sympy.log,
    "log": lambda value: sympy.log(value, 10),
    "abs": sympy.Abs,
    "fact": sympy.factorial,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
    "tanh": sympy.tanh,
    "asin": sympy.asin,
    "acos": sympy.acos,
    "atan": sympy.atan,
    "exp": sympy.exp,
}


@dataclass
class CustomFormulaResult:
    ok: bool
    variables: list[str] = field(default_factory=list)
    solved_variable: str | None = None
    solutions: list[str] = field(default_factory=list)
    residual: str | None = None
    steps: list[CalcStep] = field(default_factory=list)
    error: str | None = None


def _normalize_side(source: str, allow_implicit_multiplication: bool = False) -> str:
    side = source.strip()
    if not side:
        raise CalcError("Both sides of the formula need an expression.")
    if any(ch in side for ch in ";@#$_\\\"'`~[]{}%"):
        raise CalcError("Only numbers, variables, operators, brackets, and math functions are allowed.")

    side = (
        side.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("π", "pi")
        .replace("√", "sqrt")
        .replace("^", "**")
    )
    side = _rewrite_postfix_factorial(side)
    if allow_implicit_multiplication:
        side = _insert_implicit_multiplication(side)

    try:
        tree = ast.parse(side, mode="eval")
    except (SyntaxError, tokenize.TokenError) as exc:
        raise CalcError(
            "Could not understand the formula. Use * between values, for example a*b (not ab)."
        ) from exc

    _validate_tree(tree)
    return side


def _validate_tree(tree: ast.AST) -> set[str]:
    variables: set[str] = set()

    def visit(node: ast.AST, depth: int = 0) -> None:
        if depth > MAX_AST_DEPTH:
            raise CalcError("Formula is nested too deeply.")

        if isinstance(node, ast.Expression):
            visit(node.body, depth + 1)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise CalcError("Only numeric constants are allowed in formulas.")
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise CalcError("Numeric constants must be finite.")
        elif isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise CalcError("Variable names cannot start with an underscore.")
            if node.id in ALLOWED_CONSTANTS:
                return
            if node.id in _RESERVED_NAMES:
                raise CalcError(f"'{node.id}' is reserved and cannot be a variable.")
            variables.add(node.id)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            visit(node.operand, depth + 1)
        elif isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            exponent = node.right
            if (
                isinstance(exponent, ast.UnaryOp)
                and isinstance(exponent.op, (ast.UAdd, ast.USub))
                and isinstance(exponent.operand, ast.Constant)
            ):
                exponent_value = exponent.operand.value
                if isinstance(exponent.op, ast.USub):
                    exponent_value = -exponent_value
            elif isinstance(exponent, ast.Constant):
                exponent_value = exponent.value
            else:
                exponent_value = None
            if (
                isinstance(node.op, ast.Pow)
                and isinstance(exponent_value, (int, float))
                and abs(exponent_value) > 20
            ):
                raise CalcError("Exponents above 20 cannot be solved safely.")
            visit(node.left, depth + 1)
            visit(node.right, depth + 1)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise CalcError("Only named math functions are allowed.")
            fn_name = node.func.id
            if fn_name not in ALLOWED_FUNCTIONS:
                raise CalcError(
                    f"Unknown function '{fn_name}'. Allowed functions: "
                    f"{', '.join(sorted(ALLOWED_FUNCTIONS))}."
                )
            if node.keywords or len(node.args) != 1:
                raise CalcError(f"Function '{fn_name}' expects exactly 1 input.")
            visit(node.args[0], depth + 1)
        else:
            raise CalcError("Only numbers, variables, and supported math operations are allowed.")

    visit(tree)
    if len(variables) > MAX_CUSTOM_FORMULA_VARIABLES:
        raise CalcError(
            f"A formula can use at most {MAX_CUSTOM_FORMULA_VARIABLES} variables."
        )
    return variables


def _parse_equation(
    equation: str,
    allow_implicit_multiplication: bool = False,
) -> tuple[str, str, ast.Expression, ast.Expression, list[str]]:
    source = equation.strip()
    if not source:
        raise CalcError("Enter a formula equation.")
    if len(source) > MAX_CUSTOM_FORMULA_LENGTH:
        raise CalcError(
            f"Formula is too long (maximum is {MAX_CUSTOM_FORMULA_LENGTH} characters)."
        )
    if source.count("=") != 1:
        raise CalcError("Enter one equation with exactly one '=' sign.")

    left_source, right_source = source.split("=", 1)
    left = _normalize_side(left_source, allow_implicit_multiplication)
    right = _normalize_side(right_source, allow_implicit_multiplication)
    try:
        left_tree = ast.parse(left, mode="eval")
        right_tree = ast.parse(right, mode="eval")
    except SyntaxError as exc:
        raise CalcError(
            "Could not understand the formula. Use * between values, for example a*b (not ab)."
        ) from exc

    variables = _validate_tree(left_tree) | _validate_tree(right_tree)
    if not variables:
        raise CalcError("A formula must contain at least one variable.")
    if len(variables) > MAX_CUSTOM_FORMULA_VARIABLES:
        raise CalcError(
            f"A formula can use at most {MAX_CUSTOM_FORMULA_VARIABLES} variables."
        )
    return left, right, left_tree, right_tree, sorted(variables, key=str.casefold)


def detect_custom_formula_variables(equation: str) -> list[str]:
    """Validate a formula and return its variable names in display order."""
    return _parse_equation(equation)[-1]


def _to_sympy(
    node: ast.AST,
    symbols: dict[str, sympy.Symbol],
    angle_mode: str,
) -> Any:
    if isinstance(node, ast.Expression):
        return _to_sympy(node.body, symbols, angle_mode)
    if isinstance(node, ast.Constant):
        return sympy.Rational(str(node.value))
    if isinstance(node, ast.Name):
        if node.id in symbols:
            return symbols[node.id]
        if node.id == "pi":
            return sympy.pi
        if node.id == "e":
            return sympy.E
        raise CalcError(f"Unknown symbol '{node.id}'.")
    if isinstance(node, ast.UnaryOp):
        value = _to_sympy(node.operand, symbols, angle_mode)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _to_sympy(node.left, symbols, angle_mode)
        right = _to_sympy(node.right, symbols, angle_mode)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        value = _to_sympy(node.args[0], symbols, angle_mode)
        if node.func.id in {"sin", "cos", "tan"}:
            if angle_mode == "DEG":
                value *= sympy.pi / 180
            elif angle_mode == "GRA":
                value *= sympy.pi / 200
        elif node.func.id in {"asin", "acos", "atan"}:
            result = _SYMPY_FUNCTIONS[node.func.id](value)
            if angle_mode == "DEG":
                return result * 180 / sympy.pi
            if angle_mode == "GRA":
                return result * 200 / sympy.pi
            return result
        return _SYMPY_FUNCTIONS[node.func.id](value)
    raise CalcError("This formula operation cannot be solved.")


def _substitute_labels(source: str, values: dict[str, str]) -> str:
    result = source
    for name in sorted(values, key=len, reverse=True):
        result = re.sub(rf"\b{re.escape(name)}\b", values[name], result)
    return result


def solve_for_variable(
    equation: str,
    variable: str,
    guess: str,
    values: dict[str, str] | None = None,
    angle_mode: str = "DEG",
) -> CustomFormulaResult:
    """Numerically solve one validated equation near an initial guess."""
    try:
        left, right, left_tree, right_tree, variables = _parse_equation(
            equation, allow_implicit_multiplication=True
        )
        if variable not in variables:
            raise CalcError(f"The equation does not contain variable {variable}.")

        supplied_values = values or {}
        unknown_keys = set(supplied_values) - set(variables)
        if unknown_keys:
            raise CalcError(f"Unknown variable input: {', '.join(sorted(unknown_keys))}.")
        missing = [name for name in variables if name != variable and name not in supplied_values]
        if missing:
            raise CalcError(
                f"Store values for {', '.join(missing)} before solving for {variable}."
            )

        numeric_values: dict[str, Decimal] = {}
        text_values: dict[str, str] = {}
        for name in variables:
            if name == variable:
                continue
            raw_value = str(supplied_values[name]).strip()
            calc_result = calculate(raw_value, angle_mode=angle_mode)
            if not calc_result.ok or calc_result.result is None:
                raise CalcError(f"Invalid value for {name}: {calc_result.error}")
            numeric_values[name] = Decimal(calc_result.result)
            text_values[name] = calc_result.result

        guess_result = calculate(guess, angle_mode=angle_mode)
        if not guess_result.ok or guess_result.result is None:
            raise CalcError(f"Invalid starting guess: {guess_result.error}")
        initial_guess = Decimal(guess_result.result)

        symbols = {name: sympy.Symbol(name, real=True) for name in variables}
        residual = _to_sympy(left_tree, symbols, angle_mode) - _to_sympy(
            right_tree, symbols, angle_mode
        )
        substitutions = {
            symbols[name]: sympy.Rational(format_decimal(value))
            for name, value in numeric_values.items()
        }
        residual = residual.subs(substitutions)
        if int(sympy.count_ops(residual)) > MAX_CUSTOM_FORMULA_OPERATIONS:
            raise CalcError("Formula is too complex to solve safely.")
        for node in sympy.preorder_traversal(residual):
            if (
                node.is_Pow
                and node.exp.is_number
                and node.exp.is_real
                and (node.exp > 20 or node.exp < -20)
            ):
                raise CalcError("Exponents above 20 cannot be solved safely.")
        if residual == 0:
            raise CalcError(
                f"The equation has infinitely many values for {variable}; it does not determine it."
            )

        root = sympy.nsolve(
            residual,
            symbols[variable],
            sympy.Float(str(initial_guess), 50),
            maxsteps=80,
            prec=50,
        )
        root = sympy.N(root, 55)
        if root.is_real is not True or root.is_finite is not True:
            raise CalcError(f"No real solution was found for {variable} near {guess}.")
        root_value = Decimal(str(root))
        if not root_value.is_finite():
            raise CalcError(f"No real solution was found for {variable} near {guess}.")
        formatted_root = format_decimal(root_value)

        evaluated_values = {**numeric_values, variable: root_value}
        left_value = _SafeEvaluator(
            angle_mode=angle_mode, variables=evaluated_values, record_steps=False
        ).evaluate(ast.parse(_wrap_numbers(left), mode="eval"))
        right_value = _SafeEvaluator(
            angle_mode=angle_mode, variables=evaluated_values, record_steps=False
        ).evaluate(ast.parse(_wrap_numbers(right), mode="eval"))
        difference = format_decimal(left_value - right_value)
        substitution_values = {**text_values, variable: formatted_root}
        substituted = (
            _substitute_labels(left, substitution_values)
            + " = "
            + _substitute_labels(right, substitution_values)
        )
        steps = [
            CalcStep(
                expression=equation.strip(),
                description="Substitute stored values into the equation.",
                result=substituted,
            ),
            CalcStep(
                expression=f"Solve for {variable}",
                description=f"Find the real solution nearest the starting guess {format_decimal(initial_guess)}.",
                result=f"{variable} = {formatted_root}",
            ),
            CalcStep(
                expression="L − R",
                description="Check the difference between the left and right sides.",
                result=difference,
            ),
        ]
        return CustomFormulaResult(
            ok=True,
            variables=variables,
            solved_variable=variable,
            solutions=[formatted_root],
            residual=difference,
            steps=steps,
        )
    except (
        CalcError,
        sympy.SympifyError,
        ValueError,
        ZeroDivisionError,
        DecimalException,
        NotImplementedError,
        TypeError,
        OverflowError,
        RecursionError,
        RuntimeError,
    ) as exc:
        return CustomFormulaResult(
            ok=False,
            error=str(exc) or f"Could not solve for {variable}. Try a different guess.",
        )


def solve_custom_formula(
    equation: str,
    values: dict[str, str],
    angle_mode: str = "DEG",
) -> CustomFormulaResult:
    """Solve an equation for exactly one blank variable with a validated AST."""
    try:
        left, right, left_tree, right_tree, variables = _parse_equation(equation)
        unknown_keys = set(values) - set(variables)
        if unknown_keys:
            raise CalcError(f"Unknown variable input: {', '.join(sorted(unknown_keys))}.")

        missing = [name for name in variables if not str(values.get(name, "")).strip()]
        if len(missing) != 1:
            raise CalcError(
                f"Leave exactly 1 variable blank to solve (currently {len(missing)} blank)."
            )
        target = missing[0]

        numeric_values: dict[str, Decimal] = {}
        text_values: dict[str, str] = {}
        for name in variables:
            if name == target:
                continue
            raw_value = str(values[name]).strip()
            calc_result = calculate(raw_value, angle_mode=angle_mode)
            if not calc_result.ok or calc_result.result is None:
                raise CalcError(f"Invalid value for {name}: {calc_result.error}")
            numeric_values[name] = Decimal(calc_result.result)
            text_values[name] = calc_result.result

        symbols = {name: sympy.Symbol(name, real=True) for name in variables}
        lhs = _to_sympy(left_tree, symbols, angle_mode)
        rhs = _to_sympy(right_tree, symbols, angle_mode)
        residual = lhs - rhs
        substitutions = {
            symbols[name]: sympy.Rational(format_decimal(value))
            for name, value in numeric_values.items()
        }
        residual = residual.subs(substitutions)
        if int(sympy.count_ops(residual)) > MAX_CUSTOM_FORMULA_OPERATIONS:
            raise CalcError("Formula is too complex to solve safely.")
        for node in sympy.preorder_traversal(residual):
            if (
                node.is_Pow
                and node.exp.is_number
                and node.exp.is_real
                and (node.exp > 20 or node.exp < -20)
            ):
                raise CalcError("Exponents above 20 cannot be solved safely.")

        target_symbol = symbols[target]
        if residual == 0:
            raise CalcError(
                f"The equation has infinitely many values for {target}; it does not determine it."
            )
        probe_values = dict(numeric_values)
        probe_values[target] = Decimal(1)
        for side in (left, right):
            _SafeEvaluator(
                angle_mode=angle_mode, variables=probe_values, record_steps=False
            ).evaluate(ast.parse(_wrap_numbers(side), mode="eval"))
        raw_solutions = sympy.solve(residual, target_symbol, dict=False, simplify=False)
        if not isinstance(raw_solutions, (list, tuple)):
            raw_solutions = [raw_solutions]
        if len(raw_solutions) > MAX_CUSTOM_SOLUTIONS:
            raise CalcError(
                f"More than {MAX_CUSTOM_SOLUTIONS} solutions were found; simplify the formula to show them safely."
            )

        solutions: list[str] = []
        for solution in raw_solutions:
            if target_symbol in solution.free_symbols:
                continue
            numeric = sympy.N(solution, 55)
            if numeric.is_real is not True or numeric.is_finite is not True:
                continue
            try:
                decimal_value = Decimal(str(numeric))
            except (InvalidOperation, ValueError) as exc:
                raise CalcError(f"Could not represent a solution for {target}.") from exc
            if not decimal_value.is_finite():
                continue
            formatted = format_decimal(decimal_value)
            if formatted not in solutions:
                solutions.append(formatted)

        if not solutions:
            raise CalcError(f"No real solutions were found for {target}.")

        substituted = (
            _substitute_labels(left, text_values)
            + " = "
            + _substitute_labels(right, text_values)
        )
        evaluator_values = dict(numeric_values)
        evaluator_steps: list[CalcStep] = []
        for solution in solutions:
            evaluator_values[target] = Decimal(solution)
            left_value = _SafeEvaluator(
                angle_mode=angle_mode, variables=evaluator_values, record_steps=False
            ).evaluate(ast.parse(_wrap_numbers(left), mode="eval"))
            right_value = _SafeEvaluator(
                angle_mode=angle_mode, variables=evaluator_values, record_steps=False
            ).evaluate(ast.parse(_wrap_numbers(right), mode="eval"))
            evaluator_steps.append(
                CalcStep(
                    expression=f"{target} = {solution}",
                    description="Evaluate both sides after substitution.",
                    result=f"{format_decimal(left_value)} = {format_decimal(right_value)}",
                )
            )
        steps = [
            CalcStep(
                expression=equation.strip(),
                description="Substitute the values you entered into the equation.",
                result=substituted,
            ),
            CalcStep(
                expression=f"Solve for {target}",
                description=f"Find real solution{'s' if len(solutions) != 1 else ''} for {target}.",
                result=", ".join(f"{target} = {value}" for value in solutions),
            ),
        ] + evaluator_steps
        return CustomFormulaResult(
            ok=True,
            variables=variables,
            solved_variable=target,
            solutions=solutions,
            steps=steps,
        )
    except (
        CalcError,
        sympy.SympifyError,
        ValueError,
        ZeroDivisionError,
        DecimalException,
        NotImplementedError,
        TypeError,
        OverflowError,
        RecursionError,
    ) as exc:
        return CustomFormulaResult(
            ok=False,
            error=str(exc) or "Could not solve this formula.",
        )
