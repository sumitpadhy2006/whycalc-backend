"""Validated operations for the scientific calculator's non-COMP modes."""

from __future__ import annotations


import re
from typing import Any

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations


class ScientificModeError(ValueError):
    pass


def _numbers(value: str) -> list[float]:
    try:
        values = [float(item.strip()) for item in value.replace(";", ",").split(",") if item.strip()]
    except ValueError as exc:
        raise ScientificModeError("Enter numbers separated by commas.") from exc
    if not values:
        raise ScientificModeError("Enter at least one number.")
    return values


def _matrix(value: str) -> np.ndarray:
    try:
        rows = [[float(item.strip()) for item in row.split(",")] for row in value.split(";") if row.strip()]
    except ValueError as exc:
        raise ScientificModeError("Matrix values must be numbers separated by commas and rows by semicolons.") from exc
    if not rows or any(not row for row in rows) or len({len(row) for row in rows}) != 1:
        raise ScientificModeError("Enter a rectangular matrix, for example 1,2;3,4.")
    matrix = np.array(rows, dtype=float)
    if matrix.size > 100:
        raise ScientificModeError("Matrices are limited to 100 values.")
    return matrix


def _format(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return "\n".join(", ".join(f"{float(item):.10g}" for item in row) for row in np.atleast_2d(value))
    if isinstance(value, complex):
        real, imag = value.real, value.imag
        if abs(real) < 1e-12: real = 0
        if abs(imag) < 1e-12: imag = 0
        return f"{real:.10g}{imag:+.10g}i"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def _safe_sympy(expression: str) -> sp.Expr:
    expression = expression.strip().replace("^", "**").replace("×", "*")
    if len(expression) > 300 or not re.fullmatch(r"[A-Za-z0-9_+\-*/().,^=\s]+", expression):
        raise ScientificModeError("The expression contains unsupported characters.")
    try:
        return sp.sympify(expression, locals={"sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "pi": sp.pi, "e": sp.E})
    except (sp.SympifyError, TypeError) as exc:
        raise ScientificModeError("Enter a valid mathematical expression.") from exc


def calculate_scientific_mode(mode: str, operation: str, values: dict[str, str]) -> dict[str, str]:
    mode = mode.upper()
    operation = operation.strip().lower()

    if mode == "CMPLX":
        expression = values.get("expression", "").strip().replace("i", "I").replace("×", "*")
        if not expression or not re.fullmatch(r"[0-9I+\-*/().\s]+", expression):
            raise ScientificModeError("Enter a complex expression such as (2+3i)*(1-i).")
        try:
            result = complex(sp.N(parse_expr(
                expression,
                local_dict={"I": sp.I},
                transformations=standard_transformations + (implicit_multiplication_application,),
            )))
        except (sp.SympifyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise ScientificModeError("Enter a valid complex expression.") from exc
        return {"result": _format(result), "detail": "a + bi form"}

    if mode == "STAT":
        numbers = _numbers(values.get("numbers", ""))
        if operation == "sum": result = sum(numbers)
        elif operation == "mean": result = float(np.mean(numbers))
        elif operation == "median": result = float(np.median(numbers))
        elif operation in {"stdev", "standard deviation"}: result = float(np.std(numbers))
        elif operation == "min": result = min(numbers)
        elif operation == "max": result = max(numbers)
        else: raise ScientificModeError("Choose sum, mean, median, standard deviation, minimum, or maximum.")
        return {"result": _format(result), "detail": f"n = {len(numbers)}"}

    if mode == "BASE-N":
        raw = values.get("number", "").strip().upper()
        source = int(values.get("from_base", "10"))
        target = int(values.get("to_base", "2"))
        if source not in {2, 8, 10, 16} or target not in {2, 8, 10, 16}:
            raise ScientificModeError("Bases must be 2, 8, 10, or 16.")
        try: number = int(raw, source)
        except ValueError as exc: raise ScientificModeError("The number does not match its source base.") from exc
        if target == 10: result = str(number)
        else:
            sign = "-" if number < 0 else ""
            digits = "0123456789ABCDEF"
            number = abs(number)
            result = "0" if number == 0 else ""
            while number:
                result = digits[number % target] + result
                number //= target
            result = sign + result
        return {"result": result, "detail": f"base {source} → base {target}"}

    if mode == "EQN":
        equation = values.get("equation", "").strip()
        if "=" not in equation: raise ScientificModeError("Enter an equation such as 2*x+3=11.")
        left, right = equation.split("=", 1)
        relation = _safe_sympy(left) - _safe_sympy(right)
        symbols = sorted(relation.free_symbols, key=lambda symbol: str(symbol))
        if not symbols: raise ScientificModeError("Include a variable in the equation.")
        solutions = sp.solve(relation, symbols[0])
        if not solutions: raise ScientificModeError("No solution was found.")
        return {"result": ", ".join(str(solution) for solution in solutions), "detail": f"solved for {symbols[0]}"}

    if mode == "MATRIX":
        matrix = _matrix(values.get("matrix", ""))
        if operation == "transpose": result = matrix.T
        elif operation == "determinant":
            if matrix.shape[0] != matrix.shape[1]: raise ScientificModeError("Determinant needs a square matrix.")
            return {"result": _format(float(np.linalg.det(matrix))), "detail": "det(A)"}
        elif operation == "inverse":
            try: result = np.linalg.inv(matrix)
            except np.linalg.LinAlgError as exc: raise ScientificModeError("This matrix has no inverse.") from exc
        else: raise ScientificModeError("Choose transpose, determinant, or inverse.")
        return {"result": _format(result), "detail": operation}

    if mode == "VECTOR":
        first = np.array(_numbers(values.get("first", "")), dtype=float)
        second = np.array(_numbers(values.get("second", "")), dtype=float)
        if first.shape != second.shape: raise ScientificModeError("Both vectors must have the same dimensions.")
        if operation == "add": result = first + second
        elif operation == "subtract": result = first - second
        elif operation == "dot": return {"result": _format(float(np.dot(first, second))), "detail": "A · B"}
        elif operation == "cross":
            if len(first) != 3: raise ScientificModeError("Cross product requires 3D vectors.")
            result = np.cross(first, second)
        elif operation == "magnitude": return {"result": _format(float(np.linalg.norm(first))), "detail": "|A|"}
        else: raise ScientificModeError("Choose add, subtract, dot, cross, or magnitude.")
        return {"result": _format(result), "detail": operation}

    if mode == "TABLE":
        expression = values.get("expression", "").strip()
        xs = _numbers(values.get("x_values", ""))
        variable = values.get("variable", "x").strip() or "x"
        symbol = sp.Symbol(variable)
        formula = _safe_sympy(expression)
        if symbol not in formula.free_symbols: raise ScientificModeError(f"Use {variable} in the expression.")
        rows = [f"{x:g} → {_format(float(formula.subs(symbol, x)))}" for x in xs]
        return {"result": "\n".join(rows), "detail": f"table of {expression}"}

    raise ScientificModeError("Choose a supported scientific mode.")
