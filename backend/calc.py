"""Safe, high-precision calculator engine for WhyCalc.

Uses Python's `ast` module (never `eval()` or `sympify()`) and `decimal.Decimal`
with 50+ digit precision, large integer factorials (like 1000!), human-friendly
error messages, and step-by-step explanations.
"""

from __future__ import annotations

import ast
import io
import math
import re
import sys
import tokenize
from typing import Any

import numpy as np
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from typing import Callable

# Allow large exact integer results like 1000! (2,568 digits) or up to ~20,000 digits
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(25000)

# Safe operational limits
MAX_EXPR_LENGTH = 500
MAX_AST_DEPTH = 64
MAX_FACTORIAL = 5000
MAX_EXPONENT = 10000
DISPLAY_PRECISION = 55
INTERNAL_PRECISION = 80

# 80+ digit mathematical constants for high-precision Decimal arithmetic
PI_STR = (
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421170679"
)
E_STR = (
    "2.71828182845904523536028747135266249775724709369995"
    "95749669676277240766303535475945713821785251664274"
)

ALLOWED_CONSTANTS = {
    "pi": PI_STR,
    "e": E_STR,
}

ALLOWED_FUNCTIONS = {
    "sin",
    "cos",
    "tan",
    "sqrt",
    "log",
    "ln",
    "abs",
    "fact",
    "sinh",
    "cosh",
    "tanh",
    "asin",
    "acos",
    "atan",
    "exp",
}


class CalcError(Exception):
    """Raised when an expression has invalid syntax, unsupported ops, or math errors."""


@dataclass
class CalcStep:
    """A single human-readable calculation step."""

    expression: str
    description: str
    result: str


@dataclass
class CalcResult:
    """Outcome of evaluating an expression."""

    ok: bool
    expression: str
    result: str | None = None
    steps: list[CalcStep] = field(default_factory=list)
    error: str | None = None


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {word}"


def check_brackets(expr: str) -> None:
    """Validate bracket balance and produce clear human-friendly error messages."""
    open_count = expr.count("(")
    close_count = expr.count(")")

    # Check if any mismatched square/curly brackets were used
    if any(ch in expr for ch in "[]{}"):
        raise CalcError("Use round brackets ( ) instead of [ ] or { }.")

    balance = 0
    for ch in expr:
        if ch == "(":
            balance += 1
        elif ch == ")":
            balance -= 1
            if balance < 0:
                if open_count == 0:
                    raise CalcError(
                        f"You closed {_plural(close_count, 'bracket')} without opening any."
                    )
                raise CalcError(
                    f"You opened {open_count} "
                    f"{'bracket' if open_count == 1 else 'brackets'} "
                    f"but closed {close_count}."
                )

    if open_count != close_count:
        raise CalcError(
            f"You opened {open_count} "
            f"{'bracket' if open_count == 1 else 'brackets'} "
            f"but closed {close_count}."
        )


def _preprocess_expression(raw: str, allowed_vars: set[str] | None = None) -> str:
    """Normalize calculator symbols, implicit multiplication, postfix ! and %."""
    expr = raw.strip()
    if not expr:
        raise CalcError("Please enter a calculation.")
    if len(expr) > MAX_EXPR_LENGTH:
        raise CalcError(
            f"Expression is too long ({len(expr)} characters; maximum is {MAX_EXPR_LENGTH})."
        )

    # Reject characters that could never belong to a valid math expression
    if any(ch in expr for ch in ";@#$_\\\"'`~"):
        raise CalcError("Only numbers, operators, brackets, and math functions are allowed.")

    check_brackets(expr)

    # Normalize common unicode math symbols
    expr = (
        expr.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("π", "pi")
        .replace("⁻¹", "^(-1)")
        .replace("⁻²", "^(-2)")
        .replace("²", "^2")
        .replace("³", "^3")
        .replace("√", "sqrt")
        .replace("^", "**")
    )

    # Reject empty brackets like "()" or "sin()"
    if re.search(r"\(\s*\)", expr):
        raise CalcError("Found empty brackets '()'. Put a number or expression inside.")

    # Convert postfix factorial '!' into fact(...)
    expr = _rewrite_postfix_factorial(expr)

    # Convert postfix percent '%' (e.g. 50% or (20+30)%) into (x / 100),
    # while leaving binary modulo like `10 % 3` intact.
    expr = _rewrite_postfix_percent(expr)

    # Insert implicit multiplication (e.g. 2(3+4), (2)(3), 2pi, 3sin(30), 3x)
    expr = _insert_implicit_multiplication(expr, allowed_vars=allowed_vars)

    # Wrap all numeric literals with _num("...") so Decimal keeps exact precision
    expr = _wrap_numbers(expr)
    return expr


def _find_matching_open_paren(chars: list[str], close_idx: int) -> int:
    depth = 0
    for idx in range(close_idx, -1, -1):
        if chars[idx] == ")":
            depth += 1
        elif chars[idx] == "(":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _rewrite_postfix_factorial(expr: str) -> str:
    """Turn `5!` or `(2+3)!` into `fact(5)` or `fact(2+3)`."""
    while "!" in expr:
        idx = expr.find("!")
        left = idx - 1
        while left >= 0 and expr[left].isspace():
            left -= 1
        if left < 0:
            raise CalcError("Put a number before '!', like 5!.")

        if expr[left] == ")":
            start = _find_matching_open_paren(list(expr), left)
            if start < 0:
                raise CalcError("Unmatched bracket before '!'.")
            # Include function name if this is e.g. sqrt(16)!
            fn_start = start
            while fn_start > 0 and (expr[fn_start - 1].isalnum() or expr[fn_start - 1] == "_"):
                fn_start -= 1
            inner = expr[fn_start : left + 1]
            expr = f"{expr[:fn_start]}fact({inner}){expr[idx + 1:]}"
        elif expr[left].isdigit() or expr[left] == ".":
            start = left
            while start > 0 and (expr[start - 1].isdigit() or expr[start - 1] == "."):
                start -= 1
            number = expr[start : left + 1]
            expr = f"{expr[:start]}fact({number}){expr[idx + 1:]}"
        elif expr[left].isalpha():
            start = left
            while start > 0 and (expr[start - 1].isalnum() or expr[start - 1] == "_"):
                start -= 1
            ident = expr[start : left + 1]
            expr = f"{expr[:start]}fact({ident}){expr[idx + 1:]}"
        else:
            raise CalcError("Put a number or bracketed expression before '!'.")
    return expr


def _rewrite_postfix_percent(expr: str) -> str:
    """Turn postfix `%` (like 50% or (10+20)%) into `(x / 100)`."""
    i = 0
    while i < len(expr):
        if expr[i] != "%":
            i += 1
            continue

        # Look right past whitespace: if followed by a value start, treat as binary modulo
        right = i + 1
        while right < len(expr) and expr[right].isspace():
            right += 1
        is_binary_mod = right < len(expr) and (
            expr[right].isdigit() or expr[right] == "." or expr[right] == "(" or expr[right].isalpha()
        )
        if is_binary_mod:
            i += 1
            continue

        # Otherwise it's postfix percentage!
        left = i - 1
        while left >= 0 and expr[left].isspace():
            left -= 1
        if left < 0:
            raise CalcError("Put a number before '%', like 50%.")

        if expr[left] == ")":
            start = _find_matching_open_paren(list(expr), left)
            if start < 0:
                raise CalcError("Unmatched bracket before '%'.")
            fn_start = start
            while fn_start > 0 and (expr[fn_start - 1].isalnum() or expr[fn_start - 1] == "_"):
                fn_start -= 1
            target = expr[fn_start : left + 1]
            replacement = f"(({target}) / 100)"
            expr = f"{expr[:fn_start]}{replacement}{expr[i + 1:]}"
            i = fn_start + len(replacement)
        elif expr[left].isdigit() or expr[left] == "." or expr[left].isalpha():
            start = left
            while start > 0 and (
                expr[start - 1].isdigit() or expr[start - 1] == "." or expr[start - 1].isalpha()
            ):
                start -= 1
            target = expr[start : left + 1]
            replacement = f"({target} / 100)"
            expr = f"{expr[:start]}{replacement}{expr[i + 1:]}"
            i = start + len(replacement)
        else:
            raise CalcError("Put a number before '%', like 50%.")
    return expr


def _insert_implicit_multiplication(
    expr: str, allowed_vars: set[str] | None = None
) -> str:
    """Insert `*` for patterns like `2(3)`, `(2)(3)`, `2pi`, `2sin(30)`, `3x`."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(expr).readline))
    except tokenize.TokenError as exc:
        raise CalcError(f"Could not read the expression: {exc}") from exc

    vars_set = allowed_vars or set()
    out: list[str] = []
    prev_tok: tokenize.TokenInfo | None = None

    for tok in tokens:
        if tok.type in (tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE):
            continue
        if tok.type == tokenize.ERRORTOKEN:
            raise CalcError(f"Unexpected character '{tok.string}' in expression.")

        if prev_tok is not None:
            prev_is_value_end = (
                prev_tok.type == tokenize.NUMBER
                or prev_tok.string == ")"
                or (
                    prev_tok.type == tokenize.NAME
                    and (prev_tok.string in ALLOWED_CONSTANTS or prev_tok.string in vars_set)
                )
            )
            curr_is_value_start = (
                tok.type == tokenize.NUMBER
                or tok.string == "("
                or tok.type == tokenize.NAME
            )
            if prev_is_value_end and curr_is_value_start:
                out.append("*")

        out.append(tok.string)
        prev_tok = tok

    return " ".join(out)


def _wrap_numbers(expr: str) -> str:
    """Wrap numeric literals as `_num('...')` so Decimal preserves full precision."""
    tokens = list(tokenize.generate_tokens(io.StringIO(expr).readline))
    pieces: list[str] = []
    for tok in tokens:
        if tok.type in (tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE):
            continue
        if tok.type == tokenize.NUMBER:
            # Reject complex 'j' or hex/oct/bin literals with a friendly message
            lower = tok.string.lower()
            if "j" in lower or lower.startswith(("0x", "0o", "0b")):
                raise CalcError(f"Number format '{tok.string}' is not supported.")
            pieces.append(f'_num("{tok.string}")')
        else:
            pieces.append(tok.string)
    return " ".join(pieces)


def format_decimal(value: Decimal, max_sig_digits: int = DISPLAY_PRECISION) -> str:
    """Format a Decimal cleanly without floating-point artifacts or unnecessary trailing zeros."""
    with localcontext() as ctx:
        ctx.prec = INTERNAL_PRECISION
        if value == 0:
            return "0"

        # If exact integer (even huge like 1000!), render exact integer digits
        if value == value.to_integral_value():
            text = format(value.to_integral_value(), "f")
            return "0" if text == "-0" else text

        # Round to display precision to strip guard-digit noise (e.g. from trig Taylor series)
        exp = value.adjusted()
        if exp < -max_sig_digits:
            # Very close to zero (e.g. 1e-75 from sin(180°)) -> treat as 0
            return "0"

        # Quantize to max_sig_digits significant figures
        quant_exp = exp - max_sig_digits + 1
        rounded = value.quantize(Decimal(1).scaleb(quant_exp), rounding=ROUND_HALF_UP)
        if rounded == 0:
            return "0"

        # Convert to fixed-point string if reasonable magnitude, otherwise scientific
        adj = rounded.adjusted()
        if -15 <= adj <= 40:
            text = format(rounded, "f")
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            return "0" if text == "-0" else text

        # Normalize for scientific notation cleanly
        norm = rounded.normalize()
        text = str(norm)
        return "0" if text == "-0" else text


def _reduce_radians(rad: Decimal) -> Decimal:
    """Reduce angle in radians into [-pi, pi] using high-precision pi."""
    with localcontext() as ctx:
        ctx.prec = INTERNAL_PRECISION
        pi = Decimal(PI_STR)
        two_pi = pi * 2
        k = (rad / two_pi).to_integral_value(rounding=ROUND_HALF_UP)
        return rad - k * two_pi


def _decimal_sin(rad: Decimal) -> Decimal:
    """Compute sin(rad) at INTERNAL_PRECISION using Taylor series."""
    with localcontext() as ctx:
        ctx.prec = INTERNAL_PRECISION
        x = _reduce_radians(rad)
        x_sq = x * x
        term = x
        total = x
        n = 1
        eps = Decimal(1).scaleb(-(INTERNAL_PRECISION - 4))
        while abs(term) > eps:
            term = -term * x_sq / Decimal((2 * n) * (2 * n + 1))
            total += term
            n += 1
        return total


def _decimal_cos(rad: Decimal) -> Decimal:
    """Compute cos(rad) at INTERNAL_PRECISION using Taylor series."""
    with localcontext() as ctx:
        ctx.prec = INTERNAL_PRECISION
        x = _reduce_radians(rad)
        x_sq = x * x
        term = Decimal(1)
        total = Decimal(1)
        n = 1
        eps = Decimal(1).scaleb(-(INTERNAL_PRECISION - 4))
        while abs(term) > eps:
            term = -term * x_sq / Decimal((2 * n - 1) * (2 * n))
            total += term
            n += 1
        return total


def _to_radians(angle: Decimal, angle_mode: str) -> Decimal:
    mode = angle_mode.upper()
    if mode == "RAD":
        return angle
    if mode in {"DEG", "GRA"}:
        divisor = Decimal(180 if mode == "DEG" else 200)
        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION
            return angle * Decimal(PI_STR) / divisor
    raise CalcError(f"Unknown angle mode '{angle_mode}'. Use 'DEG', 'RAD', or 'GRA'.")


def _angle_unit(angle_mode: str) -> str:
    return {"DEG": "°", "RAD": " rad", "GRA": " gon"}[angle_mode]


def _safe_power(base: Decimal, exp: Decimal) -> Decimal:
    """Evaluate base ** exp safely using Decimal with overflow protection."""
    with localcontext() as ctx:
        ctx.prec = INTERNAL_PRECISION

        if base == 0 and exp < 0:
            raise CalcError("Cannot raise 0 to a negative power (division by zero).")
        if base == 0 and exp == 0:
            return Decimal(1)

        if abs(exp) > Decimal(MAX_EXPONENT) and abs(base) != Decimal(1):
            raise CalcError(
                f"Exponent is too large to calculate safely (maximum is {MAX_EXPONENT:,})."
            )

        is_int_exp = exp == exp.to_integral_value()
        if is_int_exp:
            int_exp = int(exp)
            # If base is an integer and exponent is positive & reasonable, compute exact integer
            if int_exp >= 0 and base == base.to_integral_value():
                int_base = int(base)
                # Guard digit explosion: bit_length * exp roughly estimates binary bits
                estimated_digits = (
                    (abs(int_base).bit_length() * int_exp) * 0.30103
                    if int_base != 0
                    else 1
                )
                if estimated_digits > 20000:
                    raise CalcError("Power result is too large to display safely.")
                return Decimal(int_base**int_exp)
            return base**int_exp

        # Fractional exponent
        if base < 0:
            raise CalcError("Cannot raise a negative number to a fractional power.")
        return (exp * base.ln()).exp()


def _safe_factorial(val: Decimal) -> Decimal:
    """Compute exact integer factorial with safe bounds."""
    if val != val.to_integral_value() or val < 0:
        raise CalcError(
            "Factorial (!) only works for non-negative whole numbers like 5 or 0."
        )
    n = int(val)
    if n > MAX_FACTORIAL:
        raise CalcError(
            f"Number is too large for factorial (maximum allowed is {MAX_FACTORIAL}!)."
        )
    return Decimal(math.factorial(n))


class _SafeEvaluator:
    """AST-based expression evaluator that records step-by-step explanations."""

    def __init__(
        self,
        angle_mode: str = "DEG",
        variables: dict[str, Decimal] | None = None,
        record_steps: bool = True,
    ) -> None:
        self.angle_mode = angle_mode.upper()
        self.variables = variables or {}
        self.record_steps = record_steps
        self.steps: list[CalcStep] = []

    def _add_step(self, expression: str, description: str, result: str) -> None:
        if self.record_steps:
            self.steps.append(
                CalcStep(expression=expression, description=description, result=result)
            )

    def evaluate(self, node: ast.AST, depth: int = 0) -> Decimal:
        if depth > MAX_AST_DEPTH:
            raise CalcError("Expression is nested too deeply.")

        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION

            if isinstance(node, ast.Expression):
                return self.evaluate(node.body, depth + 1)

            if isinstance(node, ast.Name):
                name = node.id
                if name in self.variables:
                    return self.variables[name]
                if name in ALLOWED_CONSTANTS:
                    val = Decimal(ALLOWED_CONSTANTS[name])
                    self._add_step(
                        expression=name,
                        description=f"Use constant {name} ≈ {format_decimal(val, 12)}",
                        result=format_decimal(val),
                    )
                    return val
                raise CalcError(
                    f"Unknown symbol '{name}'. Allowed constants: pi, e. "
                    f"Allowed functions: {', '.join(sorted(ALLOWED_FUNCTIONS))}."
                )

            if isinstance(node, ast.Call):
                return self._eval_call(node, depth)

            if isinstance(node, ast.UnaryOp):
                operand = self.evaluate(node.operand, depth + 1)
                if isinstance(node.op, ast.UAdd):
                    return +operand
                if isinstance(node.op, ast.USub):
                    res = -operand
                    if not isinstance(node.operand, ast.Call):
                        self._add_step(
                            expression=f"-({format_decimal(operand)})",
                            description=f"Negate value to get {format_decimal(res)}",
                            result=format_decimal(res),
                        )
                    return res
                raise CalcError("Unsupported unary operator.")

            if isinstance(node, ast.BinOp):
                return self._eval_binop(node, depth)

            raise CalcError("Only mathematical expressions are allowed.")

    def _eval_call(self, node: ast.Call, depth: int) -> Decimal:
        if not isinstance(node.func, ast.Name):
            raise CalcError("Unsupported function call.")
        fn_name = node.func.id

        # Internal exact-number wrapper `_num("12.34")`
        if fn_name == "_num":
            if (
                len(node.args) != 1
                or node.keywords
                or not isinstance(node.args[0], ast.Constant)
                or not isinstance(node.args[0].value, str)
            ):
                raise CalcError("Invalid number literal.")
            try:
                return Decimal(node.args[0].value)
            except InvalidOperation as exc:
                raise CalcError(f"Invalid number '{node.args[0].value}'.") from exc

        if fn_name not in ALLOWED_FUNCTIONS:
            raise CalcError(
                f"Unknown function '{fn_name}'. "
                f"Allowed functions: {', '.join(sorted(ALLOWED_FUNCTIONS))}."
            )
        if node.keywords or len(node.args) != 1:
            raise CalcError(f"Function '{fn_name}' expects exactly 1 input.")

        arg_val = self.evaluate(node.args[0], depth + 1)
        arg_str = format_decimal(arg_val)

        handlers: dict[str, Callable[[Decimal], tuple[Decimal, str, str]]] = {
            "sqrt": self._fn_sqrt,
            "ln": self._fn_ln,
            "log": self._fn_log10,
            "abs": self._fn_abs,
            "fact": self._fn_fact,
            "sin": self._fn_sin,
            "cos": self._fn_cos,
            "tan": self._fn_tan,
            "sinh": lambda x: self._fn_extra(x, "sinh"),
            "cosh": lambda x: self._fn_extra(x, "cosh"),
            "tanh": lambda x: self._fn_extra(x, "tanh"),
            "asin": lambda x: self._fn_extra(x, "asin"),
            "acos": lambda x: self._fn_extra(x, "acos"),
            "atan": lambda x: self._fn_extra(x, "atan"),
            "exp": lambda x: self._fn_extra(x, "exp"),
        }
        res, expr_label, desc = handlers[fn_name](arg_val)
        self._add_step(
            expression=expr_label,
            description=desc,
            result=format_decimal(res),
        )
        return res

    def _fn_sqrt(self, x: Decimal) -> tuple[Decimal, str, str]:
        if x < 0:
            raise CalcError(
                "Cannot take the square root of a negative number (real numbers only)."
            )
        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION
            res = x.sqrt()
        return res, f"sqrt({format_decimal(x)})", f"Square root of {format_decimal(x)} = {format_decimal(res)}"

    def _fn_ln(self, x: Decimal) -> tuple[Decimal, str, str]:
        if x <= 0:
            raise CalcError("Natural logarithm ln(x) only works for numbers greater than 0.")
        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION
            res = x.ln()
        return res, f"ln({format_decimal(x)})", f"Natural log of {format_decimal(x)} = {format_decimal(res)}"

    def _fn_log10(self, x: Decimal) -> tuple[Decimal, str, str]:
        if x <= 0:
            raise CalcError("Logarithm log(x) only works for numbers greater than 0.")
        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION
            res = x.log10()
        return res, f"log({format_decimal(x)})", f"Base-10 log of {format_decimal(x)} = {format_decimal(res)}"

    def _fn_abs(self, x: Decimal) -> tuple[Decimal, str, str]:
        res = abs(x)
        return res, f"abs({format_decimal(x)})", f"Absolute value of {format_decimal(x)} = {format_decimal(res)}"

    def _fn_fact(self, x: Decimal) -> tuple[Decimal, str, str]:
        res = _safe_factorial(x)
        x_str = format_decimal(x)
        res_str = format_decimal(res)
        preview = res_str if len(res_str) <= 30 else f"{res_str[:18]}... ({len(res_str)} digits)"
        return res, f"{x_str}!", f"Factorial {x_str}! = {preview}"

    def _fn_sin(self, x: Decimal) -> tuple[Decimal, str, str]:
        rad = _to_radians(x, self.angle_mode)
        res = _decimal_sin(rad)
        unit = _angle_unit(self.angle_mode)
        return (
            res,
            f"sin({format_decimal(x)}{unit})",
            f"Sine of {format_decimal(x)}{unit} = {format_decimal(res)}",
        )

    def _fn_cos(self, x: Decimal) -> tuple[Decimal, str, str]:
        rad = _to_radians(x, self.angle_mode)
        res = _decimal_cos(rad)
        unit = _angle_unit(self.angle_mode)
        return (
            res,
            f"cos({format_decimal(x)}{unit})",
            f"Cosine of {format_decimal(x)}{unit} = {format_decimal(res)}",
        )

    def _fn_tan(self, x: Decimal) -> tuple[Decimal, str, str]:
        rad = _to_radians(x, self.angle_mode)
        cos_val = _decimal_cos(rad)
        if abs(cos_val) < Decimal("1e-55"):
            unit = _angle_unit(self.angle_mode)
            raise CalcError(
                f"tan({format_decimal(x)}{unit}) is undefined because cos({format_decimal(x)}{unit}) is 0."
            )
        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION
            res = _decimal_sin(rad) / cos_val
        unit = _angle_unit(self.angle_mode)
        return (
            res,
            f"tan({format_decimal(x)}{unit})",
            f"Tangent of {format_decimal(x)}{unit} = {format_decimal(res)}",
        )

    def _fn_extra(self, x: Decimal, name: str) -> tuple[Decimal, str, str]:
        functions = {
            "sinh": math.sinh,
            "cosh": math.cosh,
            "tanh": math.tanh,
            "asin": math.asin,
            "acos": math.acos,
            "atan": math.atan,
            "exp": math.exp,
        }
        try:
            argument = float(x)
            if name in {"asin", "acos"} and not -1 <= argument <= 1:
                raise CalcError(f"{name}(x) only works when x is between -1 and 1.")
            result = functions[name](argument)
            if name in {"asin", "acos", "atan"}:
                if self.angle_mode == "DEG":
                    result = math.degrees(result)
                elif self.angle_mode == "GRA":
                    result = math.degrees(result) * (10 / 9)
            if not math.isfinite(result):
                raise CalcError(f"{name} result is too large to display.")
        except OverflowError as exc:
            raise CalcError(f"{name} result is too large to display.") from exc
        except ValueError as exc:
            raise CalcError(f"{name} is undefined for this input.") from exc
        decimal_result = Decimal(str(result))
        return (
            decimal_result,
            f"{name}({format_decimal(x)})",
            f"{name}({format_decimal(x)}) = {format_decimal(decimal_result)}",
        )

    def _eval_binop(self, node: ast.BinOp, depth: int) -> Decimal:
        left = self.evaluate(node.left, depth + 1)
        right = self.evaluate(node.right, depth + 1)
        l_str = format_decimal(left)
        r_str = format_decimal(right)

        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION

            if isinstance(node.op, ast.Add):
                res = left + right
                op_sym, verb = "+", "Add"
            elif isinstance(node.op, ast.Sub):
                res = left - right
                op_sym, verb = "-", "Subtract"
            elif isinstance(node.op, ast.Mult):
                res = left * right
                op_sym, verb = "×", "Multiply"
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise CalcError("Cannot divide by zero.")
                res = left / right
                op_sym, verb = "÷", "Divide"
            elif isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise CalcError("Cannot divide by zero.")
                res = left // right
                op_sym, verb = "//", "Integer divide"
            elif isinstance(node.op, ast.Mod):
                if right == 0:
                    raise CalcError("Cannot take remainder when dividing by zero.")
                res = left % right
                op_sym, verb = "%", "Remainder of"
            elif isinstance(node.op, ast.Pow):
                res = _safe_power(left, right)
                op_sym, verb = "^", "Raise to power"
            else:
                raise CalcError("Unsupported math operator.")

        res_str = format_decimal(res)
        res_preview = res_str if len(res_str) <= 36 else f"{res_str[:22]}... ({len(res_str)} digits)"
        self._add_step(
            expression=f"{l_str} {op_sym} {r_str}",
            description=f"{verb}: {l_str} {op_sym} {r_str} = {res_preview}",
            result=res_str,
        )
        return res


@dataclass
class GraphResult:
    """Outcome of sampling a function y = f(x) for Plotly graphing."""

    ok: bool
    expression: str
    x_values: list[float] = field(default_factory=list)
    y_values: list[float | None] = field(default_factory=list)
    series: list[dict[str, Any]] = field(default_factory=list)
    contours: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def evaluate_graph(
    expression: str,
    x_min: float = -10.0,
    x_max: float = 10.0,
    points: int = 160,
    angle_mode: str = "RAD",
) -> GraphResult:
    """Compatibility wrapper for graphing one expression."""
    return evaluate_graphs([expression], x_min, x_max, points, angle_mode)


def _strip_graph_label(expression: str) -> str:
    clean = expression.strip()
    for prefix in ("f(x) =", "f(x)=", "y =", "y="):
        if clean.lower().startswith(prefix):
            return clean[len(prefix):].strip()
    return clean


def _validate_graph_tree(tree: ast.AST, variables: set[str]) -> None:
    nodes = list(ast.walk(tree))
    if len(nodes) > 400:
        raise CalcError("Graph expression is too complex.")
    for node in nodes:
        if isinstance(node, ast.Name):
            if node.id == "_num" or node.id in ALLOWED_CONSTANTS or node.id in variables:
                continue
            if node.id not in ALLOWED_FUNCTIONS:
                raise CalcError(
                    f"Unknown symbol '{node.id}'. Use only {', '.join(sorted(variables))}."
                )
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS | {"_num"}:
                name = node.func.id if isinstance(node.func, ast.Name) else "expression"
                raise CalcError(f"Unknown function '{name}'.")
            if node.keywords or len(node.args) != 1:
                raise CalcError(f"Function '{node.func.id}' expects exactly 1 input.")
        elif isinstance(node, ast.BinOp) and not isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            raise CalcError("Only +, -, *, /, and ^ are supported in graphs.")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exponent = node.right
            if isinstance(exponent, ast.Constant) and abs(float(exponent.value)) > MAX_EXPONENT:
                raise CalcError(f"Exponent is too large (maximum is {MAX_EXPONENT:,}).")
        elif isinstance(node, ast.UnaryOp) and not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise CalcError("Unsupported graph operator.")
        elif isinstance(node, (ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
            raise CalcError("Only mathematical expressions are allowed in graphs.")


def _numpy_eval(node: ast.AST, variables: dict[str, Any], angle_mode: str) -> Any:
    if isinstance(node, ast.Expression):
        return _numpy_eval(node.body, variables, angle_mode)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        if node.id == "pi":
            return np.pi
        if node.id == "e":
            return np.e
        raise CalcError(f"Unknown symbol '{node.id}'.")
    if isinstance(node, ast.UnaryOp):
        value = _numpy_eval(node.operand, variables, angle_mode)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _numpy_eval(node.left, variables, angle_mode)
        right = _numpy_eval(node.right, variables, angle_mode)
        with np.errstate(all="ignore"):
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return np.power(left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name == "_num":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
                raise CalcError("Invalid graph number.")
            return float(node.args[0].value)
        value = _numpy_eval(node.args[0], variables, angle_mode)
        if name == "fact":
            def factorial_scalar(number: float) -> float:
                if number < 0 or number != int(number) or number > MAX_FACTORIAL:
                    return np.nan
                try:
                    return float(math.factorial(int(number)))
                except OverflowError:
                    return np.nan
            return np.vectorize(factorial_scalar, otypes=[float])(value)
        is_trig = name in {"sin", "cos", "tan"}
        if is_trig:
            if angle_mode == "DEG":
                value = np.deg2rad(value)
            elif angle_mode == "GRA":
                value = value * np.pi / 200
        funcs = {
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "sqrt": np.sqrt,
            "log": np.log10,
            "ln": np.log,
            "abs": np.abs,
            "sinh": np.sinh,
            "cosh": np.cosh,
            "tanh": np.tanh,
            "asin": np.arcsin,
            "acos": np.arccos,
            "atan": np.arctan,
            "exp": np.exp,
        }
        with np.errstate(all="ignore"):
            result = funcs[name](value)
        if name == "tan":
            result = np.where(np.abs(np.cos(value)) < 1e-12, np.nan, result)
        if name in {"asin", "acos", "atan"}:
            if angle_mode == "DEG":
                result = np.rad2deg(result)
            elif angle_mode == "GRA":
                result = np.rad2deg(result) * (10 / 9)
        return result
    raise CalcError("Only mathematical expressions are allowed in graphs.")


def _break_asymptotes(values: np.ndarray) -> np.ndarray:
    """Insert nulls where adjacent samples jump through a vertical asymptote."""
    result = values.astype(float, copy=True)
    valid = np.isfinite(result)
    finite_values = np.abs(result[valid])
    if finite_values.size < 3:
        result[~valid] = np.nan
        return result
    typical = float(np.nanpercentile(finite_values, 50))
    threshold = max(10.0, typical * 8)
    for idx in range(1, len(result)):
        if not valid[idx - 1] or not valid[idx]:
            continue
        if (
            result[idx - 1] * result[idx] < 0
            and abs(result[idx - 1]) > threshold
            and abs(result[idx]) > threshold
        ):
            result[idx] = np.nan
    result[~valid] = np.nan
    return result


def evaluate_graphs(
    expressions: list[str],
    x_min: float = -10.0,
    x_max: float = 10.0,
    points: int = 180,
    angle_mode: str = "RAD",
    grid_size: int = 100,
) -> GraphResult:
    """Evaluate up to five safe 1D curves or 2D implicit equations with NumPy."""
    labels = [_strip_graph_label(expr) for expr in expressions]
    joined = "\n".join(labels)
    if not labels or len(labels) > 5:
        return GraphResult(ok=False, expression=joined, error="Plot between 1 and 5 graphs at a time.")
    if any(not label for label in labels):
        return GraphResult(ok=False, expression=joined, error="Remove empty graph lines.")
    if any(len(label) > 300 for label in labels):
        return GraphResult(ok=False, expression=joined, error="Each graph expression is limited to 300 characters.")
    if not math.isfinite(x_min) or not math.isfinite(x_max):
        return GraphResult(ok=False, expression=joined, error="Graph range limits must be finite numbers.")
    if x_min >= x_max:
        return GraphResult(ok=False, expression=joined, error="Minimum x must be smaller than maximum x.")
    if points < 10 or points > 500:
        return GraphResult(ok=False, expression=joined, error="Graph points must be between 10 and 500.")
    if grid_size < 10 or grid_size > 120:
        return GraphResult(ok=False, expression=joined, error="Contour grid must be between 10 and 120.")

    series: list[dict[str, Any]] = []
    contours: list[dict[str, Any]] = []
    x_grid = np.linspace(x_min, x_max, points)
    for label in labels:
        try:
            if label.count("=") > 1:
                raise CalcError("Enter one equation per line.")
            if "=" in label:
                left, right = label.split("=", 1)
                prepared = (
                    _preprocess_expression(left.strip(), allowed_vars={"x", "y"}),
                    _preprocess_expression(right.strip(), allowed_vars={"x", "y"}),
                )
                trees = tuple(ast.parse(item, mode="eval") for item in prepared)
                for tree in trees:
                    _validate_graph_tree(tree, {"x", "y"})
                axis = np.linspace(x_min, x_max, grid_size)
                xx, yy = np.meshgrid(axis, axis)
                with np.errstate(all="ignore"):
                    z = _numpy_eval(trees[0], {"x": xx, "y": yy}, angle_mode) - _numpy_eval(
                        trees[1], {"x": xx, "y": yy}, angle_mode
                    )
                z = np.asarray(z, dtype=float)
                z[~np.isfinite(z)] = np.nan
                if not np.isfinite(z).any():
                    raise CalcError("No valid contour values in this range.")
                contours.append({
                    "expression": label,
                    "x_values": axis.tolist(),
                    "y_values": axis.tolist(),
                    "z_values": [
                        [float(value) if math.isfinite(float(value)) else None for value in row]
                        for row in z
                    ],
                })
            else:
                prepared = _preprocess_expression(label, allowed_vars={"x"})
                tree = ast.parse(prepared, mode="eval")
                _validate_graph_tree(tree, {"x"})
                with np.errstate(all="ignore"):
                    y_grid = np.asarray(
                        _numpy_eval(tree, {"x": x_grid}, angle_mode), dtype=float
                    )
                if y_grid.shape == ():
                    y_grid = np.full(x_grid.shape, float(y_grid))
                if y_grid.shape != x_grid.shape:
                    raise CalcError("Function did not return one y value per x point.")
                y_grid = _break_asymptotes(y_grid)
                if not np.isfinite(y_grid).any():
                    raise CalcError("Could not plot any valid points in this x range.")
                series.append({
                    "expression": label,
                    "x_values": x_grid.tolist(),
                    "y_values": [
                        float(value) if math.isfinite(float(value)) else None
                        for value in y_grid
                    ],
                })
        except (CalcError, SyntaxError, OverflowError, ValueError, TypeError) as exc:
            return GraphResult(ok=False, expression=label, error=str(exc))

    first = series[0] if series else {}
    return GraphResult(
        ok=True,
        expression=joined,
        x_values=first.get("x_values", []),
        y_values=first.get("y_values", []),
        series=series,
        contours=contours,
    )


def integrate_expression(
    expression: str,
    lower_bound: float,
    upper_bound: float,
    angle_mode: str = "DEG",
) -> CalcResult:
    """Approximate a definite integral using a validated AST and bounded Simpson sampling."""
    clean_expression = expression.strip()
    try:
        if not clean_expression:
            raise CalcError("Enter a function of x to integrate.")
        if len(clean_expression) > MAX_EXPR_LENGTH:
            raise CalcError(
                f"Expression is too long ({len(clean_expression)} characters; "
                f"maximum is {MAX_EXPR_LENGTH})."
            )
        if not math.isfinite(lower_bound) or not math.isfinite(upper_bound):
            raise CalcError("Integral bounds must be finite numbers.")
        if abs(lower_bound) > 1_000_000 or abs(upper_bound) > 1_000_000:
            raise CalcError("Integral bounds must be between -1,000,000 and 1,000,000.")

        prepared = _preprocess_expression(clean_expression, allowed_vars={"x"})
        try:
            tree = ast.parse(prepared, mode="eval")
        except SyntaxError as exc:
            raise CalcError(
                "Could not understand the integrand — check its operators and brackets."
            ) from exc
        _validate_graph_tree(tree, {"x"})
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "fact"
            for node in ast.walk(tree)
        ):
            raise CalcError("Factorial is not supported inside a continuous integral.")

        lower_text = format_decimal(Decimal(str(lower_bound)))
        upper_text = format_decimal(Decimal(str(upper_bound)))
        if lower_bound == upper_bound:
            return CalcResult(
                ok=True,
                expression=clean_expression,
                result="0",
                steps=[
                    CalcStep(
                        expression=f"∫[{lower_text},{upper_text}] {clean_expression} dx",
                        description="The lower and upper bounds are equal.",
                        result="0",
                    )
                ],
            )

        intervals = 1024
        x_values = np.linspace(lower_bound, upper_bound, intervals + 1, dtype=np.float64)
        with np.errstate(all="ignore"):
            y_values = np.asarray(
                _numpy_eval(tree, {"x": x_values}, angle_mode.upper()),
                dtype=np.float64,
            )
        if y_values.ndim == 0:
            y_values = np.full_like(x_values, float(y_values))
        if y_values.shape != x_values.shape or not np.isfinite(y_values).all():
            raise CalcError(
                "The integrand is undefined or non-finite within those bounds."
            )

        step_width = (upper_bound - lower_bound) / intervals
        area = (step_width / 3) * (
            y_values[0]
            + y_values[-1]
            + 4 * np.sum(y_values[1:-1:2])
            + 2 * np.sum(y_values[2:-1:2])
        )
        if not math.isfinite(float(area)):
            raise CalcError("The integral result is too large to represent safely.")

        result = format_decimal(Decimal(str(float(area))))
        return CalcResult(
            ok=True,
            expression=clean_expression,
            result=result,
            steps=[
                CalcStep(
                    expression=f"∫[{lower_text},{upper_text}] {clean_expression} dx",
                    description=(
                        f"Approximate with composite Simpson's rule "
                        f"({intervals} intervals)."
                    ),
                    result=result,
                )
            ],
        )
    except (CalcError, OverflowError, TypeError, ValueError) as exc:
        return CalcResult(
            ok=False,
            expression=clean_expression,
            error=str(exc),
        )


def calculate(expression: str, angle_mode: str = "DEG") -> CalcResult:
    """Safely evaluate a math expression and return answer + step-by-step explanation.

    Never uses `eval()` or `sympify()`. Parses using `ast.parse(..., mode="eval")`.
    """
    try:
        prepared = _preprocess_expression(expression)
        try:
            tree = ast.parse(prepared, mode="eval")
        except SyntaxError as exc:
            raise CalcError(
                "Could not understand the expression — check for missing numbers or extra operators."
            ) from exc

        evaluator = _SafeEvaluator(angle_mode=angle_mode)
        value = evaluator.evaluate(tree)
        formatted = format_decimal(value)
        return CalcResult(
            ok=True,
            expression=expression.strip(),
            result=formatted,
            steps=evaluator.steps,
        )
    except CalcError as exc:
        return CalcResult(
            ok=False,
            expression=expression.strip(),
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Unit conversion (exact Decimal factors + temperature formulas)
# ---------------------------------------------------------------------------

UNIT_CATEGORIES: dict[str, dict[str, tuple[str, Decimal]]] = {
    "length": {
        "mm": ("Millimeters", Decimal("0.001")),
        "cm": ("Centimeters", Decimal("0.01")),
        "m": ("Meters", Decimal("1")),
        "km": ("Kilometers", Decimal("1000")),
        "in": ("Inches", Decimal("0.0254")),
        "ft": ("Feet", Decimal("0.3048")),
        "yd": ("Yards", Decimal("0.9144")),
        "mi": ("Miles", Decimal("1609.344")),
    },
    "mass": {
        "mg": ("Milligrams", Decimal("0.000001")),
        "g": ("Grams", Decimal("0.001")),
        "kg": ("Kilograms", Decimal("1")),
        "t": ("Metric Tons", Decimal("1000")),
        "oz": ("Ounces", Decimal("0.028349523125")),
        "lb": ("Pounds", Decimal("0.45359237")),
    },
    "time": {
        "ms": ("Milliseconds", Decimal("0.001")),
        "s": ("Seconds", Decimal("1")),
        "min": ("Minutes", Decimal("60")),
        "hr": ("Hours", Decimal("3600")),
        "day": ("Days", Decimal("86400")),
    },
    "speed": {
        "m/s": ("Meters/sec", Decimal("1")),
        "km/h": ("Kilometers/hr", Decimal("1") / Decimal("3.6")),
        "mph": ("Miles/hr", Decimal("0.44704")),
    },
    "data": {
        "B": ("Bytes", Decimal("1")),
        "KB": ("Kilobytes (1024 B)", Decimal("1024")),
        "MB": ("Megabytes", Decimal("1048576")),
        "GB": ("Gigabytes", Decimal("1073741824")),
        "TB": ("Terabytes", Decimal("1099511627776")),
    },
    "temperature": {
        "C": ("Celsius (°C)", Decimal("1")),
        "F": ("Fahrenheit (°F)", Decimal("1")),
        "K": ("Kelvin (K)", Decimal("1")),
    },
}


def get_unit_catalog() -> dict[str, list[dict[str, str]]]:
    """Return supported unit categories and labels for UI dropdowns."""
    return {
        category: [
            {"code": code, "label": label}
            for code, (label, _) in units.items()
        ]
        for category, units in UNIT_CATEGORIES.items()
    }


def _find_unit_category(unit: str) -> str | None:
    for category, units in UNIT_CATEGORIES.items():
        if unit in units:
            return category
    return None


def convert_units(value_expr: str, from_unit: str, to_unit: str) -> CalcResult:
    """Convert a value (or safe math expression) between compatible units."""
    expr_label = f"{value_expr.strip()} {from_unit} -> {to_unit}"

    from_cat = _find_unit_category(from_unit)
    to_cat = _find_unit_category(to_unit)
    if from_cat is None:
        return CalcResult(
            ok=False,
            expression=expr_label,
            error=f"Unknown unit '{from_unit}'.",
        )
    if to_cat is None:
        return CalcResult(
            ok=False,
            expression=expr_label,
            error=f"Unknown unit '{to_unit}'.",
        )
    if from_cat != to_cat:
        return CalcResult(
            ok=False,
            expression=expr_label,
            error=f"Cannot convert {from_cat} ({from_unit}) to {to_cat} ({to_unit}).",
        )

    parsed = calculate(value_expr)
    if not parsed.ok or parsed.result is None:
        return CalcResult(
            ok=False,
            expression=expr_label,
            error=parsed.error or "Invalid value to convert.",
        )

    with localcontext() as ctx:
        ctx.prec = INTERNAL_PRECISION
        val = Decimal(parsed.result)
        steps: list[CalcStep] = list(parsed.steps)

        if from_unit == to_unit:
            steps.append(
                CalcStep(
                    expression=f"{format_decimal(val)} {from_unit}",
                    description="Source and target units are the same, so the value stays unchanged.",
                    result=f"{format_decimal(val)} {to_unit}",
                )
            )
            return CalcResult(
                ok=True,
                expression=expr_label,
                result=format_decimal(val),
                steps=steps,
            )

        if from_cat == "temperature":
            try:
                converted = _convert_temperature(val, from_unit, to_unit, steps)
            except CalcError as exc:
                return CalcResult(
                    ok=False,
                    expression=expr_label,
                    error=str(exc),
                )
            return CalcResult(
                ok=True,
                expression=expr_label,
                result=format_decimal(converted),
                steps=steps,
            )

        from_label, from_factor = UNIT_CATEGORIES[from_cat][from_unit]
        to_label, to_factor = UNIT_CATEGORIES[from_cat][to_unit]

        if from_cat in ("length", "mass", "time", "speed", "data") and val < 0:
            return CalcResult(
                ok=False,
                expression=expr_label,
                error=f"{from_cat.capitalize()} cannot be negative.",
            )

        base_val = val * from_factor
        converted = base_val / to_factor
        base_unit = next(
            code for code, (_, factor) in UNIT_CATEGORIES[from_cat].items() if factor == Decimal("1")
        )

        if from_unit != base_unit:
            steps.append(
                CalcStep(
                    expression=f"{format_decimal(val)} {from_unit} × {format_decimal(from_factor)}",
                    description=f"Convert {from_label} to base unit ({base_unit}): {format_decimal(base_val)} {base_unit}",
                    result=f"{format_decimal(base_val)} {base_unit}",
                )
            )
        if to_unit != base_unit:
            steps.append(
                CalcStep(
                    expression=f"{format_decimal(base_val)} {base_unit} ÷ {format_decimal(to_factor)}",
                    description=f"Convert {base_unit} to {to_label}: {format_decimal(converted)} {to_unit}",
                    result=f"{format_decimal(converted)} {to_unit}",
                )
            )

        return CalcResult(
            ok=True,
            expression=expr_label,
            result=format_decimal(converted),
            steps=steps,
        )


def _convert_temperature(
    val: Decimal, from_unit: str, to_unit: str, steps: list[CalcStep]
) -> Decimal:
    """Convert between Celsius (C), Fahrenheit (F), and Kelvin (K) with steps."""
    # Step 1: Convert input to Celsius
    if from_unit == "C":
        celsius = val
    elif from_unit == "F":
        celsius = (val - Decimal("32")) * Decimal("5") / Decimal("9")
        steps.append(
            CalcStep(
                expression=f"({format_decimal(val)} - 32) × 5 ÷ 9",
                description=f"Convert °F to °C: {format_decimal(celsius)} °C",
                result=f"{format_decimal(celsius)} °C",
            )
        )
    else:  # K
        celsius = val - Decimal("273.15")
        steps.append(
            CalcStep(
                expression=f"{format_decimal(val)} - 273.15",
                description=f"Convert K to °C: {format_decimal(celsius)} °C",
                result=f"{format_decimal(celsius)} °C",
            )
        )

    if celsius < Decimal("-273.15"):
        raise CalcError("Temperature cannot be below absolute zero (-273.15 °C / 0 K).")

    # Step 2: Convert Celsius to target unit
    if to_unit == "C":
        return celsius
    if to_unit == "F":
        fahrenheit = celsius * Decimal("9") / Decimal("5") + Decimal("32")
        steps.append(
            CalcStep(
                expression=f"({format_decimal(celsius)} × 9 ÷ 5) + 32",
                description=f"Convert °C to °F: {format_decimal(fahrenheit)} °F",
                result=f"{format_decimal(fahrenheit)} °F",
            )
        )
        return fahrenheit

    kelvin = celsius + Decimal("273.15")
    steps.append(
        CalcStep(
            expression=f"{format_decimal(celsius)} + 273.15",
            description=f"Convert °C to K: {format_decimal(kelvin)} K",
            result=f"{format_decimal(kelvin)} K",
        )
    )
    return kelvin

