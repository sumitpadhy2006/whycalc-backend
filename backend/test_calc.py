"""Tests for WhyCalc's calculator engine (calc.py).

Works with `pytest` and can also be run directly via `python3 test_calc.py`.
"""

from __future__ import annotations

import math
from decimal import Decimal

try:
    import pytest  # type: ignore
except ImportError:  # pragma: no cover
    pytest = None

from calc import calculate, convert_units, integrate_expression


def test_basic_arithmetic_and_precedence():
    res = calculate("2 + 3 * 4")
    assert res.ok is True
    assert res.result == "14"
    assert len(res.steps) == 2
    assert "3 × 4" in res.steps[0].expression

    res_paren = calculate("(2 + 3) * 4")
    assert res_paren.ok is True
    assert res_paren.result == "20"


def test_exact_decimals():
    # Classic floating-point trap: 0.1 + 0.2 should be exact "0.3"
    res = calculate("0.1 + 0.2")
    assert res.ok is True
    assert res.result == "0.3"

    res2 = calculate("1.005 * 100")
    assert res2.ok is True
    assert res2.result == "100.5"


def test_percentage():
    assert calculate("50%").result == "0.5"
    assert calculate("200 * 10%").result == "20"
    assert calculate("(20 + 30)%").result == "0.5"
    assert calculate("10 % 3").result == "1"


def test_fifty_plus_digit_precision():
    # 55 significant digits for 1 / 3
    res = calculate("1 / 3")
    assert res.ok is True
    assert res.result == "0." + ("3" * 55)

    # 52-digit exact decimal addition
    a = "1." + ("0" * 50) + "1"
    res2 = calculate(f"{a} + 2")
    assert res2.ok is True
    assert res2.result == "3." + ("0" * 50) + "1"


def test_large_factorial_1000():
    res = calculate("1000!")
    assert res.ok is True
    expected = str(math.factorial(1000))
    assert res.result == expected
    assert len(res.result) == 2568


def test_factorial_edge_cases():
    assert calculate("0!").result == "1"
    assert calculate("5!").result == "120"
    assert calculate("(2 + 3)!").result == "120"

    neg = calculate("(-3)!")
    assert neg.ok is False
    assert "non-negative whole numbers" in neg.error

    too_big = calculate("5001!")
    assert too_big.ok is False
    assert "too large" in too_big.error.lower()


def test_scientific_functions_deg_and_rad():
    assert calculate("sin(30)", angle_mode="DEG").result == "0.5"
    assert calculate("cos(60)", angle_mode="DEG").result == "0.5"
    assert calculate("tan(45)", angle_mode="DEG").result == "1"
    assert calculate("sin(180)", angle_mode="DEG").result == "0"
    assert calculate("cos(90)", angle_mode="DEG").result == "0"

    assert calculate("sin(pi / 6)", angle_mode="RAD").result == "0.5"
    assert calculate("sqrt(144)").result == "12"
    assert calculate("log(1000)").result == "3"
    assert calculate("ln(e)").result == "1"
    assert calculate("2^10").result == "1024"


def test_unicode_radicals_and_superscript_powers():
    assert calculate("√(9)").result == "3"
    assert calculate("3²").result == "9"
    assert calculate("2³").result == "8"
    assert calculate("2⁻¹").result == "0.5"
    assert calculate("2⁻²").result == "0.25"


def test_scientific_functions_gradians():
    assert calculate("sin(100)", angle_mode="GRA").result == "1"
    assert calculate("cos(200)", angle_mode="GRA").result == "-1"
    assert calculate("tan(50)", angle_mode="GRA").result == "1"
    assert calculate("asin(1)", angle_mode="GRA").result == "100"


def test_safe_definite_integration():
    square = integrate_expression("x^2", 0, 1, angle_mode="RAD")
    assert square.ok is True
    assert math.isclose(float(square.result), 1 / 3, rel_tol=1e-9)

    sine = integrate_expression("sin(x)", 0, math.pi, angle_mode="RAD")
    assert sine.ok is True
    assert math.isclose(float(sine.result), 2, rel_tol=1e-9)

    reversed_bounds = integrate_expression("x^2", 1, 0, angle_mode="RAD")
    assert reversed_bounds.ok is True
    assert math.isclose(float(reversed_bounds.result), -1 / 3, rel_tol=1e-9)

    equal_bounds = integrate_expression("sin(x)", 2, 2, angle_mode="RAD")
    assert equal_bounds.ok is True
    assert equal_bounds.result == "0"

    gradians = integrate_expression("sin(x)", 0, 200, angle_mode="GRA")
    assert gradians.ok is True
    assert math.isclose(float(gradians.result), 400 / math.pi, rel_tol=1e-9)


def test_integration_rejects_undefined_and_malicious_expressions():
    undefined = integrate_expression("1/x", -1, 1, angle_mode="RAD")
    assert undefined.ok is False
    assert "undefined or non-finite" in undefined.error

    malicious = integrate_expression('__import__("os")', 0, 1, angle_mode="RAD")
    assert malicious.ok is False


def test_implicit_multiplication_and_unicode():
    assert calculate("2(3 + 4)").result == "14"
    assert calculate("(2 + 3)(4 + 5)").result == "45"
    assert calculate("2 × 6 ÷ 3 − 1").result == "3"
    assert calculate("2sin(30)", angle_mode="DEG").result == "1"


def test_clear_bracket_error_messages():
    err1 = calculate("((2 + 3)")
    assert err1.ok is False
    assert err1.error == "You opened 2 brackets but closed 1."

    err2 = calculate("(2 + 3")
    assert err2.ok is False
    assert err2.error == "You opened 1 bracket but closed 0."

    err3 = calculate("2 + 3)")
    assert err3.ok is False
    assert "closed 1 bracket without opening any" in err3.error


def test_clear_math_and_syntax_error_messages():
    div0 = calculate("10 / 0")
    assert div0.ok is False
    assert div0.error == "Cannot divide by zero."

    tan90 = calculate("tan(90)", angle_mode="DEG")
    assert tan90.ok is False
    assert "undefined" in tan90.error.lower()

    neg_sqrt = calculate("sqrt(-9)")
    assert neg_sqrt.ok is False
    assert "negative" in neg_sqrt.error.lower()

    bad_log = calculate("log(0)")
    assert bad_log.ok is False
    assert "greater than 0" in bad_log.error.lower()

    empty = calculate("   ")
    assert empty.ok is False
    assert "enter a calculation" in empty.error.lower()


def test_security_blocks_code_injection():
    payloads = [
        "__import__('os').system('echo hacked')",
        "eval('1+1')",
        "open('/etc/passwd').read()",
        "[x for x in range(10)]",
        "lambda x: x + 1",
    ]
    for payload in payloads:
        res = calculate(payload)
        assert res.ok is False, f"Payload unexpectedly succeeded: {payload}"


def test_unit_conversion_length_and_mass():
    km_to_m = convert_units("2.5", "km", "m")
    assert km_to_m.ok is True
    assert km_to_m.result == "2500"
    assert len(km_to_m.steps) >= 1

    kg_to_g = convert_units("1.25", "kg", "g")
    assert kg_to_g.ok is True
    assert kg_to_g.result == "1250"

    # Supports safe math expressions as input value
    expr_conv = convert_units("10 + 5", "cm", "mm")
    assert expr_conv.ok is True
    assert expr_conv.result == "150"


def test_unit_conversion_temperature():
    c_to_f = convert_units("100", "C", "F")
    assert c_to_f.ok is True
    assert c_to_f.result == "212"

    f_to_c = convert_units("32", "F", "C")
    assert f_to_c.ok is True
    assert f_to_c.result == "0"

    c_to_k = convert_units("0", "C", "K")
    assert c_to_k.ok is True
    assert c_to_k.result == "273.15"


def test_unit_conversion_errors():
    mismatch = convert_units("10", "km", "kg")
    assert mismatch.ok is False
    assert "cannot convert" in mismatch.error.lower()

    below_abs_zero = convert_units("-300", "C", "K")
    assert below_abs_zero.ok is False
    assert "absolute zero" in below_abs_zero.error.lower()

    neg_len = convert_units("-5", "m", "cm")
    assert neg_len.ok is False
    assert "negative" in neg_len.error.lower()


def test_graph_evaluation_sin_and_polynomial():
    from calc import evaluate_graph, evaluate_graphs

    poly = evaluate_graph("x^2 + 3x", x_min=-5, x_max=5, points=21, angle_mode="RAD")
    assert poly.ok is True
    assert len(poly.x_values) == 21
    assert len(poly.y_values) == 21
    # At x = 0 (index 10), y should be 0
    assert poly.x_values[10] == 0.0
    assert poly.y_values[10] == 0.0
    # At x = 2 (index 14: -5 + 14*0.5 = 2.0), y = 4 + 6 = 10
    assert poly.x_values[14] == 2.0
    assert poly.y_values[14] == 10.0

    trig = evaluate_graph("sin(x)", x_min=0, x_max=180, points=19, angle_mode="DEG")
    assert trig.ok is True
    # sin(90 deg) at index 9 -> 1.0
    assert abs(trig.y_values[9] - 1.0) < 1e-9

    gradians = evaluate_graph("sin(x)", x_min=0, x_max=400, points=17, angle_mode="GRA")
    assert gradians.ok is True
    assert gradians.y_values[4] == pytest.approx(1)
    assert gradians.y_values[12] == pytest.approx(-1)


def test_graph_numpy_functions_breaks_and_implicit_equations():
    from calc import evaluate_graph, evaluate_graphs

    trig = evaluate_graphs(["sin(x)"], -360, 360, 361, "DEG")
    assert trig.ok
    assert trig.series[0]["y_values"][225] == pytest.approx(1)
    inverse = evaluate_graphs(["asin(x)"], -1, 1, 10, "DEG")
    assert inverse.ok
    assert inverse.series[0]["y_values"][-1] == pytest.approx(90)
    hyperbolic = evaluate_graphs(["sinh(x)", "cosh(x)", "tanh(x)", "exp(x)", "abs(x)"], -1, 1, 20)
    assert hyperbolic.ok
    assert len(hyperbolic.series) == 5

    tangent = evaluate_graphs(["tan(x)"], 0, 180, 181, "DEG")
    assert tangent.ok
    assert tangent.series[0]["y_values"][90] is None

    reciprocal = evaluate_graphs(["1/x"], -1, 1, 100, "RAD")
    assert reciprocal.ok
    assert None in reciprocal.series[0]["y_values"]

    circle = evaluate_graphs(["x^2 + y^2 = 25"], -6, 6, 100, "RAD")
    assert circle.ok
    assert len(circle.contours[0]["z_values"]) == 100
    assert circle.contours[0]["z_values"][50][50] < 0

    hyperbola = evaluate_graphs(["x^2/9 - y^2/4 = 1"], -6, 6, 100, "RAD")
    assert hyperbola.ok
    assert len(hyperbola.contours) == 1

    multiple = evaluate_graphs(["sin(x)", "cos(x)", "3x"], -5, 5, 40)
    assert multiple.ok
    assert len(multiple.series) == 3

    malicious = evaluate_graphs(["__import__('os').system('echo hacked')"])
    assert malicious.ok is False

    bad = evaluate_graph("foo(x)", x_min=-2, x_max=2, points=15)
    assert bad.ok is False
    assert "unknown" in bad.error.lower()


def test_money_tools_savings_emi_compound():
    from tools import calculate_compound_interest, calculate_emi, calculate_savings

    sav = calculate_savings(monthly_deposit="1000", annual_rate="12", years="1", initial_amount="0")
    assert sav.ok is True
    assert Decimal(sav.summary["Total Deposited"]) == Decimal("12000.00")
    assert Decimal(sav.summary["Final Balance"]) > Decimal("12000.00")
    assert sav.chart is not None and len(sav.chart.labels) == 2

    emi = calculate_emi(principal="12000", annual_rate="0", years="1")
    assert emi.ok is True
    assert emi.summary["Monthly EMI"] == "1000.00"
    assert emi.summary["Total Interest"] == "0.00"

    comp = calculate_compound_interest(
        principal="1000", annual_rate="10", years="2", compounding_per_year=1
    )
    assert comp.ok is True
    assert comp.summary["Final Amount"] == "1210.00"
    assert comp.summary["Interest Earned"] == "210.00"


def test_formula_library_and_solver():
    from tools import solve_formula

    # Ohm's Law: V = I * R
    find_v = solve_formula("ohms_law", {"V": "", "I": "2", "R": "6"})
    assert find_v.ok is True
    assert find_v.solved_variable == "V"
    assert find_v.result == "12"

    find_r = solve_formula("ohms_law", {"V": "12", "I": "3", "R": ""})
    assert find_r.ok is True
    assert find_r.solved_variable == "R"
    assert find_r.result == "4"

    # Pythagoras: 3-4-5 triangle
    find_c = solve_formula("pythagoras", {"a": "3", "b": "4", "c": ""})
    assert find_c.ok is True
    assert find_c.result == "5"

    # Validation: leaving two blanks must fail clearly
    two_blank = solve_formula("ohms_law", {"V": "", "I": "", "R": "5"})
    assert two_blank.ok is False
    assert "1 blank" in two_blank.error


def test_ai_service_guards():
    import asyncio
    import os
    from ai_service import (
        DEFAULT_GROQ_TEXT_MODEL,
        _build_explain_prompt,
        _build_question_prompt,
        _local_math_answer,
        explain_with_ai,
        extract_expression_from_image,
    )

    # Prompt strictly includes verified Python result so AI never calculates
    msgs = _build_explain_prompt(
        "2 + 3 * 4",
        "14",
        [{"expression": "3 × 4", "description": "Multiply first = 12"}],
        "hinglish",
    )
    assert "14" in msgs[1]["content"]
    assert "hinglish" in msgs[1]["content"].lower()
    assert "polite" in msgs[0]["content"].lower()

    question_msgs = _build_question_prompt(
        "Why is the mean different from the median?",
        '{"mean": 5000, "median": 5000}',
        "english",
    )
    assert "very polite" in question_msgs[0]["content"]
    assert "mean different from the median" in question_msgs[1]["content"]
    assert '"median": 5000' in question_msgs[1]["content"]
    assert DEFAULT_GROQ_TEXT_MODEL == "openai/gpt-oss-120b"
    assert "verified answer is 4" in _local_math_answer("What is 2 + 2?", "", "english")
    assert "mean = 5000" in _local_math_answer(
        "Please explain this chart.",
        '{"calculated_statistics":{"mean":5000}}',
        "english",
    )

    # Rejects invalid image payloads cleanly
    bad_img = asyncio.run(extract_expression_from_image("not-an-image"))
    assert bad_img.ok is False
    assert "valid image" in bad_img.error.lower()

    # When no API keys exist in env, returns clear config message instead of crashing
    old_groq = os.environ.pop("GROQ_API_KEY", None)
    old_or = os.environ.pop("OPENROUTER_API_KEY", None)
    try:
        res = asyncio.run(explain_with_ai("2+2", "4", [], language="english"))
        assert res.ok is False
        assert "GROQ_API_KEY" in res.error
    finally:
        if old_groq is not None:
            os.environ["GROQ_API_KEY"] = old_groq
        if old_or is not None:
            os.environ["OPENROUTER_API_KEY"] = old_or


def test_groq_model_404_retries_with_supported_default(monkeypatch):
    import asyncio
    import json
    import httpx
    import ai_service

    requested_models = []

    async def respond(request):
        model = json.loads(request.content)["model"]
        requested_models.append(model)
        if len(requested_models) == 1:
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "A polite answer."}}]})

    original_client = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setenv("GROQ_MODEL", "retired-model-id")
    monkeypatch.setattr(
        ai_service.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    result = asyncio.run(ai_service._request_text_completion(
        "groq",
        "test-key",
        [{"role": "user", "content": "Explain politely."}],
        max_tokens=100,
    ))

    assert result.ok is True
    assert result.content == "A polite answer."
    assert requested_models == ["retired-model-id", "openai/gpt-oss-120b"]


def test_rate_limiter_and_timeout():
    import asyncio
    import time
    from security import SlidingWindowRateLimiter, run_with_timeout

    async def exercise_limiter():
        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
        ok1, _ = await limiter.check("1.2.3.4")
        ok2, _ = await limiter.check("1.2.3.4")
        ok3, retry = await limiter.check("1.2.3.4")
        other_ok, _ = await limiter.check("5.6.7.8")
        assert ok1 is True and ok2 is True
        assert ok3 is False and retry >= 1
        assert other_ok is True

    asyncio.run(exercise_limiter())

    async def exercise_timeout():
        def slow_fn():
            time.sleep(0.25)
            return "done"

        timed_out = False
        try:
            await run_with_timeout(slow_fn, timeout_seconds=0.03)
        except asyncio.TimeoutError:
            timed_out = True
        assert timed_out is True

    asyncio.run(exercise_timeout())


if __name__ == "__main__":
    test_functions = [
        obj
        for name, obj in list(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    for fn in test_functions:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(test_functions)} tests passed!")
