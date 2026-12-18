"""Money tools (Savings, EMI, Compound Interest) and Formula Solver for WhyCalc.

All arithmetic is performed safely in Python using `decimal.Decimal` and `calc.calculate`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, localcontext

from calc import CalcStep, INTERNAL_PRECISION, calculate, format_decimal


@dataclass
class MoneySeries:
    labels: list[str]
    primary_label: str
    primary_values: list[float]
    secondary_label: str
    secondary_values: list[float]


@dataclass
class MoneyResult:
    ok: bool
    tool: str
    summary: dict[str, str] = field(default_factory=dict)
    steps: list[CalcStep] = field(default_factory=list)
    chart: MoneySeries | None = None
    error: str | None = None


def _parse_decimal_input(raw: str, label: str, *, allow_zero: bool = True) -> Decimal:
    text = str(raw).strip()
    if not text:
        raise ValueError(f"Please enter a value for {label}.")
    parsed = calculate(text)
    if not parsed.ok or parsed.result is None:
        raise ValueError(f"Invalid {label}: {parsed.error}")
    val = Decimal(parsed.result)
    if val < 0 or (not allow_zero and val == 0):
        rule = "greater than 0" if not allow_zero else "0 or greater"
        raise ValueError(f"{label} must be {rule}.")
    return val


def calculate_savings(
    monthly_deposit: str,
    annual_rate: str,
    years: str,
    initial_amount: str = "0",
) -> MoneyResult:
    """Calculate future value of recurring monthly savings + optional starting amount."""
    try:
        pmt = _parse_decimal_input(monthly_deposit, "Monthly deposit", allow_zero=True)
        rate = _parse_decimal_input(annual_rate, "Annual interest rate (%)", allow_zero=True)
        yrs = _parse_decimal_input(years, "Years", allow_zero=False)
        initial = _parse_decimal_input(initial_amount or "0", "Initial amount", allow_zero=True)
        if yrs > Decimal("100"):
            raise ValueError("Years cannot exceed 100.")
        if rate > Decimal("200"):
            raise ValueError("Annual rate looks too high (max 200%).")
        if pmt == 0 and initial == 0:
            raise ValueError("Enter an initial amount or monthly deposit greater than 0.")

        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION
            total_months = int((yrs * Decimal("12")).to_integral_value())
            if total_months <= 0:
                raise ValueError("Duration must be at least 1 month.")
            monthly_r = rate / Decimal("100") / Decimal("12")

            balance = initial
            invested = initial
            labels = ["Start"]
            invested_series = [float(round(invested, 2))]
            balance_series = [float(round(balance, 2))]

            for month in range(1, total_months + 1):
                balance = (balance + pmt) * (Decimal("1") + monthly_r)
                invested += pmt
                if month % 12 == 0 or month == total_months:
                    yr_num = month / 12
                    label = f"Yr {int(yr_num)}" if month % 12 == 0 else f"Mo {month}"
                    labels.append(label)
                    invested_series.append(float(round(invested, 2)))
                    balance_series.append(float(round(balance, 2)))

            interest = balance - invested
            steps = [
                CalcStep(
                    expression=f"r = {format_decimal(rate, 10)}% ÷ 12 = {format_decimal(monthly_r * 100, 6)}% per month",
                    description=f"Convert {format_decimal(rate, 10)}% yearly rate to monthly rate across {total_months} months.",
                    result=format_decimal(monthly_r, 8),
                ),
                CalcStep(
                    expression=f"{format_decimal(initial, 12)} + ({format_decimal(pmt, 12)} × {total_months})",
                    description=f"Total money you put in: {format_decimal(invested, 12)}",
                    result=format_decimal(invested, 12),
                ),
                CalcStep(
                    expression=f"Future Value - Total Deposited",
                    description=f"Total interest earned: {format_decimal(interest, 12)}",
                    result=format_decimal(interest, 12),
                ),
            ]

            return MoneyResult(
                ok=True,
                tool="savings",
                summary={
                    "Final Balance": format(balance.quantize(Decimal("0.01")), "f"),
                    "Total Deposited": format(invested.quantize(Decimal("0.01")), "f"),
                    "Interest Earned": format(interest.quantize(Decimal("0.01")), "f"),
                },
                steps=steps,
                chart=MoneySeries(
                    labels=labels,
                    primary_label="Total Balance",
                    primary_values=balance_series,
                    secondary_label="Total Deposited",
                    secondary_values=invested_series,
                ),
            )
    except ValueError as exc:
        return MoneyResult(ok=False, tool="savings", error=str(exc))


def calculate_emi(
    principal: str,
    annual_rate: str,
    years: str,
) -> MoneyResult:
    """Calculate monthly loan EMI, total interest, and yearly balance schedule."""
    try:
        p = _parse_decimal_input(principal, "Loan amount", allow_zero=False)
        rate = _parse_decimal_input(annual_rate, "Annual interest rate (%)", allow_zero=True)
        yrs = _parse_decimal_input(years, "Loan tenure (years)", allow_zero=False)
        if yrs > Decimal("60"):
            raise ValueError("Loan tenure cannot exceed 60 years.")
        if rate > Decimal("200"):
            raise ValueError("Annual rate looks too high (max 200%).")

        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION
            n = int((yrs * Decimal("12")).to_integral_value())
            if n <= 0:
                raise ValueError("Loan tenure must be at least 1 month.")
            r = rate / Decimal("100") / Decimal("12")

            if r == 0:
                emi = p / Decimal(n)
            else:
                factor = (Decimal("1") + r) ** n
                emi = p * r * factor / (factor - Decimal("1"))

            total_payment = emi * Decimal(n)
            total_interest = total_payment - p

            # Build yearly remaining balance & cumulative interest paid
            remaining = p
            cum_interest = Decimal("0")
            labels = ["Start"]
            balance_series = [float(round(remaining, 2))]
            interest_series = [0.0]

            for month in range(1, n + 1):
                m_interest = remaining * r
                m_principal = emi - m_interest
                remaining = max(Decimal("0"), remaining - m_principal)
                cum_interest += m_interest
                if month % 12 == 0 or month == n:
                    label = f"Yr {month // 12}" if month % 12 == 0 else f"Mo {month}"
                    labels.append(label)
                    balance_series.append(float(round(remaining, 2)))
                    interest_series.append(float(round(cum_interest, 2)))

            steps = [
                CalcStep(
                    expression=f"n = {n} months, r = {format_decimal(r, 8)}",
                    description=f"Monthly rate is {format_decimal(rate, 8)}% ÷ 12 over {n} months.",
                    result=format_decimal(r, 8),
                ),
                CalcStep(
                    expression="EMI = P × r × (1+r)^n ÷ ((1+r)^n - 1)",
                    description=f"Monthly EMI payment = {format_decimal(emi.quantize(Decimal('0.01')))}",
                    result=format_decimal(emi.quantize(Decimal("0.01"))),
                ),
                CalcStep(
                    expression=f"({format_decimal(emi, 8)} × {n}) - {format_decimal(p, 8)}",
                    description=f"Total interest paid over the loan = {format_decimal(total_interest.quantize(Decimal('0.01')))}",
                    result=format_decimal(total_interest.quantize(Decimal("0.01"))),
                ),
            ]

            return MoneyResult(
                ok=True,
                tool="emi",
                summary={
                    "Monthly EMI": format(emi.quantize(Decimal("0.01")), "f"),
                    "Total Payment": format(total_payment.quantize(Decimal("0.01")), "f"),
                    "Total Interest": format(total_interest.quantize(Decimal("0.01")), "f"),
                },
                steps=steps,
                chart=MoneySeries(
                    labels=labels,
                    primary_label="Remaining Loan",
                    primary_values=balance_series,
                    secondary_label="Cumulative Interest",
                    secondary_values=interest_series,
                ),
            )
    except ValueError as exc:
        return MoneyResult(ok=False, tool="emi", error=str(exc))


def calculate_compound_interest(
    principal: str,
    annual_rate: str,
    years: str,
    compounding_per_year: int = 12,
) -> MoneyResult:
    """Calculate compound interest A = P * (1 + r/k)^(k*t) with yearly breakdown."""
    try:
        p = _parse_decimal_input(principal, "Principal", allow_zero=False)
        rate = _parse_decimal_input(annual_rate, "Annual rate (%)", allow_zero=True)
        yrs = _parse_decimal_input(years, "Years", allow_zero=False)
        if compounding_per_year not in (1, 4, 12, 365):
            raise ValueError("Compounding frequency must be 1, 4, 12, or 365.")
        if yrs > Decimal("100"):
            raise ValueError("Years cannot exceed 100.")
        if rate > Decimal("200"):
            raise ValueError("Annual rate looks too high (max 200%).")

        with localcontext() as ctx:
            ctx.prec = INTERNAL_PRECISION
            r = rate / Decimal("100")
            k = Decimal(compounding_per_year)
            t_int = int(yrs.to_integral_value())

            def amount_at(t_val: Decimal) -> Decimal:
                base = Decimal("1") + r / k
                exp = k * t_val
                if exp == exp.to_integral_value():
                    return p * (base ** int(exp))
                return p * (exp * base.ln()).exp()

            final_amount = amount_at(yrs)
            total_interest = final_amount - p

            labels = ["Start"]
            amount_series = [float(round(p, 2))]
            principal_series = [float(round(p, 2))]

            max_step = max(1, t_int)
            for yr in range(1, max_step + 1):
                t_point = Decimal(yr) if Decimal(yr) <= yrs else yrs
                amt = amount_at(t_point)
                labels.append(f"Yr {yr}")
                amount_series.append(float(round(amt, 2)))
                principal_series.append(float(round(p, 2)))

            if yrs > Decimal(t_int):
                labels.append(f"Yr {format_decimal(yrs, 4)}")
                amount_series.append(float(round(final_amount, 2)))
                principal_series.append(float(round(p, 2)))

            steps = [
                CalcStep(
                    expression=f"A = {format_decimal(p, 10)} × (1 + {format_decimal(r, 8)} ÷ {compounding_per_year})^({compounding_per_year} × {format_decimal(yrs, 6)})",
                    description=f"Compound {compounding_per_year}x/year for {format_decimal(yrs, 6)} years.",
                    result=format_decimal(final_amount.quantize(Decimal("0.01"))),
                ),
                CalcStep(
                    expression=f"{format_decimal(final_amount.quantize(Decimal('0.01')))} - {format_decimal(p, 10)}",
                    description=f"Compound interest earned = {format_decimal(total_interest.quantize(Decimal('0.01')))}",
                    result=format_decimal(total_interest.quantize(Decimal("0.01"))),
                ),
            ]

            return MoneyResult(
                ok=True,
                tool="compound",
                summary={
                    "Final Amount": format(final_amount.quantize(Decimal("0.01")), "f"),
                    "Principal": format(p.quantize(Decimal("0.01")), "f"),
                    "Interest Earned": format(total_interest.quantize(Decimal("0.01")), "f"),
                },
                steps=steps,
                chart=MoneySeries(
                    labels=labels,
                    primary_label="Total Amount",
                    primary_values=amount_series,
                    secondary_label="Principal",
                    secondary_values=principal_series,
                ),
            )
    except ValueError as exc:
        return MoneyResult(ok=False, tool="compound", error=str(exc))


# ---------------------------------------------------------------------------
# Formula Library & Missing-Variable Solver
# ---------------------------------------------------------------------------

FORMULA_LIBRARY = [
    {
        "id": "ohms_law",
        "name": "Ohm's Law",
        "equation": "V = I × R",
        "description": "Relates voltage (V), electric current (I), and resistance (R).",
        "variables": [
            {"key": "V", "label": "Voltage (V)", "unit": "V"},
            {"key": "I", "label": "Current (I)", "unit": "A"},
            {"key": "R", "label": "Resistance (R)", "unit": "Ω"},
        ],
    },
    {
        "id": "speed_distance",
        "name": "Speed, Distance & Time",
        "equation": "d = v × t",
        "description": "Relates distance traveled (d), speed (v), and time (t).",
        "variables": [
            {"key": "d", "label": "Distance (d)", "unit": "m"},
            {"key": "v", "label": "Speed (v)", "unit": "m/s"},
            {"key": "t", "label": "Time (t)", "unit": "s"},
        ],
    },
    {
        "id": "newtons_second",
        "name": "Newton's 2nd Law",
        "equation": "F = m × a",
        "description": "Force equals mass times acceleration.",
        "variables": [
            {"key": "F", "label": "Force (F)", "unit": "N"},
            {"key": "m", "label": "Mass (m)", "unit": "kg"},
            {"key": "a", "label": "Acceleration (a)", "unit": "m/s²"},
        ],
    },
    {
        "id": "kinetic_energy",
        "name": "Kinetic Energy",
        "equation": "KE = 0.5 × m × v²",
        "description": "Energy of a moving object from mass and velocity.",
        "variables": [
            {"key": "KE", "label": "Kinetic Energy (KE)", "unit": "J"},
            {"key": "m", "label": "Mass (m)", "unit": "kg"},
            {"key": "v", "label": "Velocity (v)", "unit": "m/s"},
        ],
    },
    {
        "id": "pythagoras",
        "name": "Pythagorean Theorem",
        "equation": "c² = a² + b²",
        "description": "Finds a missing side of a right-angled triangle.",
        "variables": [
            {"key": "a", "label": "Side a", "unit": "units"},
            {"key": "b", "label": "Side b", "unit": "units"},
            {"key": "c", "label": "Hypotenuse c", "unit": "units"},
        ],
    },
    {
        "id": "simple_interest",
        "name": "Simple Interest",
        "equation": "SI = (P × R × T) ÷ 100",
        "description": "Simple interest from principal, yearly rate %, and years.",
        "variables": [
            {"key": "SI", "label": "Simple Interest (SI)", "unit": "currency"},
            {"key": "P", "label": "Principal (P)", "unit": "currency"},
            {"key": "R", "label": "Rate % (R)", "unit": "%"},
            {"key": "T", "label": "Time (T)", "unit": "yrs"},
        ],
    },
]

_FORMULA_BY_ID = {f["id"]: f for f in FORMULA_LIBRARY}


@dataclass
class FormulaResult:
    ok: bool
    formula_id: str
    solved_variable: str | None = None
    result: str | None = None
    steps: list[CalcStep] = field(default_factory=list)
    error: str | None = None


def get_formulas() -> list[dict]:
    return FORMULA_LIBRARY


def solve_formula(formula_id: str, values: dict[str, str]) -> FormulaResult:
    """Solve any supported formula when exactly one variable is left blank."""
    formula = _FORMULA_BY_ID.get(formula_id)
    if not formula:
        return FormulaResult(ok=False, formula_id=formula_id, error=f"Unknown formula '{formula_id}'.")

    expected_keys = [v["key"] for v in formula["variables"]]
    missing = [k for k in expected_keys if not str(values.get(k, "")).strip()]
    if len(missing) != 1:
        return FormulaResult(
            ok=False,
            formula_id=formula_id,
            error=f"Leave exactly 1 blank to solve (currently {len(missing)} blank).",
        )

    target = missing[0]
    parsed_vals: dict[str, Decimal] = {}
    for k in expected_keys:
        if k == target:
            continue
        calc_res = calculate(str(values[k]))
        if not calc_res.ok or calc_res.result is None:
            return FormulaResult(
                ok=False,
                formula_id=formula_id,
                error=f"Invalid value for {k}: {calc_res.error}",
            )
        parsed_vals[k] = Decimal(calc_res.result)

    with localcontext() as ctx:
        ctx.prec = INTERNAL_PRECISION
        try:
            ans, steps = _solve_specific_formula(formula_id, target, parsed_vals)
        except ValueError as exc:
            return FormulaResult(ok=False, formula_id=formula_id, error=str(exc))

    return FormulaResult(
        ok=True,
        formula_id=formula_id,
        solved_variable=target,
        result=format_decimal(ans),
        steps=steps,
    )


def _solve_multiplicative_triple(
    lhs_key: str,
    a_key: str,
    b_key: str,
    target: str,
    vals: dict[str, Decimal],
) -> tuple[Decimal, list[CalcStep]]:
    """Solve `lhs = a * b` for whichever key is missing."""
    if target == lhs_key:
        a_v, b_v = vals[a_key], vals[b_key]
        res = a_v * b_v
        return res, [
            CalcStep(
                expression=f"{lhs_key} = {a_key} × {b_key}",
                description=f"Multiply {format_decimal(a_v)} × {format_decimal(b_v)} = {format_decimal(res)}",
                result=format_decimal(res),
            )
        ]

    other_key = b_key if target == a_key else a_key
    lhs_v, other_v = vals[lhs_key], vals[other_key]
    if other_v == 0:
        raise ValueError(f"{other_key} cannot be 0 when solving for {target}.")
    res = lhs_v / other_v
    return res, [
        CalcStep(
            expression=f"{target} = {lhs_key} ÷ {other_key}",
            description=f"Rearrange {lhs_key} = {a_key} × {b_key} to isolate {target}.",
            result=f"{target} = {lhs_key} ÷ {other_key}",
        ),
        CalcStep(
            expression=f"{format_decimal(lhs_v)} ÷ {format_decimal(other_v)}",
            description=f"Divide {format_decimal(lhs_v)} by {format_decimal(other_v)} = {format_decimal(res)}",
            result=format_decimal(res),
        ),
    ]


def _solve_specific_formula(
    formula_id: str, target: str, vals: dict[str, Decimal]
) -> tuple[Decimal, list[CalcStep]]:
    if formula_id == "ohms_law":
        return _solve_multiplicative_triple("V", "I", "R", target, vals)
    if formula_id == "speed_distance":
        return _solve_multiplicative_triple("d", "v", "t", target, vals)
    if formula_id == "newtons_second":
        return _solve_multiplicative_triple("F", "m", "a", target, vals)

    if formula_id == "kinetic_energy":
        half = Decimal("0.5")
        if target == "KE":
            m, v = vals["m"], vals["v"]
            res = half * m * (v ** 2)
            return res, [
                CalcStep(
                    expression=f"KE = 0.5 × {format_decimal(m)} × ({format_decimal(v)})²",
                    description=f"Square velocity ({format_decimal(v**2)}) and multiply by 0.5 × {format_decimal(m)} = {format_decimal(res)}",
                    result=format_decimal(res),
                )
            ]
        if target == "m":
            ke, v = vals["KE"], vals["v"]
            if v == 0:
                raise ValueError("Velocity v cannot be 0 when solving for mass m.")
            res = (Decimal("2") * ke) / (v ** 2)
            return res, [
                CalcStep(
                    expression="m = (2 × KE) ÷ v²",
                    description=f"Divide 2 × {format_decimal(ke)} by {format_decimal(v**2)} = {format_decimal(res)}",
                    result=format_decimal(res),
                )
            ]
        # target == "v"
        ke, m = vals["KE"], vals["m"]
        if m <= 0:
            raise ValueError("Mass m must be greater than 0 when solving for velocity v.")
        if ke < 0:
            raise ValueError("Kinetic energy KE cannot be negative.")
        v_sq = (Decimal("2") * ke) / m
        res = v_sq.sqrt()
        return res, [
            CalcStep(
                expression=f"v = sqrt((2 × {format_decimal(ke)}) ÷ {format_decimal(m)})",
                description=f"Take square root of {format_decimal(v_sq)} = {format_decimal(res)}",
                result=format_decimal(res),
            )
        ]

    if formula_id == "pythagoras":
        if target == "c":
            a, b = vals["a"], vals["b"]
            if a <= 0 or b <= 0:
                raise ValueError("Triangle sides a and b must be greater than 0.")
            sum_sq = a ** 2 + b ** 2
            res = sum_sq.sqrt()
            return res, [
                CalcStep(
                    expression=f"c² = {format_decimal(a)}² + {format_decimal(b)}² = {format_decimal(sum_sq)}",
                    description=f"Add the squares of both sides: {format_decimal(sum_sq)}",
                    result=format_decimal(sum_sq),
                ),
                CalcStep(
                    expression=f"c = sqrt({format_decimal(sum_sq)})",
                    description=f"Take square root to find hypotenuse c = {format_decimal(res)}",
                    result=format_decimal(res),
                ),
            ]
        known_side_key = "b" if target == "a" else "a"
        c, other = vals["c"], vals[known_side_key]
        if c <= 0 or other <= 0:
            raise ValueError("Triangle sides must be greater than 0.")
        diff_sq = c ** 2 - other ** 2
        if diff_sq <= 0:
            raise ValueError(f"Hypotenuse c ({format_decimal(c)}) must be larger than side {known_side_key} ({format_decimal(other)}).")
        res = diff_sq.sqrt()
        return res, [
            CalcStep(
                expression=f"{target}² = {format_decimal(c)}² - {format_decimal(other)}² = {format_decimal(diff_sq)}",
                description=f"Subtract {known_side_key}² from c²: {format_decimal(diff_sq)}",
                result=format_decimal(diff_sq),
            ),
            CalcStep(
                expression=f"{target} = sqrt({format_decimal(diff_sq)})",
                description=f"Take square root to find {target} = {format_decimal(res)}",
                result=format_decimal(res),
            ),
        ]

    if formula_id == "simple_interest":
        hundred = Decimal("100")
        if target == "SI":
            p, r, t = vals["P"], vals["R"], vals["T"]
            res = (p * r * t) / hundred
            return res, [
                CalcStep(
                    expression=f"SI = ({format_decimal(p)} × {format_decimal(r)} × {format_decimal(t)}) ÷ 100",
                    description=f"Multiply P × R × T and divide by 100 = {format_decimal(res)}",
                    result=format_decimal(res),
                )
            ]
        other_keys = [k for k in ("P", "R", "T") if k != target]
        denom = vals[other_keys[0]] * vals[other_keys[1]]
        if denom == 0:
            raise ValueError(f"{other_keys[0]} and {other_keys[1]} must not be 0 when solving for {target}.")
        res = (vals["SI"] * hundred) / denom
        return res, [
            CalcStep(
                expression=f"{target} = (SI × 100) ÷ ({other_keys[0]} × {other_keys[1]})",
                description=f"Rearrange SI = (P × R × T) ÷ 100 to isolate {target} = {format_decimal(res)}",
                result=format_decimal(res),
            )
        ]

    raise ValueError("Unsupported formula.")
