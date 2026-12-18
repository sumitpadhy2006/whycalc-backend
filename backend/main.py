"""FastAPI backend for WhyCalc.

Exposes calculation, unit conversion, graphing, money tools, formula solver,
and backend-only AI explanation / photo-reading endpoints with input limits,
timeouts, and per-IP rate limiting.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

try:
    from dotenv import load_dotenv  # type: ignore

    backend_dir = Path(__file__).resolve().parent
    load_dotenv(backend_dir / ".env")
    load_dotenv(backend_dir.parent.parent / ".env")
except ImportError:
    pass

from ai_service import answer_question, explain_with_ai, extract_expression_from_image
from charts import ChartDataError, calculate_chart_statistics
from calc import (
    CalcError,
    calculate,
    convert_units,
    evaluate_graphs,
    get_unit_catalog,
    integrate_expression,
)
from custom_formulas import (
    detect_custom_formula_variables,
    solve_for_variable,
    solve_custom_formula,
)
from security import (
    AI_TIMEOUT_SECONDS,
    CALC_TIMEOUT_SECONDS,
    MAX_REQUEST_BODY_BYTES,
    SlidingWindowRateLimiter,
    run_with_timeout,
)
from scientific_modes import ScientificModeError, calculate_scientific_mode
from tools import (
    calculate_compound_interest,
    calculate_emi,
    calculate_savings,
    get_formulas,
    solve_formula,
)

app = FastAPI(
    title="WhyCalc API",
    description="Safe AST-based calculator, graphing, money tools, formula solver, and AI tutor backend.",
    version="2.1.0",
)

# Configurable CORS (comma-separated origins in ALLOWED_ORIGINS, or * by default)
raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
allowed_origins = (
    ["*"]
    if raw_origins == "*" or not raw_origins
    else [o.strip() for o in raw_origins.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

general_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.getenv("RATE_LIMIT_PER_MIN", "60")),
    window_seconds=60,
)
ai_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.getenv("AI_RATE_LIMIT_PER_MIN", "12")),
    window_seconds=60,
)


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    # 1. Request body size limit
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit():
        if int(content_length) > MAX_REQUEST_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "ok": False,
                    "error": "Request is too large (maximum 6.5 MB).",
                },
            )

    # 2. Per-IP rate limiting (skip static/health checks)
    path = request.url.path
    if request.method == "POST":
        client_ip = _get_client_ip(request)
        limiter = ai_limiter if "/ai/" in path else general_limiter
        allowed, retry_after = await limiter.check(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={
                    "ok": False,
                    "error": f"Too many requests. Please wait {retry_after}s and try again.",
                },
            )

    return await call_next(request)


# ---------------------------------------------------------------------------
# Request / Response Schemas with Input Limits
# ---------------------------------------------------------------------------


class CalculateRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=500)
    angle_mode: Literal["DEG", "RAD", "GRA"] = Field(default="DEG")


class IntegrateRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=500)
    lower_bound: float = Field(..., ge=-1_000_000, le=1_000_000, allow_inf_nan=False)
    upper_bound: float = Field(..., ge=-1_000_000, le=1_000_000, allow_inf_nan=False)
    angle_mode: Literal["DEG", "RAD", "GRA"] = Field(default="DEG")


class ConvertRequest(BaseModel):
    value: str = Field(..., min_length=1, max_length=120)
    from_unit: str = Field(..., min_length=1, max_length=16)
    to_unit: str = Field(..., min_length=1, max_length=16)


class GraphRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=1500)
    x_min: float = Field(default=-10.0, ge=-1_000_000, le=1_000_000)
    x_max: float = Field(default=10.0, ge=-1_000_000, le=1_000_000)
    points: int = Field(default=180, ge=10, le=500)
    grid_size: int = Field(default=100, ge=10, le=120)
    angle_mode: Literal["DEG", "RAD", "GRA"] = "RAD"


class ChartRequest(BaseModel):
    chart_type: str = Field(..., min_length=1, max_length=20)
    rows: list[Any] = Field(default_factory=list, max_length=1000)
    bins: int = Field(default=10, ge=1, le=100, strict=True)

    @model_validator(mode="before")
    @classmethod
    def accept_data_alias(cls, value):
        if isinstance(value, dict) and "rows" not in value and "data" in value:
            return {**value, "rows": value["data"]}
        return value


class SavingsRequest(BaseModel):
    monthly_deposit: str = Field(..., min_length=1, max_length=60)
    annual_rate: str = Field(..., min_length=1, max_length=60)
    years: str = Field(..., min_length=1, max_length=40)
    initial_amount: str = Field(default="0", max_length=60)


class EmiRequest(BaseModel):
    principal: str = Field(..., min_length=1, max_length=60)
    annual_rate: str = Field(..., min_length=1, max_length=60)
    years: str = Field(..., min_length=1, max_length=40)


class CompoundRequest(BaseModel):
    principal: str = Field(..., min_length=1, max_length=60)
    annual_rate: str = Field(..., min_length=1, max_length=60)
    years: str = Field(..., min_length=1, max_length=40)
    compounding_per_year: int = Field(default=12, ge=1, le=365)


class FormulaSolveRequest(BaseModel):
    formula_id: str = Field(..., min_length=1, max_length=50)
    values: dict[str, str] = Field(..., max_length=10)


class CustomFormulaRequest(BaseModel):
    equation: str = Field(..., min_length=1, max_length=300)


class CustomFormulaSolveRequest(CustomFormulaRequest):
    values: dict[str, str] = Field(..., max_length=8)
    angle_mode: Literal["DEG", "RAD", "GRA"] = "DEG"


class EquationSolveRequest(CustomFormulaRequest):
    variable: str = Field(default="X", min_length=1, max_length=20)
    guess: str = Field(default="0", min_length=1, max_length=60)
    values: dict[str, str] = Field(default_factory=dict, max_length=8)
    angle_mode: Literal["DEG", "RAD", "GRA"] = "DEG"


class AIExplainRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=500)
    result: str = Field(..., min_length=1, max_length=3000)
    steps: list[dict[str, str]] = Field(default_factory=list, max_length=40)
    language: Literal["english", "hinglish"] = "english"
    provider: Literal["auto", "groq", "openrouter"] = "auto"


class AIAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1500)
    context: str = Field(default="", max_length=5000)
    language: Literal["english", "hinglish"] = "english"
    provider: Literal["auto", "groq", "openrouter"] = "auto"


class ScientificModeRequest(BaseModel):
    mode: Literal["CMPLX", "STAT", "BASE-N", "EQN", "MATRIX", "TABLE", "VECTOR"]
    operation: str = Field(default="", max_length=40)
    values: dict[str, str] = Field(default_factory=dict, max_length=12)


class PhotoReadRequest(BaseModel):
    image_data_url: str = Field(..., min_length=10, max_length=6_000_000)
    provider: Literal["auto", "groq", "openrouter"] = "auto"


class CalcStepOut(BaseModel):
    expression: str
    description: str
    result: str


class CalcResponse(BaseModel):
    ok: bool
    expression: str
    result: str | None = None
    steps: list[CalcStepOut] = Field(default_factory=list)
    error: str | None = None


class GraphSeriesOut(BaseModel):
    expression: str
    x_values: list[float]
    y_values: list[float | None]


class GraphContourOut(BaseModel):
    expression: str
    x_values: list[float]
    y_values: list[float]
    z_values: list[list[float | None]]


class GraphResponse(BaseModel):
    ok: bool
    expression: str
    x_values: list[float] = Field(default_factory=list)
    y_values: list[float | None] = Field(default_factory=list)
    series: list[GraphSeriesOut] = Field(default_factory=list)
    contours: list[GraphContourOut] = Field(default_factory=list)
    error: str | None = None


class ChartResponse(BaseModel):
    ok: bool
    chart_type: str | None = None
    stats: dict[str, Any] = Field(default_factory=dict)
    why: dict[str, str] = Field(default_factory=dict)
    histogram: dict[str, list[Any]] | None = None
    error: str | None = None


class MoneyChartOut(BaseModel):
    labels: list[str]
    primary_label: str
    primary_values: list[float]
    secondary_label: str
    secondary_values: list[float]


class MoneyResponse(BaseModel):
    ok: bool
    tool: str
    summary: dict[str, str] = Field(default_factory=dict)
    steps: list[CalcStepOut] = Field(default_factory=list)
    chart: MoneyChartOut | None = None
    error: str | None = None


class FormulaSolveResponse(BaseModel):
    ok: bool
    formula_id: str
    solved_variable: str | None = None
    result: str | None = None
    steps: list[CalcStepOut] = Field(default_factory=list)
    error: str | None = None


class CustomFormulaPreviewResponse(BaseModel):
    ok: bool
    variables: list[str] = Field(default_factory=list)
    error: str | None = None


class CustomFormulaSolveResponse(BaseModel):
    ok: bool
    variables: list[str] = Field(default_factory=list)
    solved_variable: str | None = None
    solutions: list[str] = Field(default_factory=list)
    residual: str | None = None
    steps: list[CalcStepOut] = Field(default_factory=list)
    error: str | None = None


class AIResponse(BaseModel):
    ok: bool
    content: str | None = None
    provider_used: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Endpoints (with Timeout Guards)
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "app": "WhyCalc"}


@app.post("/calculate", response_model=CalcResponse)
@app.post("/api/calculate", response_model=CalcResponse)
async def calculate_endpoint(payload: CalculateRequest) -> CalcResponse:
    try:
        outcome = await run_with_timeout(
            calculate,
            payload.expression,
            angle_mode=payload.angle_mode,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return CalcResponse(
            ok=False,
            expression=payload.expression,
            error="Calculation took too long and timed out. Try smaller numbers.",
        )

    return CalcResponse(
        ok=outcome.ok,
        expression=outcome.expression,
        result=outcome.result,
        steps=[CalcStepOut(**asdict(step)) for step in outcome.steps],
        error=outcome.error,
    )


@app.post("/integrate", response_model=CalcResponse)
@app.post("/api/integrate", response_model=CalcResponse)
async def integrate_endpoint(payload: IntegrateRequest) -> CalcResponse:
    try:
        outcome = await run_with_timeout(
            integrate_expression,
            payload.expression,
            payload.lower_bound,
            payload.upper_bound,
            angle_mode=payload.angle_mode,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return CalcResponse(
            ok=False,
            expression=payload.expression,
            error="Integration took too long. Try a simpler function or smaller bounds.",
        )

    return CalcResponse(
        ok=outcome.ok,
        expression=outcome.expression,
        result=outcome.result,
        steps=[CalcStepOut(**asdict(step)) for step in outcome.steps],
        error=outcome.error,
    )


@app.post("/convert", response_model=CalcResponse)
@app.post("/api/convert", response_model=CalcResponse)
async def convert_endpoint(payload: ConvertRequest) -> CalcResponse:
    try:
        outcome = await run_with_timeout(
            convert_units,
            payload.value,
            payload.from_unit,
            payload.to_unit,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return CalcResponse(
            ok=False,
            expression=f"{payload.value} {payload.from_unit} -> {payload.to_unit}",
            error="Unit conversion timed out.",
        )

    return CalcResponse(
        ok=outcome.ok,
        expression=outcome.expression,
        result=outcome.result,
        steps=[CalcStepOut(**asdict(step)) for step in outcome.steps],
        error=outcome.error,
    )


@app.get("/units")
@app.get("/api/units")
def units_endpoint() -> dict[str, list[dict[str, str]]]:
    return get_unit_catalog()


@app.post("/graph", response_model=GraphResponse)
@app.post("/api/graph", response_model=GraphResponse)
async def graph_endpoint(payload: GraphRequest) -> GraphResponse:
    expressions = [line.strip() for line in payload.expression.splitlines() if line.strip()]
    try:
        outcome = await run_with_timeout(
            evaluate_graphs,
            expressions,
            x_min=payload.x_min,
            x_max=payload.x_max,
            points=payload.points,
            angle_mode=payload.angle_mode,
            grid_size=payload.grid_size,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return GraphResponse(
            ok=False,
            expression=payload.expression,
            error="Graphing timed out. Try a simpler expression or smaller range.",
        )

    return GraphResponse(
        ok=outcome.ok,
        expression=outcome.expression,
        x_values=outcome.x_values,
        y_values=outcome.y_values,
        series=outcome.series,
        contours=outcome.contours,
        error=outcome.error,
    )


@app.post("/charts", response_model=ChartResponse)
@app.post("/api/charts", response_model=ChartResponse)
async def charts_endpoint(payload: ChartRequest) -> ChartResponse:
    try:
        result = await run_with_timeout(
            calculate_chart_statistics,
            payload.rows,
            payload.chart_type,
            payload.bins,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return ChartResponse(ok=False, chart_type=payload.chart_type, error="Chart statistics timed out.")
    except ChartDataError as exc:
        return ChartResponse(ok=False, chart_type=payload.chart_type, error=str(exc))

    return ChartResponse(**result)


def _to_money_response(outcome) -> MoneyResponse:
    return MoneyResponse(
        ok=outcome.ok,
        tool=outcome.tool,
        summary=outcome.summary,
        steps=[CalcStepOut(**asdict(step)) for step in outcome.steps],
        chart=MoneyChartOut(**asdict(outcome.chart)) if outcome.chart else None,
        error=outcome.error,
    )


@app.post("/money/savings", response_model=MoneyResponse)
@app.post("/api/money/savings", response_model=MoneyResponse)
async def savings_endpoint(payload: SavingsRequest) -> MoneyResponse:
    try:
        outcome = await run_with_timeout(
            calculate_savings,
            monthly_deposit=payload.monthly_deposit,
            annual_rate=payload.annual_rate,
            years=payload.years,
            initial_amount=payload.initial_amount,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
        return _to_money_response(outcome)
    except asyncio.TimeoutError:
        return MoneyResponse(ok=False, tool="savings", error="Savings calculation timed out.")


@app.post("/money/emi", response_model=MoneyResponse)
@app.post("/api/money/emi", response_model=MoneyResponse)
async def emi_endpoint(payload: EmiRequest) -> MoneyResponse:
    try:
        outcome = await run_with_timeout(
            calculate_emi,
            principal=payload.principal,
            annual_rate=payload.annual_rate,
            years=payload.years,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
        return _to_money_response(outcome)
    except asyncio.TimeoutError:
        return MoneyResponse(ok=False, tool="emi", error="EMI calculation timed out.")


@app.post("/money/compound", response_model=MoneyResponse)
@app.post("/api/money/compound", response_model=MoneyResponse)
async def compound_endpoint(payload: CompoundRequest) -> MoneyResponse:
    try:
        outcome = await run_with_timeout(
            calculate_compound_interest,
            principal=payload.principal,
            annual_rate=payload.annual_rate,
            years=payload.years,
            compounding_per_year=payload.compounding_per_year,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
        return _to_money_response(outcome)
    except asyncio.TimeoutError:
        return MoneyResponse(ok=False, tool="compound", error="Compound calculation timed out.")


@app.get("/api/formulas")
def formulas_endpoint() -> list[dict]:
    return get_formulas()


@app.post("/formulas/solve", response_model=FormulaSolveResponse)
@app.post("/api/formulas/solve", response_model=FormulaSolveResponse)
async def solve_formula_endpoint(payload: FormulaSolveRequest) -> FormulaSolveResponse:
    try:
        outcome = await run_with_timeout(
            solve_formula,
            payload.formula_id,
            payload.values,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return FormulaSolveResponse(
            ok=False, formula_id=payload.formula_id, error="Formula solver timed out."
        )

    return FormulaSolveResponse(
        ok=outcome.ok,
        formula_id=outcome.formula_id,
        solved_variable=outcome.solved_variable,
        result=outcome.result,
        steps=[CalcStepOut(**asdict(step)) for step in outcome.steps],
        error=outcome.error,
    )


@app.post("/formulas/custom/preview", response_model=CustomFormulaPreviewResponse)
@app.post("/api/formulas/custom/preview", response_model=CustomFormulaPreviewResponse)
async def custom_formula_preview_endpoint(
    payload: CustomFormulaRequest,
) -> CustomFormulaPreviewResponse:
    try:
        variables = await run_with_timeout(
            detect_custom_formula_variables,
            payload.equation,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return CustomFormulaPreviewResponse(
            ok=False, error="Formula validation timed out. Try a simpler formula."
        )
    except CalcError as exc:
        return CustomFormulaPreviewResponse(ok=False, error=str(exc))
    return CustomFormulaPreviewResponse(ok=True, variables=variables)


@app.post("/solve", response_model=CustomFormulaSolveResponse)
@app.post("/api/solve", response_model=CustomFormulaSolveResponse)
async def equation_solve_endpoint(
    payload: EquationSolveRequest,
) -> CustomFormulaSolveResponse:
    try:
        outcome = await run_with_timeout(
            solve_for_variable,
            payload.equation,
            payload.variable,
            payload.guess,
            payload.values,
            payload.angle_mode,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return CustomFormulaSolveResponse(
            ok=False,
            error="Equation solving timed out. Try a simpler equation or another guess.",
        )
    return CustomFormulaSolveResponse(
        ok=outcome.ok,
        variables=outcome.variables,
        solved_variable=outcome.solved_variable,
        solutions=outcome.solutions,
        residual=outcome.residual,
        steps=[CalcStepOut(**asdict(step)) for step in outcome.steps],
        error=outcome.error,
    )


@app.post("/formulas/custom/solve", response_model=CustomFormulaSolveResponse)
@app.post("/api/formulas/custom/solve", response_model=CustomFormulaSolveResponse)
async def custom_formula_solve_endpoint(
    payload: CustomFormulaSolveRequest,
) -> CustomFormulaSolveResponse:
    try:
        outcome = await run_with_timeout(
            solve_custom_formula,
            payload.equation,
            payload.values,
            payload.angle_mode,
            timeout_seconds=CALC_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return CustomFormulaSolveResponse(
            ok=False,
            error="Formula solving timed out. Try a simpler formula.",
        )
    return CustomFormulaSolveResponse(
        ok=outcome.ok,
        variables=outcome.variables,
        solved_variable=outcome.solved_variable,
        solutions=outcome.solutions,
        residual=outcome.residual,
        steps=[CalcStepOut(**asdict(step)) for step in outcome.steps],
        error=outcome.error,
    )


@app.post("/scientific-mode")
@app.post("/api/scientific-mode")
async def scientific_mode_endpoint(payload: ScientificModeRequest) -> dict[str, Any]:
    try:
        return {"ok": True, **calculate_scientific_mode(payload.mode, payload.operation, payload.values)}
    except ScientificModeError as exc:
        return {"ok": False, "error": str(exc)}


@app.post("/ai/explain", response_model=AIResponse)
@app.post("/api/ai/explain", response_model=AIResponse)
async def ai_explain_endpoint(payload: AIExplainRequest) -> AIResponse:
    try:
        outcome = await asyncio.wait_for(
            explain_with_ai(
                expression=payload.expression,
                result=payload.result,
                steps=payload.steps,
                language=payload.language,
                provider=payload.provider,
            ),
            timeout=AI_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return AIResponse(ok=False, error="AI explanation timed out. Please try again.")

    return AIResponse(
        ok=outcome.ok,
        content=outcome.content,
        provider_used=outcome.provider_used,
        error=outcome.error,
    )


@app.post("/ai/ask", response_model=AIResponse)
@app.post("/api/ai/ask", response_model=AIResponse)
async def ai_ask_endpoint(payload: AIAskRequest) -> AIResponse:
    try:
        outcome = await asyncio.wait_for(
            answer_question(
                question=payload.question,
                context=payload.context,
                language=payload.language,
                provider=payload.provider,
            ),
            timeout=AI_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return AIResponse(ok=False, error="WhyCalc AI timed out. Please try again in a moment.")

    return AIResponse(
        ok=outcome.ok,
        content=outcome.content,
        provider_used=outcome.provider_used,
        error=outcome.error,
    )


@app.post("/ai/photo-read", response_model=AIResponse)
@app.post("/api/ai/photo-read", response_model=AIResponse)
async def photo_read_endpoint(payload: PhotoReadRequest) -> AIResponse:
    try:
        outcome = await asyncio.wait_for(
            extract_expression_from_image(
                image_data_url=payload.image_data_url,
                provider=payload.provider,
            ),
            timeout=AI_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return AIResponse(ok=False, error="Photo reading timed out. Please try a clearer image.")

    return AIResponse(
        ok=outcome.ok,
        content=outcome.content,
        provider_used=outcome.provider_used,
        error=outcome.error,
    )


# Serve frontend files directly when running FastAPI locally
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.is_dir():
    @app.get("/", include_in_schema=False)
    @app.get("/basic", include_in_schema=False)
    @app.get("/scientific", include_in_schema=False)
    @app.get("/graph", include_in_schema=False)
    @app.get("/charts", include_in_schema=False)
    @app.get("/money", include_in_schema=False)
    @app.get("/formulas", include_in_schema=False)
    @app.get("/convert", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")
