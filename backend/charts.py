"""Safe chart data parsing and descriptive statistics."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

MAX_CHART_ROWS = 1000
MIN_HISTOGRAM_BINS = 1
MAX_HISTOGRAM_BINS = 100
CHART_TYPES = {"bar", "pie", "donut", "line", "scatter", "histogram", "box"}


class ChartDataError(ValueError):
    """Raised when chart rows cannot be safely interpreted."""


def parse_quick_type(text: str) -> list[dict[str, Any]]:
    """Parse comma/newline-separated label:value pairs or a numeric list."""
    if not isinstance(text, str) or not text.strip():
        raise ChartDataError("Enter chart data before continuing.")

    entries = [item.strip() for item in re.split(r"[,\n]", text.strip())]
    for row_number, entry in enumerate(entries, start=1):
        if not entry:
            raise ChartDataError(f"Row {row_number}: value is missing.")

    has_labels = [":" in entry for entry in entries]
    if any(has_labels) and not all(has_labels):
        raise ChartDataError("Use either all label:value pairs or a numeric list.")

    parsed: list[dict[str, Any]] = []
    if all(has_labels):
        for row_number, entry in enumerate(entries, start=1):
            if entry.count(":") != 1:
                raise ChartDataError(f"Row {row_number}: use one ':' between label and value.")
            label, raw_value = (part.strip() for part in entry.split(":", 1))
            if not label:
                raise ChartDataError(f"Row {row_number}: label cannot be empty.")
            if not raw_value:
                raise ChartDataError(f"Row {row_number} ({label}): value is missing.")
            parsed.append({"label": label, "value": raw_value})
    else:
        parsed = [{"value": entry} for entry in entries]

    values, labels = _extract_values(parsed, "bar")
    del values
    _check_duplicate_labels(labels)
    return parsed


def _check_duplicate_labels(labels: list[str | None]) -> None:
    seen: set[str] = set()
    for row_number, label in enumerate(labels, start=1):
        if label is None:
            continue
        normalized = label.strip().casefold()
        if normalized in seen:
            raise ChartDataError(f"Row {row_number}: duplicate label '{label}'.")
        seen.add(normalized)


def _number(value: Any, row_number: int, field: str) -> float:
    field_label = "value" if field == "value" else f"{field} value"
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ChartDataError(f"Row {row_number}: {field_label} is missing.")
    if isinstance(value, bool):
        raise ChartDataError(
            f"Row {row_number}: {value!r} is not a number; {field_label} must be numeric."
        )
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ChartDataError(
            f"Row {row_number}: {value!r} is not a number; {field_label} must be numeric."
        ) from None
    if not math.isfinite(number):
        raise ChartDataError(
            f"Row {row_number}: {field_label} must be a finite number; got {value!r}."
        )
    return number


def _extract_values(
    rows: list[Any], chart_type: str
) -> tuple[np.ndarray, list[str | None]]:
    if not rows:
        raise ChartDataError("Chart data cannot be empty.")
    if len(rows) > MAX_CHART_ROWS:
        raise ChartDataError(f"Chart data cannot contain more than {MAX_CHART_ROWS} rows.")

    values: list[float] = []
    labels: list[str | None] = []
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ChartDataError(f"Row {row_number}: expected an object.")
        label = row.get("label")
        if label is not None:
            if not isinstance(label, str) or not label.strip():
                raise ChartDataError(f"Row {row_number}: label must be a non-empty string.")
            label = label.strip()
        labels.append(label)

        if chart_type == "scatter":
            if "x" not in row:
                raise ChartDataError(f"Row {row_number}: x value is missing.")
            if "y" not in row:
                raise ChartDataError(f"Row {row_number}: y value is missing.")
            _number(row["x"], row_number, "x")
            value = _number(row["y"], row_number, "y")
        elif "value" in row:
            value = _number(row["value"], row_number, "value")
        elif "y" in row:
            value = _number(row["y"], row_number, "y")
        else:
            raise ChartDataError(f"Row {row_number}: value is missing.")

        if chart_type in {"pie", "donut"} and value < 0:
            raise ChartDataError(
                f"Row {row_number}: {chart_type} values cannot be negative."
            )
        values.append(value)

    _check_duplicate_labels(labels)
    return np.asarray(values, dtype=np.float64), labels


def calculate_chart_statistics(
    rows: list[Any], chart_type: str, bins: int = 10
) -> dict[str, Any]:
    """Validate chart data and return finite, JSON-compatible statistics."""
    if chart_type not in CHART_TYPES:
        raise ChartDataError(
            "chart_type must be one of: " + ", ".join(sorted(CHART_TYPES)) + "."
        )
    if isinstance(bins, bool) or not isinstance(bins, int) or not (
        MIN_HISTOGRAM_BINS <= bins <= MAX_HISTOGRAM_BINS
    ):
        raise ChartDataError(
            f"bins must be an integer from {MIN_HISTOGRAM_BINS} to {MAX_HISTOGRAM_BINS}."
        )

    values, _ = _extract_values(rows, chart_type)
    unique_values, frequencies = np.unique(values, return_counts=True)
    max_frequency = int(frequencies.max())
    modes = [
        float(value)
        for value, frequency in zip(unique_values, frequencies)
        if int(frequency) == max_frequency
    ]

    with np.errstate(over="ignore", invalid="ignore"):
        stats: dict[str, Any] = {
            "count": int(values.size),
            "sum": float(np.sum(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "mode": modes,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "range": float(np.ptp(values)),
            "population_standard_deviation": float(np.std(values, ddof=0)),
        }
    if any(
        not math.isfinite(number)
        for value in stats.values()
        for number in (value if isinstance(value, list) else [value])
        if isinstance(number, (int, float))
    ):
        raise ChartDataError("Chart data is too large to compute finite statistics.")
    why = {
        "count": "The number of numeric data points.",
        "sum": "The total after adding every data point.",
        "mean": "The sum divided by the number of data points.",
        "median": "The middle value after sorting; for an even count, the mean of the two middle values.",
        "mode": "The most frequent value or values; ties are all included.",
        "min": "The smallest data point.",
        "max": "The largest data point.",
        "range": "The maximum minus the minimum.",
        "population_standard_deviation": "The population spread: the square root of the mean squared distance from the mean.",
    }

    result: dict[str, Any] = {
        "ok": True,
        "chart_type": chart_type,
        "stats": stats,
        "why": why,
    }

    if chart_type == "scatter":
        x_values = np.asarray(
            [_number(row["x"], row_number, "x") for row_number, row in enumerate(rows, 1)],
            dtype=np.float64,
        )
        if values.size < 2:
            raise ChartDataError("Scatter charts need at least two rows.")
        with np.errstate(over="ignore", invalid="ignore"):
            x_range = np.ptp(x_values)
            x_std = np.std(x_values)
        if not math.isfinite(float(x_range)) or not math.isfinite(float(x_std)):
            raise ChartDataError("Scatter x values are too large to compute finite statistics.")
        if x_range == 0:
            raise ChartDataError("Scatter charts need at least two distinct x values.")
        if stats["population_standard_deviation"] == 0 or x_std == 0:
            correlation = None
        else:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                correlation = float(np.corrcoef(x_values, values)[0, 1])
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                slope, intercept = np.polyfit(x_values, values, 1)
        except (FloatingPointError, np.linalg.LinAlgError):
            raise ChartDataError(
                "Scatter data is too large to compute a finite trend line."
            ) from None
        if not math.isfinite(float(slope)) or not math.isfinite(float(intercept)):
            raise ChartDataError("Scatter data is too large to compute a finite trend line.")
        if correlation is not None and not math.isfinite(correlation):
            correlation = None
        equation = f"y = {slope:.12g}x + {intercept:.12g}"
        result["stats"]["pearson_correlation"] = correlation
        result["stats"]["trend_line"] = equation
        result["why"]["pearson_correlation"] = (
            "Pearson's r measures the strength and direction of the linear relationship "
            "between x and y; it is undefined when either axis has no variation."
        )
        result["why"]["trend_line"] = (
            "The least-squares line y = mx + b that minimizes squared vertical residuals."
        )

    if chart_type == "histogram":
        with np.errstate(over="ignore", invalid="ignore"):
            counts, edges = np.histogram(values, bins=bins)
        if not np.all(np.isfinite(edges)):
            raise ChartDataError("Chart data is too large to compute finite histogram bins.")
        result["histogram"] = {
            "counts": [int(count) for count in counts],
            "edges": [float(edge) for edge in edges],
        }

    return result
