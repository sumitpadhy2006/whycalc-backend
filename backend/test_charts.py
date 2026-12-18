import math

import pytest
from fastapi.testclient import TestClient

from charts import ChartDataError, calculate_chart_statistics, parse_quick_type


def test_chart_statistics_include_explanations_and_population_standard_deviation():
    result = calculate_chart_statistics(
        [{"label": "A", "value": 1}, {"label": "B", "value": 2}, {"label": "C", "value": 2}],
        "bar",
    )

    assert result["stats"] == {
        "count": 3,
        "sum": 5.0,
        "mean": pytest.approx(5 / 3),
        "median": 2.0,
        "mode": [2.0],
        "min": 1.0,
        "max": 2.0,
        "range": 1.0,
        "population_standard_deviation": pytest.approx(math.sqrt(2 / 9)),
    }
    assert set(result["why"]) == set(result["stats"])
    assert all(result["why"].values())


def test_chart_accepts_normalized_row_shapes_and_creates_histogram():
    for rows in (
        [{"label": "A", "value": 2}, {"label": "B", "value": 4}],
        [{"x": 1, "y": 2}, {"x": 2, "y": 4}],
        [{"value": 2}, {"value": 4}],
    ):
        assert calculate_chart_statistics(rows, "line")["stats"]["sum"] == 6

    histogram = calculate_chart_statistics([{"value": 1}, {"value": 2}], "histogram", bins=2)
    assert histogram["histogram"]["counts"] == [1, 1]
    assert histogram["histogram"]["edges"] == [1.0, 1.5, 2.0]


def test_scatter_includes_pearson_correlation_and_trend_line():
    result = calculate_chart_statistics(
        [{"x": 1, "y": 3}, {"x": 2, "y": 5}, {"x": 3, "y": 7}],
        "scatter",
    )
    assert result["stats"]["pearson_correlation"] == pytest.approx(1.0)
    assert result["stats"]["trend_line"] == "y = 2x + 1"
    assert "pearson_correlation" in result["why"]
    assert "trend_line" in result["why"]


@pytest.mark.parametrize(
    ("rows", "chart_type", "message"),
    [
        ([], "bar", "cannot be empty"),
        ([{"label": "A", "value": 1}, {"label": "a", "value": 2}], "bar", "duplicate label"),
        ([{"label": "A"}], "bar", "Row 1: value is missing"),
        ([{"value": "abc"}], "bar", "Row 1: 'abc' is not a number"),
        ([{"value": float("nan")}], "bar", "Row 1: value must be a finite number"),
        ([{"value": float("inf")}], "bar", "Row 1: value must be a finite number"),
        ([{"value": -1}], "pie", "cannot be negative"),
        ([{"value": -1}], "donut", "cannot be negative"),
        ([{"x": 1}], "scatter", "Row 1: y value is missing"),
    ],
)
def test_chart_validation_errors_are_specific(rows, chart_type, message):
    with pytest.raises(ChartDataError, match=message):
        calculate_chart_statistics(rows, chart_type)


@pytest.mark.parametrize("bins", [0, 101, 1.5, True])
def test_chart_bins_are_limited(bins):
    with pytest.raises(ChartDataError, match="bins must be an integer"):
        calculate_chart_statistics([{"value": 1}], "histogram", bins=bins)


def test_chart_rejects_more_than_one_thousand_rows():
    with pytest.raises(ChartDataError, match="more than 1000"):
        calculate_chart_statistics([{"value": 1}] * 1001, "bar")


def test_chart_rejects_finite_inputs_that_overflow_statistics():
    with pytest.raises(ChartDataError, match="too large to compute finite statistics"):
        calculate_chart_statistics([{"value": 1e308}, {"value": 1e308}], "bar")


def test_quick_type_parser_accepts_label_value_and_numeric_lists():
    assert parse_quick_type("Rent: 8000, Food: 5000") == [
        {"label": "Rent", "value": "8000"},
        {"label": "Food", "value": "5000"},
    ]
    assert parse_quick_type("12, 15, 15") == [
        {"value": "12"},
        {"value": "15"},
        {"value": "15"},
    ]
    assert parse_quick_type("Rent: 8000\nFood: 5000")[1]["label"] == "Food"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "Enter chart data"),
        ("Rent: 8000, 12", "either all label:value pairs"),
        (": 10", "label cannot be empty"),
        ("Rent:", "value is missing"),
        ("Rent: 1:2", "use one"),
        ("Rent: 1, rent: 2", "duplicate label"),
        ("12,,15", "Row 2: value is missing"),
        ("1, nope", "must be numeric"),
        ("1, nan", "finite number"),
    ],
)
def test_quick_type_parser_rejects_bad_inputs(text, message):
    with pytest.raises(ChartDataError, match=message):
        parse_quick_type(text)


def test_charts_api_returns_statistics_and_clear_validation_errors():
    from main import app

    client = TestClient(app)
    response = client.post(
        "/api/charts",
        json={"chart_type": "pie", "data": [{"label": "Rent", "value": 8000}]},
    )
    assert response.status_code == 200
    assert response.json()["stats"]["sum"] == 8000
    assert response.json()["why"]["sum"]

    invalid = client.post(
        "/charts",
        json={"chart_type": "donut", "rows": [{"label": "Rent", "value": -1}]},
    )
    assert invalid.status_code == 200
    assert invalid.json()["ok"] is False
    assert "Row 1" in invalid.json()["error"]


def test_charts_mode_route_serves_frontend():
    from main import app

    response = TestClient(app).get("/charts")

    assert response.status_code == 200
    assert 'id="chartsPanel"' in response.text
