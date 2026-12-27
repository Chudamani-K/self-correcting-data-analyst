"""Chart choice, facts and the number-grounding check (no LLM)."""

from app.agents.insight_reporter import compute_facts, template_insight, unsupported_numbers
from app.tools.charts import build_figure, choose_chart
from app.tools.db import QueryResult


def _r(columns, rows):
    return QueryResult(columns=columns, rows=rows, truncated=False)


def test_single_number_is_a_kpi():
    assert choose_chart(_r(["total"], [(449.46,)])).chart_type == "kpi"


def test_category_and_number_is_a_bar():
    spec = choose_chart(_r(["country", "customers"], [("USA", 13), ("Canada", 8)]))
    assert (spec.chart_type, spec.x, spec.y) == ("bar", "country", "customers")


def test_dates_make_a_line_chart():
    spec = choose_chart(_r(["month", "revenue"], [("2010-01", 5.0), ("2010-02", 7.5)]))
    assert spec.chart_type == "line" and spec.x == "month"


def test_year_integers_are_time_not_measures():
    spec = choose_chart(_r(["year", "revenue"], [(2009, 449.46), (2010, 481.45)]))
    assert spec.chart_type == "line" and spec.x == "year" and spec.y == "revenue"


def test_two_numbers_make_a_scatter():
    assert choose_chart(_r(["a", "b"], [(1, 2), (3, 4), (5, 6)])).chart_type == "scatter"


def test_text_only_falls_back_to_table():
    assert choose_chart(_r(["name"], [("x",), ("y",)])).chart_type == "table"


def test_every_chart_type_renders():
    results = [_r(["total"], [(1,)]), _r(["country", "n"], [("USA", 13), ("Canada", 8)]),
               _r(["month", "v"], [("2010-01", 5), ("2010-02", 7)]), _r(["a", "b"], [(1, 2), (3, 4), (5, 6)]),
               _r(["name"], [("x",)])]
    for result in results:
        assert build_figure(choose_chart(result, "t"), result).to_json()


def test_facts_include_shares():
    result = _r(["country", "revenue"], [("USA", 75.0), ("Canada", 25.0)])
    facts = " ".join(compute_facts(result, choose_chart(result)))
    assert "total 100" in facts and "USA 75.0%" in facts


def test_rounded_numbers_are_supported():
    evidence = "USA | 523.06\nshare: USA 22.3%"
    assert unsupported_numbers("USA leads with 523 in revenue, 22.3% of the total.", evidence) == []


def test_invented_numbers_are_caught():
    evidence = "USA | 523.06\nCanada | 303.96"
    assert unsupported_numbers("USA earns 63% more than Canada.", evidence) == [63.0]


def test_template_insight_is_true_by_construction():
    result = _r(["country", "revenue"], [("USA", 523.06), ("Canada", 303.96)])
    text = template_insight(result, choose_chart(result))
    assert "523.06" in text and "USA" in text


def test_averages_are_never_summed():
    """A 'total of averages' is meaningless, so it must not be offered as a fact."""
    result = _r(["country", "avg_invoice"], [("Chile", 6.66), ("India", 5.79)])
    facts = " ".join(compute_facts(result, choose_chart(result)))
    assert "total" not in facts and "share" not in facts and "max 6.66" in facts


def test_template_lists_the_top_items():
    result = _r(["country", "customers"], [("USA", 13), ("Canada", 8), ("France", 5)])
    text = template_insight(result, choose_chart(result))
    assert "USA (13), Canada (8), France (5)" in text


def test_invented_scale_words_are_caught():
    from app.agents.insight_reporter import unsupported_scale_words
    assert unsupported_scale_words("Revenue was $2,328.6 million.", "total 2,328.6") == ["million"]
    assert unsupported_scale_words("Revenue was 2.3 million.", "revenue in million USD: 2.3") == []


def test_id_columns_are_labels_not_measures():
    result = _r(["EmployeeId", "customers"], [(3, 21), (4, 20), (5, 18)])
    spec = choose_chart(result)
    assert (spec.chart_type, spec.x, spec.y) == ("bar", "EmployeeId", "customers")
    assert "EmployeeId" not in " ".join(compute_facts(result, spec))
