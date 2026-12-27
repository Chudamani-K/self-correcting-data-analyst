"""Charts: pick a chart type from the SHAPE of a query result, then draw it with Plotly.

Two separate steps, on purpose:
  1. `choose_chart(result) -> ChartSpec`: rules only, no LLM. It's predictable,
     free, unit-testable, and explainable ("1 text column + 1 number = bar chart").
  2. `build_figure(spec, result) -> plotly Figure`: pure drawing.

The graph state stores only the small JSON `ChartSpec`, not the Plotly figure:
the spec is tiny, serialises cleanly into the checkpoint, and the UI (Streamlit)
can rebuild the figure from spec + rows at any time.

Rules (first match wins):
  more than MAX_CHART_COLUMNS columns -> "table" (a raw listing, nothing to plot)
  one row, one number        -> "kpi"     (a big number; a chart would be silly)
  date-like column + number  -> "line"    (change over time; only if each date appears once)
  date + category + number   -> "line" with one line per category (e.g. each customer by
                                month), if there are at most MAX_SERIES categories; else "table"
  text column + number       -> "bar"     (compare categories; horizontal if labels are long;
                                           prefers a readable name over an ID if names are unique)
  two numbers, no text       -> "scatter" (relationship)
  anything else              -> "table"   (when unsure, show the data)
Bars with more than MAX_BARS categories keep the top ones, sorted by value.

Design rules: one y-axis only (never dual axes; extra number columns are left
to the table), one colour for a single series, thin marks, light gridlines,
hover tooltips on by default.
"""

import re
from datetime import date, datetime
from typing import Literal

import plotly.graph_objects as go
from pydantic import BaseModel

from app.tools.db import QueryResult

MAX_BARS = 25
MAX_SERIES = 8  # the categorical palette has 8 hues; more lines are unreadable anyway
# Categorical palette, used in fixed order (never cycled).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MAX_CHART_COLUMNS = 6  # wider results are raw listings (e.g. SELECT * over a join): show a table
SERIES_COLOR = "#257de0"       # first colour of the categorical palette
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

_DATE_NAME = re.compile(r"date|time|day|month|year|week|quarter|period", re.IGNORECASE)
_ID_NAME = re.compile(r"(^id$|_id$|[a-z]Id$|ID$)")  # id, customer_id, EmployeeId, SupportRepID
_DATE_VALUE = re.compile(r"^\d{4}(-\d{2}){0,2}([ T]\d{2}:\d{2}(:\d{2})?)?$")


class ChartSpec(BaseModel):
    chart_type: Literal["kpi", "line", "bar", "scatter", "table"]
    x: str | None = None        # column name
    y: str | None = None        # column name (one y only: no dual axes)
    title: str = ""
    horizontal: bool = False    # bar orientation
    note: str | None = None     # e.g. "showing top 25 of 120"
    series: str | None = None   # line charts: one line per value of this column (with a legend)


def is_identifier(column: str) -> bool:
    """Columns like `EmployeeId` hold labels, not quantities."""
    return bool(_ID_NAME.search(column))


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _column_kinds(result: QueryResult) -> dict[str, str]:
    """'number', 'date' or 'text' for each column, judged from non-NULL values."""
    kinds = {}
    for i, name in enumerate(result.columns):
        values = [row[i] for row in result.rows if row[i] is not None]
        if is_identifier(name):
            # EmployeeId 3 is a label, not a quantity: never sum, average or plot it as a measure.
            kinds[name] = "text"
        elif values and all(_is_number(v) for v in values):
            # A 4-digit integer column named "year" is a time axis, not a measure.
            is_year = _DATE_NAME.search(name) and all(isinstance(v, int) and 1900 <= v <= 2100 for v in values)
            kinds[name] = "date" if is_year else "number"
        elif values and all(isinstance(v, (date, datetime)) or
                            (isinstance(v, str) and _DATE_VALUE.match(v)) for v in values):
            kinds[name] = "date"
        else:
            kinds[name] = "text"
    return kinds


def choose_chart(result: QueryResult, title: str = "") -> ChartSpec:
    if not result.rows:
        return ChartSpec(chart_type="table", title=title)
    kinds = _column_kinds(result)
    numbers = [c for c, k in kinds.items() if k == "number"]
    dates = [c for c, k in kinds.items() if k == "date"]
    texts = [c for c, k in kinds.items() if k == "text"]

    if len(result.columns) > MAX_CHART_COLUMNS:
        return ChartSpec(chart_type="table", title=title,
                         note=f"raw listing: {len(result.columns)} columns, {len(result.rows)} rows")
    if len(result.rows) == 1 and len(numbers) == 1 and len(result.columns) == 1:
        return ChartSpec(chart_type="kpi", y=numbers[0], title=title)
    # Repeated dates mean raw rows (e.g. one per invoice line), not a time series:
    # a line through them zig-zags meaninglessly.
    if dates and numbers and len(result.rows) >= 2 and _is_unique(result, dates[0]):
        return ChartSpec(chart_type="line", x=dates[0], y=numbers[0], title=title)
    if dates and numbers and len(result.rows) >= 2:
        # Dates repeat: is it several time series (customer x month)? Then one line each.
        series = _series_column(result, dates[0], texts)
        if series:
            return ChartSpec(chart_type="line", x=dates[0], y=numbers[0], series=series, title=title)
        return ChartSpec(chart_type="table", title=title)  # raw rows: a chart would mislead
    if texts and numbers and len(result.rows) >= 2:
        # A readable name ("Helena") beats an ID (6) as the bar label, but only if
        # names are unique: two bars both labelled "Helena" would merge into one.
        names = [c for c in texts if not is_identifier(c) and _is_unique(result, c)]
        label = names[0] if names else texts[0]
        labels = [str(row[result.columns.index(label)]) for row in result.rows]
        note = f"showing top {MAX_BARS} of {len(result.rows)}" if len(result.rows) > MAX_BARS else None
        return ChartSpec(chart_type="bar", x=label, y=numbers[0], title=title, note=note,
                         horizontal=max(len(label) for label in labels) > 12 or len(labels) > 8)
    if len(numbers) >= 2 and not texts and len(result.rows) >= 3:
        return ChartSpec(chart_type="scatter", x=numbers[0], y=numbers[1], title=title)
    return ChartSpec(chart_type="table", title=title)


def _series_column(result: QueryResult, date_column: str, texts: list[str]) -> str | None:
    """A text column that splits repeated dates into clean time series: each
    (date, value) pair appears once, with 2..MAX_SERIES distinct values.
    Readable names are tried before IDs."""
    for column in sorted(texts, key=is_identifier):  # False (names) sorts before True (IDs)
        values = _column(result, column)
        pairs = list(zip(_column(result, date_column), values))
        if 2 <= len(set(values)) <= MAX_SERIES and len(set(pairs)) == len(pairs):
            return column
    return None


def _is_unique(result: QueryResult, column: str) -> bool:
    values = _column(result, column)
    return len(set(values)) == len(values)


def _column(result: QueryResult, name: str) -> list:
    index = result.columns.index(name)
    return [row[index] for row in result.rows]


def build_figure(spec: ChartSpec, result: QueryResult) -> go.Figure:
    """Draw the spec. Returns a figure for every chart type (a table for 'table')."""
    if spec.chart_type == "kpi":
        value = result.rows[0][result.columns.index(spec.y)]
        # Show decimals for non-integers (Plotly would round 2328.6 to "2329").
        number_format = ",.0f" if float(value).is_integer() else ",.2f"
        fig = go.Figure(go.Indicator(mode="number", value=value, title={"text": spec.y},
                                     number={"valueformat": number_format, "font": {"color": TEXT}}))
    elif spec.chart_type == "line":
        fig = go.Figure()
        groups = _column(result, spec.series) if spec.series else [None] * len(result.rows)
        # Fixed colour order by first appearance; a filter that drops a series
        # doesn't change the colour of the others within one chart.
        for slot, group in enumerate(dict.fromkeys(groups)):
            pairs = sorted(((x, y) for x, y, g in zip(_column(result, spec.x), _column(result, spec.y), groups)
                            if g == group), key=lambda p: str(p[0]))
            name = str(group) if spec.series else spec.y
            fig.add_trace(go.Scatter(
                x=[p[0] for p in pairs], y=[p[1] for p in pairs], mode="lines+markers", name=name,
                line={"width": 2, "color": SERIES_COLORS[slot]}, marker={"size": 8},
                hovertemplate=(f"{spec.series}: {name}<br>" if spec.series else "")
                + f"{spec.x}: %{{x}}<br>{spec.y}: %{{y:,}}<extra></extra>"))
    elif spec.chart_type == "bar":
        pairs = [(str(x), y) for x, y in zip(_column(result, spec.x), _column(result, spec.y)) if y is not None]
        pairs = sorted(pairs, key=lambda p: p[1], reverse=True)[:MAX_BARS]
        if spec.horizontal:
            pairs = pairs[::-1]  # biggest bar on top
        labels, values = [p[0] for p in pairs], [p[1] for p in pairs]
        fig = go.Figure(go.Bar(
            x=values if spec.horizontal else labels, y=labels if spec.horizontal else values,
            orientation="h" if spec.horizontal else "v", marker={"color": SERIES_COLOR, "cornerradius": 4},
            hovertemplate=f"{spec.x}: %{{{'y' if spec.horizontal else 'x'}}}<br>"
                          f"{spec.y}: %{{{'x' if spec.horizontal else 'y'}:,}}<extra></extra>"))
    elif spec.chart_type == "scatter":
        fig = go.Figure(go.Scatter(x=_column(result, spec.x), y=_column(result, spec.y), mode="markers",
                                   marker={"size": 8, "color": SERIES_COLOR, "line": {"width": 2, "color": "#ffffff"}},
                                   hovertemplate=f"{spec.x}: %{{x:,}}<br>{spec.y}: %{{y:,}}<extra></extra>"))
    else:
        fig = go.Figure(go.Table(header={"values": result.columns, "align": "left"},
                                 cells={"values": [list(col) for col in zip(*result.rows)] if result.rows else [],
                                        "align": "left"}))

    title = spec.title + (f"<br><sup>{spec.note}</sup>" if spec.note else "")
    fig.update_layout(
        title={"text": title, "font": {"color": TEXT, "size": 16}},
        template="plotly_white", font={"color": TEXT_SECONDARY}, bargap=0.25,
        margin={"l": 60, "r": 20, "t": 70, "b": 50}, showlegend=False, hovermode="closest",
    )
    if spec.series:  # several lines: identity needs a legend, not colour alone
        fig.update_layout(showlegend=True, legend={"title": {"text": spec.series}})
    if spec.chart_type == "kpi":
        fig.update_layout(height=220)  # a single number doesn't need a full-size canvas
    if spec.chart_type in ("line", "bar", "scatter"):
        x_title = spec.y if spec.horizontal else spec.x
        y_title = spec.x if spec.horizontal else spec.y
        fig.update_xaxes(title=x_title, gridcolor=GRID, linecolor=AXIS, zeroline=False)
        fig.update_yaxes(title=y_title, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig
