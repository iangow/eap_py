"""Presentation of portfolio and Fama-MacBeth estimates for the book."""

import polars as pl

from ._frames import FrameT, as_eager, frame_like, map_frame
from ._portfolios import (
    _DECILE_STATS, _RETURN_STATS, assign_portfolio, decile_estimates, fama_macbeth,
    portfolio_months, quintile_estimates,
)


def _cell(estimate, t_stat, digits=2):
    return f"{estimate:.{digits}f}<br>({t_stat:.2f})"


def format_fit(fit, term, *, digits=2, scale=1):
    """Format a coefficient and its t statistic for a book table.

    Args:
        fit (statspai.EconometricResults): Fit exposing `params` and `tvalues`
            by term.
        term (str): Coefficient name in the fit.
        digits (int): Decimal places for the coefficient.
        scale (float): Multiply the coefficient by this value before rounding.
            Use 100 to display a decimal return in percent.
            The t statistic is unchanged.

    Returns:
        (str): Coefficient and parenthesized t statistic separated by an HTML
            line break. The t statistic uses two decimal places.
    """
    return _cell(fit.params[term] * scale, fit.tvalues[term], digits)


def univariate_panel(
    panel: FrameT, variable, nyse, characteristics, *, weight="cap", quantile_method="linear",
    characteristic_formats=None,
) -> FrameT:
    """Summarize monthly characteristic deciles and the high-minus-low spread.

    The sample must populate all ten deciles for the table.
    For numerical results, pass the monthly portfolio returns to
    [`decile_estimates()`](decile_estimates.html).

    Args:
        panel (polars.DataFrame or polars.LazyFrame): Stock-month data containing `month`,
            next-month `excess` and `market` in percentage points, the sort
            variable and weight, and `exchcd` for NYSE breakpoints.
        variable (str): Characteristic used for the sort.
        nyse (bool): Compute cutoffs from NYSE stocks when true and all
            stocks in the sample otherwise.
        characteristics (Iterable[polars.Expr]): Additional portfolio
            aggregates to average across months.
        characteristic_formats (dict[str, str] | None): Python number formats
            by characteristic label, applied to the final means. Defaults to
            two decimal places.
        weight (str): Column containing the formation-month value weights.
        quantile_method (str): Breakpoint estimator passed to
            [`assign_portfolio()`](assign_portfolio.html).

    Returns:
        (polars.DataFrame or polars.LazyFrame): A formatted table of characteristics, equal- and
            value-weighted excess returns, and CAPM alphas, with HAC t
            statistics for returns and alphas.
    """
    members = assign_portfolio(
        panel.filter(pl.col(variable).is_finite()), variable, 10, "month",
        nyse=nyse, quantile_method=quantile_method,
    )
    monthly = portfolio_months(members, ["portfolio"], characteristics, weight=weight)
    return format_deciles(decile_estimates(monthly), characteristic_formats=characteristic_formats)


def format_deciles(estimates: FrameT, *, characteristic_formats=None) -> FrameT:
    """Arrange previously estimated decile statistics into a book table.

    Args:
        estimates (polars.DataFrame or polars.LazyFrame): Output of `decile_estimates()`.
        characteristic_formats (dict[str, str] | None): Python number formats
            for characteristics. The default is two decimal places.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One column per decile and
            one for the 10 minus 1 spread.
    """
    columns = ["Statistic", *map(str, range(1, 11)), "10–1"]
    schema = dict.fromkeys(columns, pl.String)
    formats = characteristic_formats or {}

    def table(data):
        by_id = {row["portfolio"]: row for row in data.iter_rows(named=True)}
        deciles = [by_id[str(i)] for i in range(1, 11)]
        rows = []
        for metric in data.select(pl.exclude("portfolio", *_DECILE_STATS)).columns:
            cells = [format(row[metric], formats.get(metric, ".2f")) for row in deciles]
            rows.append([metric, *cells, ""])
        for weight in ("ew", "vw"):
            for name, label in [("mean", "Excess return"), ("alpha", "CAPM alpha")]:
                key = f"{weight}_{name}"
                cells = [_cell(row[key], row[f"{key}_t"]) for row in [*deciles, by_id["spread"]]]
                rows.append([f"{weight.upper()} {label}", *cells])
        return pl.DataFrame(rows, schema=schema, orient="row")

    return map_frame(estimates, table, schema)


def bivariate_panel(
    monthly: FrameT, value, *, independent, spread_only=False,
) -> FrameT | tuple[FrameT, FrameT]:
    """Report means and quintile spreads from a monthly two-way sort.

    Use [`quintile_estimates()`](quintile_estimates.html) for numerical
    results before formatting.

    Args:
        monthly (polars.DataFrame or polars.LazyFrame): Monthly cell returns from
            `bivariate_months()`.
        value (str): Return column, usually `EW` or `VW`.
        independent (bool): Include averages and spreads in both sort
            dimensions for independently sorted portfolios.
        spread_only (bool): Return two abbreviated tables covering target
            portfolios averaged across controls and target spreads by control.

    Returns:
        A formatted panel of means and spreads, or two abbreviated panels when
            `spread_only` is true. Each has the same frame type as `monthly`.
    """
    estimates = quintile_estimates(monthly, value, dependent=not independent)
    if spread_only:
        return format_quintiles(estimates, spread_only=True)
    # The sort setting fixes the grid's schema, so a lazy fit can stay deferred.
    schema = dict.fromkeys(_quintile_columns(independent), pl.String)
    return map_frame(estimates, format_quintiles, schema)


def _quintile_columns(independent):
    columns = ["Target", *map(str, range(1, 6)), "Control avg."]
    if independent:
        columns += ["Control 5–1", "Control 5–1 CAPM alpha"]
    return columns


def format_quintiles(
    estimates: FrameT, *, spread_only=False,
) -> FrameT | tuple[FrameT, FrameT]:
    """Arrange previously estimated quintile returns and spreads for display.

    Args:
        estimates (polars.DataFrame or polars.LazyFrame): Output of `quintile_estimates()`.
        spread_only (bool): Show just the target returns averaged over controls
            and the target spreads by control, in two separate panels.

    Returns:
        (polars.DataFrame, polars.LazyFrame or tuple): A formatted grid or a
            pair of abbreviated panels, of the same frame type as `estimates`.
            The estimates are collected to determine which spreads are available.
    """
    groups = [str(i) for i in range(1, 6)]
    data = as_eager(estimates.select("control", "target", *_RETURN_STATS))
    values = {(c, t): stats for c, t, *stats in data.iter_rows()}

    def fits(stats):
        mean, mean_t, alpha, alpha_t = stats
        return [_cell(mean, mean_t), _cell(alpha, alpha_t)]

    if spread_only:
        targets = pl.DataFrame(
            [[t, *fits(values["average", t])] for t in groups]
            + [["5–1", *fits(values["average", "spread"])]],
            schema=["Target", "Excess return", "CAPM alpha"], orient="row",
        )
        controls = pl.DataFrame(
            [[c, *fits(values[c, "spread"])] for c in groups]
            + [["Average", *fits(values["average", "spread"])]],
            schema=["Control", "5–1 excess return", "5–1 CAPM alpha"], orient="row",
        )
        return frame_like(targets, estimates), frame_like(controls, estimates)

    independent = ("spread", "average") in values
    columns = _quintile_columns(independent)
    controls = [*groups, "average"]
    rows = []
    for t in (controls if independent else groups):
        means = [f"{values[c, t][0]:.2f}" if (c, t) in values else "" for c in controls]
        extra = fits(values["spread", t]) if independent else []
        rows.append([t.title(), *means, *extra])
    spreads = [fits(values[c, "spread"]) for c in controls]
    extra = ["", ""] if independent else []
    for i, label in enumerate(["5–1", "5–1 CAPM alpha"]):
        rows.append([label, *[pair[i] for pair in spreads], *extra])
    return frame_like(pl.DataFrame(rows, schema=columns, orient="row"), estimates)


def fama_macbeth_table(panel: FrameT, specifications, labels, *, digits=2) -> FrameT:
    """Build a table of monthly Fama–MacBeth regressions.

    Winsorizes the regressors within formation months at the 0.5th and
    99.5th percentiles, then uses six Newey–West lags for inference on
    average coefficients.
    For numerical estimates, winsorize the desired variables and call
    [`fama_macbeth()`](fama_macbeth.html) directly.

    Args:
        panel (polars.DataFrame or polars.LazyFrame): Data containing `month`, next-month
            `excess` in percentage points, and the regressors.
        specifications (Iterable[list[str]]): Regressor columns for each
            model.
        labels (dict[str, str]): Regressor columns mapped to display labels
            in table order.
        digits (int): Decimal places for coefficients and intercepts.

    Returns:
        (polars.DataFrame or polars.LazyFrame): Formatted coefficients and t statistics,
            average adjusted R², and mean monthly sample size by model.
    """
    clipped = panel.with_columns(
        pl.col(list(labels)).eap.winsorize(prob=0.005).over("month")
    )
    specifications = list(specifications)
    estimates = fama_macbeth(clipped, specifications)
    columns = ["Term", *(f"({i})" for i in range(1, len(specifications) + 1))]
    return map_frame(estimates, lambda data: _fm_table(data, labels, digits),
                     dict.fromkeys(columns, pl.String))


def format_fama_macbeth(estimates: FrameT, labels, *, digits=2) -> FrameT:
    """Arrange previously fitted Fama-MacBeth estimates by specification.

    Args:
        estimates (polars.DataFrame or polars.LazyFrame): Output of `fama_macbeth()`.
        labels (dict[str, str]): Regressor names mapped to display labels in row order.
        digits (int): Decimal places for coefficients.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One column per model. The
            estimates are collected to determine the output columns.
    """
    return frame_like(_fm_table(as_eager(estimates), labels, digits), estimates)


def _fm_table(estimates, labels, digits):
    result = {"Term": [*labels.values(), "Intercept", "Adjusted R²", "n"]}
    for model in estimates.sort("model").partition_by("model", maintain_order=True):
        values = {row["term"]: row for row in model.iter_rows(named=True)}
        stats = values["Intercept"]
        result[f"({stats['model']})"] = [
            _cell(values[term]["estimate"], values[term]["t_stat"], digits)
            if term in values else "" for term in [*labels, "Intercept"]
        ] + [f"{stats['adjusted_r2']:.2f}", f"{stats['n']:.0f}"]
    return pl.DataFrame(result)
