"""Portfolio sorts and inference for the replications."""

import polars as pl
import statspai as sp

from ._frames import FrameT, as_eager, frame_like, map_frame
from ._namespaces import EAPExprNamespace


def assign_portfolio(
    data: FrameT, variable, bins, group, *, nyse=False, label="portfolio", assign_ties="lower",
    quantile_method="linear",
) -> FrameT:
    """Assign stocks to portfolios using group-specific breakpoints.

    Args:
        data (polars.DataFrame or polars.LazyFrame): Stocks to sort.
        variable (str): Column containing the sort values.
        bins (int or polars.DataFrame or polars.LazyFrame): Number of equally spaced quantile
            portfolios, or a table with one row per group. Supply the group
            keys and the interior breakpoint columns in ascending order.
        group (str or list[str]): Columns identifying the cross-section.
        nyse (bool): Use only observations with `exchcd == 1` to calculate
            quantiles. Applies when `bins` is an integer.
        label (str): Name of the portfolio column.
        assign_ties (str): Where to place a stock exactly on a breakpoint.
            Use "lower" (the default), "upper", or "both". With repeated
            breakpoints, "both" assigns the stock to every interval that
            contains it.
        quantile_method (str): How to calculate breakpoints when `bins` is
            an integer. Defaults to `"linear"` (R type 7). See
            [`EAPExprNamespace.quantile()`](EAPExprNamespace.quantile.html)
            for the StatsPAI and NumPy method names.

    Returns:
        (polars.DataFrame or polars.LazyFrame): Input rows with 1-based
            portfolio numbers. Missing sort values or breakpoints give a
            null assignment. With "both", a stock may produce several rows.
            The frame type follows `data`, including when `bins` is a table.
    """
    if assign_ties not in ("lower", "upper", "both"):
        raise ValueError('assign_ties must be "lower", "upper", or "both".')
    group = [group] if isinstance(group, str) else group
    x = pl.col(variable)
    temporary = None
    compute_breakpoints = isinstance(bins, int)
    if compute_breakpoints:
        if bins < 1:
            raise ValueError("bins must be positive.")
        reference = x.filter(pl.col("exchcd") == 1) if nyse else x
        quantile = EAPExprNamespace(reference).quantile
        cuts = [quantile(i / bins, method=quantile_method) for i in range(1, bins)]
        dtype = pl.UInt8 if bins <= 255 else pl.UInt32
    else:
        if nyse:
            raise ValueError("nyse applies only when bins is an integer.")
        if quantile_method != "linear":
            raise ValueError("quantile_method applies only when bins is an integer.")
        columns = [column for column in bins.collect_schema().names() if column not in group]
        dtype = pl.Int32
        if columns:
            temporary = "_breakpoints"
            reserved = {*data.collect_schema().names(), label}
            while temporary in reserved:
                temporary = "_" + temporary
            breaks = bins.select(*group, pl.struct(columns).alias(temporary))
            data = data.join(
                frame_like(breaks, data), on=group, how="left", validate="m:1", maintain_order="left",
            )
        cuts = [pl.col(temporary).struct.field(column) for column in columns]

    if not cuts:
        return data.with_columns(pl.when(x.is_not_null()).then(pl.lit(1, dtype=dtype)).alias(label))

    def number(comparison):
        assignment = 1 + pl.sum_horizontal(
            (comparison(cut).cast(dtype) for cut in cuts), ignore_nulls=False,
        )
        return assignment.over(group) if compute_breakpoints else assignment

    if assign_ties == "both":
        lower = number(x.gt)
        upper = number(x.ge).cast(pl.Int64)
        assignments = pl.int_ranges(lower, upper + 1, dtype=dtype)
        members = data.with_columns(assignments.alias(label)).explode(label)
    else:
        comparison = x.gt if assign_ties == "lower" else x.ge
        members = data.with_columns(number(comparison).alias(label))
    return members.drop(temporary) if temporary is not None else members


def portfolio_months(members: FrameT, groups, metrics=(), *, weight="cap") -> FrameT:
    """Aggregate equal- and value-weighted excess returns by portfolio-month.

    Args:
        members (polars.DataFrame or polars.LazyFrame): Membership rows with
            `month`, `excess`, `market`, the weight, and the grouping columns.
        groups (Sequence[str]): Portfolio grouping columns in addition to `month`.
        metrics (Sequence[polars.Expr]): Additional aggregation expressions.
        weight (str): Column containing value weights.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One row per group and month,
            with `market`, `EW`, `VW`, and any requested metrics.
    """
    valid = pl.all_horizontal(pl.col("excess", weight).is_finite())
    w = pl.col(weight).filter(valid)
    y = pl.col("excess")
    return members.group_by("month", *groups).agg(
        *metrics, market=pl.col("market").first(),
        EW=y.mean(), VW=(w * y.filter(valid)).sum() / w.sum(),
    ).with_columns(pl.col("VW").fill_nan(None))


def hac(formula, data: pl.DataFrame | pl.LazyFrame):
    """Fit a StatsPAI regression with six Newey–West lags.

    The regression uses the small-sample correction. Supply the rows in
    time order.

    Args:
        formula (str): StatsPAI regression formula.
        data: Regression sample in time order.

    Returns:
        (statspai.EconometricResults): Fitted coefficients, HAC standard
            errors, and test statistics.
    """
    return sp.regress(formula, data=as_eager(data), robust="hac", hac_lags=6, hac_small=True)


def format_fit(fit, term, *, digits=2):
    """Format a coefficient and its t statistic for a book table.

    Args:
        fit (statspai.EconometricResults): Fit exposing `params` and `tvalues`
            by term.
        term (str): Coefficient name in the fit.
        digits (int): Decimal places for the coefficient.

    Returns:
        (str): Coefficient and parenthesized t statistic separated by an HTML
            line break. The t statistic uses two decimal places.
    """
    return f"{fit.params[term]:.{digits}f}<br>({fit.tvalues[term]:.2f})"


def portfolio_inference(series, outcome, *, alpha=False):
    formula = f"{outcome} ~ {'market' if alpha else '1'}"
    return format_fit(hac(formula, series.sort("month")), "Intercept")


def spread(monthly: FrameT, high, low, key, value) -> FrameT:
    """Subtract the low portfolio's value from the high portfolio's value.

    Args:
        monthly (polars.DataFrame or polars.LazyFrame): Portfolio-month
            rows containing the grouping key, value, and `market`.
        high (str or int): Group label for the long portfolio.
        low (str or int): Group label for the short portfolio.
        key (str): Column containing the group labels.
        value (str): Column to difference.

    Returns:
        (polars.DataFrame or polars.LazyFrame): Shared months, the market
            return, and the high-minus-low difference.
    """
    def leg(index):
        return monthly.filter(pl.col(key) == index).select("month", value, "market")

    return leg(high).join(leg(low), on="month", validate="1:1").select(
        "month", "market", (pl.col(value) - pl.col(f"{value}_right")).alias(value),
    )


def univariate_panel(
    panel: FrameT, variable, nyse, characteristics, *, weight="cap", quantile_method="linear",
    characteristic_formats=None,
) -> FrameT:
    """Summarize monthly characteristic deciles and the high-minus-low spread.

    The sample must populate all ten deciles for the table.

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
    columns = ["Statistic", *map(str, range(1, 11)), "10–1"]
    return map_frame(
        monthly, lambda rows: _decile_table(rows, characteristic_formats, columns),
        dict.fromkeys(columns, pl.String),
    )


def _decile_table(monthly, characteristic_formats, columns):
    by_portfolio = monthly.partition_by("portfolio", as_dict=True)
    rows = []
    formats = characteristic_formats or {}
    for metric in monthly.select(pl.exclude("month", "portfolio", "market", "EW", "VW")).columns:
        means = [by_portfolio[i,][metric].mean() for i in range(1, 11)]
        rows.append([metric, *[format(x, formats.get(metric, ".2f")) for x in means], ""])
    for weight in ("EW", "VW"):
        high_minus_low = spread(monthly, 10, 1, "portfolio", weight)
        series = [by_portfolio[i,] for i in range(1, 11)] + [high_minus_low]
        for alpha in (False, True):
            outcome = "CAPM alpha" if alpha else "Excess return"
            rows.append([f"{weight} {outcome}", *[
                portfolio_inference(data, weight, alpha=alpha) for data in series
            ]])
    return pl.DataFrame(rows, schema=columns, orient="row")


def bivariate_months(
    panel: FrameT, control, variable, *, nyse, dependent, quantile_method="linear",
) -> FrameT:
    """Form monthly quintile portfolios on a control and a target.

    Args:
        panel (polars.DataFrame or polars.LazyFrame): Stock-month data containing `month`,
            next-month `excess` and `market` in percentage points, `cap`,
            the sort variables, and `exchcd` for NYSE breakpoints.
        control (str): Characteristic used to form the control groups.
        variable (str): Target characteristic.
        nyse (bool): Compute cutoffs from NYSE stocks when true and all
            stocks in the sample otherwise.
        dependent (bool): Set target cutoffs within each control quintile
            when true and within the entire monthly sample otherwise.
        quantile_method (str): Breakpoint estimator passed to
            [`assign_portfolio()`](assign_portfolio.html) for both sorts.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One row per month and occupied control-target
            cell, with equal-weighted (`EW`) and value-weighted (`VW`)
            returns and the market excess return (`market`).
    """
    members = assign_portfolio(
        panel, control, 5, "month", nyse=nyse, label="control",
        quantile_method=quantile_method,
    )
    groups = ["month", "control"] if dependent else ["month"]
    members = assign_portfolio(
        members, variable, 5, groups, nyse=nyse, label="target",
        quantile_method=quantile_method,
    )
    return portfolio_months(members.drop_nulls(["control", "target"]), ["control", "target"])


def bivariate_panel(
    monthly: FrameT, value, *, independent, spread_only=False,
) -> FrameT | tuple[FrameT, FrameT]:
    """Report means and quintile spreads from a monthly two-way sort.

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
    monthly = monthly.select("month", "control", "target", value, "market")
    schema = monthly.collect_schema()
    # Group 0 represents an equally weighted average of the five cell returns.
    def average(over, index):
        return (
            monthly.group_by("month", over).agg(
                pl.col(value).mean(), pl.col("market").first(),
            )
            .with_columns(pl.lit(0, dtype=schema[index]).alias(index))
            .select(schema.names())
        )

    all_cells = [monthly, average("target", "control")]
    if independent and not spread_only:
        all_cells.append(average("control", "target"))
    combined = pl.concat(all_cells)
    if spread_only:
        target_cols = ["Target", "Excess return", "CAPM alpha"]
        control_cols = ["Control", "5–1 excess return", "5–1 CAPM alpha"]
        targets = map_frame(
            combined.filter(pl.col("control") == 0), lambda rows: _target_returns(rows, value, target_cols),
            dict.fromkeys(target_cols, pl.String),
        )
        controls = map_frame(
            combined, lambda rows: _control_spreads(rows, value, control_cols),
            dict.fromkeys(control_cols, pl.String),
        )
        return targets, controls
    columns = ["Target", *map(str, range(1, 6)), "Control avg."]
    if independent:
        columns += ["Control 5–1", "Control 5–1 CAPM alpha"]
    return map_frame(
        combined, lambda rows: _quintile_table(rows, value, independent, columns),
        dict.fromkeys(columns, pl.String),
    )


def _target_returns(averages, value, schema):
    portfolios = averages.partition_by("target", as_dict=True)
    series = [(str(i), portfolios[i,]) for i in range(1, 6)]
    series.append(("5–1", spread(averages, 5, 1, "target", value)))
    rows = [[label, portfolio_inference(data, value), portfolio_inference(data, value, alpha=True)]
            for label, data in series]
    return pl.DataFrame(rows, schema=schema, orient="row")


def _control_spreads(monthly, value, schema):
    rows = []
    for control in [*range(1, 6), 0]:
        data = spread(monthly.filter(pl.col("control") == control), 5, 1, "target", value)
        rows.append([str(control) if control else "Average", portfolio_inference(data, value),
                     portfolio_inference(data, value, alpha=True)])
    return pl.DataFrame(rows, schema=schema, orient="row")


def _quintile_table(monthly, value, independent, schema):
    cells = monthly.partition_by(["control", "target"], as_dict=True)
    rows = []
    columns = [*range(1, 6), 0]
    for target in (columns if independent else range(1, 6)):
        means = [
            f"{cells[c, target][value].mean():.2f}" if (c, target) in cells else ""
            for c in columns
        ]
        extra = []
        if independent:
            group = monthly.filter(pl.col("target") == target)
            control_spread = spread(group, 5, 1, "control", value)
            extra = [portfolio_inference(control_spread, value),
                     portfolio_inference(control_spread, value, alpha=True)]
        rows.append([str(target) if target else "Average", *means, *extra])
    spread_series = [
        spread(monthly.filter(pl.col("control") == control), 5, 1, "target", value)
        for control in columns
    ]
    extra = ["", ""] if independent else []
    for label, alpha in [("5–1", False), ("5–1 CAPM alpha", True)]:
        rows.append([label, *[portfolio_inference(data, value, alpha=alpha) for data in spread_series], *extra])
    return pl.DataFrame(rows, schema=schema, orient="row")


def fama_macbeth_table(panel: FrameT, specifications, labels, *, digits=2) -> FrameT:
    """Build a table of monthly Fama–MacBeth regressions.

    Winsorizes the regressors within formation months at the 0.5th and
    99.5th percentiles, then uses six Newey–West lags for inference on
    average coefficients.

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
    specifications = [list(terms) for terms in specifications]
    columns = ["Term", *(f"({i})" for i in range(1, len(specifications) + 1))]
    return map_frame(clipped, lambda rows: _fm_table(rows, specifications, labels, digits),
                     dict.fromkeys(columns, pl.String))


def _fm_table(clipped, specifications, labels, digits):
    result = {"Term": [*labels.values(), "Intercept", "Adjusted R²", "n"]}
    for i, terms in enumerate(specifications, 1):
        fit = sp.fama_macbeth("excess ~ " + " + ".join(terms), data=clipped.select(
            "month", "excess", *terms,
        ).drop_nulls(), time="month", lags=6)
        periods = fit.model_info["period_coefs"]
        adjust = 1 - (1 - periods["r2"]) * (periods["nobs"] - 1) / (periods["nobs"] - len(terms) - 1)
        result[f"({i})"] = [
            format_fit(fit, term, digits=digits) if term in terms else "" for term in labels
        ] + [format_fit(fit, "Intercept", digits=digits), f"{adjust.mean():.2f}", f"{periods['nobs'].mean():.0f}"]
    return pl.DataFrame(result)
