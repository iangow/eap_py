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


def bivariate_sort(
    panel: FrameT, first: str, second: str, *, dependent: bool = False,
) -> tuple[FrameT, FrameT, FrameT]:
    """Form the annual three-by-four portfolios in Chapter 5.

    Keep stock-years with finite values of both characteristics.
    Use linear interpolation for the breakpoints and include both endpoints
    of each interval, as in [`assign_portfolio()`](assign_portfolio.html)
    with `assign_ties="both"`.

    Args:
        panel (polars.DataFrame or polars.LazyFrame): Stock-year observations
            with `year` and the two sort variables.
        first (str): Characteristic used to form three control groups at
            the 30th and 70th percentiles each year.
        second (str): Characteristic used to form four target groups at
            the 25th, 50th, and 75th percentiles.
        dependent (bool): Calculate the second set of breakpoints within
            each year's control groups when true or across all eligible
            stocks in the year when false (the default).

    Returns:
        (tuple): Three tables of the same frame type as `panel`.
            `members` retains the input columns and adds `control` (1 to 3)
            and `target` (1 to 4), with one row per portfolio membership.
            `first_breaks` has one row per year.
            `second_breaks` has one row per year for independent sorts
            or per year and control group for dependent sorts.
    """
    def breakpoints(stocks, variable, probabilities, by):
        return stocks.group_by(by).agg(
            pl.col(variable).quantile(p, interpolation="linear").alias(f"{p:.0%}")
            for p in probabilities
        )

    stocks = panel.filter(pl.col(first).is_finite(), pl.col(second).is_finite())
    first_breaks = breakpoints(stocks, first, [.30, .70], ["year"])
    first_groups = assign_portfolio(
        stocks, first, first_breaks, ["year"], label="control", assign_ties="both",
    )

    by = ["year", "control"] if dependent else ["year"]
    breakpoint_sample = first_groups if dependent else stocks
    second_breaks = breakpoints(breakpoint_sample, second, [.25, .50, .75], by)
    members = assign_portfolio(
        first_groups, second, second_breaks, by, label="target", assign_ties="both",
    )
    return members, first_breaks, second_breaks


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


def _return_estimates(series, value):
    """Mean excess return, CAPM alpha and their six-lag HAC t statistics."""
    series = series.select("month", value, "market").sort("month")
    mean = hac(f"{value} ~ 1", series)
    capm = hac(f"{value} ~ market", series)
    return (
        mean.params["Intercept"], mean.tvalues["Intercept"],
        capm.params["Intercept"], capm.tvalues["Intercept"],
    )


_RETURN_STATS = ["mean", "mean_t", "alpha", "alpha_t"]
_DECILE_STATS = [f"{weight}_{stat}" for weight in ("ew", "vw") for stat in _RETURN_STATS]


def decile_estimates(monthly: FrameT) -> FrameT:
    """Estimate average characteristics, excess returns and alphas by decile.

    Args:
        monthly (polars.DataFrame or polars.LazyFrame): One row per month
            and portfolio from `portfolio_months()`, with all ten deciles
            represented in the sample.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One row for each portfolio
            from "1" to "10" and one for "spread" (10 minus 1). Additional
            characteristics are averaged across months for each decile.
            For each of `ew` and `vw`, the columns give the mean excess
            return, CAPM alpha and their six-lag Newey-West t statistics.
    """
    keys = {"month", "portfolio", "market", "EW", "VW"}
    metrics = [name for name in monthly.collect_schema().names() if name not in keys]
    schema = {"portfolio": pl.String, **dict.fromkeys([*metrics, *_DECILE_STATS], pl.Float64)}

    def estimate(data):
        groups = data.partition_by("portfolio", as_dict=True)
        rows = []
        for i in range(1, 11):
            group = groups[i,]
            means = [group[name].mean() for name in metrics]
            rows.append([str(i), *means, *_return_estimates(group, "EW"),
                         *_return_estimates(group, "VW")])
        ew = spread(data, 10, 1, "portfolio", "EW")
        vw = spread(data, 10, 1, "portfolio", "VW")
        rows.append(["spread", *[None] * len(metrics), *_return_estimates(ew, "EW"),
                     *_return_estimates(vw, "VW")])
        return pl.DataFrame(rows, schema=schema, orient="row")

    return map_frame(monthly, estimate, schema)


def quintile_estimates(monthly: FrameT, value, *, dependent) -> FrameT:
    """Estimate returns and high-minus-low spreads for two-way quintile sorts.

    Args:
        monthly (polars.DataFrame or polars.LazyFrame): Monthly cell returns
            from `bivariate_months()`.
        value (str): Return column, usually `EW` or `VW`.
        dependent (bool): Use the same setting as in `bivariate_months()`.
            For independent sorts, also average across target portfolios
            and estimate control spreads.

    Returns:
        (polars.DataFrame or polars.LazyFrame): Rows identified by `control`
            and `target`, each "1" through "5", "average" (equal weights
            within month) or "spread" (5 minus 1). The mean excess return
            is in `mean`. Spreads and target portfolios averaged across
            controls also have a CAPM `alpha` and six-lag Newey-West
            statistics `mean_t` and `alpha_t`.
    """
    schema = {"control": pl.String, "target": pl.String,
              **dict.fromkeys(_RETURN_STATS, pl.Float64)}

    def estimate(data):
        def average(group):
            return data.group_by("month", group).agg(
                pl.col(value).mean(), pl.col("market").first(),
            )

        cells = data.group_by("control", "target").agg(pl.col(value).mean())
        rows = [
            (str(c), str(t), mean, None, None, None)
            for c, t, mean in cells.sort("control", "target").iter_rows()
        ]
        targets = average("target")
        for i in range(1, 6):
            group = targets.filter(target=i)
            rows.append(("average", str(i), *_return_estimates(group, value)))
            diff = spread(data.filter(control=i), 5, 1, "target", value)
            rows.append((str(i), "spread", *_return_estimates(diff, value)))
        diff = spread(targets, 5, 1, "target", value)
        rows.append(("average", "spread", *_return_estimates(diff, value)))

        if not dependent:
            controls = average("control")
            for i in range(1, 6):
                mean = controls.filter(control=i)[value].mean()
                rows.append((str(i), "average", mean, None, None, None))
                diff = spread(data.filter(target=i), 5, 1, "control", value)
                rows.append(("spread", str(i), *_return_estimates(diff, value)))
            diff = spread(controls, 5, 1, "control", value)
            rows.append(("spread", "average", *_return_estimates(diff, value)))
        return pl.DataFrame(rows, schema=schema, orient="row")

    return map_frame(monthly.select("month", "control", "target", value, "market"), estimate, schema)


def fama_macbeth(panel: FrameT, specifications, *, lags=6) -> FrameT:
    """Fit monthly Fama-MacBeth regressions of next-month excess returns.

    Regressors enter as supplied. Apply any winsorization before this call.
    Each model uses its own complete cases.

    Args:
        panel (polars.DataFrame or polars.LazyFrame): Formation `month`,
            next-month `excess` and the regressors.
        specifications (Iterable[Iterable[str]]): Regressors for each model.
            Each regression includes an intercept.
        lags (int): Newey-West lags for inference on average coefficients.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One row per 1-based `model`
            and `term`, with the average coefficient (`estimate`) and its
            `t_stat`. The time-series means of monthly adjusted R²
            (`adjusted_r2`) and sample size (`n`) repeat within model.
    """
    specifications = [list(terms) for terms in specifications]
    regressors = list(dict.fromkeys(term for terms in specifications for term in terms))
    schema = {
        "model": pl.Int64, "term": pl.String, "estimate": pl.Float64,
        "t_stat": pl.Float64, "adjusted_r2": pl.Float64, "n": pl.Float64,
    }

    def estimate(data):
        rows = []
        for i, terms in enumerate(specifications, 1):
            sample = data.select("month", "excess", *terms).drop_nulls()
            fit = sp.fama_macbeth("excess ~ " + " + ".join(terms), data=sample,
                                  time="month", lags=lags)
            periods = fit.model_info["period_coefs"]
            n = periods["nobs"]
            adjusted = 1 - (1 - periods["r2"]) * (n - 1) / (n - len(terms) - 1)
            avg_r2, avg_n = adjusted.mean(), n.mean()
            for term in [*terms, "Intercept"]:
                rows.append((i, term, fit.params[term], fit.tvalues[term], avg_r2, avg_n))
        return pl.DataFrame(rows, schema=schema, orient="row")

    return map_frame(panel.select("month", "excess", *regressors), estimate, schema)
