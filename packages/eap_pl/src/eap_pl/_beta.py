"""CRSP common-stock formation dates and daily beta inputs."""

from collections.abc import Mapping, Sequence
from itertools import combinations_with_replacement

import numpy as np
import polars as pl

from era_pl import load_parquet

from ._frames import FrameT, as_eager, frame_like, map_frame
from ._french import load_ff3


_MONTH_KEYS = ["permno", "month"]


def load_beta_universe(first: pl.Expr, last: pl.Expr) -> pl.LazyFrame:
    """Select stock-month formation dates with common share codes.

    Uses historical CRSP names records. Eligibility is determined at the
    end of the formation month.

    Args:
        first: First formation month, inclusive, as a Polars date expression.
        last: Last formation month, inclusive, as a Polars date expression.

    Returns:
        (polars.LazyFrame): Unique `permno` and `month` pairs.
    """
    names = load_parquet("msenames", "crsp").filter(pl.col("shrcd").is_in([10, 11]))
    return (
        names
        .filter(pl.col("namedt") <= last.dt.month_end(), pl.col("nameendt") >= first)
        .with_columns(month=pl.date_ranges(
            pl.max_horizontal(pl.col("namedt").dt.month_start(), first),
            pl.min_horizontal(pl.col("nameendt").dt.month_start(), last),
            interval="1mo",
        ))
        .explode("month")
        .filter(pl.col("month").dt.month_end().is_between("namedt", "nameendt"))
        .select("permno", "month")
        .unique()
    )


def load_daily_beta_inputs(
    first: pl.Expr,
    last: pl.Expr,
    *,
    preserve_order: bool = False,
    vintage: str | int | None = None,
) -> tuple[pl.DataFrame, pl.LazyFrame]:
    """Prepare the daily factors and stock observations used to estimate beta.

    Shifts the market factor on the trading-day calendar before joining it
    to stock returns. The contemporaneous market factor is `mkt_5`.

    Args:
        first: First stock-return date, inclusive, as a Polars date expression.
        last: Last stock-return date, inclusive, as a Polars date expression.
        preserve_order: Keep the stock-return order through the factor join.
        vintage: French archive vintage in YYYYMM format, or None for WRDS.

    Returns:
        (tuple[polars.DataFrame, polars.LazyFrame]): Daily factors and a query
            for matched stock excess returns with finite market predictors.
    """
    offsets = {k: f"mkt_{k + 5}" for k in range(-5, 6)}
    daily_factors = (
        load_ff3("daily", vintage)
        .select("date", "mktrf", "rf")
        .sort("date")
        .with_columns(pl.col("mktrf").shift(-k).alias(name) for k, name in offsets.items())
        .with_columns(month=pl.col("date").dt.month_start())
        .with_columns(days_left=pl.len().over("month") - pl.col("date").cum_count().over("month"))
        .collect()
    )
    daily_excess = (
        load_parquet("dsf", "crsp")
        .filter(pl.col("date").is_between(first, last))
        .select("permno", "date", "ret")
        .join(daily_factors.lazy(), on="date", validate="m:1",
              maintain_order="left" if preserve_order else "none")
        .with_columns(retrf=pl.col("ret") - pl.col("rf"))
        .filter(pl.all_horizontal(pl.col("retrf", *offsets.values()).is_finite()))
        .select("permno", "month", "retrf", "days_left", *offsets.values())
    )
    return daily_factors, daily_excess


def product_name(left: str, right: str) -> str:
    """Name the sum of products of two return columns as `left_x_right`."""
    return f"{left}_x_{right}"


def monthly_moments(
    returns: FrameT, predictors: Sequence[str], *, joint: bool = False
) -> FrameT:
    """Sum daily returns and their cross-products by stock and month.

    Args:
        returns (polars.DataFrame or polars.LazyFrame): Daily observations with `permno`, `month`, stock excess return
            `retrf`, and a complete set of market excess returns on each row.
        predictors: Market return column names, including any leads or lags.
        joint: Include products between different predictors for a joint regression.

    Returns:
        (polars.DataFrame | polars.LazyFrame): One row per stock-month with the
            count `n`, column sums, and sums of each predictor squared and
            multiplied by `retrf`. Product columns use `product_name()`.
    """
    pairs = [(x, "retrf") for x in predictors]
    pairs += list(combinations_with_replacement(predictors, 2)) if joint else [(x, x) for x in predictors]
    return returns.group_by(_MONTH_KEYS).agg(
        pl.len().cast(pl.Int64).alias("n"),
        pl.col("retrf", *predictors).sum(),
        *((pl.col(a) * pl.col(b)).sum().alias(product_name(a, b)) for a, b in pairs),
    )


def add_anchors(
    monthly: FrameT, anchors: pl.DataFrame | pl.LazyFrame
) -> FrameT:
    """Add formation months to the return history before rolling the sums.

    Supply monthly sums from `monthly_moments()` and formation dates with
    columns `permno` and `month`, each unique by stock and month. The result
    retains dates from either input, sorted by stock and month, with the frame type of `monthly`.
    """
    return monthly.join(
        frame_like(anchors, monthly), on=_MONTH_KEYS, how="full", coalesce=True, validate="1:1",
    ).sort(_MONTH_KEYS)


def roll_moments(monthly: FrameT, months: int) -> FrameT:
    """Sum monthly regression inputs over trailing calendar months.

    Supply stock-month sums sorted by `permno` and `month`, as returned by
    `add_anchors()`. Each window includes the current month and the
    preceding `months - 1` calendar months.
    """
    return (
        monthly.rolling("month", period=f"{months}mo", group_by="permno")
        .agg(pl.exclude(_MONTH_KEYS).sum())
    )


def daily_slope(market: str) -> pl.Expr:
    """Return the slope of `retrf` on `market` from sums of daily returns."""
    n = pl.col("n")
    x = pl.col(market)
    numerator = pl.col(product_name(market, "retrf")) - x * pl.col("retrf") / n
    denominator = pl.col(product_name(market, market)) - x.pow(2) / n
    return pl.when(denominator > 0).then(numerator / denominator)


def rolling_daily_beta(
    monthly: FrameT, months: int, minimum: int, label: str
) -> FrameT:
    """Estimate stock betas from daily returns over a rolling calendar window.

    Args:
        monthly (polars.DataFrame or polars.LazyFrame): Sorted stock-month sums from `add_anchors()`, including
            the sums for stock excess return `retrf` and market return `mkt_5`.
        months: Number of calendar months in the window, including the current month.
        minimum: Minimum number of daily observations required in the window.
        label: Name of the output beta column.

    Returns:
        (polars.DataFrame | polars.LazyFrame): `permno`, `month`, and the beta
            estimate. The estimate is null when the observation count is below
            `minimum` or the market variance is zero.
    """
    return roll_moments(monthly, months).select(
        *_MONTH_KEYS,
        pl.when(pl.col("n") >= minimum).then(daily_slope("mkt_5")).alias(label),
    )


def adjusted_window(
    returns: FrameT, anchors: pl.DataFrame | pl.LazyFrame, predictors: Sequence[str],
    lead: int, *, joint: bool = False,
) -> FrameT:
    """Calculate twelve-month regression sums using market returns observable at formation.

    Args:
        returns (polars.DataFrame or polars.LazyFrame): Daily observations from `load_daily_beta_inputs()`, including
            `days_left`, the number of later trading days in each month.
        anchors: Eligible `permno` and `month` pairs.
        predictors: Market return columns for the regressions.
        lead: Longest market lead in trading days (one for Scholes–Williams or five for Dimson).
        joint: Include cross-products between predictors for a joint regression.

    Returns:
        (polars.DataFrame or polars.LazyFrame): Regression sums for formation dates with at least
            200 observations after excluding the last `lead` trading days of the formation month.
            The result has the same frame type as `returns`.
    """
    anchors = frame_like(anchors, returns)
    monthly = monthly_moments(returns, predictors, joint=joint)
    windows = roll_moments(add_anchors(monthly, anchors), 12)
    month_end = monthly_moments(
        returns.filter(pl.col("days_left") < lead), predictors, joint=joint,
    )
    at_formation = (
        anchors.join(windows, on=_MONTH_KEYS, validate="1:1")
        .join(month_end, on=_MONTH_KEYS, how="left", validate="1:1", suffix="_end")
    )
    adjusted = at_formation.select(*_MONTH_KEYS, *(
        (pl.col(name) - pl.col(f"{name}_end").fill_null(0)).alias(name)
        for name in monthly.collect_schema().names() if name not in _MONTH_KEYS
    ))
    return adjusted.filter(pl.col("n") >= 200)


def _dimson_beta(windows: pl.DataFrame, predictors: Sequence[str]) -> pl.DataFrame:
    # Center X'X and X'y to fit the eleven slopes with an intercept.
    n = windows["n"].to_numpy()
    x = windows.select(predictors).to_numpy()
    y = windows["retrf"].to_numpy()
    xy = windows.select(product_name(col, "retrf") for col in predictors).to_numpy()
    row, col = np.triu_indices(len(predictors))
    xx = np.empty((windows.height, len(predictors), len(predictors)))
    upper = windows.select(
        product_name(a, b) for a, b in combinations_with_replacement(predictors, 2)
    ).to_numpy()
    xx[:, row, col] = upper
    xx[:, col, row] = upper
    gram = xx - x[:, :, None] * x[:, None, :] / n[:, None, None]
    rhs = xy - x * (y / n)[:, None]
    slopes = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
    return windows.select(_MONTH_KEYS).with_columns(pl.Series("D", slopes.sum(axis=1)))


def daily_betas(
    anchors: FrameT, daily_excess: pl.DataFrame | pl.LazyFrame,
    daily_factors: pl.DataFrame | pl.LazyFrame,
    *, windows: Mapping[str, tuple[int, int]] | None = None,
) -> FrameT:
    """Estimate ordinary, Scholes–Williams, and Dimson betas at each formation month.

    Processes up to 1,000 stocks at a time.

    Args:
        anchors (polars.DataFrame or polars.LazyFrame): Eligible `permno` and `month` pairs, with months dated on the first.
        daily_excess: Daily stock and market excess returns from `load_daily_beta_inputs()`.
        daily_factors: Trading-day factor data from the same loader.
        windows: Optional mapping from each ordinary beta's label to its window
            in calendar months and its minimum number of daily observations.
            Defaults to BEM's one-, three-, six-, twelve-, and 24-month estimates.

    Returns:
        (polars.DataFrame or polars.LazyFrame): A row for every input stock-month,
            in the frame type of `anchors`, with one column per ordinary beta
            and the twelve-month adjusted estimates `SW` and `D`.
            Missing estimates are null.
    """
    if windows is None:
        windows = {
            "1M": (1, 15), "3M": (3, 50), "6M": (6, 100),
            "12M": (12, 200), "24M": (24, 450),
        }
    anchors = anchors.select(_MONTH_KEYS)
    windows = dict(windows)
    schema = {**anchors.collect_schema(), **dict.fromkeys([*windows, "SW", "D"], pl.Float64)}
    return map_frame(
        anchors, lambda rows: _daily_betas(rows, daily_excess, daily_factors, windows), schema,
    )


def _daily_betas(anchors, daily_excess, daily_factors, windows):
    if anchors.is_empty():
        return anchors.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(name) for name in (*windows, "SW", "D")
        )

    formation_months = anchors.select("month").unique().with_columns(
        start=pl.col("month").dt.offset_by("-11mo"), end=pl.col("month").dt.month_end(),
    )
    market_rho = (
        as_eager(daily_factors)
        .select("date", "mktrf", lag="mkt_4", lag_date=pl.col("date").shift(1))
        .join_where(
            formation_months,
            pl.col("lag_date") >= pl.col("start"),
            pl.col("date") <= pl.col("end"),
        )
        .group_by("month")
        .agg(rho=pl.corr("mktrf", "lag"))
    )

    dimson_predictors = [f"mkt_{i}" for i in range(11)]
    permnos = anchors["permno"].unique().sort().to_list()
    batches = []
    for start in range(0, len(permnos), 1000):
        batch = permnos[start:start + 1000]
        batch_anchors = anchors.filter(pl.col("permno").is_between(batch[0], batch[-1]))
        returns = as_eager(daily_excess.filter(pl.col("permno").is_in(batch)))
        monthly = add_anchors(monthly_moments(returns, ["mkt_5"]), batch_anchors)
        daily = batch_anchors
        for label, (months, minimum) in windows.items():
            estimates = rolling_daily_beta(monthly, months, minimum, label)
            daily = daily.join(estimates, on=_MONTH_KEYS, how="left", validate="1:1")

        sw = (
            adjusted_window(returns, batch_anchors, ["mkt_4", "mkt_5", "mkt_6"], lead=1)
            .select(
                *_MONTH_KEYS,
                b_lag=daily_slope("mkt_4"),
                b_same=daily_slope("mkt_5"),
                b_lead=daily_slope("mkt_6"),
            )
            .join(market_rho, on="month", validate="m:1")
            .select(
                *_MONTH_KEYS,
                SW=(pl.col("b_lag") + pl.col("b_same") + pl.col("b_lead"))
                / (1 + 2 * pl.col("rho")),
            )
        )
        dimson = _dimson_beta(
            adjusted_window(returns, batch_anchors, dimson_predictors, lead=5, joint=True),
            dimson_predictors,
        )
        batches.append(
            daily.join(sw, on=_MONTH_KEYS, how="left", validate="1:1")
            .join(dimson, on=_MONTH_KEYS, how="left", validate="1:1")
        )
    return pl.concat(batches)


def load_monthly_betas(
    first: pl.Expr, last: pl.Expr, *, vintage: str | int | None = None,
) -> pl.DataFrame:
    """Estimate the 12-month daily beta for each common stock and formation month.

    A window includes the formation month and requires at least 200 matched
    daily observations.

    Args:
        first: First formation month, inclusive, as a month-start date expression.
        last: Last formation month, inclusive, as a month-start date expression.
        vintage: French archive vintage in YYYYMM format, or None for WRDS.

    Returns:
        (polars.DataFrame): Formation-month observations with ``permno``, ``month``,
            and ``beta``. An unavailable estimate is null.
    """
    return _monthly_beta_query(first, last, vintage).collect()


def _monthly_beta_query(first, last, vintage):
    anchors = load_beta_universe(first, last)
    schema = {**anchors.collect_schema(), "beta": pl.Float64}
    return map_frame(anchors, lambda dates: _monthly_beta_estimates(dates, first, last, vintage), schema)


def _monthly_beta_estimates(anchors, first, last, vintage):
    _, daily_excess = load_daily_beta_inputs(
        first.dt.offset_by("-11mo"), last.dt.month_end(), preserve_order=True, vintage=vintage,
    )
    # Keep the order of the sums consistent for stocks at portfolio cutoffs.
    observations = daily_excess.select(*_MONTH_KEYS, "retrf", "mkt_5")
    moments = monthly_moments(observations.collect(), ["mkt_5"])
    monthly = add_anchors(moments, anchors)
    estimates = rolling_daily_beta(monthly, 12, 200, "beta")
    return anchors.join(estimates, on=_MONTH_KEYS, validate="1:1")


def load_annual_betas(
    start_year: int = 1988, end_year: int = 2012, *, vintage: str | int | None = None,
) -> pl.LazyFrame:
    """Load the December values of the 12-month daily beta.

    Estimates one slope per stock and calendar year with at least 200
    matched daily returns. The query reads the legacy CRSP daily file
    when collected.

    Args:
        start_year: First formation year, inclusive.
        end_year: Last formation year, inclusive.
        vintage: French archive vintage in YYYYMM format, or None for WRDS.

    Returns:
        (polars.LazyFrame): December observations with `permno`, `year`, and `Beta`.
    """
    if start_year > end_year:
        raise ValueError("start_year must be less than or equal to end_year")
    anchors = (
        load_beta_universe(pl.date(start_year, 12, 1), pl.date(end_year, 12, 1))
        .filter(pl.col("month").dt.month() == 12)
        .select("permno", year=pl.col("month").dt.year())
    )
    _, daily_excess = load_daily_beta_inputs(
        pl.date(start_year, 1, 1), pl.date(end_year, 12, 31), vintage=vintage,
    )
    variance = pl.col("mkt_5").var()
    estimates = (
        daily_excess.with_columns(year=pl.col("month").dt.year())
        .group_by("permno", "year")
        .agg(Beta=pl.when((pl.len() >= 200) & (variance > 0))
             .then(pl.cov("retrf", "mkt_5") / variance))
    )
    return anchors.join(estimates, on=["permno", "year"], how="left", validate="1:1")
