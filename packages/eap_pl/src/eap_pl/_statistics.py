"""Period-by-period descriptive statistics and correlations."""

from collections.abc import Mapping
from itertools import combinations
from typing import overload

import polars as pl

from ._data import KEYS
from ._frames import FrameT, frame_like, map_frame


def cross_section(variable):
    x = pl.col(variable)
    return [
        x.mean().alias("Mean"), x.std().alias("SD"),
        x.skew(bias=False).alias("Skew"), x.kurtosis(fisher=True, bias=False).alias("Kurt"),
        x.min().alias("Min"), x.quantile(.05, interpolation="linear").alias("5%"),
        x.quantile(.25, interpolation="linear").alias("25%"), x.median().alias("Median"),
        x.quantile(.75, interpolation="linear").alias("75%"),
        x.quantile(.95, interpolation="linear").alias("95%"), x.max().alias("Max"),
        x.count().alias("n"),
    ]


def mean_cross_sections(panel: FrameT, variables) -> FrameT:
    """Average each descriptive statistic across monthly cross-sections.

    Args:
        panel (polars.DataFrame or polars.LazyFrame): Stock-month data with a `month` column.
        variables (Iterable[str] or dict[str, str]): Column names, optionally
            mapped to aliases for the Measure column.

    Returns:
        (polars.DataFrame or polars.LazyFrame): A row per variable, with the average of each
            month's mean, standard deviation, skewness, excess kurtosis,
            quantiles, extrema, and non-null count. The average count
            is left unrounded.
    """
    if not isinstance(variables, Mapping):
        variables = {name: name for name in variables}
    return pl.concat([
        panel.group_by("month").agg(cross_section(column))
        .select(pl.lit(label).alias("Measure"), pl.exclude("month").mean())
        for column, label in variables.items()
    ])


def winsorized_corr(a, b):
    """Compute a Pearson correlation after pairwise finite-value filtering.

    Each variable is winsorized at the 0.5th and 99.5th percentiles of the
    paired sample.

    Args:
        a (polars.Expr): First variable.
        b (polars.Expr): Second variable.

    Returns:
        (polars.Expr): Pearson correlation of the winsorized values.
    """
    both = pl.all_horizontal(a.is_finite(), b.is_finite())
    return pl.corr(
        a.filter(both).eap.winsorize(prob=0.005),
        b.filter(both).eap.winsorize(prob=0.005),
    )


def period_correlations(panel: FrameT, variables, period) -> FrameT:
    """Compute cross-sectional correlations separately for each period.

    Pearson correlations use winsorized values. Spearman correlations use
    ranks of the original values. Both use pairwise finite observations.

    Args:
        panel (polars.DataFrame or polars.LazyFrame): Cross-sections stacked across periods.
        variables (Iterable[str]): Variable columns in display order.
        period (str): Period column, such as `month` or `year`.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One row per period, with Pearson and Spearman
            columns for each pair.
    """
    cells = []
    for a, b in combinations(variables, 2):
        both = pl.all_horizontal(pl.col(a, b).is_finite())
        x, y = pl.col(a).filter(both), pl.col(b).filter(both)
        cells.extend([
            winsorized_corr(pl.col(a), pl.col(b)).alias(f"Pearson {a}–{b}"),
            pl.corr(x, y, method="spearman").alias(f"Spearman {a}–{b}"),
        ])
    return panel.group_by(period).agg(cells).with_columns(pl.exclude(period).fill_nan(None))


@overload
def correlation_matrix(averages: FrameT, variables) -> FrameT: ...


@overload
def correlation_matrix(averages: Mapping, variables) -> pl.DataFrame: ...


def correlation_matrix(averages, variables):
    """Put Pearson correlations below the diagonal and Spearman above it.

    Args:
        averages (polars.DataFrame or polars.LazyFrame or Mapping): A one-row table
            of averages using the column names produced by `period_correlations()`.
            A mapping from those names to their averages is also accepted.
        variables (dict[str, str]): Variable columns mapped to display labels,
            in the order used to compute the correlations.

    Returns:
        (polars.DataFrame or polars.LazyFrame): A labeled matrix with a blank diagonal.
            A table retains its frame type. A mapping produces a DataFrame.
    """
    if isinstance(averages, (pl.DataFrame, pl.LazyFrame)):
        schema = {"Measure": pl.String, **dict.fromkeys(variables.values(), pl.Float64)}

        def from_table(table):
            if table.height != 1:
                raise ValueError("Supply one row of average correlations")
            return correlation_matrix(table.row(0, named=True), variables).cast(schema)

        return map_frame(averages, from_table, schema)
    return pl.DataFrame({
        "Measure": list(variables.values()),
        **{
            label: [
                None if i == j else averages[
                    f"Spearman {a}–{b}" if i < j else f"Pearson {b}–{a}"
                ]
                for i, a in enumerate(variables)
            ]
            for j, (b, label) in enumerate(variables.items())
        },
    })


def persistence(panel: FrameT, variables, lags) -> FrameT:
    """Average cross-sectional correlations with future observations.

    Match stocks by `permno` across each elapsed calendar-month lag, use
    winsorized Pearson correlations, and weight each formation month equally.

    Args:
        panel (polars.DataFrame or polars.LazyFrame): Data keyed by `permno` and `month`.
        variables (Iterable[str] or dict[str, str]): Column names, optionally
            mapped to aliases for the output columns.
        lags (Iterable[int]): Positive lags in months.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One row per lag, with a
            floating-point correlation for each variable. A lag with
            no valid correlations has a null estimate.
    """
    if not isinstance(variables, Mapping):
        variables = {name: name for name in variables}
    sample = panel.select(*KEYS, *variables)
    rows = []
    for lag in lags:
        future = sample.with_columns(month=pl.col("month").dt.offset_by(f"-{lag}mo"))
        coefficients = (
            sample.join(future, on=KEYS, suffix="_future", validate="1:1")
            .group_by("month")
            .agg(winsorized_corr(pl.col(x), pl.col(f"{x}_future")).alias(x) for x in variables)
            .select(pl.col(list(variables)).fill_nan(None).mean())
        )
        rows.append(coefficients.select(
            pl.lit(lag, dtype=pl.Int64).alias("Lag (months)"),
            *(pl.col(x).alias(label) for x, label in variables.items()),
        ))
    if not rows:
        schema = {"Lag (months)": pl.Int64, **dict.fromkeys(variables.values(), pl.Float64)}
        return frame_like(pl.DataFrame(schema=schema), panel)
    return pl.concat(rows)
