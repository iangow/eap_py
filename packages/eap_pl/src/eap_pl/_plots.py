"""Cumulative factor and market return plots."""

import polars as pl

from ._frames import as_eager
from ._french import load_ff3


def plot_cumulative_returns(returns: pl.DataFrame | pl.LazyFrame, y_label="Cumulative return"):
    """Plot compounded and cumulative log returns in separate panels.

    Args:
        returns: Data with `date`, `compounded`, and
            `cumulative_log` columns. Supply returns as fractions.
        y_label (str): Vertical axis label.

    Returns:
        (plotnine_polars.ggplot): A plot with percentage axis labels.
    """
    from plotnine_polars import aes

    labels = {"compounded": "Compounded", "cumulative_log": "Cumulative log"}
    return (
        as_eager(returns.select("date", *labels)).rename(labels)
        .unpivot(index="date", variable_name="series", value_name="cumulative_return")
        .with_columns(pl.col("series").cast(pl.Enum(list(labels.values()))))
        .ggplot(aes(x="date", y="cumulative_return", color="series", linetype="series"))
        .geom_line()
        .facet_wrap("series", ncol=1, scales="free_y")
        .scale_x_date(date_breaks="10 years", date_labels="%Y")
        .scale_y_continuous(labels=lambda values: [f"{value:,.0%}" for value in values])
        .scale_color_manual(values=["#15627c", "#9b552a"], guide=None)
        .scale_linetype_manual(values=["solid", "dashed"], guide=None)
        .labs(x="Month", y=y_label)
        .theme_minimal()
        .add_theme(figure_size=(8.2, 5))
    )


def factor_path(factor, *, vintage: str | int | None = None) -> pl.DataFrame:
    """Accumulate monthly Fama–French factor returns from July 1926 to December 2012.

    Expects a complete monthly series over that interval.

    Args:
        factor (str): Factor column in the monthly file, such as `smb` or `hml`.
        vintage: French archive vintage in YYYYMM format, or None for WRDS.

    Returns:
        (polars.DataFrame): Month, factor return, compounded return and
            cumulative log return, in decimal units.
    """
    returns = (
        load_ff3("monthly", vintage)
        .filter(pl.col("date").is_between(pl.date(1926, 7, 1), pl.date(2012, 12, 31)))
        .select("date", factor)
        .sort("date")
        .with_columns(
            compounded=(1 + pl.col(factor)).cum_prod() - 1,
            cumulative_log=pl.col(factor).log1p().cum_sum(),
        )
        .collect()
    )
    assert returns.height == 1038 and returns[factor].null_count() == 0
    return returns


def plot_factor(factor, *, vintage: str | int | None = None):
    """Plot cumulative Fama–French factor returns from July 1926 to December 2012.

    Args:
        factor (str): Factor column in the monthly file, such as `smb` or `hml`.
        vintage: French archive vintage in YYYYMM format, or None for WRDS.

    Returns:
        (plotnine_polars.ggplot): Compounded and cumulative log return panels.
            Use [`factor_path()`](factor_path.html) to obtain the underlying series.
    """
    return plot_cumulative_returns(factor_path(factor, vintage=vintage))
