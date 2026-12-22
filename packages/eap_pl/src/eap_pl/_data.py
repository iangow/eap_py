"""Packaged data, local Parquet tables, and legacy CRSP panels."""

import os
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import overload

import polars as pl

from era_pl import load_parquet

from ._beta import _monthly_beta_query, load_annual_betas
from ._characteristics import build_bm, build_sizes
from ._frames import FrameT, frame_like
from ._french import load_ff3
from ._linking import DEFAULT_LINKTYPES, CCMDates, CUSIPFallback

KEYS = ["permno", "month"]


def load_pastor_stambaugh_2013() -> pl.DataFrame:
    """Load the December 2013 Pástor–Stambaugh liquidity data.

    Returns:
        (polars.DataFrame): Monthly observations from August 1962 through
            December 2013 with a month-start date, aggregate liquidity
            level, liquidity innovation, and traded factor return in
            decimal units. The traded factor is missing before January 1968.
    """
    data_file = files("eap_pl").joinpath("data", "liq_data_1962_2013.txt")
    with data_file.open("rb") as stream:
        data = pl.read_csv(
            stream,
            separator="\t",
            has_header=False,
            comment_prefix="%",
            new_columns=["date", "level", "innovation", "psl"],
            schema_overrides=[pl.String, pl.Float64, pl.Float64, pl.Float64],
            null_values="-99",
        ).drop_nulls("date")
    return data.with_columns(date=(pl.col("date") + "01").str.to_date("%Y%m%d"))


@overload
def build_annual_panel(
    start_year: int = ..., end_year: int = ..., *, annual_betas: None = None,
    vintage: str | int | None = ..., linktypes: Sequence[str] = ..., ccm_date: CCMDates = ...,
    cusip_fallback: CUSIPFallback | None = ..., one_security_per_firm: bool = ...,
    require_txdb: bool = ...,
) -> pl.DataFrame: ...


@overload
def build_annual_panel(
    start_year: int = ..., end_year: int = ..., *, annual_betas: FrameT,
    vintage: str | int | None = ..., linktypes: Sequence[str] = ..., ccm_date: CCMDates = ...,
    cusip_fallback: CUSIPFallback | None = ..., one_security_per_firm: bool = ...,
    require_txdb: bool = ...,
) -> FrameT: ...


def build_annual_panel(
    start_year: int = 1988,
    end_year: int = 2012,
    *,
    annual_betas: pl.DataFrame | pl.LazyFrame | None = None,
    vintage: str | int | None = None,
    linktypes: Sequence[str] = DEFAULT_LINKTYPES,
    ccm_date: CCMDates = "fiscal_year_end",
    cusip_fallback: CUSIPFallback | None = "unlinked_permnos",
    one_security_per_firm: bool = True,
    require_txdb: bool = True,
) -> pl.DataFrame | pl.LazyFrame:
    """Join December stock characteristics to next-year excess returns.

    The beta sample defines the stock-year rows. Signed book-to-market uses
    one security per firm and book year by default, with CCM links checked
    at the fiscal year-end as in Chapter 4.
    The next-year excess return compounds available monthly CRSP returns and
    subtracts the compounded risk-free return, which requires all 12 months.
    The final formation year has no next-year return because
    the sample ends in that calendar year.

    Args:
        start_year: First formation year, inclusive.
        end_year: Last formation year and last calendar year of returns, inclusive.
        annual_betas: Optional December estimates to reuse from
            `load_annual_betas()`. Supply every stock-year needed for the panel.
        vintage: French archive vintage in YYYYMM format for daily beta
            estimation and the monthly risk-free rate, or None for WRDS.
        linktypes: CCM link-history codes. Pass `["LC", "LU"]` to omit
            the security-specific LS links included by default.
        ccm_date: CCM link date passed to `build_bm()`. Use `"fiscal_year_end"`,
            `"december"` (CRSP price date), or both in a list.
        cusip_fallback: Pass `"unlinked_permnos"`, `"unlinked_gvkeys"`, or
            `None` (CCM only) to `build_bm()`.
        one_security_per_firm: Pass False to keep all linked share classes.
        require_txdb: Require nonmissing deferred taxes to calculate `BM`
            as in BEM (p. 178). Pass False to have `build_bm()` use zero for
            missing `txdb`. The beta sample still determines the panel rows.

    Returns:
        (polars.DataFrame or polars.LazyFrame): Stock-year observations with `permno`, `year`,
            `Beta`, market capitalization in millions (`MktCap`), its log
            (`Size`), signed book-to-market (`BM`), and next-year excess
            return in decimal form (`excess`, e.g., 0.05 for 5%). The result has the same
            frame type as `annual_betas` and defaults to a DataFrame when omitted.
    """
    if start_year > end_year:
        raise ValueError("start_year must be less than or equal to end_year")
    if annual_betas is None:
        betas = load_annual_betas(start_year, end_year, vintage=vintage)
    else:
        betas = annual_betas.lazy()
    betas = betas.filter(pl.col("year").is_between(start_year, end_year))
    keys = ["permno", "year"]
    sizes = build_sizes()
    capitalizations = (
        sizes
        .filter(pl.col("month").dt.month() == 12)
        .select("permno", year=pl.col("month").dt.year(), MktCap="cap", Size="log_cap")
        .filter(pl.col("year").is_between(start_year, end_year))
    )
    book_to_market = (
        build_bm(
            sizes, linktypes=linktypes, ccm_date=ccm_date, cusip_fallback=cusip_fallback,
            one_security_per_firm=one_security_per_firm, require_txdb=require_txdb,
        )
        .filter(pl.col("month").dt.month() == 12)
        .select("permno", year=pl.col("month").dt.year(), BM="bm_raw")
        .filter(pl.col("year").is_between(start_year, end_year))
    )
    stock_returns = (
        load_parquet("msf", "crsp")
        .filter(
            pl.col("date").is_between(pl.date(start_year + 1, 1, 1), pl.date(end_year, 12, 31)),
            pl.col("ret").is_finite(),
        )
        .with_columns(year=pl.col("date").dt.year())
        .group_by(keys)
        .agg(gross_stock=(1 + pl.col("ret")).product())
    )
    risk_free = (
        load_ff3("monthly", vintage)
        .with_columns(year=pl.col("date").dt.year())
        .filter(pl.col("year").is_between(start_year + 1, end_year))
        .group_by("year")
        .agg(gross_rf=(1 + pl.col("rf")).product(), n=pl.col("rf").count())
        .filter(pl.col("n") == 12)
    )
    next_year = (
        stock_returns.join(risk_free, on="year", validate="m:1")
        .select(
            "permno",
            year=pl.col("year") - 1,
            excess=pl.col("gross_stock") - pl.col("gross_rf"),
        )
    )
    panel = (
        betas.join(capitalizations, on=keys, how="left", validate="1:1")
        .join(book_to_market, on=keys, how="left", validate="1:1")
        .join(next_year, on=keys, how="left", validate="1:1")
    )
    return panel if isinstance(annual_betas, pl.LazyFrame) else panel.collect()


def monthly_stock_returns(first, last) -> pl.LazyFrame:
    """Load CRSP monthly stock returns with the book's delisting convention.

    Args:
        first (datetime.date or polars.Expr): First month-start date, inclusive.
        last (datetime.date or polars.Expr): Last month-start date, inclusive.

    Returns:
        (polars.LazyFrame): `permno`, month-start `month`, and decimal `ret`.
    """
    stocks = (
        load_parquet("msf", "crsp")
        .select("permno", month=pl.col("date").dt.month_start(), ret="ret")
        .filter(pl.col("month").is_between(first, last))
    )
    delists = (
        load_parquet("msedelist", "crsp")
        .select("permno", "dlret", "dlstcd", month=pl.col("dlstdt").dt.month_start())
        .filter(pl.col("month").is_between(first, last))
    )
    poor_performance = (
        pl.col("dlstcd").is_in([500, 520, 580, 584]) | pl.col("dlstcd").is_between(551, 574)
    )
    return (
        stocks.join(delists, on=KEYS, how="full", coalesce=True, validate="1:1")
        .select(
            *KEYS,
            ret=pl.when(pl.col("dlstcd").is_not_null())
            .then(pl.coalesce("dlret", pl.when(poor_performance).then(-0.30).otherwise(-1.00)))
            .otherwise(pl.col("ret")),
        )
    )


def monthly_panel(
    sizes: FrameT, first, last, *,
    monthly_factors: pl.DataFrame | pl.LazyFrame | None = None,
    vintage: str | int | None = None,
) -> FrameT:
    """Join formation-month characteristics to next-month excess returns.

    Estimates beta on demand and reads `crsp.msf` and `crsp.msedelist` from the local Parquet repository.
    By default, it also reads `ff.factors_monthly`.
    On a delisting, the recorded delisting return replaces the usual stock
    return. Missing delisting returns use −30% for poor performance and
    −100% otherwise.

    Args:
        sizes (polars.DataFrame or polars.LazyFrame): Characteristics keyed
            by `permno` and the first day of the formation `month`.
        first (polars.Expr): First formation month, such as `pl.date(1963, 6, 1)`.
        last (polars.Expr): Last formation month, inclusive.
        monthly_factors (polars.DataFrame or polars.LazyFrame, optional):
            Monthly factor table with date, mktrf, and rf in decimal units.
            Overrides the monthly series selected by vintage.
        vintage: French archive vintage in YYYYMM format for daily beta inputs
            and the monthly factors, or None for WRDS.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One row per beta observation,
            including the 12-month daily `beta`, the supplied characteristics,
            and next-month `excess` and `market` in percentage points.
            The result has the same frame type as `sizes`.
    """
    betas = _monthly_beta_query(first, last, vintage)
    returns = monthly_stock_returns(first.dt.offset_by("1mo"), last.dt.offset_by("1mo")).rename(
        {"month": "holding"},
    )
    if monthly_factors is None:
        monthly_factors = load_ff3("monthly", vintage)
    market = monthly_factors.lazy().select(
        holding=pl.col("date").dt.month_start(),
        market=100 * pl.col("mktrf"), rf=pl.col("rf"),
    )
    panel = (
        betas
        .join(sizes.lazy(), on=KEYS, how="left", validate="1:1")
        .with_columns(holding=pl.col("month").dt.offset_by("1mo"))
        .join(returns, on=["permno", "holding"], how="left", validate="1:1")
        .join(market, on="holding", how="left", validate="m:1")
        .with_columns(excess=100 * (pl.col("ret") - pl.col("rf")))
        .drop("ret", "rf", "holding")
    )
    return frame_like(panel, sizes)


def write_eap_table(frame: pl.DataFrame | pl.LazyFrame, table):
    """Write a derived stock-month table to `DATA_DIR/eap`.

    Sorts by `permno` and `month` before writing. A successful write
    atomically replaces the named table.

    Args:
        frame: Table with `permno` and `month` columns.
        table (str): File stem, such as `betas`.
    """
    target = Path(os.environ["DATA_DIR"]).expanduser() / "eap" / f"{table}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".parquet", delete=False) as temp:
        staging = Path(temp.name)
    try:
        frame.lazy().sort("permno", "month").sink_parquet(staging)
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
