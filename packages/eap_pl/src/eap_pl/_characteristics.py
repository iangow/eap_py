"""Construct the stock-month size and book-to-market inputs."""

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from era_pl import load_parquet

from ._cpi import get_cpi
from ._frames import FrameT, frame_like
from ._linking import DEFAULT_LINKTYPES, CCMDates, CUSIPFallback, link_annual_crsp_compustat


def build_sizes(cpi_path: str | Path = "data/cpi-aucns.csv") -> pl.LazyFrame:
    """Build monthly and June-based market capitalization for the BEM sample.

    Reads legacy CRSP monthly stock and names records. Retains earlier
    December capitalizations for book-to-market and marks common-stock
    eligibility separately from capitalization.

    Args:
        cpi_path: Local CPI-U CSV used to express market capitalization in
            December 2012 dollars.

    Returns:
        (polars.LazyFrame): Query for stock-month keys, eligibility, exchange
            code, nominal and real capitalizations, and their logs.
    """
    prices = (
        load_parquet("msf", "crsp")
        .filter(pl.col("date").is_between(pl.date(1962, 12, 1), pl.date(2012, 12, 31)))
        .with_columns(
            month=pl.col("date").dt.month_start(),
            cap=pl.when((pl.col("altprc") != 0) & (pl.col("shrout") > 0))
            .then((pl.col("altprc") * pl.col("shrout")).abs() / 1000),
        )
        .select("permno", "month", "cap")
    )
    names = (
        load_parquet("msenames", "crsp")
        .select("permno", "namedt", "nameendt", "shrcd", "exchcd")
        .sort("namedt")
    )
    classified_months = (
        prices
        .with_columns(month_end=pl.col("month").dt.month_end())
        .sort("month_end")
        .join_asof(
            names, left_on="month_end", right_on="namedt",
            by="permno", check_sortedness=False,
        )
        .with_columns(
            common=(pl.col("month_end").is_between("namedt", "nameendt")
                    & pl.col("shrcd").is_in([10, 11])).fill_null(False),
            exchcd=pl.when(pl.col("month_end").is_between("namedt", "nameendt"))
            .then(pl.col("exchcd")),
        )
        .select("permno", "month", "common", "exchcd", "cap")
    )

    june_caps = (
        prices
        .filter(pl.col("month").dt.month() == 6)
        .select("permno", june="month", cap_june="cap")
    )
    june_year = pl.col("month").dt.year() - (pl.col("month").dt.month() < 6)
    stock_months = (
        classified_months
        .with_columns(june=pl.date(june_year, 6, 1))
        .join(june_caps, on=["permno", "june"], how="left", validate="m:1")
        .drop("june")
    )

    cpi = get_cpi(cpi_path)
    cpi_2012 = cpi.filter(pl.col("month") == pl.date(2012, 12, 1))["cpi"].item()

    all_sizes = (
        stock_months
        .join(cpi.lazy(), on="month", how="left", validate="m:1")
        .with_columns(
            cap_real=pl.col("cap") * cpi_2012 / pl.col("cpi"),
            cap_june_real=pl.col("cap_june") * cpi_2012 / pl.col("cpi"),
        )
        .drop("cpi")
        .with_columns(
            pl.col("cap", "cap_real", "cap_june", "cap_june_real").log().name.prefix("log_")
        )
    )
    return all_sizes


def build_bm(
    sizes: FrameT,
    *,
    linktypes: Sequence[str] = DEFAULT_LINKTYPES,
    ccm_date: CCMDates = "december",
    cusip_fallback: CUSIPFallback | None = "unlinked_permnos",
    one_security_per_firm: bool = False,
    require_txdb: bool = True,
) -> FrameT:
    """Construct monthly book-to-market using prior-year fiscal book equity.

    Uses `link_annual_crsp_compustat()` to identify each security's firm.
    The default checks CCM on the date of the December price and tries historical CUSIPs for
    unmatched securities. Chapter 10 passes `linktypes=("LC", "LU", "LS", "LN")`,
    `ccm_date=["fiscal_year_end", "december"]`, and `cusip_fallback=None` for its tables.
    Each ratio becomes available the June after the book year.
    The output includes signed ratios for the annual methods chapters and
    positive ratios for the monthly value replication.

    Args:
        sizes (polars.DataFrame or polars.LazyFrame): The stock-month
            capitalization table from `build_sizes()`.
        linktypes: CCM link-history codes. Pass `["LC", "LU"]` to omit
            the security-specific LS links included by default.
        ccm_date: Check CCM on the December CRSP price date (`"december"`)
            or the fiscal year-end (`"fiscal_year_end"`). Pass both in a list to require
            the same security–firm pair at both dates.
        cusip_fallback: Try `"unlinked_permnos"`, `"unlinked_gvkeys"`, or
            `None` for CCM only. CUSIP validity is checked on the fiscal year-end.
        one_security_per_firm: For the annual methodologies sample, select
            the valid CCM link with the earliest start per firm and book year,
            breaking ties with the lowest PERMNO. The default keeps all valid
            links for the monthly analyses.
        require_txdb: Require nonmissing deferred taxes (`txdb`) as in BEM
            (p. 178). Pass False to use zero for missing `txdb`. Either way,
            `seq` is required and missing `itcb` is treated as zero.

    Returns:
        (polars.DataFrame or polars.LazyFrame): Stock-month keys, book year,
            book equity, prior December market capitalization, and book-to-market
            measures. The result has the same frame type as `sizes`.
    """
    last = pl.date(2012, 11, 1)
    keys = ["permno", "month"]

    txdb = pl.col("txdb") if require_txdb else pl.col("txdb").fill_null(0)
    funda = (
        load_parquet("funda", "comp")
        .filter(
            pl.col("indfmt") == "INDL", pl.col("datafmt") == "STD",
            pl.col("consol") == "C", pl.col("popsrc") == "D",
            pl.col("datadate").dt.year().is_between(1962, 2011),
        )
        .select(
            "gvkey", "datadate", year=pl.col("datadate").dt.year(),
            cusip=pl.col("cusip").str.slice(0, 8),
            be=pl.col("seq") + txdb + pl.col("itcb").fill_null(0)
            - pl.coalesce("pstkrv", "pstkl", "pstk", pl.lit(0)),
        )
        .filter(pl.col("datadate") == pl.col("datadate").max().over("gvkey", "year"))
        .unique()
        .filter(pl.len().over("gvkey", "year") == 1)
    )

    december_cap = (
        sizes.lazy()
        .filter(pl.col("month").dt.month() == 12)
        .select("permno", year=pl.col("month").dt.year(), me="cap")
    )
    annual_keys = ["permno", "year"]
    annual_links = link_annual_crsp_compustat(
        december_cap, funda, linktypes=linktypes, ccm_date=ccm_date, cusip_fallback=cusip_fallback,
        one_security_per_firm=one_security_per_firm,
    )
    book = (
        annual_links.join(funda, on=["gvkey", "year"], validate="m:1")
        .filter(pl.col("be").is_finite())
        .select(*annual_keys, "be")
    )

    annual_bm = (
        book
        .join(december_cap, on=["permno", "year"], validate="1:1")
        .with_columns(
            available=pl.date(pl.col("year") + 1, 6, 1),
            bm_raw=pl.col("be") / pl.col("me"),
        )
    )
    book_to_market = (
        annual_bm
        .with_columns(
            month=pl.date_ranges(
                pl.col("available"), pl.col("available").dt.offset_by("11mo"),
                interval="1mo",
            ),
            bm=pl.when(pl.col("bm_raw") > 0).then(pl.col("bm_raw")),
        )
        .explode("month")
        .filter(pl.col("month") <= last.dt.offset_by("1mo"))
        .select(*keys, book_year="year", be="be", me="me", bm_raw="bm_raw",
                bm="bm", log_bm=pl.col("bm").log())
    )
    return frame_like(book_to_market, sizes)


build_book_to_market = build_bm
