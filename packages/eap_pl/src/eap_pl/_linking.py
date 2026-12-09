"""Annual CRSP–Compustat links for the book's security and firm samples."""

from typing import Literal

import polars as pl
from era_pl import load_parquet

from ._frames import FrameT, collect_like

CCMDate = Literal["december_31", "fiscal_year_end"]
CUSIPFallback = Literal["unlinked_permnos", "unlinked_gvkeys"]


def _dated_ccm_links(security_years, firm_years, links, ccm_date):
    if ccm_date == "december_31":
        dated = security_years.with_columns(link_date=pl.date(pl.col("year"), 12, 31))
        join_key = "permno"
    else:
        dated = firm_years.select("gvkey", "year", link_date="datadate").unique()
        join_key = "gvkey"

    return (
        dated.join(links, on=join_key)
        .filter(pl.col("link_date") >= pl.col("start"),
                (pl.col("link_date") <= pl.col("end")) | pl.col("end").is_null())
    )


def _historical_cusip_links(firm_years):
    cusip_links = (
        load_parquet("msenames", "crsp")
        .select("permno", "namedt", "nameendt", cusip="ncusip")
        .filter(pl.col("cusip").str.len_chars() == 8)
        .join(firm_years.with_columns(pl.col("cusip").str.slice(0, 8)), on="cusip")
        .filter(pl.col("datadate").is_between("namedt", "nameendt"))
        .select("permno", "year", "gvkey")
        .unique()
    )
    return cusip_links


def _match_unlinked_permnos(security_years, valid_links, cusip_links):
    annual_keys = ["permno", "year"]
    unlinked = security_years.join(valid_links.select(annual_keys), on=annual_keys, how="anti")
    cusip_matches = (
        unlinked.join(cusip_links, on=annual_keys)
        .filter(pl.len().over(*annual_keys) == 1)
    )
    return cusip_matches


def link_annual_crsp_compustat(
    securities: FrameT,
    fundamentals: pl.DataFrame | pl.LazyFrame,
    *,
    ccm_date: CCMDate = "december_31",
    cusip_fallback: CUSIPFallback | None = "unlinked_permnos",
    one_security_per_firm: bool = False,
) -> FrameT:
    """Link annual CRSP securities to Compustat firms using CCM and optional CUSIPs.

    Args:
        securities (polars.DataFrame or polars.LazyFrame): December CRSP
            sample with columns `permno` and `year`.
            December 31 CCM lookups start from this sample. Fiscal-year-end
            lookups start from the supplied firms and restrict the final
            matches to these security-years.
        fundamentals: Annual Compustat observations with `gvkey` and `datadate`,
            already selected to one fiscal year-end per firm and calendar year.
            CUSIP matching also requires `cusip` (eight or nine characters).
        ccm_date: Use the CCM link on December 31 (`"december_31"`) or
            on the firm's fiscal year-end (`"fiscal_year_end"`). A December
            CCM link identifies the issuer even when its accounts are missing.
        cusip_fallback: `"unlinked_permnos"` fills only security-years with no
            valid CCM link. `"unlinked_gvkeys"` tries firm-years without a CCM
            link and requires a unique CUSIP-matched security per firm-year.
            A conflict between two firms for one security-year drops that
            security-year. Use `None` for CCM alone. Both CUSIP methods check
            the historical security identifier on the fiscal year-end.
        one_security_per_firm: Select the CCM security with the earliest link
            start per firm-year, breaking ties by lowest PERMNO. A firm-year
            without a CCM link may contribute one unambiguous CUSIP match.

    Returns:
        (polars.DataFrame or polars.LazyFrame): One row per matched input `permno` and `year`,
            with `gvkey` and `link_source` (`"ccm"` or `"cusip"`). Ambiguous
            security-years are omitted. The result has the same frame type as `securities`.
    """
    if ccm_date not in ("december_31", "fiscal_year_end"):
        raise ValueError("ccm_date must be 'december_31' or 'fiscal_year_end'")
    if cusip_fallback not in (None, "unlinked_permnos", "unlinked_gvkeys"):
        raise ValueError("cusip_fallback must be None, 'unlinked_permnos', or 'unlinked_gvkeys'")

    annual_keys = ["permno", "year"]
    firm_keys = ["gvkey", "year"]
    security_years = securities.lazy().select(pl.col(annual_keys).cast(pl.Int32)).unique()
    firm_years = fundamentals.lazy().with_columns(year=pl.col("datadate").dt.year())
    links = (
        load_parquet("ccmxpf_lnkhist", "crsp")
        .filter(pl.col("linktype").is_in(["LC", "LU"]))
        .select("gvkey", permno="lpermno", start="linkdt", end="linkenddt")
    )
    valid_links = _dated_ccm_links(security_years, firm_years, links, ccm_date)
    selected_links = valid_links
    if one_security_per_firm:
        selected_links = valid_links.sort("start", "permno").unique(firm_keys, keep="first")
    ccm_matches = selected_links.select(*annual_keys, "gvkey").unique()
    matches = ccm_matches.with_columns(link_source=pl.lit("ccm"))

    if cusip_fallback is not None:
        cusip_matches = _historical_cusip_links(firm_years)
        if cusip_fallback == "unlinked_permnos":
            cusip_matches = _match_unlinked_permnos(security_years, valid_links, cusip_matches)
        if one_security_per_firm or cusip_fallback == "unlinked_gvkeys":
            cusip_matches = (
                cusip_matches.join(valid_links.select(firm_keys), on=firm_keys, how="anti")
                .filter(pl.len().over(*firm_keys) == 1)
            )
        matches = pl.concat([matches, cusip_matches.with_columns(link_source=pl.lit("cusip"))])

    annual_links = (
        matches.filter(pl.len().over(*annual_keys) == 1)
        .join(security_years, on=annual_keys, how="semi")
    )
    return collect_like(annual_links, securities)
