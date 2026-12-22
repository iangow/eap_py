"""Polars helpers for Empirical Asset Pricing: A Python Reader’s Companion."""

from era_pl import load_parquet, ptime

from ._beta import (
    add_anchors,
    adjusted_window,
    daily_betas,
    daily_slope,
    load_annual_betas,
    load_beta_universe,
    load_daily_beta_inputs,
    load_monthly_betas,
    monthly_moments,
    product_name,
    roll_moments,
    rolling_daily_beta,
)
from ._characteristics import build_bm, build_book_to_market, build_sizes
from ._cpi import get_cpi
from ._data import (
    build_annual_panel,
    load_pastor_stambaugh_2013,
    monthly_panel,
    monthly_stock_returns,
    write_eap_table,
)
from ._french import get_ff_factors, load_ff3
from ._frames import as_eager, frame_like
from ._linking import link_annual_crsp_compustat
from ._momentum import build_momentum, compound_trailing_return
from ._namespaces import EAPExprNamespace
from ._plots import factor_path, plot_cumulative_returns, plot_factor
from ._portfolio_tables import (
    bivariate_panel,
    fama_macbeth_table,
    format_deciles,
    format_fama_macbeth,
    format_fit,
    format_quintiles,
    univariate_panel,
)
from ._portfolios import (
    assign_portfolio,
    bivariate_months,
    bivariate_sort,
    decile_estimates,
    fama_macbeth,
    hac,
    portfolio_months,
    quintile_estimates,
    spread,
)
from ._rolling_ols import rolling_ols
from ._skewness import rolling_skewness
from ._statistics import (
    correlation_matrix,
    mean_cross_sections,
    period_correlations,
    persistence,
    winsorized_corr,
)
from ._tables import EAPDataFrameNamespace
from ._volatility import rolling_volatility

__all__ = [
    "EAPDataFrameNamespace",
    "EAPExprNamespace",
    "add_anchors",
    "adjusted_window",
    "as_eager",
    "assign_portfolio",
    "bivariate_months",
    "bivariate_panel",
    "bivariate_sort",
    "build_annual_panel",
    "build_bm",
    "build_book_to_market",
    "build_momentum",
    "build_sizes",
    "compound_trailing_return",
    "correlation_matrix",
    "daily_betas",
    "daily_slope",
    "decile_estimates",
    "factor_path",
    "fama_macbeth",
    "fama_macbeth_table",
    "format_deciles",
    "format_fama_macbeth",
    "format_fit",
    "format_quintiles",
    "frame_like",
    "get_cpi",
    "get_ff_factors",
    "hac",
    "link_annual_crsp_compustat",
    "load_annual_betas",
    "load_beta_universe",
    "load_daily_beta_inputs",
    "load_ff3",
    "load_monthly_betas",
    "load_parquet",
    "load_pastor_stambaugh_2013",
    "mean_cross_sections",
    "monthly_moments",
    "monthly_panel",
    "monthly_stock_returns",
    "period_correlations",
    "persistence",
    "plot_cumulative_returns",
    "plot_factor",
    "portfolio_months",
    "product_name",
    "ptime",
    "quintile_estimates",
    "roll_moments",
    "rolling_daily_beta",
    "rolling_ols",
    "rolling_skewness",
    "rolling_volatility",
    "spread",
    "univariate_panel",
    "winsorized_corr",
    "write_eap_table",
]
