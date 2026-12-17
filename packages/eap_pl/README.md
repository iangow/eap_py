# eap_pl

`eap_pl` provides Polars helpers for [Empirical Asset Pricing: A Python Reader’s Companion](https://iangow.github.io/eap_py/).
It supports descriptive statistics, portfolio sorts, inference, and plots for the book's legacy CRSP replications.

From the book checkout, run `uv sync` to install the package into the book environment.
To install the package into another environment, run `python -m pip install ./packages/eap_pl` from the checkout with that environment's Python.

The package includes the December 2013 Pástor–Stambaugh liquidity series used in BEM Chapter 13. Load it with `eap_pl.load_pastor_stambaugh_2013()`. [Archived Chicago Booth file](https://web.archive.org/web/20141121162425id_/http://faculty.chicagobooth.edu:80/lubos.pastor/research/liq_data_1962_2013.txt).

Use `eap_pl.get_ff_factors("daily", vintage="201406")` to download daily Fama–French factors for a pinned vintage.
The loader also supports monthly and annual three-factor data, momentum at all three frequencies, and monthly short-term reversal.
Pass the same `vintage` to `build_annual_panel()`, `monthly_panel()`, or the beta loaders to use an archived release for those calculations.

The [function reference](https://iangow.github.io/eap_py/eap_pl/reference/) describes each function's inputs and outputs.

## Licence

Copyright (c) 2026 Ian Gow.
The original package software, tests, and documentation are licensed under the [MIT License](LICENSE).
Bundled third-party data is not covered by that grant; see [third-party notices](THIRD_PARTY.md).
