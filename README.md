# Empirical Asset Pricing: A Python Reader’s Companion

A Quarto book following Bali, Engle, and Murray's *Empirical Asset Pricing*.
The rendered chapters use Python Polars, legacy CRSP, Compustat, and
Fama–French factors.

## Render

Copy `.env.example` to `.env`, set `DATA_DIR` to your local Parquet root,
and set `WRDS_ID` to your WRDS username if you need to download the inputs.
An exported `DATA_DIR` takes precedence.

```sh
uv sync
```

If you need to create the Parquet repository, run the download script from
this checkout with a WRDS account that has access to the source tables.
`db2pq` prompts for your WRDS password if needed. If you already have the
source files under `DATA_DIR`, skip this step. The required tables and the
vintages used in the book are listed in [Preliminaries](data.qmd).

```sh
uv run scripts/download_wrds_tables.py
```

`eap_pl.get_cpi()` downloads the monthly, non-seasonally adjusted US CPI-U
from FRED on first use and reuses `data/cpi-aucns.csv` on later runs.
You can also download the same CSV directly.

```sh
mkdir -p data
curl -fLsS 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS&cosd=1925-12-01&coed=2012-12-01' \
  -o data/cpi-aucns.csv
```

The book uses the June 2014 vintage of the Fama–French, momentum, and short-term reversal factors.
The portfolio analysis chapter compounds the monthly series to estimate annual alphas.
Use `eap_pl.get_ff_factors()` with an explicit vintage to load the archive you need.
The first call downloads the archive, and later calls reuse the checksum-verified file in `data/french-factors/`.

```python
from eap_pl import get_ff_factors

daily = get_ff_factors("daily", vintage="201406")
monthly = get_ff_factors("monthly", vintage="201406")
momentum = get_ff_factors("momentum", vintage="201406")
daily_momentum = get_ff_factors("momentum_daily", vintage="201406")
reversal = get_ff_factors("reversal", vintage="201406")
```

The [package reference](https://iangow.github.io/eap_py/eap_pl/reference/get_ff_factors.html) lists the other supported vintages and frequencies.

Render the full book and open `_book/index.html`. The chapters calculate
betas, size, and book-to-market from the local source files as needed.

```sh
QUARTO_PYTHON="$PWD/.venv/bin/python" \
  quarto render --to html
```

Set `EAP_WRITE_BOOK_TO_MARKET=1` when rendering `value.qmd` to save the book-to-market table for use outside the book.

## CIZ examples

The [original CRSP CIZ examples](examples/ciz/) are separate from the book.
They cover [size portfolios](examples/ciz/size-ciz.qmd), [size and momentum](examples/ciz/momentum-ciz.qmd), [monthly Fama–MacBeth regressions](examples/ciz/fama-macbeth.qmd), and [size and illiquidity](examples/ciz/illiquidity.qmd).
The book's [Chapter 6](annual-regressions.qmd) uses annual regressions.

The CIZ examples use AnomalyLab as an optional numerical reference.
The original comparisons used [commit ab045b8](https://github.com/FinPhD/AnomalyLab/commit/ab045b8e1aa4de8d4c2c854538013f00f420f2de).
The 2000–2002 size check matched all 215,991 stock-month assignments,
all 216 portfolio-months per weighting method, and all 12 three-factor
alphas and HAC t-statistics.

## Package and help site

`uv sync` installs [`eap_pl`](packages/eap_pl/README.md) from this checkout.
The package has its own build metadata. To build its wheel and source
distribution, run `uv build packages/eap_pl`.

The help site uses Quarto and quartodoc to generate the function reference
from the package docstrings. After rendering the book, build and copy the
help site into the book's GitHub Pages output.

```sh
sh scripts/build-package-docs.sh
```

Open `_book/eap_pl/index.html` to preview the help site locally.

## Publish

Render the book, build the help site, and inspect the HTML in `_book/`.
Push the source and run
`quarto publish gh-pages --no-render --no-prompt --no-browser`.
GitHub Pages serves the help site under `eap_pl/` alongside the book.
Keep licensed inputs, generated Parquet, and `.env` off both public branches.

## Copyright and licensing

The original `eap_pl` software and the Python code examples in the book are licensed under the [MIT License](packages/eap_pl/LICENSE).
Copyright (c) 2026 Ian Gow.
All rights reserved in the book's prose, figures, tables, and other copyrightable content except as explicitly licensed.
See the [repository licensing notice](LICENSE.md) for details, including third-party materials and data.
