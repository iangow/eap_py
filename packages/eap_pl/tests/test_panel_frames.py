from datetime import date
from unittest import TestCase
from unittest.mock import patch

import polars as pl
from polars.testing import assert_frame_equal

from eap_pl import build_annual_panel, monthly_panel


class TestPanelFrames(TestCase):
    def setUp(self):
        self.sizes = pl.DataFrame({
            "permno": [10], "month": [date(2001, 12, 1)], "cap": [1.0], "log_cap": [0.0],
        })
        self.factors = pl.DataFrame({"date": [date(2002, 1, 1)], "mktrf": [0.02], "rf": [0.01]})

    def test_monthly_panel_follows_sizes(self):
        betas = self.sizes.select("permno", "month", beta=pl.lit(1.0))
        returns = self.factors.select("date").rename({"date": "month"}).with_columns(
            permno=pl.lit(10, dtype=pl.Int64), ret=pl.lit(0.03),
        )
        anchors = betas.select("permno", "month").lazy()
        self.enterContext(patch("eap_pl._beta.load_beta_universe", return_value=anchors))
        estimate = self.enterContext(patch("eap_pl._beta._monthly_beta_estimates", return_value=betas))
        self.enterContext(patch("eap_pl._data.monthly_stock_returns", return_value=returns.lazy()))
        month = pl.date(2001, 12, 1)
        expected = monthly_panel(self.sizes, month, month, monthly_factors=self.factors)
        self.assertAlmostEqual(expected["excess"].item(), 2.0)
        for sizes in (self.sizes, self.sizes.lazy()):
            for factors in (self.factors, self.factors.lazy()):
                with self.subTest(sizes=type(sizes), factors=type(factors)):
                    estimate.reset_mock()
                    result = monthly_panel(sizes, month, month, monthly_factors=factors)
                    self.assertIsInstance(result, type(sizes))
                    self.assertEqual(estimate.call_count, int(isinstance(sizes, pl.DataFrame)))
                    assert_frame_equal(result.lazy().collect(), expected)
                    estimate.assert_called_once()

    def test_annual_panel_follows_betas_and_defaults_to_eager(self):
        betas = self.sizes.select("permno", year=pl.col("month").dt.year(), Beta=pl.lit(1.0))
        book = self.sizes.select("permno", "month", bm_raw=pl.lit(0.5))
        months = pl.date_range(date(2002, 1, 1), date(2002, 12, 1), "1mo", eager=True)
        returns = pl.DataFrame({"permno": 10, "date": months, "ret": 0.03})
        factors = pl.DataFrame({"date": months, "rf": 0.01})
        build = self.enterContext(patch("eap_pl._data.build_bm", return_value=book.lazy()))
        for loader, table in [
            ("build_sizes", self.sizes), ("load_annual_betas", betas),
            ("load_parquet", returns), ("load_ff3", factors),
        ]:
            self.enterContext(patch(f"eap_pl._data.{loader}", return_value=table.lazy()))

        expected = build_annual_panel(2001, 2002)
        self.assertTrue(build.call_args.kwargs["require_txdb"])
        self.assertIsInstance(expected, pl.DataFrame)
        self.assertEqual(expected["BM"].item(), 0.5)
        self.assertAlmostEqual(expected["excess"].item(), 1.03**12 - 1.01**12)
        for source in (betas, betas.lazy()):
            with self.subTest(betas=type(source)):
                result = build_annual_panel(
                    2001, 2002, annual_betas=source, linktypes=["LC", "LU"], require_txdb=False,
                )
                self.assertEqual(build.call_args.kwargs["linktypes"], ["LC", "LU"])
                self.assertFalse(build.call_args.kwargs["require_txdb"])
                self.assertIsInstance(result, type(source))
                assert_frame_equal(result.lazy().collect(), expected)
