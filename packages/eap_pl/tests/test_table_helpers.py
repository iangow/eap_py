from datetime import date, timedelta
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from eap_pl import (
    add_anchors, adjusted_window, assign_portfolio, bivariate_months, bivariate_panel, bivariate_sort,
    compound_trailing_return, correlation_matrix, daily_betas, decile_estimates, factor_path,
    fama_macbeth, fama_macbeth_table, format_deciles, format_fama_macbeth, format_fit,
    format_quintiles, hac, mean_cross_sections, monthly_moments, period_correlations, persistence,
    plot_cumulative_returns, portfolio_months, quintile_estimates, rolling_daily_beta, rolling_ols,
    rolling_skewness, rolling_volatility, spread, univariate_panel, write_eap_table,
)


class TestTableHelpers(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(34)
        months = pl.date_range(date(2000, 1, 1), date(2001, 12, 1), "1mo", eager=True)
        cls.panel = pl.DataFrame({"month": months, "market": rng.normal(size=len(months))}).join(
            pl.DataFrame({"permno": range(50)}), how="cross",
        ).with_columns(
            cap=rng.uniform(0.5, 2, 1200), signal=rng.normal(size=1200),
            excess=rng.normal(size=1200),
        )
        days = [date(2000, 1, 1) + timedelta(days=i) for i in range(366)]
        cls.factors = pl.DataFrame({
            "date": days,
            **{name: rng.normal(0, .01, len(days)) for name in ("mktrf", "smb", "hml", "mom", "rf")},
        }).with_columns(pl.col("mktrf").shift(5 - i).alias(f"mkt_{i}") for i in range(11))
        cls.returns = cls.factors.with_columns(
            permno=pl.lit(10), month=pl.col("date").dt.month_start(),
            ret=rng.normal(0, .01, len(days)),
            days_left=pl.col("date").dt.month_end().dt.day() - pl.col("date").dt.day(),
        ).with_columns(retrf=pl.col("ret") - pl.col("rf")).drop_nulls()
        cls.anchors = cls.returns.select("permno", "month").unique().sort("month", descending=True)

    def check_result(self, result, expected, lazy, keys=()):
        self.assertIsInstance(result, pl.LazyFrame if lazy else pl.DataFrame)
        actual = result.collect() if lazy else result
        if keys:
            actual, expected = actual.sort(keys), expected.sort(keys)
        assert_frame_equal(actual, expected)

    def test_mixed_join_inputs(self):
        keys = ["permno", "month"]
        moments = monthly_moments(self.returns, ["mkt_5"])
        breaks = self.panel.group_by("month").agg(pl.col("signal").median().alias("cut"))
        for function, primary, secondary, order in (
            (add_anchors, moments, self.anchors, keys),
            (lambda r, a: adjusted_window(r, a, ["mkt_5"], 1), self.returns, self.anchors, keys),
            (lambda p, b: assign_portfolio(p, "signal", b, "month", assign_ties="both"),
             self.panel, breaks, keys),
        ):
            expected = function(primary, secondary)
            for left, right in product((False, True), repeat=2):
                with self.subTest(function=function, left=left, right=right):
                    result = function(primary.lazy() if left else primary,
                                      secondary.lazy() if right else secondary)
                    self.check_result(result, expected, left, order)

    def test_annual_bivariate_sort(self):
        # Stocks 3 and 7 sit on the control breakpoints.
        # Each counts only once in the independent target breakpoints.
        panel = pl.DataFrame({
            "year": [2000] * 13,
            "permno": range(13),
            "beta": [*range(12), None],
            "cap": [10.0 * i for i in range(11)] + [float("inf"), 120.0],
        })
        members, first, second = bivariate_sort(panel, "beta", "cap")
        self.assertEqual(first.rows(), [(2000, 3.0, 7.0)])
        self.assertEqual(second.rows(), [(2000, 25.0, 50.0, 75.0)])
        self.assertEqual(members["permno"].n_unique(), 11)
        self.assertEqual(
            members.filter(permno=3).select("control", "target").rows(), [(1, 2), (2, 2)],
        )
        self.assertEqual(members.filter(permno=5)["target"].to_list(), [2, 3])

        conditional, same_first, by_group = bivariate_sort(panel, "beta", "cap", dependent=True)
        assert_frame_equal(same_first, first)
        self.assertEqual(by_group.sort("control").rows(), [
            (2000, 1, 7.5, 15.0, 22.5),
            (2000, 2, 40.0, 50.0, 60.0),
            (2000, 3, 77.5, 85.0, 92.5),
        ])
        self.assertEqual(
            conditional.filter(permno=3).select("control", "target").rows(), [(1, 4), (2, 1)],
        )

        for dependent, expected in [
            (False, (members, first, second)),
            (True, (conditional, same_first, by_group)),
        ]:
            lazy = bivariate_sort(panel.lazy(), "beta", "cap", dependent=dependent)
            for result, table in zip(lazy, expected, strict=True):
                self.check_result(result, table, True, table.columns)

    def test_rolling_estimators(self):
        anchors, returns, factors = self.anchors, self.returns, self.factors
        estimators = [
            lambda a, r, f: daily_betas(a, r, f, windows={"beta": (12, 5)}),
            lambda a, r, f: rolling_skewness(a, r, f, {"quarter": (3, 10)}),
            lambda a, r, f: rolling_volatility(a, r, f, {"quarter": (3, 10)}, 252),
        ]
        for estimate in estimators:
            expected = estimate(anchors, returns, factors)
            for lazy_anchors, lazy_returns, lazy_factors in product((False, True), repeat=3):
                with self.subTest(estimate=estimate, modes=(lazy_anchors, lazy_returns, lazy_factors)):
                    result = estimate(anchors.lazy() if lazy_anchors else anchors,
                                      returns.lazy() if lazy_returns else returns,
                                      factors.lazy() if lazy_factors else factors)
                    self.check_result(result, expected, lazy_anchors)

        ols = dict(y="ret", x=["mktrf"], date_col="date", group_by="permno", months=3, min_obs=10)
        expected = rolling_ols(returns, anchors=anchors, **ols)
        for left, right in product((False, True), repeat=2):
            result = rolling_ols(returns.lazy() if left else returns,
                                 anchors=anchors.lazy() if right else anchors, **ols)
            self.check_result(result, expected, left)

    def test_native_rolling_windows(self):
        monthly = monthly_moments(self.returns, ["mkt_5"]).sort("permno", "month")
        self.check_result(rolling_daily_beta(monthly.lazy(), 3, 10, "beta"),
                          rolling_daily_beta(monthly, 3, 10, "beta"), True)
        stock = self.panel.sort("permno", "month").with_columns(gross=1 + pl.col("excess") / 100)
        self.check_result(compound_trailing_return(stock.lazy(), "mom", 3, 1, 2),
                          compound_trailing_return(stock, "mom", 3, 1, 2), True)

    def test_full_sample_fits_are_deferred(self):
        calls = []

        def observe(rows):
            calls.append(rows.height)
            return rows

        source = self.panel.lazy().map_batches(observe)
        result = fama_macbeth_table(source, (terms for terms in [["signal"]]), {"signal": "Signal"})
        selected = result.select("Term").head(1)
        self.assertEqual(selected.collect_schema().names(), ["Term"])
        self.assertEqual(calls, [])
        for _ in range(2):
            self.assertEqual(selected.collect().item(), "Signal")
        self.assertEqual(calls, [self.panel.height, self.panel.height])

        calls.clear()
        monthly = bivariate_months(source, "cap", "signal", nyse=False, dependent=True)
        grid = bivariate_panel(monthly, "EW", independent=False)
        self.assertEqual(calls, [])
        self.assertEqual(grid.select("Target").head(1).collect().item(), "1")
        self.assertEqual(calls, [self.panel.height])

    def test_statistics_and_portfolios(self):
        p = self.panel
        labels = {"signal": "Signal", "cap": "Size"}
        def sorts(frame):
            return bivariate_months(frame, "cap", "signal", nyse=False, dependent=True)

        def monthly_deciles(frame):
            members = assign_portfolio(frame, "signal", 10, "month")
            return portfolio_months(members, ["portfolio"])

        for name, function, keys in [
            ("summary", lambda frame: mean_cross_sections(frame, labels), ()),
            ("correlations", lambda frame: period_correlations(frame, labels, "month"), ["month"]),
            ("persistence", lambda frame: persistence(frame, labels, [1, 30]), ()),
            ("bivariate sorts", sorts, ["month", "control", "target"]),
            ("portfolio returns", monthly_deciles, ["month", "portfolio"]),
            ("spread", lambda f: spread(monthly_deciles(f), 10, 1, "portfolio", "EW"), ["month"]),
            ("univariate table", lambda f: univariate_panel(f, "signal", False, [pl.col("cap").mean()]), ()),
            ("FM", lambda frame: fama_macbeth_table(frame, [["signal"]], labels), ()),
        ]:
            with self.subTest(function=name):
                self.check_result(function(p.lazy()), function(p), True, keys)

        averages = period_correlations(p, labels, "month").select(pl.exclude("month").mean())
        self.check_result(correlation_matrix(averages.lazy(), labels),
                          correlation_matrix(averages.row(0, named=True), labels), True)
        monthly = sorts(p)
        for independent in (False, True):
            opts = dict(independent=independent)
            self.check_result(bivariate_panel(monthly.lazy(), "EW", **opts),
                              bivariate_panel(monthly, "EW", **opts), True)
            pair = bivariate_panel(monthly.lazy(), "EW", spread_only=True, **opts)
            expected_pair = bivariate_panel(monthly, "EW", spread_only=True, **opts)
            for result, expected in zip(pair, expected_pair, strict=True):
                self.check_result(result, expected, True)

    def test_precision_is_a_display_choice(self):
        panel = self.panel.slice(1)
        summary = mean_cross_sections(panel, ["signal"])
        self.assertAlmostEqual(summary["n"].item(), panel.height / 24)
        corr = persistence(panel, ["signal"], [1, 30])
        self.assertEqual(corr.schema["signal"], pl.Float64)
        self.assertIsNone(corr["signal"][1])
        self.assertNotEqual(corr["signal"][0], round(corr["signal"][0], 3))
        self.assertEqual(persistence(panel, ["signal"], []).schema, corr.schema)
        with patch("IPython.display.display") as display:
            summary.eap.show_table(decimals={"n": 0})
            self.assertIn(">50</td>", display.call_args.args[0].as_raw_html())
            corr.eap.show_table(decimals=3)
            html = display.call_args.args[0].as_raw_html()
            self.assertIn(f">{corr['signal'][0]:.3f}</td>", html)
            self.assertIn("></td>", html)

    def test_format_fit_scales_only_the_estimate(self):
        returns = pl.DataFrame({"excess": [0.01, 0.03, 0.06] * 8})
        fit = hac("excess ~ 1", returns)
        t_stat = fit.tvalues["Intercept"]
        self.assertEqual(format_fit(fit, "Intercept", scale=100), f"3.33<br>({t_stat:.2f})")
        self.assertEqual(format_fit(fit, "Intercept", digits=4), f"0.0333<br>({t_stat:.2f})")

    def test_decile_estimates(self):
        members = assign_portfolio(self.panel, "signal", 10, "month")
        monthly = portfolio_months(members, ["portfolio"], [pl.col("cap").mean()])
        estimates = decile_estimates(monthly)
        self.check_result(decile_estimates(monthly.lazy()), estimates, True)
        top = monthly.filter(portfolio=10)
        self.assertAlmostEqual(estimates.filter(portfolio="10")["cap"].item(), top["cap"].mean())
        diff = estimates.filter(portfolio="spread").row(0, named=True)
        self.assertIsNone(diff["cap"])
        for weight in ["EW", "VW"]:
            series = spread(monthly, 10, 1, "portfolio", weight).sort("month")
            fit = hac(f"{weight} ~ market", series)
            self.assertAlmostEqual(diff[f"{weight.lower()}_mean"], series[weight].mean())
            self.assertAlmostEqual(diff[f"{weight.lower()}_alpha"], fit.params["Intercept"])
            self.assertAlmostEqual(diff[f"{weight.lower()}_alpha_t"], fit.tvalues["Intercept"])
        expected = univariate_panel(self.panel, "signal", False, [pl.col("cap").mean()])
        self.check_result(format_deciles(estimates.lazy()), expected, True)

    def test_quintile_estimates(self):
        for dependent in [True, False]:
            monthly = bivariate_months(self.panel, "cap", "signal", nyse=False, dependent=dependent)
            estimates = quintile_estimates(monthly, "EW", dependent=dependent)
            self.check_result(quintile_estimates(monthly.lazy(), "EW", dependent=dependent),
                              estimates, True)
            avg = monthly.group_by("month", "target").agg(
                pl.col("EW").mean(), pl.col("market").first(),
            )
            diff = spread(avg, 5, 1, "target", "EW")
            result = estimates.filter(control="average", target="spread").row(0, named=True)
            self.assertAlmostEqual(result["mean"], diff["EW"].mean())
            self.assertEqual(estimates.filter(control="spread").height, 0 if dependent else 6)
            expected = bivariate_panel(monthly, "EW", independent=not dependent)
            self.check_result(format_quintiles(estimates.lazy()), expected, True)

    def test_fama_macbeth_uses_supplied_regressors_and_model_samples(self):
        panel = self.panel.with_columns(
            cap=pl.when(pl.col("permno") > 0).then(pl.col("cap")),
        )
        specs = [["signal"], ["signal", "cap"]]
        estimates = fama_macbeth(panel, specs)
        self.check_result(fama_macbeth(panel.lazy(), iter(specs)), estimates, True)
        self.assertEqual(estimates["n"].to_list(), [50, 50, 49, 49, 49])
        slopes = panel.group_by("month").agg(
            (pl.cov("excess", "signal") / pl.col("signal").var()).alias("slope")
        )
        slope = estimates.filter(model=1, term="signal")["estimate"].item()
        self.assertAlmostEqual(slope, slopes["slope"].mean())
        labels = {"signal": "Signal", "cap": "Size"}
        clipped = panel.with_columns(pl.col(list(labels)).eap.winsorize(prob=0.005).over("month"))
        fits = fama_macbeth(clipped.lazy(), specs)
        expected = fama_macbeth_table(panel, specs, labels, digits=3)
        self.check_result(format_fama_macbeth(fits, labels, digits=3), expected, True)

    def test_factor_path(self):
        dates = pl.date_range(date(1926, 6, 1), date(2013, 1, 1), "1mo", eager=True)
        factors = pl.DataFrame({"date": dates, "hml": 0.01}).reverse()
        with patch("eap_pl._plots.load_ff3", return_value=factors.lazy()):
            path = factor_path("hml")
        self.assertEqual(path["date"].to_list(), dates[1:-1].to_list())
        self.assertAlmostEqual(path["compounded"][1], 1.01**2 - 1)
        self.assertAlmostEqual(path["cumulative_log"][1], 2 * np.log1p(0.01))

    def test_plot_and_parquet_accept_both_types(self):
        data = self.panel.select("permno", "month", date="month", compounded="cap", cumulative_log="signal")
        with TemporaryDirectory() as directory, patch.dict("os.environ", DATA_DIR=directory):
            for frame in (data, data.lazy()):
                write_eap_table(frame, "signals")
                saved = pl.read_parquet(Path(directory) / "eap" / "signals.parquet")
                assert_frame_equal(saved, data.sort("permno", "month"))
                plot = plot_cumulative_returns(frame)
                self.assertIsNotNone(plot)
