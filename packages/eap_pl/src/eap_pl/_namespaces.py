"""Expression helpers available through the book's Polars namespace."""

from decimal import Decimal
from math import floor

import numpy as np
import polars as pl
from era_pl.namespaces import EraExpr


_NUMPY_METHODS = (
    "inverted_cdf", "averaged_inverted_cdf", "closest_observation",
    "interpolated_inverted_cdf", "hazen", "weibull", "linear",
    "median_unbiased", "normal_unbiased", "lower", "higher", "midpoint", "nearest",
)


def _type2_cutoff(values, prob, method):
    n = len(values)
    if method == "stata":
        percent = float(Decimal(str(prob)).scaleb(2))
        position = n * percent / 100
        whole = floor(position)
        average = position == whole
    else:
        position = n * prob
        whole = floor(position * (1 + 4 * np.finfo(float).eps))
        average = position <= whole

    if average and 0 < whole < n:
        ordered = np.partition(values, [whole - 1, whole])
        return (float(ordered[whole - 1]) + float(ordered[whole])) / 2
    index = min(max(whole if average else whole + 1, 1), n) - 1
    return float(np.partition(values, index)[index])


@pl.api.register_expr_namespace("eap")
class EAPExprNamespace(EraExpr):
    """Portfolio, tail-treatment, and ratio helpers on ``Expr.eap``."""

    def quantile(self, prob: float, *, method: str = "linear") -> pl.Expr:
        """Estimate a sample quantile within the current group.

        Args:
            prob: Probability on the scale from 0 to 1.
            method: `"linear"` uses Polars's linear quantile (R type 7).
                `"stata"` and `"r"` follow StatsPAI 1.47.0's implementations
                of Stata's `_pctile` and R's `quantile(type = 2)`. They can
                differ at some percentiles because of floating-point rounding.
                The other NumPy method names are
                `"inverted_cdf"`, `"averaged_inverted_cdf"`,
                `"closest_observation"`, `"interpolated_inverted_cdf"`,
                `"hazen"`, `"weibull"`, `"median_unbiased"`, and
                `"normal_unbiased"` (R types 1–6 and 8–9 in that order,
                using NumPy's arithmetic). Four variants of `"linear"` are
                also available: `"lower"`, `"higher"`, `"midpoint"`, and
                `"nearest"`. [NumPy percentile methods](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html).

        Returns:
            (polars.Expr): Quantile expression suitable for grouped
                aggregations or window expressions.

        Notes:
            The NumPy, R, and Stata calculations omit nulls and NaNs.
            Linear interpolation follows Polars's missing-value handling.
            Filter infinite values before calling if they should be
            excluded from the reference sample.
            With `"stata"`, the probability's decimal representation is
            converted to the percentage scale used by `_pctile`.
            [StatsPAI 1.47.0](https://pypi.org/project/StatsPAI/1.47.0/).
        """
        prob = float(prob)
        if not 0 <= prob <= 1:
            raise ValueError("prob must be between 0 and 1.")
        if method == "linear":
            return self._expr.quantile(prob, interpolation="linear")
        rule = method.lower()
        if rule not in ("stata", "r") and method not in _NUMPY_METHODS:
            raise ValueError(f"Unknown quantile method {method!r}.")

        def cutoff(series):
            values = series[0].drop_nulls().to_numpy()
            values = values[~np.isnan(values)]
            if not len(values):
                return None
            if rule in ("stata", "r"):
                result = _type2_cutoff(values, prob, rule)
            else:
                result = float(np.quantile(values, prob, method=method))
            return None if np.isnan(result) else result

        return pl.map_groups(
            [self._expr], cutoff, return_dtype=pl.Float64, returns_scalar=True,
        )

    def _cutoffs(self, prob, p_low, p_high, method):
        low = p_low if p_low is not None else prob
        high = p_high if p_high is not None or prob is None else 1 - prob
        if low is None and high is None:
            raise ValueError("Provide at least one cutoff probability.")
        return (
            self.quantile(low, method=method) if low is not None else None,
            self.quantile(high, method=method) if high is not None else None,
        )

    def winsorize(
        self, prob: float | None = 0.01, p_low: float | None = None,
        p_high: float | None = None, *, quantile_method: str = "linear",
    ) -> pl.Expr:
        """Clip values to percentile cutoffs.

        Args:
            prob: Tail probability. The cutoffs are `prob` and `1 - prob`.
                Use `None` with an explicit probability for one-sided clipping.
            p_low: Override the lower cutoff probability.
            p_high: Override the upper cutoff probability.
            quantile_method: `"linear"` (the default) uses Polars's linear
                interpolation. `"type2"` uses the `era_pl` calculation.
                See [`EAPExprNamespace.quantile()`](EAPExprNamespace.quantile.html)
                for the additional StatsPAI and NumPy method names, including
                the separate `"r"` and `"stata"` rules.

        Returns:
            (polars.Expr): Values clipped to the requested cutoffs.
        """
        if quantile_method in ("type2", "linear"):
            return super().winsorize(prob, p_low, p_high, quantile_method=quantile_method)
        lower, upper = self._cutoffs(prob, p_low, p_high, quantile_method)
        return self._expr.clip(lower_bound=lower, upper_bound=upper).name.keep()

    def truncate(
        self, prob: float | None = 0.01, p_low: float | None = None,
        p_high: float | None = None, *, quantile_method: str = "type2",
    ) -> pl.Expr:
        """Set values outside percentile cutoffs to null.

        The probabilities and method names match
        [`EAPExprNamespace.winsorize()`](EAPExprNamespace.winsorize.html).
        Truncation defaults to `"type2"`.
        """
        if quantile_method in ("type2", "linear"):
            return super().truncate(prob, p_low, p_high, quantile_method=quantile_method)
        lower, upper = self._cutoffs(prob, p_low, p_high, quantile_method)
        keep = pl.lit(True)
        if lower is not None:
            keep = keep & (self._expr >= lower)
        if upper is not None:
            keep = keep & (self._expr <= upper)
        return pl.when(keep).then(self._expr).otherwise(None).name.keep()
