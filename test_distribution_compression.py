"""Tests of distribution_compressor.py (Python) and distribution_compression_numba.py (numba).

Both implementations of Algorithm 1 of docs/compression/main.tex compress a sorted sample into a piecewise linear CDF.
The numba version has to give the same points as the Python version.
"""

from datetime import datetime
from unittest import TestCase

import numpy as np
import plotly.graph_objects as go

from coordinates import Coordinates
from distribution_compression_numba import compress_cdf as compress_cdf_numba, compress_sample as compress_numba
from distribution_compressor import _reference_expected_value, compress_cdf as compress_cdf_python, compress_sample as compress_python

COLORS = {"Python": "#9467bd", "Numba": "#e377c2"}


def _generate_sample(n_points: int, poisson_lambda: float, severity_ded: float, severity_limit: float) -> np.ndarray:
    """Sorted sample of the aggregate loss: Poisson frequency x LogNormal(3, 1) severity, with deductible and limit."""
    np.random.seed(seed=42)
    frequencies = np.random.poisson(lam=poisson_lambda, size=n_points)
    total_claims = int(np.sum(frequencies))
    severities = np.minimum(np.maximum(np.random.lognormal(mean=3, sigma=1, size=total_claims) - severity_ded, 0.0), severity_limit)
    sim_indices = np.repeat(np.arange(n_points), frequencies)
    return np.sort(np.bincount(sim_indices, weights=severities, minlength=n_points))


def _mean(result: Coordinates) -> float:
    """Mean of a piecewise linear distribution (np.sum: np.dot crashes the interpreter on large outputs in some BLAS builds)."""
    return float(np.sum(np.diff(result.y) * (result.x[:-1] + result.x[1:]) / 2))


def _wasserstein_area_exact(sample: np.ndarray, compressed_x: np.ndarray, compressed_y: np.ndarray) -> float:
    """Exact W1 = integral |F_empirical(x) - G(x)| dx, where G may contain vertical jumps (repeated x values).

    np.interp is ambiguous at a repeated x value: it takes the upper value also for the segment on the left of a jump,
    and overestimates the area for outputs with many jumps. Here, on every open interval between two consecutive
    breakpoints, F is constant and G is linear between the right limit at the left end and the left limit at the right end.
    """
    compressed_x = np.asarray(compressed_x, dtype=np.float64)
    compressed_y = np.asarray(compressed_y, dtype=np.float64)
    ux, first, counts = np.unique(compressed_x, return_index=True, return_counts=True)
    y_left = compressed_y[first]
    y_right = compressed_y[first + counts - 1]

    all_x = np.unique(np.concatenate([[min(sample[0], ux[0])], sample, ux, [max(sample[-1], ux[-1])]]))
    a, b = all_x[:-1], all_x[1:]
    emp = np.searchsorted(sample, (a + b) / 2, side="right").astype(np.float64) / sample.size

    j = np.clip(np.searchsorted(ux, a, side="right") - 1, 0, ux.size - 1)
    inside = j < ux.size - 1
    j_next = np.minimum(j + 1, ux.size - 1)
    span = np.where(inside, ux[j_next] - ux[j], 1.0)
    slope = np.where(inside, (y_left[j_next] - y_right[j]) / span, 0.0)
    g_a = y_right[j] + slope * (a - ux[j])
    g_b = y_right[j] + slope * (b - ux[j])
    g_a = np.where(a < ux[0], 0.0, np.where(a >= ux[-1], 1.0, g_a))
    g_b = np.where(a < ux[0], 0.0, np.where(a >= ux[-1], 1.0, g_b))

    d_left, d_right = emp - g_a, emp - g_b
    abs_sum = np.abs(d_left) + np.abs(d_right)
    area = np.where(
        d_left * d_right >= 0,
        np.abs(d_left + d_right) * 0.5 * (b - a),
        (d_left**2 + d_right**2) / np.where(abs_sum > 0, abs_sum, 1.0) * 0.5 * (b - a),
    )
    return float(np.sum(area))


def _assert_valid_cdf(test: TestCase, result: Coordinates):
    test.assertIsInstance(result, Coordinates)
    test.assertEqual(result.x.size, result.y.size)
    test.assertAlmostEqual(float(result.y[-1]), 1.0, places=6)
    test.assertTrue(np.all(np.diff(result.y) >= -1e-10), "CDF must be non-decreasing")
    test.assertTrue(np.all(np.diff(result.x) >= -1e-10), "x must be non-decreasing")


def _assert_same_points(test: TestCase, expected: Coordinates, result: Coordinates):
    test.assertEqual(result.x.size, expected.x.size)
    np.testing.assert_allclose(result.x, expected.x, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.y, expected.y, rtol=0, atol=1e-9)


class TestCompressors(TestCase):
    """Benchmark of both implementations on 1 000 000 points: Poisson(3) x LogNormal(3, 1) with deductible and limit."""

    N_POINTS = 1_000_000
    POISSON_LAMBDA = 3.0
    SEVERITY_LIMIT = 60.0
    SEVERITY_DED = 10.0

    # Approximate number of points of the empirical CDF in the plot (the sample itself is much larger)
    PLOT_POINTS = 5_000

    # Target total Wasserstein distance of the compressed distribution, relative to E[X]
    TARGET_WASSERSTEIN = 4e-4

    # Table 2 of the paper (linear column): (relative precision eps, number of points N, total Wasserstein distance W)
    TABLE2 = (
        (1e-1, 13, 2.33e-1),
        (1e-2, 31, 3.68e-2),
        (1e-3, 79, 4.43e-3),
        (1e-4, 205, 8.89e-4),
        (1e-5, 548, 3.92e-4),
        (1e-6, 1784, 1.56e-4),
        (1e-7, 5734, 5.85e-5),
    )

    @classmethod
    def accuracy_from_target_wasserstein(cls, target_wasserstein: float) -> float:
        """Convert a target total Wasserstein distance (relative to E[X]) to the per-section tolerance eps.

        The tolerance is checked per section, so the total Wasserstein distance W is only known after the compression.
        It is estimated empirically from Table 2 of the paper:
          - W is proportional to the number of points N and to the tolerance: W = c * N * eps. The coefficient c is the
            geometric mean of W / (N * eps) over the rows with eps <= 1e-3 (c = 0.069);
          - N is proportional to 1 / sqrt(eps): N = a / sqrt(eps). The coefficient a is the geometric mean of
            N * sqrt(eps) over the rows with eps <= 1e-5, where the asymptotic behaviour is reached (a = 1.78).
        Hence W = c * a * sqrt(eps), and eps = (W / (c * a)) ** 2.

        This is an estimate, not a guarantee. It reproduces Table 2 for the log-normal distribution of the paper.
        """
        c = np.exp(np.mean([np.log(w / (n * eps)) for eps, n, w in cls.TABLE2 if eps <= 1e-3]))
        a = np.exp(np.mean([np.log(n * np.sqrt(eps)) for eps, n, _ in cls.TABLE2 if eps <= 1e-5]))
        return float((target_wasserstein / (c * a)) ** 2)

    @classmethod
    def setUpClass(cls):
        cls.sample = _generate_sample(cls.N_POINTS, cls.POISSON_LAMBDA, cls.SEVERITY_DED, cls.SEVERITY_LIMIT)
        cls.original_mean = float(np.mean(cls.sample))
        cls.x_accuracy = cls.accuracy_from_target_wasserstein(cls.TARGET_WASSERSTEIN)
        cls.results = {}
        cls.curves = {}

    @classmethod
    def tearDownClass(cls):
        if not cls.results:
            return
        header = (
            f"{'Algorithm':<10} {'Points':>8} {'Ratio':>8} {'Time (s)':>10} {'W area':>13} {'W / E[X]':>12}"
            f" {'Mean (E[X])':>13} {'Mean rel err':>13}"
        )
        separator = "-" * len(header)
        print(f"\n\n{separator}")
        print(
            f"  Compressor benchmark — {cls.N_POINTS:,} sample points"
            f", Poisson({cls.POISSON_LAMBDA}) x LogNormal(3,1) limited to {cls.SEVERITY_LIMIT:.0f}"
        )
        print(f"  Original mean (E[X]) = {cls.original_mean:.6f}, eps = {cls.x_accuracy:.3e}")
        print(separator)
        print(header)
        print(separator)
        for name, r in cls.results.items():
            print(
                f"{name:<10} {r['n_points']:>8} {r['ratio']:>7.3f}% {r['elapsed']:>10.3f} {r['wasserstein']:>13.6f}"
                f" {r['wasserstein'] / cls.original_mean:>12.3e} {r['mean']:>13.6f} {r['mean_rel_error']:>13.3e}"
            )
        print(separator)

        cls._plot_cdf_comparison()

    @staticmethod
    def empirical_steps(sample: np.ndarray, plot_points: int) -> tuple:
        """Vertices (x, y) of the empirical CDF as a piecewise constant function (steps), thinned to about plot_points steps.

        Without thinning this is the staircase (x0, 0), (x0, y0), (x1, y0), (x1, y1), ..., (x_last, 1) with y_i = (i + 1) / n,
        where equal sample values (atoms) collapse to one vertical segment.

        With thinning, one step replaces many sample values. Its riser is at a kept sample value and its tread is the value
        of the empirical CDF in the middle between that riser and the next one, (F(x_i) + F(x_j-)) / 2. The empirical CDF
        and a compressed CDF that follows it then cross the treads (above after the middle of a tread, below before it),
        instead of running above all of them. Atoms with a mass of at least 1 / plot_points are always kept as risers.
        """
        unique_x, counts = np.unique(sample, return_counts=True)
        cumulative = np.cumsum(counts) / sample.size  # F(x_i)
        before = np.concatenate(([0.0], cumulative[:-1]))  # F(x_i-)

        keep = np.zeros(unique_x.size, dtype=bool)
        keep[np.linspace(0, unique_x.size - 1, min(plot_points, unique_x.size)).astype(np.int64)] = True
        keep |= counts * plot_points >= sample.size
        x, upper, lower = unique_x[keep], cumulative[keep], before[keep]

        # tread after the riser i: between F(x_i) and F(x_{i+1}-); the last riser ends at 1
        tread = np.concatenate(((upper[:-1] + lower[1:]) / 2, [1.0]))
        plot_x = np.repeat(x, 2)
        plot_y = np.empty(plot_x.size)
        plot_y[0::2] = np.concatenate(([0.0], tread[:-1]))  # bottom of the riser: the previous tread
        plot_y[1::2] = tread  # top of the riser: the next tread
        return plot_x, plot_y

    @classmethod
    def _plot_cdf_comparison(cls):
        plot_x, plot_y = cls.empirical_steps(cls.sample, cls.PLOT_POINTS)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=plot_x, y=plot_y, mode="lines", name="Empirical CDF", line=dict(color="black", width=1)))
        for name, coords in cls.curves.items():
            fig.add_trace(
                go.Scatter(
                    x=coords.x,
                    y=coords.y,
                    mode="lines+markers",
                    name=f"{name} ({coords.x.size} pts)",
                    line=dict(color=COLORS[name], width=2),
                    marker=dict(size=4),
                )
            )
        fig.update_layout(
            title=(
                f"CDF Comparison — {cls.N_POINTS:,} sample points"
                f", Poisson({cls.POISSON_LAMBDA}) x LogNormal(3,1) limited to {cls.SEVERITY_LIMIT:.0f}"
            ),
            xaxis_title="x",
            yaxis_title="CDF",
            legend=dict(x=0.7, y=0.3),
        )
        fig.show()

    def _run(self, name: str, compress) -> Coordinates:
        # warm-up (jit compilation): a spread of the sample, since its first values are all equal (atom at 0)
        compress(self.sample[:: self.N_POINTS // 1_000], x_accuracy=self.x_accuracy)

        start = datetime.now()
        result = compress(self.sample, x_accuracy=self.x_accuracy)
        elapsed = (datetime.now() - start).total_seconds()

        _assert_valid_cdf(self, result)
        wasserstein = _wasserstein_area_exact(self.sample, result.x, result.y)
        mean = _mean(result)
        self.results[name] = dict(
            n_points=result.x.size,
            ratio=result.x.size / self.N_POINTS * 100,
            elapsed=elapsed,
            wasserstein=wasserstein,
            mean=mean,
            mean_rel_error=abs(mean - self.original_mean) / self.original_mean,
        )
        self.curves[name] = result
        print(
            f"{name}: eps={self.x_accuracy:.3e}, target W={self.TARGET_WASSERSTEIN * self.original_mean:.6f}, W={wasserstein:.6f}, N={result.x.size}"
        )
        return result

    def _check_accuracy(self, name: str):
        r = self.results[name]
        self.assertLess(r["n_points"], self.N_POINTS)
        # the expected value is preserved
        self.assertLess(r["mean_rel_error"], 1e-9)
        # the conversion of the target is an estimate, check that the target is met for this distribution
        self.assertLessEqual(r["wasserstein"], self.TARGET_WASSERSTEIN * self.original_mean)

    def test_python(self):
        self._run("Python", compress_python)
        self._check_accuracy("Python")

    def test_numba(self):
        result = self._run("Numba", compress_numba)
        self._check_accuracy("Numba")

        # the numba version gives the same points as the Python version
        _assert_same_points(self, compress_python(self.sample, x_accuracy=self.x_accuracy), result)


class TestEpsilonSweep(TestCase):
    """Number of points N and Wasserstein distance W of both implementations for the target eps = 1e-1 ... 1e-6.

    The distribution is the one of TestCompressors. The target eps is a total Wasserstein distance relative to E[X]; it is
    converted to the per-section tolerance with TestCompressors.accuracy_from_target_wasserstein (empirical conversion
    based on Table 2 of the paper). W is the exact Wasserstein distance between the empirical and the compressed CDF,
    shown relative to E[X].
    """

    N_POINTS = TestCompressors.N_POINTS
    EPSILONS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)

    @classmethod
    def setUpClass(cls):
        c = TestCompressors
        cls.sample = _generate_sample(cls.N_POINTS, c.POISSON_LAMBDA, c.SEVERITY_DED, c.SEVERITY_LIMIT)
        cls.original_mean = float(np.mean(cls.sample))

    def _compress(self, compress, epsilon: float) -> tuple:
        """Returns (result, W / E[X], seconds)."""
        x_accuracy = TestCompressors.accuracy_from_target_wasserstein(epsilon)
        start = datetime.now()
        result = compress(self.sample, x_accuracy=x_accuracy)
        elapsed = (datetime.now() - start).total_seconds()
        return result, _wasserstein_area_exact(self.sample, result.x, result.y) / self.original_mean, elapsed

    def test_epsilon_sweep(self):
        compress_numba(self.sample[:: self.N_POINTS // 1_000], x_accuracy=1e-5)  # warm-up (jit compilation)

        rows = []
        for eps in self.EPSILONS:
            python, w_python, t_python = self._compress(compress_python, eps)
            numba, w_numba, t_numba = self._compress(compress_numba, eps)
            _assert_same_points(self, python, numba)
            _assert_valid_cdf(self, python)
            self.assertAlmostEqual(_mean(python) / self.original_mean, 1.0, places=9)
            rows.append((eps, python.x.size, w_python, t_python, t_numba))

        header = f"{'eps':>8} | {'N':>8} {'W/E[X]':>11} | {'t Python (s)':>13} {'t Numba (s)':>12}"
        separator = "-" * len(header)
        print(f"\n\n{separator}")
        print(f"  Epsilon sweep — {self.N_POINTS:,} sample points, E[X] = {self.original_mean:.6f}")
        print(separator)
        print(header)
        print(separator)
        for eps, n, w, t_python, t_numba in rows:
            print(f"{eps:>8.0e} | {n:>8} {w:>11.3e} | {t_python:>13.2f} {t_numba:>12.3f}")
        print(separator)

        # more points for a smaller target, and W decreases
        n_points = [r[1] for r in rows]
        self.assertEqual(n_points, sorted(n_points))
        self.assertLess(max(n_points), self.N_POINTS)
        wasserstein = [r[2] for r in rows]
        self.assertEqual(wasserstein, sorted(wasserstein, reverse=True))


class TestOtherDistributions(TestCase):
    """Produces the table "Number of support points ... for further test distributions" of the paper.

    Each distribution is sampled with a fixed seed, compressed at the relative tolerance EPSILON_MAX, and evaluated with
    the exact Wasserstein distance W1 = integral |F_n - G| dx. The distance is reported relative to the reference value
    E_ref[X] (Eq. 4 of the paper) which is multiplied by EPSILON_MAX inside the algorithm. The results are printed as a
    table.
    """

    N_POINTS = 1_000_000
    EPSILON_MAX = 1e-5
    SEED = 42

    # name, sampler(rng, n)
    DISTRIBUTIONS = (
        ("Log-normal (0, 1)", lambda rng, n: rng.lognormal(mean=0.0, sigma=1.0, size=n)),
        ("Pareto (2.5, 1)", lambda rng, n: 1.0 + rng.pareto(2.5, size=n)),
        ("Normal (0, 1)", lambda rng, n: rng.normal(0.0, 1.0, size=n)),
        (
            "Mixture 1/2 N(-3, 1) + 1/2 N(4, 1.5^2)",
            lambda rng, n: np.where(rng.random(n) < 0.5, rng.normal(-3.0, 1.0, size=n), rng.normal(4.0, 1.5, size=n)),
        ),
    )

    @classmethod
    def _evaluate(cls, sampler) -> dict:
        rng = np.random.default_rng(cls.SEED)
        sample = np.sort(sampler(rng, cls.N_POINTS))

        result = compress_python(sample, x_accuracy=cls.EPSILON_MAX)

        # reference value used by the algorithm to convert the relative to the absolute tolerance
        keep = np.concatenate([np.diff(sample) > 0, [True]])
        ys = (np.arange(1, sample.size + 1, dtype=np.float64) / sample.size)[keep]
        e_ref = _reference_expected_value(sample[keep], ys)

        n_points = int(result.x.size)
        wasserstein = _wasserstein_area_exact(sample, result.x, result.y)
        return dict(
            result=result,
            sample=sample,
            n_points=n_points,
            e_ref=e_ref,
            relative_wasserstein=wasserstein / e_ref,
            bound=n_points / 2 * cls.EPSILON_MAX,
            mean_error=abs(_mean(result) - float(np.mean(sample))) / e_ref,
        )

    def test_table_other_distributions(self):
        rows = []
        for name, sampler in self.DISTRIBUTIONS:
            with self.subTest(distribution=name):
                r = self._evaluate(sampler)
                result = r["result"]

                _assert_valid_cdf(self, result)
                self.assertGreater(r["e_ref"], 0.0)
                # the expected value is preserved to machine precision (relative to E_ref, as the mean of a normal sample is close to 0)
                self.assertLess(r["mean_error"], 1e-12)
                # a posteriori bound of the paper: W <= N / 2 * eps_max * E_ref
                self.assertLessEqual(r["relative_wasserstein"], r["bound"])
                self.assertLess(r["n_points"], self.N_POINTS // 100)
                # the numba version gives the same points
                _assert_same_points(self, result, compress_numba(r["sample"], x_accuracy=self.EPSILON_MAX))

                rows.append((name, r["n_points"], r["relative_wasserstein"], r["bound"], r["mean_error"]))

        name_width = max([len("Distribution")] + [len(row[0]) for row in rows])
        header = f"{'Distribution':<{name_width}} | {'N':>6} {'W/E_ref':>11} {'Bound':>11} | {'Mean err/E_ref':>14}"
        separator = "-" * len(header)
        print(f"\n\n{separator}")
        print(f"  Other distributions — n = {self.N_POINTS:,}, eps_max = {self.EPSILON_MAX:g}, seed = {self.SEED}")
        print(separator)
        print(header)
        print(separator)
        for name, n_points, relative_wasserstein, bound, mean_error in rows:
            print(f"{name:<{name_width}} | {n_points:>6} {relative_wasserstein:>11.3e} {bound:>11.3e} | {mean_error:>14.1e}")
        print(separator)


class TestReferenceValue(TestCase):
    """E_ref (Eq. 4 of the paper) is positive, unless the distribution is concentrated in a single point.

    E_ref = E|X| is zero only if all values are 0. This trivial case is detected before the compression starts, and the
    clean distribution with the two points (0, 0) and (0, 1) is returned.
    """

    def test_sample_of_zeros_gives_two_points(self):
        for n in (1, 2, 1000):
            for compress in (compress_python, compress_numba):
                with self.subTest(n=n, compress=compress.__module__):
                    result = compress(np.zeros(n), x_accuracy=1e-5)
                    np.testing.assert_array_equal(result.x, [0.0, 0.0])
                    np.testing.assert_array_equal(result.y, [0.0, 1.0])

    def test_cdf_of_zeros_gives_two_points(self):
        cdf = Coordinates(x=np.array([0.0, 0.0, 0.0]), y=np.array([0.2, 0.7, 1.0]))
        for compress in (compress_cdf_python, compress_cdf_numba):
            result = compress(cdf)
            np.testing.assert_array_equal(result.x, [0.0, 0.0])
            np.testing.assert_array_equal(result.y, [0.0, 1.0])

    def test_constant_sample_at_another_value_is_not_changed(self):
        """Only the case E_ref = 0 is handled: a distribution at another single value has nothing to compress."""
        for value in (5.0, -3.0):
            for compress in (compress_python, compress_numba):
                with self.subTest(value=value, compress=compress.__module__):
                    result = compress(np.full(1000, value), x_accuracy=1e-5)
                    np.testing.assert_array_equal(result.x, [value])
                    np.testing.assert_array_equal(result.y, [1.0])

    def test_zero_reference_value_without_probability_mass_returns_the_input(self):
        """A CDF without any mass before its last point has E_ref = 0 but is not concentrated at 0: nothing to compress."""
        cdf = Coordinates(x=np.array([-3.0, -2.0, -1.0, -0.5]), y=np.array([0.0, 0.0, 0.0, 1.0]))
        self.assertEqual(_reference_expected_value(cdf.x, cdf.y), 0.0)
        for compress in (compress_cdf_python, compress_cdf_numba):
            result = compress(cdf)
            np.testing.assert_array_equal(result.x, cdf.x)
            np.testing.assert_array_equal(result.y, cdf.y)

    def test_reference_value_is_positive_for_samples_with_three_or_more_values(self):
        rng = np.random.default_rng(0)
        checked = 0
        for _ in range(2000):
            n = int(rng.integers(3, 60))
            sample = np.sort(rng.choice(np.round(rng.normal(0.0, 3.0, size=int(rng.integers(3, 8))), 1), size=n))
            distinct, counts = np.unique(sample, return_counts=True)
            if distinct.size < 3:
                continue
            checked += 1
            self.assertGreater(_reference_expected_value(distinct, np.cumsum(counts) / n), 0.0)
        self.assertGreater(checked, 1000)


class TestLargeSampleNumba(TestCase):
    """The numba implementation on a sample of 10 million points (the size of the timing table of the paper)."""

    N_POINTS = 10_000_000
    EPSILON_MAX = 1e-5
    MAX_SECONDS = 5.0

    @classmethod
    def setUpClass(cls):
        cls.sample = np.sort(np.random.default_rng(42).lognormal(mean=0.0, sigma=1.0, size=cls.N_POINTS))
        cls.original_mean = float(np.mean(cls.sample))
        ys = np.arange(1, cls.N_POINTS + 1, dtype=np.float64) / cls.N_POINTS
        cls.e_ref = _reference_expected_value(cls.sample, ys)

    def test_numba(self):
        # warm-up (jit compilation) with a spread of the sample
        compress_numba(self.sample[:: self.N_POINTS // 1_000], x_accuracy=self.EPSILON_MAX)

        start = datetime.now()
        result = compress_numba(self.sample, x_accuracy=self.EPSILON_MAX)
        elapsed = (datetime.now() - start).total_seconds()

        _assert_valid_cdf(self, result)
        self.assertLess(result.x.size, self.N_POINTS // 1_000)

        # the expected value is preserved
        self.assertLess(abs(_mean(result) - self.original_mean) / self.original_mean, 1e-9)

        # a posteriori bound of the paper: W <= N / 2 * eps_max * E_ref
        wasserstein = _wasserstein_area_exact(self.sample, result.x, result.y)
        self.assertLessEqual(wasserstein, result.x.size / 2 * self.EPSILON_MAX * self.e_ref)

        print(f"\nNumba: n = {self.N_POINTS:,}, time {elapsed:.3f} s, N = {result.x.size}, W / E_ref = {wasserstein / self.e_ref:.3e}")
        self.assertLess(elapsed, self.MAX_SECONDS)
