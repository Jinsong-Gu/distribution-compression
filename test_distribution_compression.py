"""Tests of distribution_compressor.py (Python) and distribution_compression_numba.py (numba).

Both implementations of Algorithm 1 of docs/compression/main.tex compress a sorted sample into a piecewise linear CDF.
The numba version has to give the same points as the Python version.
"""

from datetime import datetime
from unittest import TestCase

import numpy as np
import plotly.graph_objects as go

from coordinates import Coordinates
from distribution_compression_numba import (
    _reference_expected_value_jit,
    compress_cdf as compress_cdf_numba,
    compress_sample as compress_numba,
)
from distribution_compressor import (
    DEFAULT_RELATIVE_TOLERANCE,
    TARGET_POINTS_COEFFICIENT,
    _reference_expected_value,
    compress_cdf as compress_cdf_python,
    compress_sample as compress_python,
    relative_tolerance,
)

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

    # Reference runs on a log-normal sample of an earlier version of the algorithm: (relative precision eps, number of points N, total Wasserstein distance W)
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
        It is estimated empirically from the reference runs (TABLE2):
          - W is proportional to the number of points N and to the tolerance: W = c * N * eps. The coefficient c is the
            geometric mean of W / (N * eps) over the rows with eps <= 1e-3 (c = 0.069);
          - N is proportional to 1 / sqrt(eps): N = a / sqrt(eps). The coefficient a is the geometric mean of
            N * sqrt(eps) over the rows with eps <= 1e-5, where the asymptotic behaviour is reached (a = 1.78).
        Hence W = c * a * sqrt(eps), and eps = (W / (c * a)) ** 2.

        This is a rough rule of thumb, not a guarantee and not part of the paper (Design choice 10 there: the relation between the overall error and the
        tolerance depends on the regime). It only chooses a tolerance for this benchmark; the tests check the achieved distance.
        """
        c = np.exp(np.mean([np.log(w / (n * eps)) for eps, n, w in cls.TABLE2 if eps <= 1e-3]))
        a = np.exp(np.mean([np.log(n * np.sqrt(eps)) for eps, n, _ in cls.TABLE2 if eps <= 1e-5]))
        return float((target_wasserstein / (c * a)) ** 2)

    @classmethod
    def setUpClass(cls):
        cls.sample = _generate_sample(cls.N_POINTS, cls.POISSON_LAMBDA, cls.SEVERITY_DED, cls.SEVERITY_LIMIT)
        cls.original_mean = float(np.mean(cls.sample))
        cls.accuracy = cls.accuracy_from_target_wasserstein(cls.TARGET_WASSERSTEIN)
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
        print(f"  Original mean (E[X]) = {cls.original_mean:.6f}, eps = {cls.accuracy:.3e}")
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
        compress(self.sample[:: self.N_POINTS // 1_000], accuracy=self.accuracy)

        start = datetime.now()
        result = compress(self.sample, accuracy=self.accuracy)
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
            f"{name}: eps={self.accuracy:.3e}, target W={self.TARGET_WASSERSTEIN * self.original_mean:.6f}, W={wasserstein:.6f}, N={result.x.size}"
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
        _assert_same_points(self, compress_python(self.sample, accuracy=self.accuracy), result)


class TestEpsilonSweep(TestCase):
    """Number of points N and Wasserstein distance W of both implementations for the target eps = 1e-1 ... 1e-6.

    The distribution is the one of TestCompressors. The target eps is a total Wasserstein distance relative to E[X]; it is
    converted to the per-section tolerance with TestCompressors.accuracy_from_target_wasserstein (empirical conversion
    rough rule of thumb based on reference runs). W is the exact Wasserstein distance between the empirical and the compressed CDF,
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
        accuracy = TestCompressors.accuracy_from_target_wasserstein(epsilon)
        start = datetime.now()
        result = compress(self.sample, accuracy=accuracy)
        elapsed = (datetime.now() - start).total_seconds()
        return result, _wasserstein_area_exact(self.sample, result.x, result.y) / self.original_mean, elapsed

    def test_epsilon_sweep(self):
        compress_numba(self.sample[:: self.N_POINTS // 1_000], accuracy=1e-5)  # warm-up (jit compilation)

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
    """Produces the table of the example "Further distributions" of the paper (Table 1).

    Each distribution is sampled with a fixed seed. The tolerance is prescribed by the target number of points N_target
    (accuracy >= 1, converted to eps_max = (c / N_target)^2, Design choice 10 of the paper). The sample is compressed and
    evaluated with the exact Wasserstein distance W1 = integral |F_n - G| dx, which is reported relative to the reference
    value E_ref[X] (Eq. 4 of the paper). The table shows the effective number of points N and W for each target, and the
    bound eps_max * N_target / 2 (relative to E_ref, the bound of Proposition 6 with N_target instead of N; it depends only
    on N_target). The results are printed as a table and as LaTeX rows.
    """

    N_POINTS = 1_000_000
    N_TARGETS = (1, 10, 100, 1000, 10000)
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
    def _evaluate(cls, sampler) -> list:
        """One dict per target: the result and its quality, for the sample of one distribution."""
        rng = np.random.default_rng(cls.SEED)
        sample = np.sort(sampler(rng, cls.N_POINTS))

        # reference value used by the algorithm to convert the relative to the absolute tolerance
        keep = np.concatenate([np.diff(sample) > 0, [True]])
        ys = (np.arange(1, sample.size + 1, dtype=np.float64) / sample.size)[keep]
        e_ref = _reference_expected_value(sample[keep], ys)

        rows = []
        for n_target in cls.N_TARGETS:
            result = compress_python(sample, accuracy=n_target)  # accuracy >= 1: target number of points
            wasserstein = _wasserstein_area_exact(sample, result.x, result.y)
            rows.append(
                dict(
                    n_target=n_target,
                    result=result,
                    sample=sample,
                    n_points=int(result.x.size),
                    e_ref=e_ref,
                    relative_wasserstein=wasserstein / e_ref,
                    mean_error=abs(_mean(result) - float(np.mean(sample))) / e_ref,
                )
            )
        return rows

    @staticmethod
    def _bound(n_target: float, n_points: float | None = None) -> float:
        """Bound of Proposition 6 relative to E_ref: N / 2 * eps_max, with N = N_target unless the effective N is given."""
        return (n_points if n_points is not None else n_target) / 2 * relative_tolerance(n_target)

    def test_table_other_distributions(self):
        tables = {}
        for name, sampler in self.DISTRIBUTIONS:
            with self.subTest(distribution=name):
                rows = tables[name] = self._evaluate(sampler)
                for r in rows:
                    _assert_valid_cdf(self, r["result"])
                    self.assertGreater(r["e_ref"], 0.0)
                    # the expected value is preserved to machine precision (relative to E_ref, as the mean of a normal sample is close to 0)
                    self.assertLess(r["mean_error"], 1e-12)
                    # a posteriori bound of the paper: W <= N / 2 * eps_max * E_ref, with the effective N
                    self.assertLessEqual(r["relative_wasserstein"], self._bound(r["n_target"], r["n_points"]))
                    # the numba version gives the same points
                    _assert_same_points(self, r["result"], compress_numba(r["sample"], accuracy=r["n_target"]))
                # a larger target gives more points and a smaller distance
                n_points = [r["n_points"] for r in rows]
                wasserstein = [r["relative_wasserstein"] for r in rows]
                self.assertEqual(n_points, sorted(n_points))
                self.assertTrue(all(a >= b for a, b in zip(wasserstein, wasserstein[1:])), wasserstein)

        names = [name for name, _ in self.DISTRIBUTIONS]
        top = f"{'':>9} {'':>10}" + "".join(f" | {name[:21]:^21}" for name in names)
        header = f"{'N_target':>9} {'Bound':>10}" + "".join(f" | {'N':>8} {'W/E_ref':>12}" for _ in names)
        separator = "-" * len(header)
        print(f"\n\n{separator}")
        print(f"  Other distributions — n = {self.N_POINTS:,}, eps_max = (c / N_target)^2, seed = {self.SEED}")
        print(separator)
        print("\n".join([top, header, separator]))
        for i, n_target in enumerate(self.N_TARGETS):
            cells = "".join(f" | {tables[name][i]['n_points']:>8} {tables[name][i]['relative_wasserstein']:>12.3e}" for name in names)
            print(f"{n_target:>9} {self._bound(n_target):>10.3e}{cells}")
        print(separator)
        max_mean_error = max(r["mean_error"] for rows in tables.values() for r in rows)
        print(f"  Largest mean error / E_ref: {max_mean_error:.1e}")
        print("LaTeX rows (N_target, bound, then N and W for each distribution):")
        for i, n_target in enumerate(self.N_TARGETS):
            cells = "".join(f" & {tables[name][i]['n_points']} & \\num{{{tables[name][i]['relative_wasserstein']:.2e}}}" for name in names)
            print(f"{n_target} & \\num{{{self._bound(n_target):.2e}}}{cells} \\\\")


class TestReferenceValue(TestCase):
    """E_ref (Eq. 4 of the paper) is positive, unless the distribution is concentrated at the origin.

    E_ref = E|X| is zero only if all values are 0. This trivial case is detected before the compression starts, and the
    clean distribution with the two points (0, 0) and (0, 1) is returned.
    """

    def test_sample_of_zeros_gives_two_points(self):
        for n in (1, 2, 1000):
            for compress in (compress_python, compress_numba):
                with self.subTest(n=n, compress=compress.__module__):
                    result = compress(np.zeros(n), accuracy=1e-5)
                    np.testing.assert_array_equal(result.x, [0.0, 0.0])
                    np.testing.assert_array_equal(result.y, [0.0, 1.0])

    def test_cdf_of_zeros_gives_two_points(self):
        cdf = Coordinates(x=np.array([0.0, 0.0, 0.0]), y=np.array([0.2, 0.7, 1.0]))
        for compress in (compress_cdf_python, compress_cdf_numba):
            result = compress(cdf)
            np.testing.assert_array_equal(result.x, [0.0, 0.0])
            np.testing.assert_array_equal(result.y, [0.0, 1.0])

    def test_constant_sample_at_another_value(self):
        """No special handling: a piecewise linear distribution has at least 2 points, a single value gives (v, 0), (v, 1)."""
        for value in (5.0, -3.0):
            for compress in (compress_python, compress_numba):
                with self.subTest(value=value, compress=compress.__module__):
                    result = compress(np.full(1000, value), accuracy=1e-5)
                    np.testing.assert_array_equal(result.x, [value, value])
                    np.testing.assert_array_equal(result.y, [0.0, 1.0])

    def test_reference_value_of_one_and_two_points(self):
        """E_ref is defined for every input: |x_0| for a single point, the area beyond the first point for two points."""
        for value in (5.0, -3.0, 0.0):
            for e_ref in (_reference_expected_value, _reference_expected_value_jit):
                self.assertEqual(e_ref(np.array([value]), np.array([1.0])), abs(value))
        for x, y, expected in (([1.0, 3.0], [0.4, 1.0], 1.2), ([-3.0, -1.0], [0.25, 1.0], 0.5), ([-2.0, 3.0], [0.5, 1.0], 1.0 + 0.5 * 3.0)):
            for e_ref in (_reference_expected_value, _reference_expected_value_jit):
                self.assertAlmostEqual(e_ref(np.array(x), np.array(y)), expected, places=12)

    def test_samples_of_one_and_two_distinct_values_at_any_position(self):
        """One or two distinct values (zero, positive or negative): exact piecewise linear distribution, at least 2 points."""
        for values in ([0.0], [4.0], [-4.0], [1.0, 2.0], [-2.0, 3.0], [-5.0, -1.0], [0.0, 5.0], [-5.0, 0.0]):
            sample = np.repeat(values, 3)
            results = {}
            for compress in (compress_python, compress_numba):
                with self.subTest(values=values, compress=compress.__module__):
                    result = compress(sample, accuracy=1e-5)
                    results[compress.__module__] = result
                    self.assertGreaterEqual(result.x.size, 2)
                    _assert_valid_cdf(self, result)
                    self.assertEqual(float(result.y[0]), 0.0)
                    self.assertAlmostEqual(_mean(result), float(np.mean(sample)), places=12)
                    self.assertEqual(float(result.x[0]), values[0])
                    self.assertEqual(float(result.x[-1]), values[-1])
            _assert_same_points(self, *results.values())

    def test_two_steps_are_converted_exactly(self):
        for compress in (compress_cdf_python, compress_cdf_numba):
            with self.subTest(compress=compress.__module__):
                result = compress(Coordinates(x=np.array([1.0, 3.0]), y=np.array([0.4, 1.0])))
                np.testing.assert_array_equal(result.x, [1.0, 1.0, 3.0, 3.0])
                np.testing.assert_array_equal(result.y, [0.0, 0.4, 0.4, 1.0])

    def test_zero_reference_value_without_probability_mass(self):
        """A CDF without any mass before its last point has E_ref = 0 (zero tolerance): all steps are converted exactly."""
        cdf = Coordinates(x=np.array([-3.0, -2.0, -1.0, -0.5]), y=np.array([0.0, 0.0, 0.0, 1.0]))
        self.assertEqual(_reference_expected_value(cdf.x, cdf.y), 0.0)
        for compress in (compress_cdf_python, compress_cdf_numba):
            with self.subTest(compress=compress.__module__):
                result = compress(cdf)
                np.testing.assert_array_equal(np.unique(result.x), cdf.x)
                np.testing.assert_array_equal(result.y[:-1], 0.0)
                self.assertEqual(float(result.y[-1]), 1.0)
                self.assertEqual(float(result.x[-1]), -0.5)
                self.assertAlmostEqual(_mean(result), -0.5)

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

    def test_reference_value_is_symmetric_under_reflection(self):
        """The tails are truncated symmetrically: E_ref of X and of -X agree (up to the discretization of the quantile), and
        the numba version gives the same value as the Python version."""
        rng = np.random.default_rng(1)
        n = 100_000
        samples = {
            "log-normal": rng.lognormal(0.0, 1.0, n),
            "Pareto": rng.pareto(1.5, n) + 1.0,
            "normal": rng.normal(0.0, 1.0, n),
            "mixture": np.where(rng.random(n) < 0.5, rng.normal(-3.0, 1.0, n), rng.normal(4.0, 1.5, n)),
        }
        ys = np.arange(1, n + 1) / n
        for name, sample in samples.items():
            with self.subTest(name=name):
                values = []
                for x in (np.sort(sample), np.sort(-sample)):
                    e_python = _reference_expected_value(x, ys)
                    self.assertAlmostEqual(_reference_expected_value_jit(x, ys), e_python, delta=1e-12 * e_python)
                    values.append(e_python)
                self.assertAlmostEqual(values[1] / values[0], 1.0, delta=1e-3)
                # the truncation only removes tails: E_ref does not exceed E|X|
                self.assertLessEqual(values[0], np.mean(np.abs(sample)) * (1 + 1e-9))


class TestRepeatedPoints(TestCase):
    """Input with repeated coordinates: the preprocessing (collapsing of ties, 'Full algorithm' of the paper) must make the
    compressor work for them.

    - repeated x, different y: a vertical step of the input CDF (an atom of the sample, several points at the same x);
    - repeated y, different x: a horizontal plateau of the input CDF (a gap of the support without probability mass).

    The reference for the quality is the empirical distribution which the input CDF describes. It is a sample of the x values,
    repeated as often as the CDF increases at them (np.repeat(x, counts)), so that the exact Wasserstein distance applies.
    """

    EPSILON_MAX = 1e-3

    COMPRESSORS = {
        "Python": (compress_python, compress_cdf_python),
        "Numba": (compress_numba, compress_cdf_numba),
    }

    @staticmethod
    def _sample_with_atoms(n: int, atom_share: float, seed: int, n_atoms: int = 15) -> np.ndarray:
        """Sorted log-normal sample in which the share atom_share of the points repeats n_atoms values (atoms)."""
        rng = np.random.default_rng(seed)
        atoms = rng.choice(np.round(rng.lognormal(0.0, 1.0, n_atoms), 2), n)
        return np.sort(np.where(rng.random(n) < atom_share, atoms, rng.lognormal(0.0, 1.0, n)))

    @staticmethod
    def _cdf_from_counts(x: np.ndarray, counts: np.ndarray) -> tuple[Coordinates, np.ndarray]:
        """CDF with the points x (possibly repeated) which increases by counts / sum(counts) at them, and its sample.

        A zero count gives a point with the same y as its predecessor (a plateau); repeated x values with positive counts
        give a vertical step with several points.
        """
        return Coordinates(x=x, y=np.cumsum(counts) / np.sum(counts)), np.repeat(x, counts)

    def _check_result(self, sample: np.ndarray, result: Coordinates):
        """The compressed CDF is valid, preserves the mean, and obeys the bound W <= N / 2 * eps_abs (Proposition 6)."""
        _assert_valid_cdf(self, result)
        self.assertTrue(np.all(np.isfinite(result.x)) and np.all(np.isfinite(result.y)))
        self.assertGreaterEqual(float(result.y[0]), 0.0)
        self.assertAlmostEqual(_mean(result), float(np.mean(sample)), delta=1e-9 * float(np.mean(np.abs(sample))))
        distinct, counts = np.unique(sample, return_counts=True)
        e_ref = _reference_expected_value(distinct, np.cumsum(counts) / sample.size)
        wasserstein = _wasserstein_area_exact(sample, result.x, result.y)
        self.assertLessEqual(wasserstein, result.x.size / 2 * self.EPSILON_MAX * e_ref)
        self.assertLess(result.x.size, distinct.size)  # the points of the input are really compressed

    def _check_cdf(self, cdf: Coordinates, sample: np.ndarray, **kwargs):
        """Both implementations give the same valid compressed CDF for the input CDF."""
        results = {name: compress_cdf(cdf, accuracy=self.EPSILON_MAX, **kwargs) for name, (_, compress_cdf) in self.COMPRESSORS.items()}
        for name, result in results.items():
            with self.subTest(compressor=name):
                self._check_result(sample, result)
        _assert_same_points(self, results["Python"], results["Numba"])

    def test_sample_with_repeated_x_values(self):
        for atom_share in (0.3, 0.9):
            sample = self._sample_with_atoms(20_000, atom_share, seed=1)
            self.assertLess(np.unique(sample).size, 0.8 * sample.size)
            results = {}
            for name, (compress_sample, _) in self.COMPRESSORS.items():
                with self.subTest(compressor=name, atom_share=atom_share):
                    results[name] = compress_sample(sample, accuracy=self.EPSILON_MAX)
                    self._check_result(sample, results[name])
            _assert_same_points(self, results["Python"], results["Numba"])

    def test_sample_of_few_distinct_values(self):
        """Few atoms with many repeated points each: three, five and ten distinct values."""
        rng = np.random.default_rng(2)
        for n_values in (3, 5, 10):
            sample = np.sort(rng.choice(np.round(rng.lognormal(0.0, 1.0, n_values), 2) + np.arange(n_values), 5000))
            distinct = np.unique(sample)
            for name, (compress_sample, _) in self.COMPRESSORS.items():
                with self.subTest(compressor=name, n_values=distinct.size):
                    result = compress_sample(sample, accuracy=self.EPSILON_MAX)
                    _assert_valid_cdf(self, result)
                    self.assertAlmostEqual(_mean(result), float(np.mean(sample)), delta=1e-9 * float(np.mean(sample)))
                    self.assertLessEqual(result.x.size, 2 * distinct.size)
                    self.assertGreaterEqual(float(result.x[0]), distinct[0])
                    self.assertLessEqual(float(result.x[-1]), distinct[-1])

    def test_cdf_with_repeated_x_and_different_y_equals_the_collapsed_cdf(self):
        """Points at the same x with increasing y are one step to the last y: the result is the same as for that step."""
        x = np.array([1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0])
        y = np.array([0.05, 0.1, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        collapsed = Coordinates(x=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), y=np.array([0.05, 0.3, 0.4, 0.6, 0.7, 0.9, 1.0]))
        for name, (_, compress_cdf) in self.COMPRESSORS.items():
            with self.subTest(compressor=name):
                with_ties = compress_cdf(Coordinates(x=x, y=y), accuracy=1e-1, jump_check=False)
                _assert_valid_cdf(self, with_ties)
                _assert_same_points(self, compress_cdf(collapsed, accuracy=1e-1, jump_check=False), with_ties)

    def test_cdf_with_repeated_x_equals_the_collapsed_cdf_for_large_input(self):
        """A CDF with all points of a sample at atoms is the same as the CDF of the distinct values."""
        sample = self._sample_with_atoms(20_000, 0.5, seed=3)
        distinct, counts = np.unique(sample, return_counts=True)
        with_ties = Coordinates(x=sample, y=np.arange(1, sample.size + 1) / sample.size)
        collapsed = Coordinates(x=distinct, y=np.cumsum(counts) / sample.size)
        for name, (_, compress_cdf) in self.COMPRESSORS.items():
            with self.subTest(compressor=name):
                _assert_same_points(
                    self,
                    compress_cdf(collapsed, accuracy=self.EPSILON_MAX, jump_check=False),
                    compress_cdf(with_ties, accuracy=self.EPSILON_MAX, jump_check=False),
                )

    def test_cdf_with_repeated_y_and_different_x(self):
        """Plateaus: distinct x values with zero increase of the CDF, in the interior and at the two ends of the CDF."""
        rng = np.random.default_rng(4)
        x = np.sort(rng.lognormal(0.0, 1.0, 5000))
        counts = rng.integers(1, 4, x.size)
        counts[rng.random(x.size) < 0.4] = 0  # about 40% of the points are on a plateau
        counts[100:140] = 0  # a long plateau (a gap of the support)
        for label, leading, trailing in (("interior", 0, 0), ("leading", 25, 0), ("trailing", 0, 25), ("both ends", 25, 25)):
            c = counts.copy()
            c[:leading] = 0
            if trailing:
                c[-trailing:] = 0
            cdf, sample = self._cdf_from_counts(x, c)
            self.assertTrue(np.any(np.diff(cdf.y) == 0.0))
            with self.subTest(plateaus=label):
                self._check_cdf(cdf, sample)

    def test_cdf_with_plateau_example(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        y = np.array([0.1, 0.1, 0.1, 0.5, 0.5, 0.8, 0.8, 1.0])
        for name, (_, compress_cdf) in self.COMPRESSORS.items():
            with self.subTest(compressor=name):
                result = compress_cdf(Coordinates(x=x, y=y), accuracy=1e-1, jump_check=False)
                _assert_valid_cdf(self, result)
                sample = np.repeat(x, np.round(np.diff(np.concatenate([[0.0], y])) * 10).astype(int))
                self.assertAlmostEqual(_mean(result), float(np.mean(sample)), places=9)

    def test_cdf_with_repeated_x_and_repeated_y(self):
        """Both at once: x values rounded to three decimals (repeated x with several points) and zero increases (plateaus)."""
        rng = np.random.default_rng(5)
        x = np.sort(np.round(rng.lognormal(0.0, 1.0, 20_000), 3))
        counts = rng.integers(0, 3, x.size)
        counts[0], counts[-1] = 1, 1
        cdf, sample = self._cdf_from_counts(x, counts)
        self.assertLess(np.unique(x).size, 0.5 * x.size)
        self.assertTrue(np.any(np.diff(cdf.y) == 0.0))
        self._check_cdf(cdf, sample)

    def test_compound_sample_of_the_benchmark_has_repeated_points(self):
        """The sample of the timing benchmark (Poisson frequency, deductible) has many points at 0 and is compressed correctly."""
        sample = _generate_sample(200_000, 3.0, 10.0, 60.0)
        n_zeros = int(np.sum(sample == 0.0))
        self.assertGreater(n_zeros, 1000)
        results = {}
        for name, (compress_sample, _) in self.COMPRESSORS.items():
            with self.subTest(compressor=name):
                results[name] = compress_sample(sample, accuracy=self.EPSILON_MAX)
                self._check_result(sample, results[name])
                self.assertEqual(float(results[name].x[0]), 0.0)  # the atom at 0 is kept as the start of the CDF
        _assert_same_points(self, results["Python"], results["Numba"])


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
        compress_numba(self.sample[:: self.N_POINTS // 1_000], accuracy=self.EPSILON_MAX)

        start = datetime.now()
        result = compress_numba(self.sample, accuracy=self.EPSILON_MAX)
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
