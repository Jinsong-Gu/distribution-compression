"""Numba version of distribution_compressor.py (Algorithm 1 of docs/compression/main.tex).

The structure and the numerics are identical to the pure Python version, so that both give the same points: the
operations Convert, Extend and Merge are separate jit functions, the working set P is held in the two arrays px, py
with the 4 points p_0 ... p_3. The preprocessing (collapsing of ties, reference value E_ref) is also compiled, in single
passes without temporary arrays: with numpy it would take more time than the compression itself.
"""

import numpy as np
from numba import njit

from .coordinates import Coordinates
from .distribution_compressor import JUMP_PROBABILITY, REFERENCE_QUANTILE, _zero_distribution, jump_threshold, relative_tolerance

DEFAULT_RELATIVE_TOLERANCE: float = 1e-5

# A section stops at a jump of the CDF: an increase of at least jump_threshold(n) at a step (JUMP_PROBABILITY and
# jump_threshold are those of distribution_compressor.py, which also explains how the threshold is derived from n).

# gaps and validity checks are performed with this tolerance (rounding errors)
_TOL = 1e-12


@njit(cache=True)
def _collapse_ties_jit(xs, ys):
    """Collapse tied support points into one step with the CDF value of the last of them (atoms of the distribution).

    If ys is empty, the CDF values of a sorted sample are used: y_j = (j + 1) / n.
    """
    n = xs.size
    out_x = np.empty(n)
    out_y = np.empty(n)
    count = 0
    for j in range(n):
        if j == n - 1 or xs[j + 1] > xs[j]:
            out_x[count] = xs[j]
            out_y[count] = ys[j] if ys.size > 0 else (j + 1) / n
            count += 1
    return out_x[:count].copy(), out_y[:count].copy()


@njit(cache=True)
def _reference_expected_value_jit(xs, ys):
    """Reference value E_ref (Eq. 4 of the paper) which converts the relative into the absolute tolerance.

    E_ref is the integral of g(x) from x_(1-q) to x_q, with g(x) = F(x) for x < 0 and g(x) = 1 - F(x) for x >= 0, where
    F(x_p) = p and q = REFERENCE_QUANTILE. The negative and the positive axis are added as absolute values, not
    compensated. Both tails are truncated at the same quantiles, whatever the sign of the data. The integration extends
    at least over one interval; for a single point E_ref = |x_0|.
    """
    n = xs.size
    if n == 1:
        return abs(xs[0])  # a single point: E_ref = E|X| = |x_0|
    i_hi = max(1, min(n - 1, np.searchsorted(ys, REFERENCE_QUANTILE, side="right")))
    i_lo = min(np.searchsorted(ys, 1.0 - REFERENCE_QUANTILE, side="left"), i_hi - 1)
    area = 0.0
    for j in range(i_lo, i_hi):
        if xs[j] >= 0.0:
            area += (1.0 - ys[j]) * (xs[j + 1] - xs[j])
        elif xs[j + 1] <= 0.0:
            area += abs(ys[j] * (xs[j + 1] - xs[j]))
        else:  # the interval contains the origin
            area += (1.0 - ys[j]) * xs[j + 1] + abs(ys[j] * (-xs[j]))
    return area


@njit(cache=True)
def _error_joint_at_x2(x21, x32, y1a, yc1, y2c, d2):
    """Error of a solution with the joint at x2: twice the area below the steps (two triangles)."""
    error = 0.0
    if y1a > 0.0:
        error = x21 * y1a * y1a / (y1a + yc1)
    if y2c > 0.0:
        error += x32 * y2c * y2c / (y2c + d2)
    return error


@njit(cache=True)
def _convert(xs, ys, k, y_a):
    """Convert the steps k and k + 1 into two linear segments starting at p0 = (x_k, y_a).

    Returns (valid, p1x, p1y, p2x, p2y, error); valid is False if no valid solution exists.
    """
    x1, x2, x3 = xs[k], xs[k + 1], xs[k + 2]
    y1, y2, y3 = ys[k], ys[k + 1], ys[k + 2]
    x21, x32, x31 = x2 - x1, x3 - x2, x3 - x1
    y21, y32, y1a = y2 - y1, y3 - y2, y1 - y_a

    # auxiliary segments (Design choice 7): the segment over [x2, x3] runs from y2 - d2 to y2 + d2
    d2 = min(y21, y32) / 2.0
    d1 = min(y1a, y21 - d2)
    g1 = y1a - d1  # gap at x1
    g2 = y21 - d1 - d2  # gap at x2
    p2x = x3
    p2y = y2 + d2

    if g1 <= _TOL and g2 <= _TOL:  # Case 3: no gap
        return True, x2, y1 + d1, p2x, p2y, x31 * y21 / 2.0

    if g1 <= _TOL:  # Case 2: gap at x2, a single solution
        yc = y1 + ((y21 - d2) * x32 + d1 * x21) / x31
        return True, x2, yc, p2x, p2y, _error_joint_at_x2(x21, x32, y1a, yc - y1, y2 - yc, d2)

    # Case 1: gap at x1, two candidates, the one with the smaller error is selected
    found = False
    best_error = np.inf
    best_x = 0.0
    best_y = 0.0
    yc = y1 - d1 - 2.0 * (x21 * d2 - x32 * d1) / x31  # joint at x1
    if yc >= y_a - _TOL:
        y1c = y1 - yc
        big_y = y1c + y21 + d2
        best_error = 0.0  # the error is big_y times a bounded factor: zero for zero-height steps (big_y = 0)
        if big_y > 0.0:
            ratio = x32 / x31 - d2 / big_y
            error = ratio * ratio
            if y1c > 0.0:
                error += (y1c / big_y) ** 2
            best_error = x31 * big_y * error
        found = True
        best_x = x1
        best_y = max(yc, y_a)

    yc = y2 - d2 + x21 * (y1a - d1) / x31  # joint at x2; the CDF must stay non-decreasing
    if y_a - _TOL <= yc <= y2 + d2 + _TOL:
        error = _error_joint_at_x2(x21, x32, y1a, yc - y1, y2 - yc, d2)
        if (not found) or error < best_error:
            found = True
            best_error = error
            best_x = x2
            best_y = yc

    if not found:
        return False, 0.0, 0.0, 0.0, 0.0, np.inf
    return True, best_x, best_y, p2x, p2y, best_error


@njit(cache=True)
def _extend(px, py, xs, ys, m):
    """Append the step m - 1 (level y_{m-1} between x_{m-1} and x_m) to the points p_0, p_1, p_2.

    The gap at x_{m-1} is eliminated by moving p_2 to the joint (x_{m-1}, y_d); p_3 is the end of the extension.
    Returns the error.
    """
    x1 = px[1]
    x2, y_e = px[2], py[2]
    y3, y4, x4 = ys[m - 1], ys[m], xs[m]
    x43, x42 = x4 - x2, x4 - x1
    y3e, y43 = y3 - y_e, y4 - y3
    d3 = min(y3e, y43 / 2.0)  # the extension runs from y3 - d3 to y3 + d3
    y_d = y_e + x43 / x42 * (y3e - d3)
    y3d = y3 - y_d
    py[2] = y_d
    px[3] = x4
    py[3] = y3 + d3
    if y3d + d3 > 0.0:
        return x43 * y3d * y3d / (y3d + d3)
    return 0.0  # the jump is below the rounding errors


@njit(cache=True)
def _merge(px, py):
    """Reduce the 3 segments of the 4 points to 2 segments (Propositions 1 - 3).

    Of the two candidates (joint at x2 or at x3) the valid one with the smaller error is selected.
    Returns (valid, joint x, joint y, error); the new points are p_0, joint, p_3.
    """
    x1, y1 = px[0], py[0]
    x2, y2 = px[1], py[1]
    x3, y3 = px[2], py[2]
    x4, y4 = px[3], py[3]
    x21, x32, x43, x41, x31, x42 = x2 - x1, x3 - x2, x4 - x3, x4 - x1, x3 - x1, x4 - x2
    y21, y32, y43 = y2 - y1, y3 - y2, y4 - y3
    denominator = x32 + x41

    found = False
    best_error = np.inf
    best_x = 0.0
    best_y = 0.0
    delta1 = (x32 * y43 - x43 * y32) / x41
    if delta1 <= y21:
        found = True
        best_error = x31 * x41 / denominator * abs(delta1)
        best_x = x2
        best_y = y2 - delta1
    delta2 = (x32 * y21 - x21 * y32) / x41
    if delta2 <= y43:
        error = x42 * x41 / denominator * abs(delta2)
        if (not found) or error < best_error:
            found = True
            best_error = error
            best_x = x3
            best_y = y3 + delta2

    if not found:
        return False, 0.0, 0.0, np.inf
    return True, best_x, best_y, best_error


@njit(cache=True)
def _compress_pwc_to_pwl_jit(xs, ys, epsilon_abs, jump_threshold):  # noqa: C901
    """Algorithm 1: bottom-up compression of a piecewise constant CDF (distinct x) into a piecewise linear CDF.

    The control flow is kept as in the pseudocode of the paper, hence the complexity.

    A section stops at a jump (y_j - y_{j-1} >= jump_threshold at x_j), whatever its error is, and the next section
    starts at the jump (see distribution_compressor.py).
    """
    n = xs.size
    out_x = np.empty(2 * n + 4)
    out_y = np.empty(2 * n + 4)
    out_x[0] = xs[0]
    out_y[0] = 0.0
    count = 1

    px = np.zeros(4)  # working set P = (p_0, p_1, p_2, p_3)
    py = np.zeros(4)
    k = 0  # first step of the current section
    y_a = 0.0  # y-value of the last output point
    finished = False

    while n - k >= 4 and not finished:
        if ys[k + 1] - ys[k] >= jump_threshold:
            valid, p1x, p1y, p2x, p2y, eps_local = False, 0.0, 0.0, 0.0, 0.0, np.inf  # jump at x_{k+1}: stop here
        else:
            valid, p1x, p1y, p2x, p2y, eps_local = _convert(xs, ys, k, y_a)
        if (not valid) or eps_local >= epsilon_abs:
            # copy step k: its two corner points
            out_x[count], out_y[count] = xs[k], ys[k]
            out_x[count + 1], out_y[count + 1] = xs[k + 1], ys[k]
            count += 2
            y_a = ys[k]
            k += 1
            continue

        if ys[k + 2] - ys[k + 1] >= jump_threshold:
            # jump at the end point x_{k+2}: accept the two segments, the next section starts at the jump
            out_x[count], out_y[count] = p1x, p1y
            out_x[count + 1], out_y[count + 1] = p2x, p2y
            count += 2
            y_a = p2y
            k += 2
            continue

        m = k + 3  # index of the last input point contained in P
        end_x = p2x  # end point of the compressed solution before the extension
        end_y = p2y
        px[0], py[0] = xs[k], y_a
        px[1], py[1] = p1x, p1y
        px[2], py[2] = p2x, p2y
        eps_local += _extend(px, py, xs, ys, m)

        while True:
            valid, jx, jy, eps_new = _merge(px, py)
            if (not valid) or eps_local + eps_new >= epsilon_abs:
                # reject the extension: accept the solution before it, the next section starts at its end point
                out_x[count], out_y[count] = px[1], py[1]
                out_x[count + 1], out_y[count + 1] = end_x, end_y
                count += 2
                y_a = end_y
                k = m - 1
                break
            eps_local += eps_new
            px[1], py[1] = jx, jy  # P' = (p_0, joint, p_3); the former p_3 is now p_2
            px[2], py[2] = px[3], py[3]
            if m == n - 1:
                out_x[count], out_y[count] = px[1], py[1]
                out_x[count + 1], out_y[count + 1] = px[2], py[2]
                count += 2
                finished = True
                break
            if ys[m] - ys[m - 1] >= jump_threshold:
                # jump at the end point x_m: accept the solution, the next section starts at the jump
                out_x[count], out_y[count] = px[1], py[1]
                out_x[count + 1], out_y[count + 1] = px[2], py[2]
                count += 2
                y_a = py[2]
                k = m
                break
            m += 1
            end_x, end_y = px[2], py[2]
            eps_local += _extend(px, py, xs, ys, m)

    if (not finished) and n - k == 3 and ys[k + 1] - ys[k] < jump_threshold:
        valid, p1x, p1y, p2x, p2y, error = _convert(xs, ys, k, y_a)
        if valid and error < epsilon_abs:
            out_x[count], out_y[count] = p1x, p1y
            out_x[count + 1], out_y[count + 1] = p2x, p2y
            count += 2
            finished = True

    if not finished:
        # copy the remaining steps
        out_x[count], out_y[count] = xs[k], ys[k]
        count += 1
        for j in range(k + 1, n):
            out_x[count], out_y[count] = xs[j], ys[j - 1]
            out_x[count + 1], out_y[count + 1] = xs[j], ys[j]
            count += 2

    if out_y[count - 1] < 1.0:
        out_x[count], out_y[count] = out_x[count - 1], 1.0  # vertical jump to 1
        count += 1

    return out_x[:count].copy(), out_y[:count].copy()


def compress_sample(
    sample: np.ndarray,
    accuracy: float | None = None,
    jump_check: bool = True,
    jump_probability: float = JUMP_PROBABILITY,
) -> Coordinates:
    """Compress a sorted empirical sample into a piecewise linear CDF.

    Arguments:
        sample: sorted array of sample values.
        accuracy: relative error tolerance eps_max (default 1e-5). It is multiplied by the reference expected value
            E_ref to obtain the absolute tolerance of the local error. A value >= 1 is understood as the target number of
            points N_target of the compressed distribution and is converted to eps_max = (TARGET_POINTS_COEFFICIENT /
            N_target)^2; the number of points obtained is only approximately N_target (see TARGET_POINTS_COEFFICIENT).
        jump_check: a section stops at a jump of the CDF (default), see jump_threshold. A step which reaches the threshold
            (about 30 times the average increase 1/n) is a jump. Switch the check off if the distribution is known to be
            smooth.
        jump_probability: a jump is an increase of the CDF which a sample of this size from a continuous distribution
            has by chance with at most this probability (default 1e-9).
    """
    if sample.size == 0:
        return Coordinates(x=np.array([]), y=np.array([]))
    xs, ys = _collapse_ties_jit(np.ascontiguousarray(sample, dtype=np.float64), np.empty(0))
    return _compress(xs, ys, accuracy, jump_threshold(sample.size, jump_probability, jump_check))


def compress_cdf(
    cdf_coordinates: Coordinates,
    accuracy: float | None = None,
    jump_check: bool = True,
    jump_probability: float = JUMP_PROBABILITY,
) -> Coordinates:
    """Compress a piecewise constant CDF into a piecewise linear CDF.

    Arguments:
        cdf_coordinates: the empirical CDF as (x, y) coordinate pairs.
        accuracy: relative error tolerance (default 1e-5), or the target number of points if >= 1, see compress_sample.
        jump_check, jump_probability: see compress_sample. The check does not require equally weighted points: for a
            weighted sample (y are cumulative weights) a step which reaches the threshold is a jump as well.
    """
    if cdf_coordinates.x.size == 0:
        return Coordinates(x=np.array([]), y=np.array([]))
    xs, ys = _collapse_ties_jit(
        np.ascontiguousarray(cdf_coordinates.x, dtype=np.float64), np.ascontiguousarray(cdf_coordinates.y, dtype=np.float64)
    )
    return _compress(xs, ys, accuracy, jump_threshold(cdf_coordinates.x.size, jump_probability, jump_check))


def _compress(xs: np.ndarray, ys: np.ndarray, accuracy: float | None, threshold: float = float("inf")) -> Coordinates:
    """Compress the steps (xs, ys) with distinct xs."""
    # E_ref = E|X| is zero only if all values are 0 (trivial case): return the clean distribution, nothing to compress
    if xs.size == 1 and xs[0] == 0.0:
        return _zero_distribution()
    # A zero reference value (a CDF without probability mass before its last point) gives a zero tolerance: no section is
    # accepted, all steps are converted exactly. Inputs of 1 or 2 points have nothing to compress and are converted exactly.
    e_ref = _reference_expected_value_jit(xs, ys)
    epsilon_max = relative_tolerance(accuracy)
    rx, ry = _compress_pwc_to_pwl_jit(xs, ys, e_ref * epsilon_max, threshold)
    return Coordinates(x=rx, y=ry)
