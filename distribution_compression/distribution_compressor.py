"""Bottom-up compression of an empirical CDF into a piecewise linear CDF.

The code follows Algorithm 1 of docs/compression/main.tex (notation of the paper: x_ij = x_i - x_j, y_ij = y_i - y_j):

    Convert(k, y_a)   two steps -> two linear segments   (Sections 4.1 - 4.3)
    Extend(P, m)      append one more step               (Section 4.4)
    Merge(P)          three segments -> two segments     (Propositions 1 - 3)

A step j of the input has the level y_j on [x_j, x_{j+1}) and the jump to y_j at x_j. The working set P is a list of
points (x, y); P[0] is always the last point of the output.
"""

import math

import numpy as np

from .coordinates import Coordinates

DEFAULT_RELATIVE_TOLERANCE: float = 1e-5

# An accuracy >= 1 is not a relative tolerance but a target number N_target of points of the compressed distribution.
# For small tolerances the number of points follows N = TARGET_POINTS_COEFFICIENT / sqrt(eps_max) (Design choice 10 of the
# paper); this is inverted to eps_max = (TARGET_POINTS_COEFFICIENT / N_target)^2. The coefficient is a least-squares fit for
# samples of 1e6 points of four distributions (log-normal, Pareto, normal, mixture) and eps_max = 1e-1 ... 1e-8. The number of
# points obtained is only approximately N_target: within about 25 % for N_target >= 1000, but it depends on the distribution
# and is larger than N_target for small targets (about 2 times for N_target = 10).
TARGET_POINTS_COEFFICIENT: float = 1.20

# A step j (j > 0) of the distinct points is a jump if y_j - y_{j-1} >= JUMP_FACTOR * (1 / n), where 1 / n is the average
# increase of the CDF per input point. A section never extends over a jump: it stops at the jump, whatever its error is,
# and the next section starts at the jump. The factor is not a constant, it is computed from n such that a sample of n
# points of a continuous distribution has a jump by chance with a probability below JUMP_PROBABILITY, see jump_threshold.
# The check is on by default. It compares the height of a step with the threshold and does not require equally weighted
# points, so that it can also be used for weighted samples, e.g. from importance sampling. If the distribution is known to
# be smooth, it can be switched off (jump_check=False).
JUMP_PROBABILITY: float = 1e-9

# gaps and validity checks are performed with this tolerance (rounding errors)
# Quantile q at which the tails are truncated in the reference value E_ref (Eq. 4 and Design choice 3 of the paper): at 1 - q and q
REFERENCE_QUANTILE: float = 0.999

_TOL = 1e-12


def compress_sample(
    sample: np.array,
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

    Returns:
        Coordinates with x (support points) and y (CDF values) of the compressed piecewise linear distribution. No
        more than two points have the same x (a vertical segment).
    """
    n = sample.size
    if n == 0:
        return Coordinates(x=np.array([]), y=np.array([]))
    ys = np.arange(1, n + 1, dtype=np.float64) / n
    return _compress(np.asarray(sample, dtype=np.float64), ys, accuracy, jump_check, jump_probability)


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
    xs = np.asarray(cdf_coordinates.x, dtype=np.float64)
    return _compress(xs, np.asarray(cdf_coordinates.y, dtype=np.float64), accuracy, jump_check, jump_probability)


def jump_threshold(n: int, probability: float = JUMP_PROBABILITY, enabled: bool = True) -> float:
    """Smallest increase of the CDF at a support point which is regarded as a jump of the distribution.

    A heuristic, not a statistical test. The probability masses between neighbouring points of n points sampled from a
    continuous distribution are the spacings of n uniform variables, each has the distribution Beta(1, n):
    P(mass >= t) = (1 - t)^n. The probability that any of the n masses reaches t is at most n * (1 - t)^n. This is set
    equal to the given probability:

        t = 1 - (probability / n)^(1 / n),   which is  JUMP_FACTOR / n  with  JUMP_FACTOR ~ ln(n / probability)

    e.g. JUMP_FACTOR = 27 for n = 1 000, 34.5 for n = 1 000 000 and 36.8 for n = 10 000 000 at a probability of 1e-9.
    The factor grows only with ln(n): the larger the sample, the more evidence a given increase is a real jump.
    With enabled=False the threshold is infinite: no increase is a jump.
    """
    if not enabled:
        return float("inf")
    return -math.expm1(math.log(probability / n) / n)


def relative_tolerance(accuracy: float | None) -> float:
    """Relative tolerance eps_max for the argument accuracy of the compression functions.

    None gives the default tolerance, a value below 1 is the tolerance itself, and a value >= 1 is the target number of
    points N_target, which is converted to eps_max = (TARGET_POINTS_COEFFICIENT / N_target)^2.
    """
    if accuracy is None:
        return DEFAULT_RELATIVE_TOLERANCE
    if accuracy >= 1:
        return (TARGET_POINTS_COEFFICIENT / accuracy) ** 2
    return accuracy


def _compress(
    xs: np.array,
    ys: np.array,
    accuracy: float | None,
    jump_check: bool = True,
    jump_probability: float = JUMP_PROBABILITY,
) -> Coordinates:
    # n is the number of input points, before the ties are collapsed
    threshold = jump_threshold(xs.size, jump_probability, jump_check)
    xs, ys = _collapse_ties(xs, ys)
    # E_ref = E|X| is zero only if all values are 0 (trivial case): return the clean distribution, nothing to compress
    if xs.size == 1 and xs[0] == 0.0:
        return _zero_distribution()
    # A zero reference value (a CDF without probability mass before its last point) gives a zero tolerance: no section is
    # accepted, all steps are converted exactly. Inputs of 1 or 2 points have nothing to compress and are converted exactly.
    e_ref = _reference_expected_value(xs, ys)
    epsilon_max = relative_tolerance(accuracy)
    return _compress_pwc_to_pwl(xs, ys, e_ref * epsilon_max, threshold)


def _zero_distribution() -> Coordinates:
    """Clean representation of the trivial distribution concentrated at 0 (E_ref = 0): the points (0, 0) and (0, 1)."""
    return Coordinates(x=np.array([0.0, 0.0]), y=np.array([0.0, 1.0]))


def _collapse_ties(xs: np.array, ys: np.array) -> tuple[np.array, np.array]:
    """Collapse tied support points into one step with the CDF value of the last of them (atoms of the distribution)."""
    keep = np.concatenate([np.diff(xs) > 0, [True]])
    return xs[keep], ys[keep]


def _reference_expected_value(xs: np.array, ys: np.array) -> float:
    """Reference value E_ref (Eq. 4 of the paper) which converts the relative into the absolute tolerance.

    E_ref is the integral of g(x) from x_(1-q) to x_q, with g(x) = F(x) for x < 0 and g(x) = 1 - F(x) for x >= 0, where
    F(x_p) = p and q = REFERENCE_QUANTILE. The negative and the positive axis are added as absolute values, not
    compensated. Both tails are truncated at the same quantiles, whatever the sign of the data. The integration extends
    at least over one interval; for a single point E_ref = |x_0|.
    """
    n = xs.size
    if n == 1:
        return abs(float(xs[0]))  # a single point: E_ref = E|X| = |x_0|
    i_hi = max(1, min(n - 1, int(np.searchsorted(ys, REFERENCE_QUANTILE, side="right"))))
    i_lo = min(int(np.searchsorted(ys, 1.0 - REFERENCE_QUANTILE, side="left")), i_hi - 1)

    left, right, y = xs[i_lo:i_hi], xs[i_lo + 1 : i_hi + 1], ys[i_lo:i_hi]
    dx = right - left
    pos_mask = left >= 0
    neg_mask = right <= 0
    mixed = ~pos_mask & ~neg_mask  # the interval contains the origin

    e_pos = float(np.sum((1.0 - y[pos_mask]) * dx[pos_mask]))
    e_neg = float(np.sum(np.abs(y[neg_mask] * dx[neg_mask])))

    if np.any(mixed):
        e_pos += float(np.sum((1.0 - y[mixed]) * right[mixed]))
        e_neg += float(np.sum(np.abs(y[mixed] * (-left[mixed]))))

    return e_pos + e_neg


def _convert(xs: list, ys: list, k: int, y_a: float):
    """Convert the steps k and k + 1 into two linear segments starting at p0 = (x_k, y_a).

    Returns (p1, p2, error); p1 is None and the error is infinite if no valid solution exists.
    """
    x1, x2, x3 = xs[k], xs[k + 1], xs[k + 2]
    y1, y2, y3 = ys[k], ys[k + 1], ys[k + 2]
    x21, x32, x31 = x2 - x1, x3 - x2, x3 - x1
    y21, y32, y1a = y2 - y1, y3 - y2, y1 - y_a

    # auxiliary segments (Design choice 7): the segment over [x2, x3] runs from y2 - d2 to y2 + d2
    d2 = min(y21, y32) / 2
    d1 = min(y1a, y21 - d2)
    g1, g2 = y1a - d1, y21 - d1 - d2  # gaps at x1 and at x2, at most one of them is non-zero
    p2 = (x3, y2 + d2)

    if g1 <= _TOL and g2 <= _TOL:  # Case 3: no gap
        return (x2, y1 + d1), p2, x31 * y21 / 2

    if g1 <= _TOL:  # Case 2: gap at x2, a single solution
        yc = y1 + ((y21 - d2) * x32 + d1 * x21) / x31
        return (x2, yc), p2, _error_joint_at_x2(x21, x32, y1a, yc - y1, y2 - yc, d2)

    # Case 1: gap at x1, two candidates, the one with the smaller error is selected
    best = None
    yc = y1 - d1 - 2 * (x21 * d2 - x32 * d1) / x31  # joint at x1
    if yc >= y_a - _TOL:
        y1c = y1 - yc
        big_y = y1c + y21 + d2
        # the error is big_y times a bounded factor: zero for zero-height steps (big_y = 0)
        error = x31 * big_y * ((x32 / x31 - d2 / big_y) ** 2 + ((y1c / big_y) ** 2 if y1c > 0 else 0.0)) if big_y > 0 else 0.0
        best = (error, (x1, max(yc, y_a)))

    yc = y2 - d2 + x21 * (y1a - d1) / x31  # joint at x2; the CDF must stay non-decreasing
    if y_a - _TOL <= yc <= y2 + d2 + _TOL:
        error = _error_joint_at_x2(x21, x32, y1a, yc - y1, y2 - yc, d2)
        if best is None or error < best[0]:
            best = (error, (x2, yc))

    if best is None:
        return None, None, float("inf")
    return best[1], p2, best[0]


def _error_joint_at_x2(x21: float, x32: float, y1a: float, yc1: float, y2c: float, d2: float) -> float:
    """Error of a solution with the joint at x2: twice the area below the steps (two triangles)."""
    error = x21 * y1a * y1a / (y1a + yc1) if y1a > 0 else 0.0
    if y2c > 0:
        error += x32 * y2c * y2c / (y2c + d2)
    return error


def _extend(p: list, xs: list, ys: list, m: int):
    """Append the step m - 1 (level y_{m-1} between x_{m-1} and x_m) to the 3 points p = [p0, p1, p2].

    The gap at x_{m-1} is eliminated by moving p2 to the joint (x_{m-1}, y_d). Returns the 4 points and the error.
    """
    (x0, y0), (x1, y1), (x2, y_e) = p
    y3, y4, x4 = ys[m - 1], ys[m], xs[m]
    x43, x42 = x4 - x2, x4 - x1
    y3e, y43 = y3 - y_e, y4 - y3
    d3 = min(y3e, y43 / 2)  # the extension runs from y3 - d3 to y3 + d3
    y_d = y_e + x43 / x42 * (y3e - d3)
    y3d = y3 - y_d
    error = x43 * y3d * y3d / (y3d + d3) if y3d + d3 > 0 else 0.0  # zero if the jump is below the rounding errors
    return [(x0, y0), (x1, y1), (x2, y_d), (x4, y3 + d3)], error


def _merge(p: list):
    """Reduce the 3 segments of the 4 points p to 2 segments (Propositions 1 - 3).

    Of the two candidates (joint at x2 or at x3) the valid one with the smaller error is selected.
    Returns ([p0, p1', p3], error); the error is infinite if neither candidate is valid.
    """
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = p
    x21, x32, x43, x41, x31, x42 = x2 - x1, x3 - x2, x4 - x3, x4 - x1, x3 - x1, x4 - x2
    y21, y32, y43 = y2 - y1, y3 - y2, y4 - y3
    denominator = x32 + x41

    best = None
    delta1 = (x32 * y43 - x43 * y32) / x41
    if delta1 <= y21:
        best = (x31 * x41 / denominator * abs(delta1), (x2, y2 - delta1))
    delta2 = (x32 * y21 - x21 * y32) / x41
    if delta2 <= y43:
        error = x42 * x41 / denominator * abs(delta2)
        if best is None or error < best[0]:
            best = (error, (x3, y3 + delta2))

    if best is None:
        return None, float("inf")
    return [p[0], best[1], p[3]], best[0]


def _compress_pwc_to_pwl(xs: np.array, ys: np.array, epsilon_abs: float, jump_threshold: float = float("inf")) -> Coordinates:  # noqa: C901
    """Algorithm 1: bottom-up compression of a piecewise constant CDF (distinct x) into a piecewise linear CDF.

    The control flow is kept as in the pseudocode of the paper, hence the complexity.

    A section stops at a jump (y_j - y_{j-1} >= jump_threshold at x_j), whatever its error is, and the next section
    starts at the jump:
      - jump at x_{k+1}: the section would start with a single step, which is copied exactly;
      - jump at the end point x_m of the section: the section is accepted as it is and the next one starts at k = m.
    """
    xs, ys = xs.tolist(), ys.tolist()
    n = len(xs)
    out = [(xs[0], 0.0)]
    k = 0  # first step of the current section
    y_a = 0.0  # y-value of the last output point
    finished = False

    while n - k >= 4 and not finished:
        if ys[k + 1] - ys[k] >= jump_threshold:
            p1, p2, eps_local = None, None, float("inf")  # jump at x_{k+1}: stop the section here
        else:
            p1, p2, eps_local = _convert(xs, ys, k, y_a)
        if eps_local >= epsilon_abs:
            # copy step k: its two corner points
            out += [(xs[k], ys[k]), (xs[k + 1], ys[k])]
            y_a = ys[k]
            k += 1
            continue

        if ys[k + 2] - ys[k + 1] >= jump_threshold:
            # jump at the end point x_{k+2}: accept the two segments, the next section starts at the jump
            out += [p1, p2]
            y_a = p2[1]
            k += 2
            continue

        m = k + 3  # index of the last input point contained in P
        end = p2  # end point of the compressed solution before the extension
        p, eps_add = _extend([(xs[k], y_a), p1, p2], xs, ys, m)
        eps_local += eps_add

        while True:
            p_new, eps_new = _merge(p)
            if eps_local + eps_new >= epsilon_abs:
                # reject the extension: accept the solution before it, the next section starts at its end point
                out += [p[1], end]
                y_a = end[1]
                k = m - 1
                break
            eps_local += eps_new
            p = p_new  # the former p3 is now p2
            if m == n - 1:
                out += [p[1], p[2]]
                finished = True
                break
            if ys[m] - ys[m - 1] >= jump_threshold:
                # jump at the end point x_m: accept the solution, the next section starts at the jump
                out += [p[1], p[2]]
                y_a = p[2][1]
                k = m
                break
            m += 1
            end = p[2]
            p, eps_add = _extend(p, xs, ys, m)
            eps_local += eps_add

    if not finished and n - k == 3 and ys[k + 1] - ys[k] < jump_threshold:
        p1, p2, error = _convert(xs, ys, k, y_a)
        if error < epsilon_abs:
            out += [p1, p2]
            finished = True

    if not finished:
        # copy the remaining steps
        out.append((xs[k], ys[k]))
        for j in range(k + 1, n):
            out += [(xs[j], ys[j - 1]), (xs[j], ys[j])]

    if out[-1][1] < 1.0:
        out.append((out[-1][0], 1.0))  # vertical jump to 1

    points = np.array(out)
    return Coordinates(x=points[:, 0], y=points[:, 1])
