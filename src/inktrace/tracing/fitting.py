"""Fit few-node cubic Bezier chains to dense outline samples.

The fitter works on one span of samples at a time (corner to corner, or one whole
smooth loop). It splits where the fit is worst, then merges and re-places nodes so the
chain keeps as few nodes as the tolerance allows. Neighbouring curves share one tangent
at every smooth node, so the join has collinear handles.
"""

from __future__ import annotations

import dataclasses

import numpy as np

SAMPLE_STEP_PX = 0.2
"""Spacing of the resampled outline points, in source pixels."""

_TANGENT_WINDOW = max(int(round(1.0 / SAMPLE_STEP_PX)), 2)
_FIT_ITERATIONS = 14
_NODE_CANDIDATES = 15
_HOPELESS_FACTOR = 4.0

Curve = np.ndarray
"""One cubic Bezier as a (4, 2) array of control points."""


@dataclasses.dataclass
class _Segment:
    """One fitted curve over samples ``start..end`` with its fixed end tangents."""

    start: int
    end: int
    curve: Curve
    tangent_in: np.ndarray | None
    tangent_out: np.ndarray | None


@dataclasses.dataclass(frozen=True)
class FitOptions:
    """Bound one span fit: tolerance, node spacing, and the stubby-segment tidy-up."""

    tolerance_px: float
    min_node_spacing_px: float = 2.0
    short_segment_px: float = 4.0
    short_segment_relax: float = 1.5


def _power_basis(curve: Curve) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the cubic's coefficients a, b, c, d with B(u) = ((a u + b) u + c) u + d."""
    return (
        curve[3] - 3 * curve[2] + 3 * curve[1] - curve[0],
        3 * (curve[2] - 2 * curve[1] + curve[0]),
        3 * (curve[1] - curve[0]),
        curve[0],
    )


def bezier(curve: Curve, u: np.ndarray) -> np.ndarray:
    """Evaluate a cubic at parameters ``u``; returns (len(u), 2) points."""
    a, b, c, d = _power_basis(curve)
    u = u[:, None]
    return ((a * u + b) * u + c) * u + d


def _chord_parameters(points: np.ndarray) -> np.ndarray:
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(steps)])
    return distance / distance[-1]


def _handle(length: float, tangent: np.ndarray, anchor: np.ndarray, chord: float, limit: float):
    """Place a smooth node's handle, falling back to a third of the chord when unusable."""
    if not np.isfinite(length) or length < 1e-3 * max(chord, 1e-6) or length > limit:
        length = chord / 3
    return anchor + length * tangent


def _solve(
    points: np.ndarray,
    u: np.ndarray,
    tangent_in: np.ndarray | None,
    tangent_out: np.ndarray | None,
    path_length: float,
) -> Curve:
    """Least-squares cubic through the first and last point (normal equations).

    A tangent fixes the direction of that end's handle (smooth node); ``None`` leaves the
    handle free (corner node).
    """
    first, last = points[0], points[-1]
    chord = float(np.linalg.norm(last - first))
    limit = 3 * max(chord, path_length)
    v = 1 - u
    b1, b2 = 3 * v * v * u, 3 * v * u * u
    rhs = points - (v * v * v)[:, None] * first - (u * u * u)[:, None] * last
    s11, s12, s22 = float(b1 @ b1), float(b1 @ b2), float(b2 @ b2)
    r1, r2 = b1 @ rhs, b2 @ rhs
    tiny = 1e-12
    if tangent_in is None and tangent_out is None:
        det = s11 * s22 - s12 * s12
        if abs(det) < tiny:
            return np.array([first, first + (last - first) / 3, last + (first - last) / 3, last])
        return np.array([first, (s22 * r1 - s12 * r2) / det, (s11 * r2 - s12 * r1) / det, last])
    if tangent_in is not None and tangent_out is not None:
        q1 = float(tangent_in @ (r1 - s11 * first - s12 * last))
        q2 = float(tangent_out @ (r2 - s12 * first - s22 * last))
        cross = s12 * float(tangent_in @ tangent_out)
        det = s11 * s22 - cross * cross
        if abs(det) < tiny:
            length_in = length_out = float("nan")
        else:
            length_in = (s22 * q1 - cross * q2) / det
            length_out = (s11 * q2 - cross * q1) / det
        return np.array(
            [
                first,
                _handle(length_in, tangent_in, first, chord, limit),
                _handle(length_out, tangent_out, last, chord, limit),
                last,
            ]
        )
    if tangent_in is not None:
        # smooth start (one unknown length), free end handle (two unknowns)
        q1 = r1 - s11 * first
        q2 = r2 - s12 * first
        det = s11 - s12 * s12 / max(s22, tiny)
        length = (
            (float(tangent_in @ q1) - s12 * float(tangent_in @ q2) / max(s22, tiny)) / det
            if abs(det) > tiny
            else float("nan")
        )
        start = _handle(length, tangent_in, first, chord, limit)
        end = (r2 - s12 * start) / max(s22, tiny)
        return np.array([first, start, end, last])
    assert tangent_out is not None
    q1 = r1 - s12 * last
    q2 = r2 - s22 * last
    det = s22 - s12 * s12 / max(s11, tiny)
    length = (
        (float(tangent_out @ q2) - s12 * float(tangent_out @ q1) / max(s11, tiny)) / det
        if abs(det) > tiny
        else float("nan")
    )
    end = _handle(length, tangent_out, last, chord, limit)
    start = (r1 - s12 * end) / max(s11, tiny)
    return np.array([first, start, end, last])


def _reparameterise(curve: Curve, points: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Move each sample's parameter towards its nearest point on the curve."""
    a, b, c, d = _power_basis(curve)
    for _ in range(2):
        t = u[:, None]
        delta = ((a * t + b) * t + c) * t + d - points
        d1 = (3 * a * t + 2 * b) * t + c
        d2 = 6 * a * t + 2 * b
        numerator = np.einsum("ij,ij->i", delta, d1)
        denominator = np.einsum("ij,ij->i", d1, d1) + np.einsum("ij,ij->i", delta, d2)
        safe = np.where(np.abs(denominator) > 1e-12, denominator, 1.0)
        u = np.clip(u - numerator / safe, 0, 1)
    u[0], u[-1] = 0, 1
    return np.maximum.accumulate(u)


def _fit_one(
    points: np.ndarray,
    weights: np.ndarray,
    tangent_in: np.ndarray | None,
    tangent_out: np.ndarray | None,
    tolerance: float | None = None,
) -> tuple[Curve, float, int]:
    """Fit one cubic; return it with its weighted worst error and that sample's index.

    With a tolerance the search stops at the first fit that is good enough, and gives up
    early on a fit that is clearly out of reach.
    """
    if len(points) < 4:
        first, last = points[0], points[-1]
        third = float(np.linalg.norm(last - first)) / 3
        handle_in = first + (tangent_in * third if tangent_in is not None else (last - first) / 3)
        handle_out = last + (tangent_out * third if tangent_out is not None else (first - last) / 3)
        return np.array([first, handle_in, handle_out, last]), 0.0, 0
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    path_length = float(steps.sum())
    u = np.concatenate([[0.0], np.cumsum(steps)]) / path_length
    best: tuple[Curve, float, int] | None = None
    stalled = 0
    for iteration in range(_FIT_ITERATIONS):
        curve = _solve(points, u, tangent_in, tangent_out, path_length)
        u = _reparameterise(curve, points, u)
        gap = bezier(curve, u) - points
        errors = np.sqrt(np.einsum("ij,ij->i", gap, gap)) * weights
        worst = int(np.argmax(errors))
        error = float(errors[worst])
        if best is None or error < best[1]:
            stalled = stalled + 1 if best is not None and error > 0.97 * best[1] else 0
            best = (curve, error, worst)
        else:
            stalled += 1
        if tolerance is not None and best[1] <= tolerance:
            break
        if stalled >= 2:
            break
        if tolerance is not None and iteration >= 3 and best[1] > _HOPELESS_FACTOR * tolerance:
            break
    assert best is not None
    return best


def _centre_tangent(points: np.ndarray, index: int) -> np.ndarray:
    low = max(index - _TANGENT_WINDOW, 0)
    high = min(index + _TANGENT_WINDOW, len(points) - 1)
    direction = points[high] - points[low]
    return direction / (np.linalg.norm(direction) + 1e-12)


def _split_fit(  # noqa: PLR0913 - recursion carries the span and its offset.
    points: np.ndarray,
    weights: np.ndarray,
    tangent_in: np.ndarray | None,
    tangent_out: np.ndarray | None,
    tolerance: float,
    min_samples: int,
    offset: int = 0,
) -> list[_Segment]:
    """Fit top-down: split at the worst sample until every piece is within tolerance."""
    curve, error, worst = _fit_one(points, weights, tangent_in, tangent_out, tolerance)
    if error <= tolerance or len(points) < 2 * min_samples + 2:
        return [_Segment(offset, offset + len(points) - 1, curve, tangent_in, tangent_out)]
    split = int(np.clip(worst, min_samples, len(points) - 1 - min_samples))
    tangent = _centre_tangent(points, split)
    head = _split_fit(
        points[: split + 1],
        weights[: split + 1],
        tangent_in,
        -tangent,
        tolerance,
        min_samples,
        offset,
    )
    tail = _split_fit(
        points[split:],
        weights[split:],
        tangent,
        tangent_out,
        tolerance,
        min_samples,
        offset + split,
    )
    return head + tail


def _chord(points: np.ndarray, segment: _Segment) -> float:
    return float(np.linalg.norm(points[segment.end] - points[segment.start]))


def _merge(
    points: np.ndarray,
    weights: np.ndarray,
    segments: list[_Segment],
    tolerance: float,
    only_shorter_than: float | None = None,
) -> list[_Segment]:
    """Join neighbouring segments while one curve still fits both."""
    index = 0
    while index < len(segments) - 1:
        left, right = segments[index], segments[index + 1]
        if only_shorter_than is not None and (
            min(_chord(points, left), _chord(points, right)) >= only_shorter_than
        ):
            index += 1
            continue
        window = slice(left.start, right.end + 1)
        curve, error, _ = _fit_one(
            points[window], weights[window], left.tangent_in, right.tangent_out, tolerance
        )
        if error <= tolerance:
            segments[index : index + 2] = [
                _Segment(left.start, right.end, curve, left.tangent_in, right.tangent_out)
            ]
            index = max(index - 1, 0)
        else:
            index += 1
    return segments


def _reduce(  # noqa: PLR0913 - mirrors _merge plus the node-spacing bound.
    points: np.ndarray,
    weights: np.ndarray,
    segments: list[_Segment],
    tolerance: float,
    min_samples: int,
    only_shorter_than: float | None = None,
) -> list[_Segment]:
    """Replace three neighbouring segments by two when a better-placed node allows it."""
    index = 0
    while index < len(segments) - 2:
        first, middle, last = segments[index : index + 3]
        low, high = first.start + min_samples, last.end - min_samples
        skip = high <= low or (
            only_shorter_than is not None
            and min(_chord(points, s) for s in (first, middle, last)) >= only_shorter_than
        )
        if skip:
            index += 1
            continue
        best: tuple[float, int, Curve, Curve, np.ndarray] | None = None
        for node in np.unique(np.linspace(low, high, _NODE_CANDIDATES).round().astype(int)):
            tangent = _centre_tangent(points, int(node))
            head = slice(first.start, node + 1)
            curve_a, error_a, _ = _fit_one(
                points[head], weights[head], first.tangent_in, -tangent, tolerance
            )
            if error_a > tolerance:
                continue
            tail = slice(node, last.end + 1)
            curve_b, error_b, _ = _fit_one(
                points[tail], weights[tail], tangent, last.tangent_out, tolerance
            )
            if error_b > tolerance:
                continue
            if best is None or max(error_a, error_b) < best[0]:
                best = (max(error_a, error_b), int(node), curve_a, curve_b, tangent)
        if best is None:
            index += 1
            continue
        _, node, curve_a, curve_b, tangent = best
        segments[index : index + 3] = [
            _Segment(first.start, node, curve_a, first.tangent_in, -tangent),
            _Segment(node, last.end, curve_b, tangent, last.tangent_out),
        ]
        index = max(index - 2, 0)
    return segments


def fit_span(
    points: np.ndarray,
    weights: np.ndarray,
    tangent_in: np.ndarray | None,
    tangent_out: np.ndarray | None,
    options: FitOptions,
) -> tuple[list[Curve], float]:
    """Fit one span of samples; return its curves and the worst weighted error in px."""
    tolerance = options.tolerance_px
    min_samples = max(int(round(options.min_node_spacing_px / SAMPLE_STEP_PX)), 2)
    segments = _split_fit(points, weights, tangent_in, tangent_out, tolerance, min_samples)
    segments = _merge(points, weights, segments, tolerance)
    segments = _reduce(points, weights, segments, tolerance, min_samples)
    segments = _merge(points, weights, segments, tolerance)
    if options.short_segment_relax > 1:
        relaxed = tolerance * options.short_segment_relax
        segments = _merge(points, weights, segments, relaxed, options.short_segment_px)
        segments = _reduce(
            points, weights, segments, relaxed, min_samples, options.short_segment_px
        )
    worst = 0.0
    curves: list[Curve] = []
    for segment in segments:
        window = slice(segment.start, segment.end + 1)
        curve, error, _ = _fit_one(
            points[window], weights[window], segment.tangent_in, segment.tangent_out
        )
        curves.append(curve)
        worst = max(worst, error)
    return curves, worst


def loop_tangent(points: np.ndarray, index: int) -> np.ndarray:
    """Unit tangent of a closed sample loop at ``index``."""
    ahead = np.take(points, index + _TANGENT_WINDOW, axis=0, mode="wrap")
    behind = np.take(points, index - _TANGENT_WINDOW, axis=0, mode="wrap")
    direction = ahead - behind
    return direction / (np.linalg.norm(direction) + 1e-12)
