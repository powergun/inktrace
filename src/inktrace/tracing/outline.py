"""Turn a source's ink edges into fitted curve outlines.

Pipeline for one set of options: optional pre-smoothing, sub-pixel contour extraction,
matching each contour to its numbered source region, corner detection, corner
restoration, and curve fitting between corners.
"""

from __future__ import annotations

import dataclasses

import contourpy
import numpy as np
from scipy import ndimage

import inktrace.tracing.fitting as fitting
import inktrace.tracing.source as source_image

_STEP = fitting.SAMPLE_STEP_PX
_UP = source_image.UPSAMPLE
_THRESHOLD = source_image.INK_THRESHOLD

_CORNER_WINDOW_PX = 1.4
_CORNER_ZONE_PX = 1.0
_CORNER_EDGE_PX = 2.0
_CORNER_MAX_SHIFT_PX = 2.5
_CORNER_INK_RADIUS_PX = 2.5
_CORNER_SOFT_PX = 1.5
_CORNER_MIN_WEIGHT = 0.5
_MIN_CONTOUR_AREA_PX = 0.25
_TONE_PROBE_PX = 0.25
_PROBE_OFFSETS_PX = (0.125, 0.25, 0.5)
_PROBE_COUNT = 64


@dataclasses.dataclass(frozen=True)
class OutlineOptions:
    """Choose how closely and how sharply the outlines follow the pixels."""

    tolerance_px: float
    smoothing_px: float
    corner_angle_deg: float
    sharpen_corners: bool


@dataclasses.dataclass(frozen=True)
class Outline:
    """One closed, fitted outline of a source region.

    ``curves`` chain end to start and close on themselves. ``corner_starts[i]`` is true
    when curve ``i`` begins at a corner node; every other node is smooth. Ink outlines
    run clockwise on screen and cut-outs counter-clockwise.
    """

    region: int
    curves: tuple[np.ndarray, ...]
    corner_starts: tuple[bool, ...]
    worst_fit_px: float


def fit_outlines(source: source_image.SourceImage, options: OutlineOptions) -> list[Outline]:
    """Extract and fit every outline that belongs to a numbered source region."""
    field = source.field
    if options.smoothing_px > 0:
        core = ndimage.gaussian_filter(field[1:-1, 1:-1], options.smoothing_px * _UP)
        field = np.pad(core, 1, constant_values=255.0)
    # ink the pixels hold around a point beyond what the hard threshold keeps
    excess = np.clip((255.0 - field) / 255.0, 0.0, 1.0) - (field < _THRESHOLD)
    fit_options = fitting.FitOptions(tolerance_px=options.tolerance_px)

    outlines: list[Outline] = []
    generator = contourpy.contour_generator(z=field, line_type=contourpy.LineType.Separate)
    for line in generator.lines(_THRESHOLD):
        points = (np.asarray(line, dtype=np.float64) - 1 + 0.5) / _UP
        if len(points) < 4 or not np.allclose(points[0], points[-1]):
            continue
        points = points[:-1]
        if abs(_signed_area(points)) < _MIN_CONTOUR_AREA_PX:
            continue
        samples = _resample_closed(points)
        region = _owning_region(samples, field, source)
        if region is None:
            continue
        wants_clockwise = source.regions[region].kind == "ink"
        if (_signed_area(samples) > 0) != wants_clockwise:
            samples = samples[::-1].copy()
        curves, corner_starts, worst = _fit_closed(samples, options, fit_options, excess)
        outlines.append(Outline(region, tuple(curves), tuple(corner_starts), worst))
    outlines.sort(key=lambda outline: outline.region)
    return outlines


def _signed_area(points: np.ndarray) -> float:
    """Shoelace area; positive is clockwise on screen (y runs down)."""
    x, y = points[:, 0], points[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _resample_closed(points: np.ndarray) -> np.ndarray:
    closed = np.vstack([points, points[:1]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(lengths)])
    count = max(int(round(distance[-1] / _STEP)), 8)
    at = np.linspace(0, distance[-1], count, endpoint=False)
    return np.stack(
        [np.interp(at, distance, closed[:, 0]), np.interp(at, distance, closed[:, 1])], axis=1
    )


def _owning_region(
    samples: np.ndarray,
    field: np.ndarray,
    source: source_image.SourceImage,
) -> int | None:
    """Name the source region a contour bounds, or None for an edge the source lacks."""
    window = max(int(round(1.0 / _STEP)), 1)
    tangent = np.roll(samples, -window, axis=0) - np.roll(samples, window, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-12
    inward = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    if _signed_area(samples) < 0:
        inward = -inward
    pick = np.linspace(0, len(samples), min(_PROBE_COUNT, len(samples)), endpoint=False)
    pick = pick.astype(int)

    def sample_position(offset: float) -> tuple[np.ndarray, np.ndarray]:
        probe = samples[pick] + offset * inward[pick]
        return probe[:, 1] * _UP + 0.5, probe[:, 0] * _UP + 0.5

    def sample_index(offset: float) -> tuple[np.ndarray, np.ndarray]:
        row, col = sample_position(offset)
        return (
            np.clip(np.round(row).astype(int), 0, field.shape[0] - 1),
            np.clip(np.round(col).astype(int), 0, field.shape[1] - 1),
        )

    just_inside = ndimage.map_coordinates(
        field, list(sample_position(_TONE_PROBE_PX)), order=1, mode="nearest"
    )
    kind = "ink" if float(np.median(just_inside)) < _THRESHOLD else "cutout"
    votes: dict[int, int] = {}
    for offset in _PROBE_OFFSETS_PX:
        for label in source.region_map[sample_index(offset)]:
            index = int(label)
            if index >= 0 and source.regions[index].kind == kind:
                votes[index] = votes.get(index, 0) + 1
    if not votes:
        return None
    return max(sorted(votes), key=lambda index: votes[index])


def _find_corners(samples: np.ndarray, threshold_deg: float) -> list[int]:
    """Indices where the outline turns more sharply than the threshold."""
    window = max(int(round(_CORNER_WINDOW_PX / _STEP)), 2)
    before = samples - np.roll(samples, window, axis=0)
    after = np.roll(samples, -window, axis=0) - samples
    cosine = np.sum(before * after, axis=1) / (
        np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1) + 1e-12
    )
    turn = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    count = len(samples)
    chosen: list[int] = []
    for index in np.argsort(-turn, kind="stable"):
        if turn[index] < threshold_deg:
            break
        apart = all(
            min(abs(index - other), count - abs(index - other)) > 2 * window for other in chosen
        )
        if apart:
            chosen.append(int(index))
    return sorted(chosen)


def _ink_excess(excess: np.ndarray, point: np.ndarray) -> float:
    """Ink (px^2) the pixels hold near a point that the threshold contour leaves out."""
    centre_col = point[0] * _UP + 0.5
    centre_row = point[1] * _UP + 0.5
    radius = _CORNER_INK_RADIUS_PX * _UP
    col0 = int(max(centre_col - radius - 1, 0))
    col1 = int(min(centre_col + radius + 2, excess.shape[1]))
    row0 = int(max(centre_row - radius - 1, 0))
    row1 = int(min(centre_row + radius + 2, excess.shape[0]))
    rows, cols = np.mgrid[row0:row1, col0:col1]
    near = (cols - centre_col) ** 2 + (rows - centre_row) ** 2 <= radius * radius
    return float(excess[row0:row1, col0:col1][near].sum()) / (_UP * _UP)


def _restored_corner(
    samples: np.ndarray,
    corner: int,
    gap_before: int,
    gap_after: int,
    excess: np.ndarray,
) -> np.ndarray:
    """Undo the rounding that anti-aliasing gives a sharp corner.

    The corner moves towards the meeting point of the two edges beside it, and stops
    where the vector shape holds as much ink around the corner as the pixels do.
    """
    apex = samples[corner].copy()
    zone = int(round(_CORNER_ZONE_PX / _STEP))
    reach = int(round((_CORNER_ZONE_PX + _CORNER_EDGE_PX) / _STEP))
    reach_before = min(reach, gap_before // 2)
    reach_after = min(reach, gap_after // 2)
    if reach_before - zone < 4 or reach_after - zone < 4:
        return apex
    edge_before = np.take(
        samples, np.arange(corner - reach_before, corner - zone + 1), axis=0, mode="wrap"
    )
    edge_after = np.take(
        samples, np.arange(corner + zone, corner + reach_after + 1), axis=0, mode="wrap"
    )

    def line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        centre = points.mean(axis=0)
        return centre, np.linalg.svd(points - centre)[2][0]

    centre_a, direction_a = line(edge_before)
    centre_b, direction_b = line(edge_after)
    system = np.array([direction_a, -direction_b]).T
    if abs(np.linalg.det(system)) < 0.05:
        return apex
    along, _ = np.linalg.solve(system, centre_b - centre_a)
    meeting = centre_a + along * direction_a
    shift = meeting - apex
    distance = float(np.linalg.norm(shift))
    if distance < 1e-6:
        return apex
    if distance > _CORNER_MAX_SHIFT_PX:
        meeting = apex + shift / distance * _CORNER_MAX_SHIFT_PX

    span = min(zone, gap_before // 4, gap_after // 4)
    if span < 1:
        return apex
    before = np.take(samples, np.arange(corner - span, corner), axis=0, mode="wrap")
    after = np.take(samples, np.arange(corner + 1, corner + span + 1), axis=0, mode="wrap")
    rounded = _signed_area(np.vstack([before, apex, after]))
    at_apex = _signed_area(np.vstack([before[:1], apex, after[-1:]])) - rounded
    at_meeting = _signed_area(np.vstack([before[:1], meeting, after[-1:]])) - rounded
    if abs(at_meeting - at_apex) < 1e-6:
        return apex
    share = (_ink_excess(excess, apex) - at_apex) / (at_meeting - at_apex)
    return apex + float(np.clip(share, 0.0, 1.0)) * (meeting - apex)


def _fit_closed(
    samples: np.ndarray,
    options: OutlineOptions,
    fit_options: fitting.FitOptions,
    excess: np.ndarray,
) -> tuple[list[np.ndarray], list[bool], float]:
    """Fit one closed sample loop; return curves, corner flags, and the worst error."""
    count = len(samples)
    corners = _find_corners(samples, options.corner_angle_deg)
    if not corners:
        start = int(np.argmin(samples[:, 1]))  # a smooth loop starts at its top-most point
        ring = np.take(samples, np.arange(start, start + count + 1), axis=0, mode="wrap")
        tangent = fitting.loop_tangent(samples, start)
        loop, error = fitting.fit_span(ring, np.ones(len(ring)), tangent, -tangent, fit_options)
        return loop, [False] * len(loop), error

    total = len(corners)
    gaps = [(corners[(i + 1) % total] - corners[i]) % count or count for i in range(total)]
    zone_px = _CORNER_ZONE_PX if options.sharpen_corners else 0.0
    if options.sharpen_corners:
        nodes = [
            _restored_corner(samples, corners[i], gaps[i - 1], gaps[i], excess)
            for i in range(total)
        ]
    else:
        nodes = [samples[corner].copy() for corner in corners]

    curves: list[np.ndarray] = []
    corner_starts: list[bool] = []
    worst = 0.0
    for i in range(total):
        start, gap = corners[i], gaps[i]
        skip = min(int(round(zone_px / _STEP)), gap // 4)
        span = np.take(
            samples, np.arange(start + skip, start + gap - skip + 1), axis=0, mode="wrap"
        )
        if skip > 0:
            span = np.vstack([nodes[i], span, nodes[(i + 1) % total]])
        else:
            span[0], span[-1] = nodes[i], nodes[(i + 1) % total]
        # samples close to a corner are softened by anti-aliasing, so they count for less
        travelled = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(span, axis=0), axis=1))]
        )
        from_corner = np.minimum(travelled, travelled[-1] - travelled)
        weights = np.clip(
            _CORNER_MIN_WEIGHT
            + (1 - _CORNER_MIN_WEIGHT) * (from_corner - zone_px) / _CORNER_SOFT_PX,
            _CORNER_MIN_WEIGHT,
            1.0,
        )
        fitted, error = fitting.fit_span(span, weights, None, None, fit_options)
        worst = max(worst, error)
        curves.extend(fitted)
        corner_starts.extend([True] + [False] * (len(fitted) - 1))
    return curves, corner_starts, worst
