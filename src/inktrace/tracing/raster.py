"""Rasterise fitted outlines in-process and measure them against the source.

The rasteriser needs no SVG renderer, so measuring works wherever NumPy does. Coverage
is exact along x and averaged over sub-scanlines along y, with the even-odd fill rule
inside one path and ordinary overlay between paths: the same picture an SVG renderer
draws for the file this package writes.
"""

from __future__ import annotations

import dataclasses

import numpy as np

import inktrace.tracing.fitting as fitting
import inktrace.tracing.source as source_image

_SUB_SCANLINES = 16
_MAX_FLATTEN_STEPS = 96
_CHECK_STEPS = 10
_INTERSECTION_CHUNK = 256

Path = list[list[np.ndarray]]
"""One SVG path: a list of closed subpaths, each a list of (4, 2) cubic curves."""


@dataclasses.dataclass(frozen=True)
class Fidelity:
    """How far a rendered trace is from the source pixels."""

    pixel_agreement: float
    mismatched_px: int
    mean_abs_diff: float
    max_abs_diff: int
    edge_p99_px: float
    edge_max_px: float
    edge_max_at: tuple[float, float]


def flatten(curves: list[np.ndarray], scale: float = 1.0, steps: int | None = None) -> np.ndarray:
    """Turn a closed chain of cubics into one polygon, in output pixels."""
    pieces = []
    for curve in curves:
        if steps is None:
            length = float(np.sum(np.linalg.norm(np.diff(curve, axis=0), axis=1))) * scale
            count = int(np.clip(np.ceil(length * 1.5) + 2, 6, _MAX_FLATTEN_STEPS))
        else:
            count = steps
        u = np.linspace(0, 1, count, endpoint=False)
        pieces.append(fitting.bezier(curve, u))
    return np.vstack(pieces) * scale


def coverage(paths: list[Path], width: int, height: int, scale: float = 1.0) -> np.ndarray:
    """Ink coverage (0..1) of every output pixel for the given paths."""
    out_w, out_h = int(round(width * scale)), int(round(height * scale))
    total_clear = np.ones((out_h, out_w), dtype=np.float32)
    for path in paths:
        polygons = [flatten(subpath, scale) for subpath in path]
        total_clear *= 1.0 - _even_odd_coverage(polygons, out_w, out_h)
    return 1.0 - total_clear


def _even_odd_coverage(polygons: list[np.ndarray], width: int, height: int) -> np.ndarray:
    starts = np.vstack(polygons)
    ends = np.vstack([np.roll(polygon, -1, axis=0) for polygon in polygons])
    x0, y0, x1, y1 = starts[:, 0], starts[:, 1], ends[:, 0], ends[:, 1]
    sub = _SUB_SCANLINES
    # sub-scanline k samples y = (k + 0.5) / sub; an edge owns [y_low, y_high)
    low = np.ceil(np.minimum(y0, y1) * sub - 0.5).astype(np.int64)
    high = np.ceil(np.maximum(y0, y1) * sub - 0.5).astype(np.int64)
    low = np.clip(low, 0, height * sub)
    high = np.clip(high, 0, height * sub)
    counts = np.maximum(high - low, 0)
    if counts.sum() == 0:
        return np.zeros((height, width), dtype=np.float32)
    edge = np.repeat(np.arange(len(counts)), counts)
    firsts = np.cumsum(counts) - counts
    line = low[edge] + (np.arange(counts.sum()) - firsts[edge])
    y = (line + 0.5) / sub
    slope = (x1[edge] - x0[edge]) / (y1[edge] - y0[edge])
    x = np.clip(x0[edge] + (y - y0[edge]) * slope, 0.0, float(width))

    order = np.lexsort((x, line))
    line, x = line[order], x[order]
    line_start = np.concatenate([[True], line[1:] != line[:-1]])
    rank = np.arange(len(line)) - np.maximum.accumulate(
        np.where(line_start, np.arange(len(line)), 0)
    )
    sign = np.where(rank % 2 == 0, 1.0, -1.0) / sub  # enter the shape, then leave it

    column = np.floor(x).astype(np.int64)
    fraction = x - column
    row = line // sub
    accumulator = np.zeros((height, width + 2), dtype=np.float64)
    np.add.at(accumulator, (row, column), sign * (1.0 - fraction))
    np.add.at(accumulator, (row, column + 1), sign * fraction)
    filled = np.cumsum(accumulator, axis=1)[:, :width]
    return np.clip(filled, 0.0, 1.0).astype(np.float32)


def measure(
    source: source_image.SourceImage,
    paths: list[Path],
    edge_distance_px: np.ndarray,
) -> Fidelity:
    """Compare the rendered paths with the source at its own size and on the fine grid."""
    rendered = 255.0 * (1.0 - coverage(paths, source.width, source.height))
    difference = np.abs(rendered - source.gray)
    threshold = source_image.INK_THRESHOLD
    mismatch = (rendered < threshold) != (source.gray < threshold)

    up = source_image.UPSAMPLE
    fine = coverage(paths, source.width, source.height, scale=up) >= 0.5
    source_fine = source.field[1:-1, 1:-1] < threshold
    off = fine != source_fine
    if off.any():
        deviation = edge_distance_px[off]
        worst = int(np.argmax(deviation))
        rows, cols = np.nonzero(off)
        edge_max = float(deviation[worst])
        edge_p99 = float(np.percentile(deviation, 99))
        edge_at = (
            round(float(cols[worst] + 0.5) / up, 1),
            round(float(rows[worst] + 0.5) / up, 1),
        )
    else:
        edge_max, edge_p99, edge_at = 0.0, 0.0, (0.0, 0.0)
    return Fidelity(
        pixel_agreement=round(1.0 - float(mismatch.mean()), 5),
        mismatched_px=int(mismatch.sum()),
        mean_abs_diff=round(float(difference.mean()), 3),
        max_abs_diff=int(round(float(difference.max()))),
        edge_p99_px=round(edge_p99, 3),
        edge_max_px=round(edge_max, 3),
        edge_max_at=edge_at,
    )


def self_intersections(curves: list[np.ndarray]) -> int:
    """Count the places where one closed outline crosses itself."""
    polygon = flatten(curves, steps=_CHECK_STEPS)
    a = polygon
    b = np.roll(polygon, -1, axis=0)
    count = len(a)
    d = b - a
    crossings = 0
    for start in range(0, count, _INTERSECTION_CHUNK):
        rows = np.arange(start, min(start + _INTERSECTION_CHUNK, count))
        # orientation of every segment's ends relative to each segment in this chunk
        rel_a = a[None, :, :] - a[rows, None, :]
        rel_b = b[None, :, :] - a[rows, None, :]
        side_a = d[rows, None, 0] * rel_a[..., 1] - d[rows, None, 1] * rel_a[..., 0]
        side_b = d[rows, None, 0] * rel_b[..., 1] - d[rows, None, 1] * rel_b[..., 0]
        back_a = d[None, :, 0] * (-rel_a[..., 1]) - d[None, :, 1] * (-rel_a[..., 0])
        rel_end = b[rows, None, :] - a[None, :, :]
        back_b = d[None, :, 0] * rel_end[..., 1] - d[None, :, 1] * rel_end[..., 0]
        proper = (side_a * side_b < 0) & (back_a * back_b < 0)
        other = np.arange(count)[None, :]
        gap = np.abs(other - rows[:, None])
        neighbours = (gap <= 1) | (gap >= count - 1)
        proper &= ~neighbours & (other > rows[:, None])
        crossings += int(proper.sum())
    return crossings
