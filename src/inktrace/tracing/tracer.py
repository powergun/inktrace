"""Trace one source deterministically and remember what was already traced.

Tracing is a pure function of the source pixels, the outline options, and the set of
hidden shapes. The Sergent runtime applies a Patch once in the dry-run and again at
commit, so results are memoised: each distinct request is computed once.
"""

from __future__ import annotations

import collections
import collections.abc as cabc
import dataclasses

import numpy as np

import inktrace.tracing.outline as outline
import inktrace.tracing.raster as raster
import inktrace.tracing.source as source_image
import inktrace.tracing.svg as svg_writer

_CACHE_SIZE = 24


@dataclasses.dataclass(frozen=True)
class DrawnShape:
    """One ink shape as it is drawn: its outline(s), then its visible cut-outs."""

    region: int
    subpaths: tuple[tuple[np.ndarray, ...], ...]
    cutouts: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class Trace:
    """The complete deterministic result for one request."""

    shapes: tuple[DrawnShape, ...]
    nodes: int
    corners: int
    worst_fit_px: float
    self_intersections: int
    missing_shapes: tuple[int, ...]
    fidelity: raster.Fidelity


@dataclasses.dataclass(frozen=True)
class _Fitted:
    outlines: tuple[outline.Outline, ...]
    crossings: tuple[int, ...]


class Tracer:
    """Own one source image and serve memoised traces of it."""

    def __init__(self, source: source_image.SourceImage) -> None:
        self.source = source
        self._edge_distance: np.ndarray | None = None
        self._fitted: collections.OrderedDict[outline.OutlineOptions, _Fitted] = (
            collections.OrderedDict()
        )
        self._traces: collections.OrderedDict[
            tuple[outline.OutlineOptions, frozenset[int]], Trace
        ] = collections.OrderedDict()

    def trace(self, options: outline.OutlineOptions, hidden: cabc.Iterable[int] = ()) -> Trace:
        """Return the trace for these options with the given shapes left out."""
        key = (options, frozenset(hidden))
        cached = self._traces.get(key)
        if cached is not None:
            self._traces.move_to_end(key)
            return cached
        result = self._assemble(self._fit(options), key[1])
        self._traces[key] = result
        while len(self._traces) > _CACHE_SIZE:
            self._traces.popitem(last=False)
        return result

    def svg(self, trace: Trace, names: cabc.Mapping[int, str], title: str) -> str:
        """Write a trace as an SVG document with the given shape names."""
        source = self.source
        return svg_writer.write_svg(
            title=title,
            width=source.width,
            height=source.height,
            ink_color=source.ink_color,
            shapes=[(shape.region, shape.subpaths, shape.cutouts) for shape in trace.shapes],
            names=names,
        )

    def coverage(self, trace: Trace, scale: float = 1.0) -> np.ndarray:
        """Render a trace's ink coverage at the given scale."""
        return raster.coverage(_paths(trace), self.source.width, self.source.height, scale)

    def _fit(self, options: outline.OutlineOptions) -> _Fitted:
        cached = self._fitted.get(options)
        if cached is not None:
            self._fitted.move_to_end(options)
            return cached
        outlines = tuple(outline.fit_outlines(self.source, options))
        crossings = tuple(raster.self_intersections(list(item.curves)) for item in outlines)
        fitted = _Fitted(outlines, crossings)
        self._fitted[options] = fitted
        while len(self._fitted) > _CACHE_SIZE:
            self._fitted.popitem(last=False)
        return fitted

    def _assemble(self, fitted: _Fitted, hidden: frozenset[int]) -> Trace:
        regions = self.source.regions
        drawn_cache: dict[int, bool] = {}

        def drawn(index: int) -> bool:
            if index not in drawn_cache:
                region = regions[index]
                if index in hidden:
                    value = False
                elif region.kind == "cutout":
                    value = region.parent is not None and drawn(region.parent)
                else:
                    holder = regions[region.parent] if region.parent is not None else None
                    swallowed = (
                        holder is not None
                        and holder.index in hidden
                        and holder.parent is not None
                        and drawn(holder.parent)
                    )
                    value = not swallowed
                drawn_cache[index] = value
            return drawn_cache[index]

        by_region: dict[int, list[int]] = {}
        for position, item in enumerate(fitted.outlines):
            by_region.setdefault(item.region, []).append(position)

        shapes: list[DrawnShape] = []
        nodes = corners = crossings = 0
        worst = 0.0
        missing: list[int] = []
        for region in regions:
            if not drawn(region.index):
                continue
            if region.index not in by_region:
                missing.append(region.index)
                continue
            if region.kind != "ink":
                continue
            members = list(by_region[region.index])
            cutouts = [
                other.index
                for other in regions
                if other.kind == "cutout"
                and other.parent == region.index
                and drawn(other.index)
                and other.index in by_region
            ]
            positions = members + [p for cut in cutouts for p in by_region[cut]]
            cutout_ids = [cut for cut in cutouts for _ in by_region[cut]]
            for position in positions:
                item = fitted.outlines[position]
                nodes += len(item.curves)
                corners += sum(item.corner_starts)
                crossings += fitted.crossings[position]
                worst = max(worst, item.worst_fit_px)
            shapes.append(
                DrawnShape(
                    region=region.index,
                    subpaths=tuple(fitted.outlines[p].curves for p in positions),
                    cutouts=tuple(cutout_ids),
                )
            )
        if self._edge_distance is None:
            self._edge_distance = self.source.edge_distance_px()
        fidelity = raster.measure(
            self.source,
            [[list(subpath) for subpath in shape.subpaths] for shape in shapes],
            self._edge_distance,
        )
        return Trace(
            shapes=tuple(shapes),
            nodes=nodes,
            corners=corners,
            worst_fit_px=round(worst, 3),
            self_intersections=crossings,
            missing_shapes=tuple(missing),
            fidelity=fidelity,
        )


def _paths(trace: Trace) -> list[raster.Path]:
    return [[list(subpath) for subpath in shape.subpaths] for shape in trace.shapes]
