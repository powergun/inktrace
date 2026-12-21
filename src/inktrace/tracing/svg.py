"""Write traced shapes as a small, hand-editable SVG document."""

from __future__ import annotations

import collections.abc as cabc
import xml.sax.saxutils as saxutils

import numpy as np

GROUP_ID = "artwork"


def default_shape_id(region: int) -> str:
    """Return the id a shape carries until someone names it."""
    return f"shape-{region}"


def _number(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _point(point: np.ndarray) -> str:
    return f"{_number(float(point[0]))} {_number(float(point[1]))}"


def subpath_data(curves: cabc.Sequence[np.ndarray]) -> str:
    """Render one closed chain of cubics as absolute path commands."""
    parts = [f"M{_point(curves[0][0])}"]
    for curve in curves:
        parts.append(f"C{_point(curve[1])} {_point(curve[2])} {_point(curve[3])}")
    parts.append("Z")
    return "".join(parts)


def write_svg(  # noqa: PLR0913 - one flat description of the document.
    *,
    title: str,
    width: int,
    height: int,
    ink_color: str,
    shapes: cabc.Sequence[tuple[int, cabc.Sequence[cabc.Sequence[np.ndarray]], cabc.Sequence[int]]],
    names: cabc.Mapping[int, str],
) -> str:
    """Compose the document.

    ``shapes`` lists every drawn ink shape as (region, subpaths, cut-out regions): the
    subpaths are the ink outline(s) first, then one per cut-out in the given order.
    """
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">',
        f"  <title>{saxutils.escape(title)}</title>",
        "  <!--",
        f"    Vector trace on the source's own {width} x {height} px grid (overlays it 1:1).",
        "    One colour on a transparent background: paper areas inside the art are cut-outs.",
        f'    Recolour by changing the fill on the "{GROUP_ID}" group.',
        "    Corner nodes are true corners; every other node is smooth (collinear handles).",
        "  -->",
        f'  <g id="{GROUP_ID}" fill="{ink_color}">',
    ]
    for region, subpaths, cutouts in shapes:
        shape_id = names.get(region, default_shape_id(region))
        data = [subpath_data(curves) for curves in subpaths]
        if len(data) == 1:
            lines.append(f'    <path id="{shape_id}" d="{data[0]}"/>')
            continue
        if cutouts:
            listed = ", ".join(names.get(cut, default_shape_id(cut)) for cut in cutouts)
            lines.append(
                f"    <!-- {shape_id}: the outer silhouette comes first, "
                f"then these cut-outs in order: {listed} -->"
            )
        joined = "\n         ".join(data)
        lines.append(f'    <path id="{shape_id}" fill-rule="evenodd"\n      d="{joined}"/>')
    lines += ["  </g>", "</svg>"]
    return "\n".join(lines) + "\n"
