"""Prove the deterministic layer alone: no model, no runtime."""

from __future__ import annotations

import io
import pathlib
import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest
from PIL import Image

import inktrace.tracing.outline as outline
import inktrace.tracing.raster as raster
import inktrace.tracing.source as source_image
import inktrace.tracing.tracer as tracing
import inktrace_testing

BULL = pathlib.Path(__file__).parent / "testdata" / "bull.png"
DEFAULT_OPTIONS = outline.OutlineOptions(
    tolerance_px=0.14, smoothing_px=0.35, corner_angle_deg=58.0, sharpen_corners=True
)


def _line(start: tuple[float, float], end: tuple[float, float]) -> np.ndarray:
    a, b = np.array(start, float), np.array(end, float)
    return np.array([a, a + (b - a) / 3, a + 2 * (b - a) / 3, b])


def _polygon(points: list[tuple[float, float]]) -> list[np.ndarray]:
    return [_line(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]


def test_rasteriser_gives_exact_coverage_for_a_rectangle() -> None:
    rectangle = _polygon([(10.25, 10.5), (30.75, 10.5), (30.75, 20.25), (10.25, 20.25)])
    coverage = raster.coverage([[rectangle]], 40, 30)
    assert coverage.sum() == pytest.approx(20.5 * 9.75, abs=1e-4)
    assert coverage[10, 10] == pytest.approx(0.75 * 0.5, abs=1e-5)
    assert coverage[10, 15] == pytest.approx(0.5, abs=1e-5)
    assert coverage[15, 15] == pytest.approx(1.0, abs=1e-5)
    assert coverage[5, 5] == 0.0


def test_rasteriser_cuts_holes_inside_a_path_and_overlays_separate_paths() -> None:
    outer = _polygon([(2, 2), (38, 2), (38, 28), (2, 28)])
    hole = _polygon([(10, 8), (10, 20), (30, 20), (30, 8)])
    island = _polygon([(15, 11), (25, 11), (25, 17), (15, 17)])
    ring = raster.coverage([[outer, hole]], 40, 30)
    assert ring.sum() == pytest.approx(36 * 26 - 20 * 12, abs=1e-3)
    both = raster.coverage([[outer, hole], [island]], 40, 30)
    assert both.sum() == pytest.approx(36 * 26 - 20 * 12 + 10 * 6, abs=1e-3)


def test_self_intersection_count_finds_a_bow_tie() -> None:
    square = _polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    bow_tie = _polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    assert raster.self_intersections(square) == 0
    assert raster.self_intersections(bow_tie) == 1


def test_source_numbers_regions_and_flags_dust() -> None:
    source = source_image.SourceImage.from_image(inktrace_testing.badge_image(), "badge.png")
    kinds = [(region.kind, region.parent, region.speck) for region in source.regions]
    assert kinds == [
        ("ink", None, False),  # the disc
        ("cutout", 0, False),  # its square hole
        ("ink", None, False),  # the triangle
        ("ink", None, True),  # the stray pixel
    ]
    assert source.ink_color == "#000000"
    disc = source.regions[0]
    assert disc.bbox == pytest.approx((8, 22, 68, 82), abs=0.5)


def test_source_accepts_light_ink_on_dark_paper() -> None:
    inverted = Image.eval(inktrace_testing.badge_image(), lambda value: 255 - value)
    source = source_image.SourceImage.from_image(inverted, "inverted.png")
    assert [region.kind for region in source.regions[:3]] == ["ink", "cutout", "ink"]
    assert source.ink_color == "#ffffff"


def test_source_rejects_pictures_that_are_not_two_tone() -> None:
    ramp = Image.fromarray(np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1)), mode="L")
    with pytest.raises(source_image.SourceError, match="two-tone"):
        source_image.SourceImage.from_image(ramp, "ramp.png")
    with pytest.raises(source_image.SourceError, match="single tone"):
        source_image.SourceImage.from_image(Image.new("L", (64, 64), 255), "blank.png")


def test_source_rejects_files_that_are_not_png(tmp_path: pathlib.Path) -> None:
    buffer = io.BytesIO()
    inktrace_testing.badge_image().save(buffer, format="BMP")
    with pytest.raises(source_image.SourceError, match="not a PNG"):
        source_image.SourceImage.from_bytes(buffer.getvalue(), "badge.png")
    with pytest.raises(source_image.SourceError, match="cannot read"):
        source_image.SourceImage.load(tmp_path / "missing.png")


def test_trace_follows_the_pixels_with_few_nodes() -> None:
    source = source_image.SourceImage.from_image(inktrace_testing.badge_image(), "badge.png")
    tracer = tracing.Tracer(source)
    trace = tracer.trace(DEFAULT_OPTIONS, hidden=[3])

    assert trace.fidelity.pixel_agreement >= 0.998
    assert trace.fidelity.edge_p99_px <= 0.35
    assert trace.self_intersections == 0
    assert trace.missing_shapes == ()
    assert [shape.region for shape in trace.shapes] == [0, 2]
    disc, triangle = trace.shapes
    assert disc.cutouts == (1,)
    assert len(disc.subpaths[0]) <= 6  # a circle needs only a handful of smooth nodes
    assert len(disc.subpaths[1]) == 4  # the square hole keeps its four corners
    assert len(triangle.subpaths[0]) == 3
    assert trace.corners == 7


def test_trace_is_memoised_and_hidden_shapes_leave_the_picture() -> None:
    source = source_image.SourceImage.from_image(inktrace_testing.badge_image(), "badge.png")
    tracer = tracing.Tracer(source)
    first = tracer.trace(DEFAULT_OPTIONS, hidden=[3])
    assert tracer.trace(DEFAULT_OPTIONS, hidden=[3]) is first

    without_triangle = tracer.trace(DEFAULT_OPTIONS, hidden=[2, 3])
    assert [shape.region for shape in without_triangle.shapes] == [0]
    assert without_triangle.fidelity.pixel_agreement < first.fidelity.pixel_agreement

    filled_hole = tracer.trace(DEFAULT_OPTIONS, hidden=[1, 3])
    assert filled_hole.shapes[0].cutouts == ()


def test_svg_is_well_formed_and_carries_names() -> None:
    source = source_image.SourceImage.from_image(inktrace_testing.badge_image(), "badge.png")
    tracer = tracing.Tracer(source)
    trace = tracer.trace(DEFAULT_OPTIONS, hidden=[3])
    document = tracer.svg(trace, {0: "disc", 1: "window"}, "badge")
    root = ElementTree.fromstring(document)
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    assert root.get("viewBox") == "0 0 96 96"
    paths = root.findall(".//svg:path", namespace)
    assert [path.get("id") for path in paths] == ["disc", "shape-2"]
    assert paths[0].get("fill-rule") == "evenodd"
    assert "cut-outs in order: window" in document
    assert set(c for c in paths[1].get("d", "") if c.isalpha()) == {"M", "C", "Z"}


@pytest.mark.skipif(not BULL.exists(), reason="bull.png regression image is not present")
def test_bull_regression_matches_the_hand_tuned_trace() -> None:
    tracer = tracing.Tracer(source_image.SourceImage.load(BULL))
    trace = tracer.trace(DEFAULT_OPTIONS)
    assert 100 <= trace.nodes <= 135
    assert 22 <= trace.corners <= 26
    assert trace.fidelity.pixel_agreement >= 0.998
    assert trace.self_intersections == 0
    assert [shape.region for shape in trace.shapes] == [0, 4, 5]
