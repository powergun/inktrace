"""Project a trace Scene for the model: one comparison picture, one text block, one MindBuf.

The picture is the direct projection of the Scene. The text carries the facts a picture
cannot show (settings, measurements, limits, shape numbers). The MindBuf carries what
the committed Scene cannot hold: which settings earlier rounds tried, and the one
proposal that was last rejected.
"""

from __future__ import annotations

import dataclasses
import io
import typing

import numpy as np
import sergent_py as sergent
from PIL import Image, ImageDraw, ImageFont

import inktrace.scene as trace_scene
import inktrace.tracing.tracer as tracing

TILE_MAX_PX = 512
MAX_PNG_BYTES = 900_000
MAX_LISTED_SHAPES = 60
MAX_MINDBUF_LINES = 5
MAX_REJECTION_CHARS = 400

_CAPTION_PX = 20
_GUTTER_PX = 8
_DIFFERENCE_GAIN = 4.0
_CAPTIONS = (
    "source",
    "vector trace",
    "difference: red = extra ink, blue = missing ink",
    "shape numbers: red = ink, blue = cut-out, x = discarded",
)


class SceneViewer(typing.Protocol):
    """Render the comparison picture a model observes for one Scene."""

    def compose(self, scene: trace_scene.TraceScene) -> bytes:
        """Return one PNG that shows the source, the trace, and how they differ."""
        ...


class ComparisonViewer:
    """Compose the four-tile comparison picture from the tracer's own renderer."""

    def __init__(self, tracer: tracing.Tracer) -> None:
        self.tracer = tracer

    def compose(self, scene: trace_scene.TraceScene) -> bytes:
        """Render the picture, shrinking it until it fits the model-input size bound."""
        tile_max = TILE_MAX_PX
        while True:
            png = self._compose_at(scene, tile_max)
            if len(png) <= MAX_PNG_BYTES or tile_max <= 128:
                return png
            tile_max = int(tile_max * 0.75)

    def _compose_at(self, scene: trace_scene.TraceScene, tile_max: int) -> bytes:
        source = self.tracer.source
        trace = self.tracer.trace(scene.settings.options(), scene.hidden())
        scale = tile_max / max(source.width, source.height)
        size = (int(round(source.width * scale)), int(round(source.height * scale)))
        resample = Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.BOX

        source_tile = _gray_image(source.gray).resize(size, Image.Resampling.BICUBIC).convert("RGB")
        vector_gray = 255.0 * (1.0 - self.tracer.coverage(trace, scale))
        vector_tile = _gray_image(vector_gray).resize(size).convert("RGB")

        native = 255.0 * (1.0 - self.tracer.coverage(trace))
        difference_tile = _difference_image(native, source.gray).resize(size, resample)

        map_tile = _gray_image(255.0 - 0.22 * (255.0 - vector_gray)).resize(size).convert("RGB")
        _draw_shape_numbers(map_tile, scene, scale)

        tiles = (source_tile, vector_tile, difference_tile, map_tile)
        cell_w, cell_h = size[0], size[1] + _CAPTION_PX
        sheet = Image.new(
            "RGB", (2 * cell_w + 3 * _GUTTER_PX, 2 * cell_h + 3 * _GUTTER_PX), "white"
        )
        draw = ImageDraw.Draw(sheet)
        font = _font(13)
        for position, (tile, caption) in enumerate(zip(tiles, _CAPTIONS)):
            left = _GUTTER_PX + (position % 2) * (cell_w + _GUTTER_PX)
            top = _GUTTER_PX + (position // 2) * (cell_h + _GUTTER_PX)
            draw.text((left, top + 2), caption, fill=(0, 0, 0), font=font)
            sheet.paste(tile, (left, top + _CAPTION_PX))
            draw.rectangle(
                [left - 1, top + _CAPTION_PX - 1, left + size[0], top + _CAPTION_PX + size[1]],
                outline=(170, 170, 170),
            )
        buffer = io.BytesIO()
        sheet.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()


def _gray_image(values: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.round(values), 0, 255).astype(np.uint8), mode="L")


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except (OSError, TypeError):  # a Pillow built without FreeType has one fixed size
        return ImageFont.load_default()


def _difference_image(rendered: np.ndarray, source_gray: np.ndarray) -> Image.Image:
    """Colour where the trace and the source disagree, over a faint source silhouette."""
    delta = rendered - source_gray  # negative: the vector is darker, so it has extra ink
    strength = np.clip(np.abs(delta) / 255.0 * _DIFFERENCE_GAIN, 0.0, 1.0)[..., None]
    backdrop = (255.0 - 0.10 * (255.0 - source_gray))[..., None].repeat(3, axis=2)
    colour = np.where((delta < 0)[..., None], (220.0, 30.0, 30.0), (30.0, 70.0, 230.0))
    blended = backdrop * (1.0 - strength) + colour * strength
    return Image.fromarray(np.clip(np.round(blended), 0, 255).astype(np.uint8), mode="RGB")


def _draw_shape_numbers(tile: Image.Image, scene: trace_scene.TraceScene, scale: float) -> None:
    draw = ImageDraw.Draw(tile)
    font = _font(14)
    listed = _listed_shapes(scene)
    for shape in listed:
        label = str(shape.index) if shape.kept else f"x{shape.index}"
        if not shape.kept:
            fill = (110, 110, 110)
        elif shape.kind == "ink":
            fill = (200, 20, 20)
        else:
            fill = (20, 60, 210)
        x, y = shape.anchor[0] * scale, shape.anchor[1] * scale
        draw.text(
            (x, y),
            label,
            fill=fill,
            font=font,
            anchor="mm",
            stroke_width=2,
            stroke_fill=(255, 255, 255),
        )


def _listed_shapes(scene: trace_scene.TraceScene) -> list[trace_scene.ShapeState]:
    """Return the shapes worth showing: every kept one, and discarded ones that are not dust."""
    shown = [shape for shape in scene.shapes if shape.kept or not shape.speck]
    return shown[:MAX_LISTED_SHAPES]


def scene_text(scene: trace_scene.TraceScene) -> str:
    """Render the Scene facts that the comparison picture cannot show."""
    metrics = scene.metrics
    lines = [
        f"Source: {scene.source.name}, {scene.source.width} x {scene.source.height} px.",
        f"Settings: {scene.settings.describe()}.",
        f"Measurements: {metrics.describe()} at "
        f"({metrics.edge_max_at[0]:.1f}, {metrics.edge_max_at[1]:.1f}).",
        f"Limits: pixel agreement at least {scene.limits.min_pixel_agreement:.4%}; "
        f"at most {scene.limits.max_nodes} nodes.",
        "Shapes (number, kind, enclosing shape, bounding box, area in px^2, state):",
    ]
    listed = _listed_shapes(scene)
    for shape in listed:
        inside = f"inside {shape.parent}" if shape.parent is not None else "top level"
        x0, y0, x1, y1 = shape.bbox
        if not shape.kept:
            state = "discarded"
        elif shape.name is None:
            state = "unnamed"
        else:
            state = f"named {shape.name}"
        lines.append(
            f"  {shape.index} {shape.kind}, {inside}, "
            f"({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f}), {shape.area_px:.0f}, {state}"
        )
    hidden_dust = sum(1 for shape in scene.shapes if not shape.kept and shape.speck)
    omitted = len([s for s in scene.shapes if s.kept or not s.speck]) - len(listed)
    if hidden_dust:
        numbers = [str(s.index) for s in scene.shapes if not s.kept and s.speck][:20]
        lines.append(
            f"  plus {hidden_dust} discarded speck(s) under 6 px^2: numbers {', '.join(numbers)}"
        )
    if omitted > 0:
        lines.append(f"  plus {omitted} smaller shape(s) not listed")
    return "\n".join(lines)


@dataclasses.dataclass
class TraceMindBuf(sergent.MindBuf):
    """Remember which settings were tried and the one proposal last rejected."""

    tried: list[str] = dataclasses.field(default_factory=list)
    rejection: str | None = None

    def record_trace(self, label: str, scene: trace_scene.TraceScene) -> None:
        """Note the settings a committed trace used and what they measured."""
        fact = f"{scene.settings.describe()} -> {scene.metrics.describe()}"
        if any(line.endswith(fact) for line in self.tried):
            return
        self.tried.append(f"{label}: {fact}")

    def record_rejection(self, error: sergent.RunError) -> None:
        """Keep the one unresolved rejection as a fact for the next attempt."""
        issues = error.metadata.get("verification_issues")
        if isinstance(issues, list) and issues:
            detail = "; ".join(str(issue) for issue in issues)
        else:
            detail = error.message
        self.rejection = f"{error.kind}: {detail}"[:MAX_REJECTION_CHARS]

    def clear_rejection(self) -> None:
        """Forget the rejection once a later attempt has succeeded."""
        self.rejection = None

    def export(self) -> str:
        """Render at most five tried settings and the current rejection, without mutation."""
        lines = [f"Tried {line}" for line in self.tried[-MAX_MINDBUF_LINES:]]
        if self.rejection is not None:
            lines.append(
                f"The previous proposal was rejected and changed nothing ({self.rejection})."
            )
        return "\n".join(lines)
