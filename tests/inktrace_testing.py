"""Shared test doubles: synthetic drawings and a scripted model client."""

from __future__ import annotations

import collections.abc as cabc
import pathlib
import typing

import sergent_py as sergent
from PIL import Image, ImageDraw

BADGE_SIZE = 96
_SUPERSAMPLE = 8


def badge_image() -> Image.Image:
    """Draw a small anti-aliased two-tone badge.

    It holds a black disc with a white square hole, a separate black triangle, and one
    stray dark pixel that the tracer should treat as dust.
    """
    big = BADGE_SIZE * _SUPERSAMPLE
    picture = Image.new("L", (big, big), 255)
    draw = ImageDraw.Draw(picture)

    def scaled(points: cabc.Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * _SUPERSAMPLE, y * _SUPERSAMPLE) for x, y in points]

    draw.ellipse(scaled([(8, 22), (68, 82)]), fill=0)
    draw.polygon(scaled([(28, 42), (48, 42), (48, 62), (28, 62)]), fill=255)
    draw.polygon(scaled([(66, 8), (90, 14), (74, 34)]), fill=0)
    small = picture.resize((BADGE_SIZE, BADGE_SIZE), Image.Resampling.LANCZOS)
    small.putpixel((88, 88), 20)
    return small


def write_badge(path: pathlib.Path) -> pathlib.Path:
    """Save the badge as a PNG file and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    badge_image().save(path, format="PNG")
    return path


def intent(decision: str, reason: str = "scripted reason") -> dict[str, typing.Any]:
    """Build a scripted Intent Proposal payload."""
    return {"decision": decision, "reason": reason}


def plan(*operations: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Build a scripted Plan Proposal payload."""
    return {"operations": list(operations)}


def settings_step(
    tolerance: float = 0.2,
    smoothing: float = 0.3,
    angle: float = 60.0,
    sharpen: bool = True,
) -> dict[str, typing.Any]:
    return {
        "call": "set_trace_settings",
        "tolerance_px": tolerance,
        "smoothing_px": smoothing,
        "corner_angle_deg": angle,
        "sharpen_corners": sharpen,
    }


def name_step(shape: int, name: str) -> dict[str, typing.Any]:
    return {"call": "name_shape", "shape": shape, "name": name}


def discard_step(shape: int) -> dict[str, typing.Any]:
    return {"call": "discard_shape", "shape": shape}


def restore_step(shape: int) -> dict[str, typing.Any]:
    return {"call": "restore_shape", "shape": shape}


class ScriptedClient:
    """Serve scripted proposal payloads in order and remember every request."""

    def __init__(
        self,
        proposals: cabc.Sequence[dict[str, typing.Any]] | None = None,
        *,
        error_at: int | None = None,
    ) -> None:
        self.proposals = list(proposals or [])
        self.error_at = error_at
        self.requests: list[sergent.ModelRequest] = []

    async def invoke(
        self,
        request: sergent.ModelRequest,
    ) -> tuple[sergent.ModelResponse, dict[str, typing.Any]]:
        self.requests.append(request)
        if self.error_at == len(self.requests):
            raise sergent.ModelError("provider_error", "scripted endpoint refused")
        if not self.proposals:
            raise sergent.ModelError("invalid_response", "scripted client has no proposal")
        output = self.proposals.pop(0)
        response = sergent.ModelResponse(
            identity=sergent.ModelIdentity(provider="fake", model="fake-inktrace"),
            usage=sergent.CallUsage(
                latency_ms=1,
                tokens={"input": 1, "output": 1},
                request_id=f"fake-{len(self.requests)}",
            ),
        )
        return response.model_copy(update={"parsed_json": output}), output
