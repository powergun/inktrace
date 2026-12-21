"""Define the closed set of decisions a model may propose for one trace job.

Every Operation edits a decision on the Scene. None of them draws: the tracer derives
the new outlines after the whole Patch has been applied.
"""

from __future__ import annotations

import typing

import pydantic
import sergent_py as sergent

import inktrace.scene as trace_scene


class SetTraceSettings(sergent.Operation, frozen=True):
    """Re-trace the whole drawing with new settings.

    State all four values. The trace is re-measured, and the change is rejected when
    the result falls outside the Scene's limits.
    """

    call: typing.Literal["set_trace_settings"] = "set_trace_settings"
    tolerance_px: float = pydantic.Field(
        ge=0.05,
        le=0.60,
        description=(
            "Largest distance, in source pixels, a curve may stray from the pixel edge. "
            "Lower follows the pixels more closely and adds nodes; higher gives smoother "
            "curves with fewer nodes."
        ),
    )
    smoothing_px: float = pydantic.Field(
        ge=0.0,
        le=0.80,
        description=(
            "Blur radius, in source pixels, applied before the edge is located. More "
            "smoothing hides compression noise and edge wobble; too much rounds fine "
            "detail and can make a small shape vanish."
        ),
    )
    corner_angle_deg: float = pydantic.Field(
        ge=35.0,
        le=110.0,
        description=(
            "A turn sharper than this many degrees becomes a corner node. Lower finds "
            "more corners; higher keeps more turns as smooth curves."
        ),
    )
    sharpen_corners: bool = pydantic.Field(
        description=(
            "True restores the points that anti-aliasing rounded off. False leaves each "
            "corner where the pixel edge puts it, which suits art with blunt tips."
        ),
    )

    def apply(
        self, scene: trace_scene.TraceScene, _target: sergent.Target
    ) -> trace_scene.TraceScene:
        """Record the new settings."""
        return scene.with_settings(
            trace_scene.TraceSettings(
                tolerance_px=self.tolerance_px,
                smoothing_px=self.smoothing_px,
                corner_angle_deg=self.corner_angle_deg,
                sharpen_corners=self.sharpen_corners,
            )
        )


class NameShape(sergent.Operation, frozen=True):
    """Give one kept shape the id a designer will see for it in the SVG."""

    call: typing.Literal["name_shape"] = "name_shape"
    shape: int = pydantic.Field(ge=0, description="Number of a kept shape, as listed in the Scene.")
    name: str = pydantic.Field(
        description=(
            "What the shape depicts: lowercase words joined by hyphens, at most "
            f"{trace_scene.NAME_MAX_CHARS} characters, unique in the drawing. Left and "
            "right are the viewer's."
        ),
    )

    @pydantic.field_validator("name")
    @classmethod
    def _name_is_valid(cls, value: str) -> str:
        return trace_scene.validate_shape_name(value)

    def validate_for(
        self,
        scene: trace_scene.TraceScene,
        _intent: object,
        _target: sergent.Target,
    ) -> None:
        """Reject a name for a shape that is unknown or left out of the trace."""
        if not scene.shape(self.shape).kept:
            raise ValueError(f"shape {self.shape} is discarded and cannot be named")

    def apply(
        self, scene: trace_scene.TraceScene, _target: sergent.Target
    ) -> trace_scene.TraceScene:
        """Record the name."""
        return scene.with_name(self.shape, self.name)


class DiscardShape(sergent.Operation, frozen=True):
    """Leave one shape out of the trace because it is dust or a scan artefact.

    Discarding ink removes that ink. Discarding a cut-out fills it with ink.
    """

    call: typing.Literal["discard_shape"] = "discard_shape"
    shape: int = pydantic.Field(ge=0, description="Number of a kept shape, as listed in the Scene.")

    def validate_for(
        self,
        scene: trace_scene.TraceScene,
        _intent: object,
        _target: sergent.Target,
    ) -> None:
        """Reject discarding a shape that is unknown or already left out."""
        if not scene.shape(self.shape).kept:
            raise ValueError(f"shape {self.shape} is already discarded")

    def apply(
        self, scene: trace_scene.TraceScene, _target: sergent.Target
    ) -> trace_scene.TraceScene:
        """Record that the shape is left out."""
        return scene.with_kept(self.shape, False)


class RestoreShape(sergent.Operation, frozen=True):
    """Bring a discarded shape back because it is a real detail of the drawing."""

    call: typing.Literal["restore_shape"] = "restore_shape"
    shape: int = pydantic.Field(
        ge=0, description="Number of a discarded shape, as listed in the Scene."
    )

    def validate_for(
        self,
        scene: trace_scene.TraceScene,
        _intent: object,
        _target: sergent.Target,
    ) -> None:
        """Reject restoring a shape that is unknown or already kept."""
        if scene.shape(self.shape).kept:
            raise ValueError(f"shape {self.shape} is already kept")

    def apply(
        self, scene: trace_scene.TraceScene, _target: sergent.Target
    ) -> trace_scene.TraceScene:
        """Record that the shape is kept again."""
        return scene.with_kept(self.shape, True)


OPERATION_REGISTRY = sergent.OperationRegistry(
    (SetTraceSettings, NameShape, DiscardShape, RestoreShape)
)
