"""Define the trace job Scene and the deterministic authority over it.

The Scene holds decisions (settings, which shapes are kept, their names) and the trace
those decisions produce (SVG text and measurements). Operations edit decisions only;
the Scene Actions re-derive the trace once per Patch and advance the revision.
"""

from __future__ import annotations

import re
import typing

import pydantic
import sergent_py as sergent

import inktrace.tracing.outline as outline
import inktrace.tracing.svg as svg_writer
import inktrace.tracing.tracer as tracing

SCENE_ID_PREFIX = "tracescene"
NAME_MAX_CHARS = 40
AGREEMENT_SLACK = 0.005
NODE_BUDGET_FACTOR = 3.0
MIN_NODE_BUDGET = 60

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")
_DEFAULT_ID_PATTERN = re.compile(r"^shape-\d+$")
_SCENE_IDENTITY = sergent.field_identity("scene_id", "revision")


def validate_shape_name(value: str) -> str:
    """Admit one SVG-id-safe shape name or reject it."""
    name = value.strip()
    if not name or len(name) > NAME_MAX_CHARS:
        raise ValueError(f"shape name must be 1 to {NAME_MAX_CHARS} characters")
    if _NAME_PATTERN.fullmatch(name) is None:
        raise ValueError("shape name must be lowercase words joined by single hyphens")
    if name == svg_writer.GROUP_ID or _DEFAULT_ID_PATTERN.fullmatch(name) is not None:
        raise ValueError(f"shape name {name!r} is reserved")
    return name


class TraceSettings(sergent.StrictModel):
    """Choose how the tracer follows the pixels; every knob is bounded."""

    tolerance_px: float = pydantic.Field(default=0.14, ge=0.05, le=0.60)
    smoothing_px: float = pydantic.Field(default=0.35, ge=0.0, le=0.80)
    corner_angle_deg: float = pydantic.Field(default=58.0, ge=35.0, le=110.0)
    sharpen_corners: bool = True

    @pydantic.field_validator("tolerance_px", "smoothing_px")
    @classmethod
    def _hundredths(cls, value: float) -> float:
        return round(value, 2)

    @pydantic.field_validator("corner_angle_deg")
    @classmethod
    def _whole_degrees(cls, value: float) -> float:
        return float(round(value))

    def options(self) -> outline.OutlineOptions:
        """Return the tracer's view of these settings."""
        return outline.OutlineOptions(
            tolerance_px=self.tolerance_px,
            smoothing_px=self.smoothing_px,
            corner_angle_deg=self.corner_angle_deg,
            sharpen_corners=self.sharpen_corners,
        )

    def describe(self) -> str:
        """Render the settings as one compact line."""
        sharpen = "on" if self.sharpen_corners else "off"
        return (
            f"tolerance {self.tolerance_px:.2f} px, smoothing {self.smoothing_px:.2f} px, "
            f"corner angle {self.corner_angle_deg:.0f} deg, corner sharpening {sharpen}"
        )


class SourceFacts(sergent.StrictModel):
    """Identify the PNG this Scene traces."""

    name: str
    digest: str
    width: int = pydantic.Field(ge=1)
    height: int = pydantic.Field(ge=1)
    ink_color: str


class ShapeState(sergent.StrictModel):
    """One numbered source region with the decisions made about it."""

    index: int = pydantic.Field(ge=0)
    kind: typing.Literal["ink", "cutout"]
    parent: int | None
    area_px: float
    bbox: tuple[float, float, float, float]
    anchor: tuple[float, float]
    speck: bool
    kept: bool
    name: str | None = None


class TraceLimits(sergent.StrictModel):
    """Bound what any committed trace may measure, fixed when the Scene is created."""

    min_pixel_agreement: float
    max_nodes: int


class TraceMetrics(sergent.StrictModel):
    """Measurements of the current trace against the source pixels."""

    paths: int
    nodes: int
    corners: int
    pixel_agreement: float
    mismatched_px: int
    mean_abs_diff: float
    max_abs_diff: int
    edge_p99_px: float
    edge_max_px: float
    edge_max_at: tuple[float, float]
    worst_fit_px: float
    self_intersections: int
    missing_shapes: list[int]

    def describe(self) -> str:
        """Render the measurements as one compact line."""
        return (
            f"{self.nodes} nodes ({self.corners} corners) in {self.paths} path(s), "
            f"pixel agreement {self.pixel_agreement:.4%} ({self.mismatched_px} px differ), "
            f"edge deviation p99 {self.edge_p99_px:.2f} px, max {self.edge_max_px:.2f} px"
        )


class TraceScene(sergent.StrictModel):
    """Store one trace job: its source, limits, decisions, and current result."""

    schema_version: typing.Literal["inktrace.scene.v1"] = "inktrace.scene.v1"
    scene_id: str = pydantic.Field(default_factory=lambda: sergent.new_id(SCENE_ID_PREFIX))
    revision: int = pydantic.Field(default=0, ge=0)
    source: SourceFacts
    limits: TraceLimits
    settings: TraceSettings
    shapes: list[ShapeState]
    metrics: TraceMetrics
    svg: str

    @pydantic.field_validator("scene_id")
    @classmethod
    def _scene_id_is_tracescene(cls, value: str) -> str:
        return sergent.checked_id(value, SCENE_ID_PREFIX)

    def shape(self, index: int) -> ShapeState:
        """Return one shape or reject an unknown number."""
        if not 0 <= index < len(self.shapes):
            raise ValueError(f"shape {index} does not exist; shapes are 0..{len(self.shapes) - 1}")
        return self.shapes[index]

    def hidden(self) -> frozenset[int]:
        """Return the shapes left out of the trace."""
        return frozenset(shape.index for shape in self.shapes if not shape.kept)

    def names(self) -> dict[int, str]:
        """Return the names given so far, by shape number."""
        return {shape.index: shape.name for shape in self.shapes if shape.name is not None}

    def unnamed(self) -> list[ShapeState]:
        """Return the kept shapes that still carry a default id."""
        return [shape for shape in self.shapes if shape.kept and shape.name is None]

    def with_settings(self, settings: TraceSettings) -> TraceScene:
        """Return this Scene with new trace settings (trace not yet re-derived)."""
        return self.model_copy(update={"settings": settings.model_copy()})

    def with_name(self, index: int, name: str) -> TraceScene:
        """Return this Scene with one shape named; names stay unique."""
        target = self.shape(index)
        checked = validate_shape_name(name)
        for shape in self.shapes:
            if shape.index != index and shape.name == checked:
                raise ValueError(f"name {checked!r} already belongs to shape {shape.index}")
        return self._with_shape(target.model_copy(update={"name": checked}))

    def with_kept(self, index: int, kept: bool) -> TraceScene:
        """Return this Scene with one shape discarded or restored."""
        return self._with_shape(self.shape(index).model_copy(update={"kept": kept}))

    def _with_shape(self, changed: ShapeState) -> TraceScene:
        shapes = [changed if shape.index == changed.index else shape for shape in self.shapes]
        return self.model_copy(update={"shapes": shapes})


class TraceSceneActions:
    """Give the runtime deterministic authority over one source's trace Scene."""

    def __init__(self, tracer: tracing.Tracer) -> None:
        self.tracer = tracer

    def initial_scene(self, settings: TraceSettings | None = None) -> TraceScene:
        """Trace the source with baseline settings and fix the Scene's limits from it."""
        source = self.tracer.source
        chosen = settings or TraceSettings()
        shapes = [
            ShapeState(
                index=region.index,
                kind=region.kind,
                parent=region.parent,
                area_px=region.area_px,
                bbox=region.bbox,
                anchor=region.anchor,
                speck=region.speck,
                kept=not region.speck,
            )
            for region in source.regions
        ]
        hidden = frozenset(shape.index for shape in shapes if not shape.kept)
        trace = self.tracer.trace(chosen.options(), hidden)
        metrics = _metrics(trace)
        return TraceScene(
            source=SourceFacts(
                name=source.name,
                digest=source.digest,
                width=source.width,
                height=source.height,
                ink_color=source.ink_color,
            ),
            limits=TraceLimits(
                min_pixel_agreement=round(metrics.pixel_agreement - AGREEMENT_SLACK, 5),
                max_nodes=max(MIN_NODE_BUDGET, int(round(metrics.nodes * NODE_BUDGET_FACTOR))),
            ),
            settings=chosen,
            shapes=shapes,
            metrics=metrics,
            svg=self.tracer.svg(trace, {}, _title(source.name)),
        )

    def identity(self, scene: TraceScene) -> sergent.SceneIdentity:
        """Expose the Scene's stable id and revision."""
        return _SCENE_IDENTITY(scene)

    def clone(self, scene: TraceScene) -> TraceScene:
        """Return an isolated copy for rehearsal."""
        return sergent.pydantic_clone(scene)

    def select_target(self, scene: TraceScene) -> sergent.Target | None:
        """Select the one whole-Scene Target."""
        return sergent.whole_scene_target(scene, _SCENE_IDENTITY)

    def has_target(self, scene: TraceScene, target: sergent.Target) -> bool:
        """Return whether the Target still names this Scene."""
        return sergent.whole_scene_has_target(scene, target, _SCENE_IDENTITY)

    def apply(
        self,
        scene: TraceScene,
        target: sergent.Target,
        operations: list[sergent.Operation],
    ) -> TraceScene:
        """Apply the decisions in order, then re-derive the trace once."""
        self._require_own_source(scene)
        decided = sergent.apply_operations_in_order(scene, target, operations)
        trace = self.tracer.trace(decided.settings.options(), decided.hidden())
        return decided.model_copy(
            update={
                "revision": scene.revision + 1,
                "metrics": _metrics(trace),
                "svg": self.tracer.svg(trace, decided.names(), _title(decided.source.name)),
            }
        )

    def verify(
        self,
        before: TraceScene,
        after: TraceScene,
        _target: sergent.Target,
        _operations: list[sergent.Operation],
    ) -> sergent.VerificationReport:
        """Report every way the rehearsed trace breaks the Scene's invariants."""
        issues = sergent.basic_identity_verifier(before, after, _SCENE_IDENTITY)
        metrics, limits = after.metrics, after.limits
        if metrics.paths == 0:
            issues.append("no ink shape is left in the trace")
        if metrics.self_intersections:
            issues.append(
                f"{metrics.self_intersections} outline crossing(s): a path crosses itself"
            )
        if metrics.missing_shapes:
            listed = ", ".join(str(index) for index in metrics.missing_shapes)
            issues.append(f"kept shape(s) {listed} vanished from the trace at these settings")
        if metrics.pixel_agreement < limits.min_pixel_agreement:
            issues.append(
                f"pixel agreement {metrics.pixel_agreement:.4%} is below the limit "
                f"{limits.min_pixel_agreement:.4%}"
            )
        if metrics.nodes > limits.max_nodes:
            issues.append(f"node count {metrics.nodes} exceeds the limit {limits.max_nodes}")
        return sergent.VerificationReport(issues=issues)

    def _require_own_source(self, scene: TraceScene) -> None:
        if scene.source.digest != self.tracer.source.digest:
            raise ValueError("scene belongs to a different source image")


def _metrics(trace: tracing.Trace) -> TraceMetrics:
    fidelity = trace.fidelity
    return TraceMetrics(
        paths=len(trace.shapes),
        nodes=trace.nodes,
        corners=trace.corners,
        pixel_agreement=fidelity.pixel_agreement,
        mismatched_px=fidelity.mismatched_px,
        mean_abs_diff=fidelity.mean_abs_diff,
        max_abs_diff=fidelity.max_abs_diff,
        edge_p99_px=fidelity.edge_p99_px,
        edge_max_px=fidelity.edge_max_px,
        edge_max_at=fidelity.edge_max_at,
        worst_fit_px=trace.worst_fit_px,
        self_intersections=trace.self_intersections,
        missing_shapes=list(trace.missing_shapes),
    )


def _title(file_name: str) -> str:
    stem = file_name.rsplit(".", maxsplit=1)[0]
    return stem or file_name
