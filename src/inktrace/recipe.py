"""Define the two model decisions of one trace Run and the rules around them.

The Intent call judges the current trace: one more pass, or done. The Execution Plan
call proposes the decisions for that pass. Prompts explain the task and the evidence;
the Proposal Schema, derived from the typed definitions, carries all structure.
"""

from __future__ import annotations

import base64
import typing

import pydantic
import sergent_py as sergent

import inktrace.observation as observation
import inktrace.operations as trace_operations
import inktrace.scene as trace_scene

INTENT_MAX_OUTPUT_TOKENS = 11024
PLAN_MAX_OUTPUT_TOKENS = 16_000
INTENT_TIMEOUT_SECONDS = 120
PLAN_TIMEOUT_SECONDS = 280
INTENT_REASON_MAX_CHARS = 980
MAX_PLAN_OPERATIONS = 48
DONE_MESSAGE = "trace accepted"

_PICTURE_GUIDE = (
    "The attached picture has four tiles. Top left: the source PNG. Top right: the "
    "current vector trace. Bottom left: their difference, where red marks ink only the "
    "vector has, blue marks ink only the source has, and white means they agree. Bottom "
    "right: the trace with shape numbers; red numbers are ink shapes, blue numbers are "
    "cut-outs (paper enclosed by ink), and a leading x marks a discarded shape. "
    "Coordinates are source pixels, x to the right and y down."
)

INTENT_SYSTEM_PROMPT = (
    "You are InktraceSergent, the reviewer of a deterministic PNG-to-SVG tracer.\n"
    "On every Run you judge one trace of a two-tone drawing: ready for a designer, or "
    "worth one more pass of trace settings, shape names, or dust removal.\n"
    "Fidelity comes first: the vector must match the source pixels, so the difference "
    "tile should show no more than faint, scattered edge noise. After fidelity, fewer "
    "nodes is better. A ready trace also has every kept shape named.\n"
    "Choose done when another pass would not visibly improve the result. "
    f"Keep the reason non-empty and at most {INTENT_REASON_MAX_CHARS} characters."
)

PLAN_SYSTEM_PROMPT = (
    "You are InktraceSergent, the operator of a deterministic PNG-to-SVG tracer.\n"
    "On every Run you propose the decisions for one pass over a two-tone drawing. You "
    "never draw: the tracer derives the outlines from your decisions and measures them.\n"
    "Fidelity comes first, then fewer nodes. Change the settings only when the "
    "difference tile or the measurements give a reason, and do not repeat settings "
    "that were already tried. Name every kept shape that is still unnamed by what it "
    "depicts. Discard a shape only when it is dust or a scan artefact, and restore one "
    "only when it is a real detail of the drawing."
)

_NonEmptyText = typing.Annotated[str, pydantic.AfterValidator(sergent.strip_non_empty)]


class TraceIntentProposal(sergent.StrictModel):
    """Propose another pass or acceptance for one observed trace, with a short reason."""

    decision: typing.Literal["work", "done"] = pydantic.Field(
        description="work: one more pass would visibly improve the trace. done: accept it."
    )
    reason: _NonEmptyText = pydantic.Field(
        max_length=INTENT_REASON_MAX_CHARS,
        description="What you saw that decides it, in a sentence or two.",
    )


class TraceIntent(sergent.StrictModel):
    """Carry one validated work-or-done decision with the Scene revision it judged."""

    base_scene_id: str
    base_revision: int = pydantic.Field(ge=0)
    decision: typing.Literal["work", "done"]
    reason: _NonEmptyText = pydantic.Field(max_length=INTENT_REASON_MAX_CHARS)

    @pydantic.computed_field
    @property
    def flow(self) -> typing.Literal["continue", "stop"]:
        """Continue to an Execution Plan only for a work decision."""
        return "continue" if self.decision == "work" else "stop"

    def terminal_message(self) -> str | None:
        """Return the clean-stop message for a done decision."""
        return DONE_MESSAGE if self.decision == "done" else None

    def terminal_metadata(self) -> dict[str, object]:
        """Expose the validated reason when the Run stops cleanly."""
        return {"reason": self.reason} if self.decision == "done" else {}


class TraceRecipe(sergent.SergentRecipe[trace_scene.TraceScene, TraceIntentProposal, TraceIntent]):
    """Define picture-backed review and decision-only Plans for one trace job."""

    intent_proposal_type = TraceIntentProposal
    operation_registry = trace_operations.OPERATION_REGISTRY
    max_operations = MAX_PLAN_OPERATIONS
    no_target_error = sergent.RunError(
        kind="no_trace_target", message="no trace Scene is available"
    )

    def __init__(
        self,
        viewer: observation.SceneViewer,
        *,
        intent_model_settings: sergent.ModelSettings | None = None,
        plan_model_settings: sergent.ModelSettings | None = None,
    ) -> None:
        self.viewer = viewer
        self.intent_model_settings = (
            intent_model_settings or default_intent_settings()
        ).model_copy()
        self.plan_model_settings = (plan_model_settings or default_plan_settings()).model_copy()

    def build_intent_request(
        self,
        scene: trace_scene.TraceScene,
        mindbuf: sergent.MindBuf,
        _target: sergent.Target,
        model_name: str,
        proposal_schema: sergent.ProposalSchema,
        /,
    ) -> sergent.ModelRequest:
        """Ask for one work-or-done judgment of the observed trace."""
        return self._request(
            INTENT_SYSTEM_PROMPT,
            _user_message(
                task=f"Review the current trace of {scene.source.name}. {_PICTURE_GUIDE}",
                scene=scene,
                mindbuf=mindbuf,
                ask="Decide whether another pass is useful: work or done, with a short reason.",
            ),
            scene,
            model_name,
            self.intent_model_settings,
            proposal_schema,
        )

    def derive_intent(
        self,
        scene: trace_scene.TraceScene,
        identity: sergent.SceneIdentity,
        _target: sergent.Target,
        intent_proposal: TraceIntentProposal,
        /,
    ) -> TraceIntent:
        """Bind the decision to the observed revision; a broken or never-named trace must work."""
        decision, reason = intent_proposal.decision, intent_proposal.reason
        if decision == "done":
            forced = _required_work(scene)
            if forced is not None:
                decision, reason = "work", forced
        return TraceIntent(
            base_scene_id=identity.scene_id,
            base_revision=identity.revision,
            decision=decision,
            reason=reason,
        )

    def build_plan_request(  # noqa: PLR0913 - exact Recipe interface contract.
        self,
        scene: trace_scene.TraceScene,
        _target: sergent.Target,
        intent: TraceIntent,
        mindbuf: sergent.MindBuf,
        model_name: str,
        proposal_schema: sergent.ProposalSchema,
        /,
    ) -> sergent.ModelRequest:
        """Ask for the decisions of one pass, given the validated Intent."""
        return self._request(
            PLAN_SYSTEM_PROMPT,
            _user_message(
                task=(
                    f"Improve the current trace of {scene.source.name}. {_PICTURE_GUIDE}\n"
                    f"Validated Intent: {intent.decision}. Reason: {intent.reason}"
                ),
                scene=scene,
                mindbuf=mindbuf,
                ask="Propose the decisions for this pass.",
            ),
            scene,
            model_name,
            self.plan_model_settings,
            proposal_schema,
        )

    def validate_plan(
        self,
        scene: trace_scene.TraceScene,
        _identity: sergent.SceneIdentity,
        _target: sergent.Target,
        _intent: TraceIntent,
        plan: sergent.ExecutionPlan,
        /,
    ) -> None:
        """Reject a Plan whose steps contradict each other.

        Admissibility checks each Operation against the observed Scene on its own, and
        the Scene itself keeps names unique when they are applied. These two rules are
        the ones only the whole Plan can break.
        """
        settings_steps = 0
        touched: dict[int, str] = {}
        for step in plan.steps:
            if isinstance(step, trace_operations.SetTraceSettings):
                settings_steps += 1
                if settings_steps > 1:
                    raise ValueError("a plan may set the trace settings only once")
                continue
            shape = typing.cast(int, getattr(step, "shape"))
            if shape in touched:
                raise ValueError(
                    f"shape {shape} is addressed twice ({touched[shape]} and {step.call})"
                )
            touched[shape] = step.call

    def _request(  # noqa: PLR0913 - one place assembles both model requests.
        self,
        system_prompt: str,
        user_text: str,
        scene: trace_scene.TraceScene,
        model_name: str,
        model_settings: sergent.ModelSettings,
        proposal_schema: sergent.ProposalSchema,
    ) -> sergent.ModelRequest:
        picture = base64.b64encode(self.viewer.compose(scene)).decode("ascii")
        return sergent.ModelRequest(
            model_name=model_name,
            messages=[
                sergent.ModelMessage(role="system", content=system_prompt),
                sergent.ModelMessage(
                    role="user",
                    content=user_text,
                    images=[sergent.ImagePart(data_base64=picture)],
                ),
            ],
            model_settings=model_settings,
            proposal_schema=proposal_schema,
        )


def default_intent_settings() -> sergent.ModelSettings:
    """Size the Intent call for one small decision."""
    return sergent.ModelSettings(
        thinking_effort="low",
        max_output_tokens=INTENT_MAX_OUTPUT_TOKENS,
        timeout_seconds=INTENT_TIMEOUT_SECONDS,
    )


def default_plan_settings() -> sergent.ModelSettings:
    """Size the Execution Plan call for a list of decisions."""
    return sergent.ModelSettings(
        thinking_effort="medium",
        max_output_tokens=PLAN_MAX_OUTPUT_TOKENS,
        timeout_seconds=PLAN_TIMEOUT_SECONDS,
    )


def _required_work(scene: trace_scene.TraceScene) -> str | None:
    """Name the deterministic reason a trace may not be accepted yet, if there is one."""
    metrics = scene.metrics
    if metrics.self_intersections or metrics.missing_shapes:
        return "The current trace has a crossed outline or a missing kept shape."
    if scene.revision == 0 and scene.unnamed():
        return "No pass has run yet and kept shapes still carry default ids."
    return None


def _user_message(
    *,
    task: str,
    scene: trace_scene.TraceScene,
    mindbuf: sergent.MindBuf,
    ask: str,
) -> str:
    sections = [f"Task:\n{task}", f"Scene:\n{observation.scene_text(scene)}"]
    recent = mindbuf.export()
    if recent:
        sections.append(f"MindBuf:\n{recent}")
    sections.append(f"Ask:\n{ask}")
    return "\n\n".join(sections)
