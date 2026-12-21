"""Prove the Recipe's requests and rules by meaning, not by exact wording."""

from __future__ import annotations

import pytest
import sergent_py as sergent

import inktrace.observation as observation
import inktrace.operations as trace_operations
import inktrace.recipe as trace_recipe
import inktrace.scene as trace_scene
import inktrace.tracing.source as source_image
import inktrace.tracing.tracer as tracing
import inktrace_testing

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def tracer() -> tracing.Tracer:
    source = source_image.SourceImage.from_image(inktrace_testing.badge_image(), "badge.png")
    return tracing.Tracer(source)


@pytest.fixture()
def scene(tracer: tracing.Tracer) -> trace_scene.TraceScene:
    return trace_scene.TraceSceneActions(tracer).initial_scene()


@pytest.fixture()
def recipe(tracer: tracing.Tracer) -> trace_recipe.TraceRecipe:
    return trace_recipe.TraceRecipe(observation.ComparisonViewer(tracer))


def _schema(name: str = "test-schema") -> sergent.ProposalSchema:
    return sergent.ProposalSchema(name=name, json_schema={"type": "object"})


def _identity(scene: trace_scene.TraceScene) -> sergent.SceneIdentity:
    return sergent.SceneIdentity(scene_id=scene.scene_id, revision=scene.revision)


def _target(scene: trace_scene.TraceScene) -> sergent.Target:
    return sergent.Target(target_id=scene.scene_id)


def test_registry_offers_exactly_the_four_decisions() -> None:
    schema = trace_operations.OPERATION_REGISTRY.plan_proposal_schema(
        trace_recipe.MAX_PLAN_OPERATIONS
    ).json_schema
    assert sorted(schema["$defs"]) == [
        "DiscardShape",
        "NameShape",
        "RestoreShape",
        "SetTraceSettings",
    ]
    tolerance = schema["$defs"]["SetTraceSettings"]["properties"]["tolerance_px"]
    assert (tolerance["minimum"], tolerance["maximum"]) == (0.05, 0.6)
    assert schema["properties"]["operations"]["maxItems"] == trace_recipe.MAX_PLAN_OPERATIONS


def test_intent_request_shows_the_picture_and_the_scene_once(
    recipe: trace_recipe.TraceRecipe,
    scene: trace_scene.TraceScene,
) -> None:
    schema = _schema()
    request = recipe.build_intent_request(
        scene, observation.TraceMindBuf(), _target(scene), "fake/model", schema
    )
    assert request.proposal_schema is schema
    assert request.model_settings.thinking_effort == "low"
    system, user = request.messages
    assert system.role == "system" and not system.images
    assert len(user.images) == 1
    assert user.images[0].decoded_bytes().startswith(PNG_SIGNATURE)
    assert user.content.count("Scene:") == 1
    assert "badge.png" in user.content and "pixel agreement" in user.content
    assert "MindBuf:" not in user.content  # an empty MindBuf adds no section


def test_plan_request_carries_the_intent_and_the_mindbuf_facts(
    recipe: trace_recipe.TraceRecipe,
    scene: trace_scene.TraceScene,
) -> None:
    mindbuf = observation.TraceMindBuf()
    mindbuf.record_trace("the baseline", scene)
    mindbuf.record_rejection(
        sergent.RunError(
            kind="validation_error",
            message="dry-run verification failed",
            metadata={"verification_issues": ["node count 900 exceeds the limit 60"]},
        )
    )
    intent = trace_recipe.TraceIntent(
        base_scene_id=scene.scene_id, base_revision=0, decision="work", reason="names are missing"
    )
    request = recipe.build_plan_request(
        scene, _target(scene), intent, mindbuf, "fake/model", _schema()
    )
    text = request.messages[1].content
    assert "names are missing" in text
    assert "Tried the baseline" in text
    assert "node count 900 exceeds the limit 60" in text
    assert request.model_settings.max_output_tokens == trace_recipe.PLAN_MAX_OUTPUT_TOKENS


def test_done_is_overruled_until_a_naming_pass_has_run(
    recipe: trace_recipe.TraceRecipe,
    scene: trace_scene.TraceScene,
) -> None:
    proposal = trace_recipe.TraceIntentProposal(decision="done", reason="looks fine")
    intent = recipe.derive_intent(scene, _identity(scene), _target(scene), proposal)
    assert intent.decision == "work" and intent.flow == "continue"
    assert intent.terminal_message() is None

    later = scene.model_copy(update={"revision": 1})
    accepted = recipe.derive_intent(later, _identity(later), _target(later), proposal)
    assert accepted.decision == "done" and accepted.flow == "stop"
    assert accepted.terminal_message() == trace_recipe.DONE_MESSAGE
    assert accepted.terminal_metadata() == {"reason": "looks fine"}


def test_done_is_overruled_while_the_trace_is_broken(
    recipe: trace_recipe.TraceRecipe,
    scene: trace_scene.TraceScene,
) -> None:
    broken = scene.model_copy(
        update={
            "revision": 3,
            "metrics": scene.metrics.model_copy(update={"missing_shapes": [2]}),
        }
    )
    proposal = trace_recipe.TraceIntentProposal(decision="done", reason="looks fine")
    intent = recipe.derive_intent(broken, _identity(broken), _target(broken), proposal)
    assert intent.decision == "work"


def test_plan_rules_reject_contradictory_steps(
    recipe: trace_recipe.TraceRecipe,
    scene: trace_scene.TraceScene,
) -> None:
    identity, target = _identity(scene), _target(scene)
    intent = trace_recipe.TraceIntent(
        base_scene_id=scene.scene_id, base_revision=0, decision="work", reason="r"
    )
    settings = trace_operations.SetTraceSettings(
        tolerance_px=0.2, smoothing_px=0.3, corner_angle_deg=60.0, sharpen_corners=True
    )

    def plan(*steps: sergent.Operation) -> sergent.ExecutionPlan:
        return sergent.ExecutionPlan(base=identity, steps=list(steps))

    recipe.validate_plan(
        scene,
        identity,
        target,
        intent,
        plan(settings, trace_operations.NameShape(shape=0, name="disc")),
    )
    with pytest.raises(ValueError, match="only once"):
        recipe.validate_plan(scene, identity, target, intent, plan(settings, settings))
    with pytest.raises(ValueError, match="addressed twice"):
        recipe.validate_plan(
            scene,
            identity,
            target,
            intent,
            plan(
                trace_operations.DiscardShape(shape=2),
                trace_operations.NameShape(shape=2, name="triangle"),
            ),
        )


def test_mindbuf_stays_bounded_and_clears_a_resolved_rejection(
    scene: trace_scene.TraceScene,
) -> None:
    mindbuf = observation.TraceMindBuf()
    assert mindbuf.export() == ""
    for number in range(8):
        varied = scene.model_copy(
            update={"settings": trace_scene.TraceSettings(tolerance_px=0.1 + number / 100)}
        )
        mindbuf.record_trace(f"round {number}", varied)
    mindbuf.record_trace("round 9", varied)  # the same settings are not listed twice
    assert len(mindbuf.export().splitlines()) == observation.MAX_MINDBUF_LINES
    mindbuf.record_rejection(sergent.RunError(kind="schema_validation_failed", message="bad"))
    assert "rejected and changed nothing" in mindbuf.export()
    mindbuf.clear_rejection()
    assert "rejected" not in mindbuf.export()
