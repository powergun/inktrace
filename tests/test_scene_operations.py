"""Prove the Scene, its Operations, and its verification without any model."""

from __future__ import annotations

import pydantic
import pytest
import sergent_py as sergent

import inktrace.operations as trace_operations
import inktrace.scene as trace_scene
import inktrace.tracing.source as source_image
import inktrace.tracing.tracer as tracing
import inktrace_testing


@pytest.fixture(scope="module")
def actions() -> trace_scene.TraceSceneActions:
    source = source_image.SourceImage.from_image(inktrace_testing.badge_image(), "badge.png")
    return trace_scene.TraceSceneActions(tracing.Tracer(source))


@pytest.fixture()
def scene(actions: trace_scene.TraceSceneActions) -> trace_scene.TraceScene:
    return actions.initial_scene()


def _apply(
    actions: trace_scene.TraceSceneActions,
    scene: trace_scene.TraceScene,
    *operations: sergent.Operation,
) -> trace_scene.TraceScene:
    target = actions.select_target(scene)
    assert target is not None
    return actions.apply(actions.clone(scene), target, list(operations))


def test_initial_scene_traces_the_baseline_and_fixes_limits(
    scene: trace_scene.TraceScene,
) -> None:
    assert scene.revision == 0
    assert scene.settings == trace_scene.TraceSettings()
    assert [shape.kept for shape in scene.shapes] == [True, True, True, False]
    assert scene.metrics.paths == 2
    assert scene.limits.min_pixel_agreement == pytest.approx(
        scene.metrics.pixel_agreement - trace_scene.AGREEMENT_SLACK
    )
    assert scene.limits.max_nodes == trace_scene.MIN_NODE_BUDGET
    assert 'id="shape-0"' in scene.svg


def test_settings_change_retraces_once_and_advances_the_revision(
    actions: trace_scene.TraceSceneActions,
    scene: trace_scene.TraceScene,
) -> None:
    looser = trace_operations.SetTraceSettings(
        tolerance_px=0.5, smoothing_px=0.6, corner_angle_deg=100.0, sharpen_corners=False
    )
    after = _apply(actions, scene, looser)
    assert after.revision == 1
    assert after.settings.tolerance_px == 0.5
    assert after.metrics != scene.metrics
    assert after.metrics.corners < scene.metrics.corners  # 100 degrees keeps the square smooth
    assert actions.verify(scene, after, sergent.Target(target_id=scene.scene_id), []).ok


def test_names_reach_the_svg_and_stay_unique(
    actions: trace_scene.TraceSceneActions,
    scene: trace_scene.TraceScene,
) -> None:
    after = _apply(
        actions,
        scene,
        trace_operations.NameShape(shape=0, name="disc"),
        trace_operations.NameShape(shape=1, name="window"),
    )
    assert after.revision == 1
    assert after.names() == {0: "disc", 1: "window"}
    assert 'id="disc"' in after.svg and "cut-outs in order: window" in after.svg
    assert after.metrics == scene.metrics  # naming does not move a single node
    with pytest.raises(ValueError, match="already belongs"):
        after.with_name(2, "disc")


@pytest.mark.parametrize("name", ["Disc", "two words", "shape-3", "artwork", "-x", "a--b", ""])
def test_shape_names_must_be_svg_safe(name: str) -> None:
    with pytest.raises(pydantic.ValidationError):
        trace_operations.NameShape(shape=0, name=name)


def test_out_of_range_settings_never_become_an_operation() -> None:
    with pytest.raises(pydantic.ValidationError):
        trace_operations.SetTraceSettings(
            tolerance_px=2.0, smoothing_px=0.3, corner_angle_deg=60.0, sharpen_corners=True
        )


def test_admissibility_rejects_operations_that_do_not_fit_the_scene(
    scene: trace_scene.TraceScene,
) -> None:
    target = sergent.Target(target_id=scene.scene_id)
    with pytest.raises(ValueError, match="does not exist"):
        trace_operations.NameShape(shape=99, name="ghost").validate_for(scene, None, target)
    with pytest.raises(ValueError, match="discarded"):
        trace_operations.NameShape(shape=3, name="speck").validate_for(scene, None, target)
    with pytest.raises(ValueError, match="already discarded"):
        trace_operations.DiscardShape(shape=3).validate_for(scene, None, target)
    with pytest.raises(ValueError, match="already kept"):
        trace_operations.RestoreShape(shape=0).validate_for(scene, None, target)
    trace_operations.RestoreShape(shape=3).validate_for(scene, None, target)
    trace_operations.DiscardShape(shape=2).validate_for(scene, None, target)


def test_verification_rejects_a_discard_that_costs_too_much_fidelity(
    actions: trace_scene.TraceSceneActions,
    scene: trace_scene.TraceScene,
) -> None:
    target = sergent.Target(target_id=scene.scene_id)
    without_triangle = _apply(actions, scene, trace_operations.DiscardShape(shape=2))
    report = actions.verify(scene, without_triangle, target, [])
    assert not report.ok
    assert any("pixel agreement" in issue for issue in report.issues)


def test_verification_rejects_a_kept_shape_the_settings_cannot_trace(
    actions: trace_scene.TraceSceneActions,
    scene: trace_scene.TraceScene,
) -> None:
    target = sergent.Target(target_id=scene.scene_id)
    blurred_away = _apply(actions, scene, trace_operations.RestoreShape(shape=3))
    report = actions.verify(scene, blurred_away, target, [])
    assert report.issues == ["kept shape(s) 3 vanished from the trace at these settings"]

    sharp = trace_operations.SetTraceSettings(
        tolerance_px=0.14, smoothing_px=0.0, corner_angle_deg=58.0, sharpen_corners=True
    )
    traced = _apply(actions, scene, trace_operations.RestoreShape(shape=3), sharp)
    assert actions.verify(scene, traced, target, []).ok
    assert traced.metrics.paths == 3


def test_verification_rejects_a_revision_that_did_not_advance_by_one(
    actions: trace_scene.TraceSceneActions,
    scene: trace_scene.TraceScene,
) -> None:
    target = sergent.Target(target_id=scene.scene_id)
    report = actions.verify(scene, scene, target, [])
    assert "scene revision mismatch" in report.issues


def test_scene_actions_refuse_a_scene_from_another_source(
    scene: trace_scene.TraceScene,
) -> None:
    other = source_image.SourceImage.from_image(
        inktrace_testing.badge_image().rotate(90), "rotated.png"
    )
    foreign = trace_scene.TraceSceneActions(tracing.Tracer(other))
    target = sergent.Target(target_id=scene.scene_id)
    with pytest.raises(ValueError, match="different source"):
        foreign.apply(scene, target, [trace_operations.NameShape(shape=0, name="disc")])
