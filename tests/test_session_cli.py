"""Run the real command against a scripted model client and temporary folders."""

from __future__ import annotations

import io
import json
import pathlib
import typing
import xml.etree.ElementTree as ElementTree

import pytest

import inktrace.cli as cli
import inktrace_testing as fake


class Result(typing.NamedTuple):
    code: int
    out: str
    err: str
    out_dir: pathlib.Path
    log_dir: pathlib.Path


def _run(
    tmp_path: pathlib.Path,
    *arguments: str,
    client: fake.ScriptedClient | None = None,
    sources: typing.Sequence[pathlib.Path] | None = None,
) -> Result:
    if sources is None:
        sources = [fake.write_badge(tmp_path / "in" / "badge.png")]
    out_dir, log_dir = tmp_path / "out", tmp_path / "log"
    output, error = io.StringIO(), io.StringIO()
    code = cli.run(
        [*map(str, sources), "--out-dir", str(out_dir), "--log-dir", str(log_dir), *arguments],
        io=cli.CliIO(output=output, error=error),
        client=client,
    )
    return Result(code, output.getvalue(), error.getvalue(), out_dir, log_dir)


def _path_ids(svg_file: pathlib.Path) -> list[str | None]:
    root = ElementTree.fromstring(svg_file.read_text(encoding="utf-8"))
    return [path.get("id") for path in root.iter("{http://www.w3.org/2000/svg}path")]


def _events(log_dir: pathlib.Path) -> list[dict[str, typing.Any]]:
    (record_file,) = log_dir.glob("inktrace+*.jsonl")
    return [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines()]


def test_no_model_mode_writes_the_baseline_trace(tmp_path: pathlib.Path) -> None:
    result = _run(tmp_path, "--rounds", "0")
    assert result.code == 0
    assert "traced without a model" in result.out
    assert _path_ids(result.out_dir / "badge.svg") == ["shape-0", "shape-2"]
    assert (result.log_dir / "inktrace-badge-round-000-rev-000.svg").exists()


def test_a_work_round_commits_and_a_done_round_stops(tmp_path: pathlib.Path) -> None:
    client = fake.ScriptedClient(
        [
            fake.intent("work", "shapes are unnamed"),
            fake.plan(
                fake.settings_step(tolerance=0.2, smoothing=0.3),
                fake.name_step(0, "disc"),
                fake.name_step(1, "window"),
                fake.name_step(2, "pennant"),
            ),
            fake.intent("done", "matches the source"),
        ]
    )
    result = _run(tmp_path, "--llm", "fake/model", client=client)

    assert result.code == 0, result.err
    assert "accepted after 2 round(s)" in result.out
    assert "accepted: matches the source" in result.out
    assert _path_ids(result.out_dir / "badge.svg") == ["disc", "pennant"]
    assert (result.log_dir / "inktrace-badge-round-001-rev-001.svg").exists()
    assert len(client.requests) == 3
    assert all(request.model_name == "fake/model" for request in client.requests)
    # the second round's review sees what the first round tried
    assert "Tried round 1: tolerance 0.20 px" in client.requests[2].messages[1].content
    names = [event.get("event") for event in _events(result.log_dir)]
    assert names[0] == "app.started" and names[-1] == "app.exiting"
    assert "output.write_succeeded" in names


def test_a_premature_done_is_overruled_so_shapes_get_named(tmp_path: pathlib.Path) -> None:
    client = fake.ScriptedClient(
        [
            fake.intent("done", "good enough already"),
            fake.plan(fake.name_step(0, "disc")),
            fake.intent("done", "named"),
        ]
    )
    result = _run(tmp_path, "--llm", "fake/model", client=client)
    assert result.code == 0, result.err
    assert _path_ids(result.out_dir / "badge.svg")[0] == "disc"


@pytest.mark.parametrize(
    ("bad_plan", "fact"),
    [
        (fake.plan(fake.name_step(99, "ghost")), "shape 99 does not exist"),
        (fake.plan(fake.settings_step(tolerance=2.0)), "schema_validation_failed"),
        (fake.plan(fake.discard_step(0)), "pixel agreement"),
        (fake.plan(fake.discard_step(2), fake.name_step(2, "pennant")), "addressed twice"),
        (fake.plan(fake.name_step(0, "twin"), fake.name_step(2, "twin")), "already belongs"),
    ],
    ids=["inadmissible", "malformed", "fails-verification", "contradictory", "duplicate-name"],
)
def test_a_rejected_proposal_changes_nothing_and_is_reported_to_the_next_round(
    tmp_path: pathlib.Path,
    bad_plan: dict[str, typing.Any],
    fact: str,
) -> None:
    client = fake.ScriptedClient(
        [
            fake.intent("work", "first try"),
            bad_plan,
            fake.intent("work", "second try"),
            fake.plan(fake.name_step(0, "disc")),
            fake.intent("done", "fine now"),
        ]
    )
    result = _run(tmp_path, "--llm", "fake/model", client=client)

    assert result.code == 0, result.err
    assert "round 1 proposal rejected" in result.out
    assert "accepted after 3 round(s)" in result.out
    # round 1 committed nothing: the first saved revision belongs to round 2
    assert not list(result.log_dir.glob("inktrace-badge-round-001-*"))
    assert (result.log_dir / "inktrace-badge-round-002-rev-001.svg").exists()
    retry_review = client.requests[2].messages[1].content
    assert "rejected and changed nothing" in retry_review and fact in retry_review
    # once a later round succeeds, the rejection is no longer shown
    assert "rejected and changed nothing" not in client.requests[4].messages[1].content
    assert _path_ids(result.out_dir / "badge.svg") == ["disc", "shape-2"]


def test_a_provider_failure_ends_the_session_but_keeps_the_committed_trace(
    tmp_path: pathlib.Path,
) -> None:
    client = fake.ScriptedClient([fake.intent("work")], error_at=2)
    result = _run(tmp_path, "--llm", "fake/model", client=client)
    assert result.code == 1
    assert "provider_error" in result.err
    assert len(client.requests) == 2  # no retry after an infrastructure failure
    assert _path_ids(result.out_dir / "badge.svg") == ["shape-0", "shape-2"]


def test_the_round_budget_bounds_the_model_calls(tmp_path: pathlib.Path) -> None:
    client = fake.ScriptedClient(
        [
            fake.intent("work"),
            fake.plan(fake.name_step(0, "disc")),
            fake.intent("work"),
            fake.plan(fake.name_step(2, "pennant")),
        ]
    )
    result = _run(tmp_path, "--llm", "fake/model", "--rounds", "2", client=client)
    assert result.code == 0, result.err
    assert "round budget reached after 2 round(s)" in result.out
    assert len(client.requests) == 4
    assert _path_ids(result.out_dir / "badge.svg") == ["disc", "pennant"]


def test_a_folder_of_drawings_is_traced_as_independent_scenes(tmp_path: pathlib.Path) -> None:
    folder = tmp_path / "in"
    fake.write_badge(folder / "first.png")
    fake.write_badge(folder / "second.png")
    (folder / "notes.txt").write_text("not a drawing", encoding="utf-8")
    result = _run(tmp_path, "--rounds", "0", "--jobs", "2", sources=[folder])
    assert result.code == 0, result.err
    assert sorted(path.name for path in result.out_dir.iterdir()) == ["first.svg", "second.svg"]


def test_an_unusable_drawing_fails_alone(tmp_path: pathlib.Path) -> None:
    good = fake.write_badge(tmp_path / "in" / "good.png")
    bad = tmp_path / "in" / "blank.png"
    fake.badge_image().point(lambda _value: 255).save(bad, format="PNG")
    result = _run(tmp_path, "--rounds", "0", sources=[good, bad])
    assert result.code == 1
    assert "blank.png: failure" in result.err and "single tone" in result.err
    assert (result.out_dir / "good.svg").exists()
    assert not (result.out_dir / "blank.svg").exists()


def test_effort_options_reach_their_own_model_calls(tmp_path: pathlib.Path) -> None:
    client = fake.ScriptedClient(
        [fake.intent("work"), fake.plan(fake.name_step(0, "disc")), fake.intent("done")]
    )
    result = _run(
        tmp_path,
        "--llm",
        "fake/model",
        "--effort",
        "high",
        "--effort-intent",
        "medium:900",
        client=client,
    )
    assert result.code == 0, result.err
    intent_settings = client.requests[0].model_settings
    plan_settings = client.requests[1].model_settings
    assert (intent_settings.thinking_effort, intent_settings.max_output_tokens) == ("medium", 900)
    assert plan_settings.thinking_effort == "high"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((), "--llm PROVIDER/MODEL is required"),
        (("--rounds", "0", "--effort", "extreme"), "effort must be one of"),
    ],
)
def test_usage_errors_exit_with_two(
    tmp_path: pathlib.Path,
    arguments: tuple[str, ...],
    message: str,
) -> None:
    result = _run(tmp_path, *arguments)
    assert result.code == 2
    assert message in result.err
    assert not result.out_dir.exists()


def test_non_png_sources_are_refused(tmp_path: pathlib.Path) -> None:
    text_file = tmp_path / "in" / "notes.txt"
    text_file.parent.mkdir(parents=True)
    text_file.write_text("x", encoding="utf-8")
    result = _run(tmp_path, "--rounds", "0", sources=[text_file])
    assert result.code == 2
    assert "must be a PNG file" in result.err
