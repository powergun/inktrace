"""Provide the inktrace command: options, wiring, batch control, and status output."""

from __future__ import annotations

import asyncio
import dataclasses
import pathlib
import sys
import typing

import dotenv
import sergent_py as sergent
import typer

import inktrace.observation as observation
import inktrace.recipe as trace_recipe
import inktrace.scene as trace_scene
import inktrace.session as trace_session
import inktrace.tracing.source as source_image
import inktrace.tracing.tracer as tracing

DEFAULT_OUT_DIR = pathlib.Path("inktrace-out")
DEFAULT_LOG_DIR = pathlib.Path(".tmp")
_EFFORTS = ("low", "medium", "high")
_SHOWN_STAGES = {
    "intent_call": "asking the model: another pass, or done?",
    "plan_call": "asking the model for this pass's decisions",
    "dry_run": "re-tracing and checking the proposal",
    "commit": "committing",
}

app = typer.Typer(
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
    rich_markup_mode=None,
)


@dataclasses.dataclass
class CliIO:
    """Keep the command's output and error streams injectable."""

    output: typing.TextIO
    error: typing.TextIO

    def write(self, text: str) -> None:
        """Write one flushed line to the output stream."""
        print(text, file=self.output, flush=True)

    def error_line(self, text: str) -> None:
        """Write one flushed line to the error stream."""
        print(text, file=self.error, flush=True)


@dataclasses.dataclass(frozen=True)
class CliContext:
    """Carry the streams and the injectable model client."""

    io: CliIO
    client: sergent.ModelClient | None = None


@dataclasses.dataclass(frozen=True)
class CliOptions:
    """Carry the validated choices for one invocation."""

    jobs: tuple[trace_session.TraceJob, ...]
    model_name: str | None
    intent_model_settings: sergent.ModelSettings
    plan_model_settings: sergent.ModelSettings
    max_rounds: int
    parallel: int
    log_dir: pathlib.Path


@dataclasses.dataclass(frozen=True)
class _ProgressWriter:
    """Print each distinct Run stage of one drawing once."""

    io: CliIO
    label: str
    seen: dict[str, tuple[str, str]] = dataclasses.field(default_factory=dict)

    def progress(self, snapshot: sergent.ProgressSnapshot) -> None:
        if snapshot.stage not in _SHOWN_STAGES or snapshot.status != "running":
            return
        state = (snapshot.stage, snapshot.status)
        if self.seen.get(snapshot.run_id) == state:
            return
        self.seen[snapshot.run_id] = state
        self.io.write(f"[{self.label}]   {_SHOWN_STAGES[snapshot.stage]}")

    def finished(self, _result: object) -> None:
        return None


def parse_effort(value: str) -> tuple[sergent.ThinkingEffort, int | None]:
    """Parse ``effort`` or ``effort:max_output_tokens``."""
    effort, separator, tokens_text = value.partition(":")
    if effort not in _EFFORTS:
        raise ValueError(f"effort must be one of: {', '.join(_EFFORTS)}")
    if not separator:
        return typing.cast(sergent.ThinkingEffort, effort), None
    if not tokens_text.isdigit() or int(tokens_text) < 1:
        raise ValueError("max_output_tokens must be an integer greater than 0")
    return typing.cast(sergent.ThinkingEffort, effort), int(tokens_text)


def _effort_option(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        parse_effort(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return value


def resolve_model_settings(
    broad: str | None,
    stage: str | None,
    default: sergent.ModelSettings,
) -> sergent.ModelSettings:
    """Resolve one call's settings; the stage option wins over the broad one."""
    effort, tokens = default.thinking_effort, default.max_output_tokens
    for chosen in (broad, stage):
        if chosen is not None:
            effort, cap = parse_effort(chosen)
            tokens = cap or default.max_output_tokens
    return sergent.ModelSettings(
        thinking_effort=effort,
        max_output_tokens=tokens,
        timeout_seconds=default.timeout_seconds,
    )


def collect_jobs(
    sources: typing.Sequence[pathlib.Path],
    out_dir: pathlib.Path,
) -> tuple[trace_session.TraceJob, ...]:
    """Expand files and folders into one job per PNG, with distinct output names."""
    found: list[pathlib.Path] = []
    for source in sources:
        if source.is_dir():
            members = sorted(p for p in source.iterdir() if p.suffix.lower() == ".png")
            if not members:
                raise typer.BadParameter(f"{source} contains no PNG files")
            found.extend(members)
        elif source.suffix.lower() != ".png":
            raise typer.BadParameter(f"{source} must be a PNG file or a folder of PNG files")
        elif not source.is_file():
            raise typer.BadParameter(f"{source} does not exist")
        else:
            found.append(source)
    jobs: list[trace_session.TraceJob] = []
    taken: dict[str, pathlib.Path] = {}
    for source in found:
        if source.stem in taken:
            raise typer.BadParameter(
                f"{source} and {taken[source.stem]} would both write {source.stem}.svg"
            )
        taken[source.stem] = source
        jobs.append(trace_session.TraceJob(source=source, output=out_dir / f"{source.stem}.svg"))
    return tuple(jobs)


def main(argv: list[str] | None = None) -> int:
    """Run the command and return its exit code (0 clean, 1 failed round, 2 usage or output)."""
    return run(sys.argv[1:] if argv is None else argv)


def run(
    argv: list[str] | None = None,
    *,
    io: CliIO | None = None,
    client: sergent.ModelClient | None = None,
) -> int:
    """Invoke the command with injectable streams and model client."""
    if io is None:
        io = CliIO(output=sys.stdout, error=sys.stderr)
    context = CliContext(io=io, client=client)
    try:
        code = app(args=list(argv or []), standalone_mode=False, obj=context)
    except typer.Abort:
        io.error_line("inktrace interrupted")
        return 130
    except Exception as exc:
        # Usage errors carry a formatted message and an exit code. Typer has shipped them
        # from more than one module, so recognise them by shape rather than by class.
        format_message = getattr(exc, "format_message", None)
        exit_code = getattr(exc, "exit_code", None)
        if not callable(format_message) or not isinstance(exit_code, int):
            raise
        io.error_line(f"error: {format_message()}")
        return exit_code
    return code if isinstance(code, int) else 0


@app.command()
def _command(  # noqa: PLR0913 - the Typer callback mirrors the public command line.
    ctx: typer.Context,
    sources: typing.Annotated[
        list[pathlib.Path],
        typer.Argument(metavar="SOURCES", help="PNG files, or folders of PNG files, to trace"),
    ],
    out_dir: typing.Annotated[
        pathlib.Path, typer.Option("--out-dir", help="folder for the SVG files")
    ] = DEFAULT_OUT_DIR,
    llm: typing.Annotated[
        str | None,
        typer.Option("--llm", help="full provider/model name; needed unless --rounds 0"),
    ] = None,
    rounds: typing.Annotated[
        int,
        typer.Option("--rounds", min=0, help="model rounds per drawing; 0 traces without a model"),
    ] = trace_session.DEFAULT_MAX_ROUNDS,
    jobs: typing.Annotated[
        int, typer.Option("--jobs", min=1, help="drawings worked on at the same time")
    ] = 1,
    effort: typing.Annotated[
        str | None,
        typer.Option(
            "--effort",
            callback=_effort_option,
            help="thinking effort[:max_output_tokens] for both model calls",
        ),
    ] = None,
    effort_intent: typing.Annotated[
        str | None,
        typer.Option(
            "--effort-intent",
            callback=_effort_option,
            help="thinking effort[:max_output_tokens] for the Intent call",
        ),
    ] = None,
    effort_plan: typing.Annotated[
        str | None,
        typer.Option(
            "--effort-plan",
            callback=_effort_option,
            help="thinking effort[:max_output_tokens] for the Execution Plan call",
        ),
    ] = None,
    log_dir: typing.Annotated[
        pathlib.Path,
        typer.Option("--log-dir", help="folder for the Run Record file and per-round SVGs"),
    ] = DEFAULT_LOG_DIR,
) -> int:
    """Trace two-tone PNG drawings into clean SVG files."""
    context = ctx.obj if isinstance(ctx.obj, CliContext) else None
    if context is None:
        context = CliContext(io=CliIO(output=sys.stdout, error=sys.stderr))
    if rounds > 0 and not llm:
        raise typer.BadParameter("--llm PROVIDER/MODEL is required unless --rounds 0")
    options = CliOptions(
        jobs=collect_jobs(sources, out_dir),
        model_name=llm if rounds > 0 else None,
        intent_model_settings=resolve_model_settings(
            effort, effort_intent, trace_recipe.default_intent_settings()
        ),
        plan_model_settings=resolve_model_settings(
            effort, effort_plan, trace_recipe.default_plan_settings()
        ),
        max_rounds=rounds,
        parallel=jobs,
        log_dir=log_dir,
    )
    return asyncio.run(_run_async(options, context))


async def _run_async(options: CliOptions, context: CliContext) -> int:
    """Run every drawing's session and report the outcomes."""
    env_file = dotenv.find_dotenv(usecwd=True)
    if env_file:
        dotenv.load_dotenv(env_file, override=False)
    io = context.io
    logger = sergent.JsonlRunRecordWriter(options.log_dir, "inktrace")
    logger.app(
        "app.started",
        {
            "drawings": [job.source for job in options.jobs],
            "max_rounds": options.max_rounds,
            "model_name": options.model_name,
            "intent_effort": options.intent_model_settings.thinking_effort,
            "plan_effort": options.plan_model_settings.thinking_effort,
        },
    )
    mode = (
        f"model={options.model_name} rounds={options.max_rounds}"
        if options.max_rounds
        else "no model"
    )
    io.write(f"inktrace started: {len(options.jobs)} drawing(s), {mode}, log={logger.path}")
    client = None
    if options.max_rounds > 0:
        client = context.client or sergent.make_llm_client()

    async def run_one(job: trace_session.TraceJob) -> trace_session.JobReport:
        try:
            session = await asyncio.to_thread(_build_session, job, options, client, logger, io)
        except source_image.SourceError as exc:
            return trace_session.JobReport(job=job, exit_reason="failure", error=str(exc))
        return await session.run()

    try:
        settled = await sergent.fan_out(options.jobs, run_one, limit=options.parallel)
    finally:
        logger.app("app.exiting", None)
        logger.close()
    reports = [
        item
        if isinstance(item, trace_session.JobReport)
        else trace_session.JobReport(
            job=job, exit_reason="failure", error=f"{type(item).__name__}: {item}"
        )
        for job, item in zip(options.jobs, settled)
    ]
    return _report(io, reports)


def _build_session(
    job: trace_session.TraceJob,
    options: CliOptions,
    client: sergent.ModelClient | None,
    logger: sergent.JsonlRunRecordWriter,
    io: CliIO,
) -> trace_session.TraceSession:
    """Load one drawing, trace its baseline, and wire its serial session."""
    tracer = tracing.Tracer(source_image.SourceImage.load(job.source))
    actions = trace_scene.TraceSceneActions(tracer)
    scene = actions.initial_scene()
    runtime = None
    if options.max_rounds > 0:
        assert client is not None
        recipe = trace_recipe.TraceRecipe(
            observation.ComparisonViewer(tracer),
            intent_model_settings=options.intent_model_settings,
            plan_model_settings=options.plan_model_settings,
        )
        runtime = sergent.create_sergent(
            actions,
            recipe,
            client=client,
            observers=(logger, _ProgressWriter(io, job.source.name)),
        )
    state = (
        runtime.live_state(scene)
        if runtime is not None
        else sergent.SceneState(actions.identity, actions.clone, scene)
    )
    return trace_session.TraceSession(
        job,
        state,
        runtime,
        model_name=options.model_name,
        max_rounds=options.max_rounds,
        artifact_dir=options.log_dir,
        run_record_writer=logger,
        status=io.write,
    )


def _report(io: CliIO, reports: list[trace_session.JobReport]) -> int:
    """Print one outcome line per drawing and choose the exit code."""
    for report in reports:
        name = report.job.source.name
        if report.exit_reason == "done":
            head = f"accepted after {report.rounds_run} round(s)"
        elif report.exit_reason == "round_cap":
            head = f"round budget reached after {report.rounds_run} round(s)"
        elif report.exit_reason == "baseline":
            head = "traced without a model"
        else:
            head = f"{report.exit_reason}: {report.error}"
        where = f" -> {report.job.output}" if report.output_written else ""
        detail = f"; {report.summary}" if report.summary else ""
        line = f"{name}: {head}{where}{detail}"
        if report.clean:
            io.write(line)
        else:
            io.error_line(line)
    if all(report.clean for report in reports):
        return 0
    if any(report.exit_reason in ("failure", "cancelled") for report in reports):
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
