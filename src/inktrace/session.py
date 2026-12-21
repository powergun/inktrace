"""Own one drawing's serial rounds, its saved files, and its outcome.

One round is one Sergent Run. The loop, the round budget, the retry posture, and every
file write live here, above the runtime. Two Runs over one drawing never overlap, so
each drawing has one serial writer.
"""

from __future__ import annotations

import asyncio
import collections.abc as cabc
import dataclasses
import pathlib
import typing

import sergent_py as sergent

import inktrace.observation as observation
import inktrace.scene as trace_scene

DEFAULT_MAX_ROUNDS = 4

ExitReason = typing.Literal["baseline", "done", "round_cap", "failure", "output_error", "cancelled"]

# A proposal the deterministic checks turned down is the model's to fix: the next round
# sees the rejection and tries again inside the same round budget. Every other failure
# (transport, provider, internal) ends the drawing's session.
MODEL_ATTRIBUTABLE_KINDS = frozenset({"schema_validation_failed", "validation_error"})


@dataclasses.dataclass(frozen=True)
class TraceJob:
    """Name one drawing to trace and where its SVG goes."""

    source: pathlib.Path
    output: pathlib.Path


@dataclasses.dataclass
class JobReport:
    """Record how one drawing's session ended."""

    job: TraceJob
    exit_reason: ExitReason
    rounds_run: int = 0
    rejected_rounds: int = 0
    revision: int = 0
    summary: str = ""
    error: str | None = None
    output_written: bool = False

    @property
    def clean(self) -> bool:
        """Return whether the session stopped without a failed round or write."""
        return self.exit_reason in ("baseline", "done", "round_cap")


class TraceSession:
    """Run bounded serial refinement of one drawing and own its artifacts."""

    def __init__(  # noqa: PLR0913 - session wiring mirrors the app's dependencies.
        self,
        job: TraceJob,
        state: sergent.SceneState[trace_scene.TraceScene],
        runtime: sergent.SergentRuntime[trace_scene.TraceScene] | None,
        *,
        model_name: str | None,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        artifact_dir: pathlib.Path,
        run_record_writer: sergent.JsonlRunRecordWriter | None = None,
        status: cabc.Callable[[str], None] | None = None,
    ) -> None:
        if max_rounds < 0:
            raise ValueError("max_rounds must be at least 0")
        if max_rounds > 0 and (runtime is None or not model_name):
            raise ValueError("model rounds need a runtime and a model name")
        self.job = job
        self.state = state
        self.runtime = runtime
        self.model_name = model_name
        self.max_rounds = max_rounds
        self.artifact_dir = pathlib.Path(artifact_dir)
        self.run_record_writer = run_record_writer
        self.status = status
        self.mindbuf = observation.TraceMindBuf()
        self.rounds_run = 0
        self.rejected_rounds = 0

    def scene(self) -> trace_scene.TraceScene:
        """Return the current authoritative Scene snapshot."""
        return self.state.snapshot()[0]

    async def run(self) -> JobReport:
        """Run rounds until the model accepts, the budget ends, or a round fails."""
        baseline = self.scene()
        self.mindbuf.record_trace("the baseline", baseline)
        self._status(f"baseline: {baseline.metrics.describe()}")
        self._write_round_svg(0)
        if self.max_rounds == 0:
            return self._finish("baseline")
        for round_number in range(1, self.max_rounds + 1):
            result = await self._run_round(round_number)
            self.rounds_run += 1
            if result.status == "success":
                self.mindbuf.clear_rejection()
                if result.stage == "intent":
                    accepted_because = result.terminal_metadata.get("reason")
                    if accepted_because:
                        self._status(f"accepted: {accepted_because}")
                    return self._finish("done")
                self.mindbuf.record_trace(f"round {round_number}", self.scene())
                self._write_round_svg(round_number)
                continue
            error = typing.cast(sergent.RunError, result.error)
            if result.status == "failure" and error.kind in MODEL_ATTRIBUTABLE_KINDS:
                self.rejected_rounds += 1
                self.mindbuf.record_rejection(error)
                self._status(f"round {round_number} proposal rejected: {self.mindbuf.rejection}")
                continue
            message = (
                f"round {round_number} failed at {result.stage}: {error.kind}: {error.message}"
            )
            self._app_event(
                "session.failed",
                {"error": error, "stage": result.stage},
                run_id=result.run_record.run_id,
            )
            ended: ExitReason = "cancelled" if result.status == "cancelled" else "failure"
            return self._finish(ended, error=message)
        return self._finish("round_cap")

    async def _run_round(
        self,
        round_number: int,
    ) -> sergent.SergentResult[trace_scene.TraceScene]:
        """Complete one Run; pass a host cancellation on and wait for the Run to end."""
        assert self.runtime is not None and self.model_name is not None
        label = f"{round_number}/{self.max_rounds}"
        self._status(f"round {label} started at revision {self.scene().revision}")
        handle = self.runtime.start(self.state, self.mindbuf, model_name=self.model_name)
        self._app_event("round.started", {"round": round_number}, run_id=handle.run_id)
        try:
            result = await asyncio.shield(handle.result())
        except asyncio.CancelledError:
            handle.cancel()
            await asyncio.wait([asyncio.ensure_future(handle.result())])
            raise
        self._app_event(
            "round.completed",
            {"round": round_number, "stage": result.stage, "status": result.status},
            run_id=result.run_record.run_id,
        )
        scene = self.scene()
        self._status(
            f"round {label} {result.status} at {result.stage}; revision {scene.revision}"
            + (f"; {scene.metrics.describe()}" if result.stage == "commit" else "")
        )
        return result

    def _finish(self, reason: ExitReason, *, error: str | None = None) -> JobReport:
        """Write the last committed trace and report the outcome.

        Every committed revision passed the deterministic checks, so the file is written
        after a failed round too; the report still names the failure.
        """
        scene = self.scene()
        report = JobReport(
            job=self.job,
            exit_reason=reason,
            rounds_run=self.rounds_run,
            rejected_rounds=self.rejected_rounds,
            revision=scene.revision,
            summary=scene.metrics.describe(),
            error=error,
        )
        try:
            _write_text(self.job.output, scene.svg)
        except OSError as exc:
            report.exit_reason = "output_error"
            report.error = f"could not write {self.job.output}: {exc}"
            self._app_event("output.write_failed", {"error": exc, "path": self.job.output})
            return report
        report.output_written = True
        self._app_event(
            "output.write_succeeded",
            {"bytes": len(scene.svg.encode("utf-8")), "path": self.job.output, "reason": reason},
        )
        self._status(f"wrote {self.job.output} (revision {scene.revision}, {reason})")
        return report

    def _write_round_svg(self, round_number: int) -> None:
        """Best-effort save of one committed revision for human review."""
        scene = self.scene()
        path = self.artifact_dir / (
            f"inktrace-{self.job.source.stem}-round-{round_number:03d}-rev-{scene.revision:03d}.svg"
        )
        try:
            _write_text(path, scene.svg)
        except OSError as exc:
            self._app_event("round_svg.write_failed", {"error": exc, "path": path})
            self._status(f"could not save round SVG {path}: {exc}")
            return
        self._app_event(
            "round_svg.write_succeeded",
            {"path": path, "revision": scene.revision, "round": round_number},
        )

    def _app_event(self, event: str, payload: object = None, *, run_id: str | None = None) -> None:
        if self.run_record_writer is None:
            return
        scene = self.scene()
        self.run_record_writer.app(
            event, payload, run_id=run_id, scene_id=scene.scene_id, revision=scene.revision
        )

    def _status(self, message: str) -> None:
        if self.status is not None:
            self.status(f"[{self.job.source.name}] {message}")


def _write_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
