# inktrace

## Introduction and high-level design

inktrace turns two-tone PNG drawings (logos, icons, mascots, line art) into clean,
hand-editable SVG files. You give it PNG files or a folder of them; it writes one SVG per
drawing, on the same pixel grid as the source, with few nodes, true corners, and named
shapes.

It is built with [Sergent](https://sergent.build): the model only proposes, and a
deterministic runtime validates, rehearses, and commits every change.

The division of work is the point of the design:

- **Deterministic code draws.** A tracer extracts sub-pixel outlines, finds corners, fits
  cubic curves, and measures the result against the source pixels. It needs no model, and
  the same input always gives the same output.
- **The model judges.** Each round it looks at the source, the current trace, and their
  difference, then decides: is this ready, or would other trace settings help? What does
  each shape depict, so it can carry a useful id? Is this small mark dust or a detail?
- **The runtime decides what takes effect.** Every proposal is re-traced and measured on a
  scratch copy first. A proposal that would cost fidelity, bloat the node count, cross an
  outline, or lose a shape is rejected and changes nothing.

The model never writes SVG. It cannot make the trace less faithful than the limits allow,
however it answers.

## Usage

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Run the commands from
this folder; `uv` installs the dependencies on first use.

```sh
uv run inktrace bull.png --llm PROVIDER/MODEL
uv run inktrace art/ --out-dir svg/ --llm PROVIDER/MODEL --jobs 2
uv run inktrace art/ --rounds 0
```

`PROVIDER/MODEL` names a provider and a model you can access: `openai/...`,
`anthropic/...`, `gemini/...`, or `ollama/...`. Put the provider's API key in the
environment or in a `.env` file here or in any parent folder; `.env.example` lists the
variables. Choose a model that accepts images and supports structured output, because
every model call carries the comparison picture and a schema.

`--rounds 0` traces with the built-in baseline settings and no model at all. It needs no
key and costs nothing, and its shapes keep default ids such as `shape-3`.

Arguments and options:

- `SOURCES...`: PNG files, or folders whose PNG files are all traced.
- `--out-dir DIR`: where the SVG files go. The default is `inktrace-out`. Each drawing
  writes `<name>.svg`.
- `--llm PROVIDER/MODEL`: the model for every Run. Required unless `--rounds 0`.
- `--rounds N`: the round budget per drawing. The default is 4. One round makes at most
  two model calls.
- `--jobs N`: how many drawings are worked on at once. The default is 1.
- `--effort LEVEL`: thinking effort for both model calls. `LEVEL` is `low`, `medium`, or
  `high`, optionally followed by an output-token cap, as in `high:8000`.
- `--effort-intent LEVEL`, `--effort-plan LEVEL`: the same syntax for one call only. A
  stage option wins over `--effort`. The defaults are `low:1024` for the Intent call and
  `medium:6000` for the Execution Plan call. If a Run fails at a call stage because the
  answer was cut off, raise that call's cap.
- `--log-dir DIR`: the folder for the Run Record file and the per-round SVG files. The
  default is `.tmp`.

What you get:

- **The SVG** for each drawing in the output folder. It is the last committed trace.
- **One SVG per committed revision** in the log folder, named after the drawing, the
  round, and the revision. Revision 000 is the baseline trace.
- **A Run Record file** (JSON Lines) in the log folder: every Run's request, raw answer,
  typed proposal, stage, and error kind, plus this tool's own events. It can contain your
  file names, the prompts, and the model's output, so choose the folder with care.
  Pictures are recorded by size only.
- **One outcome line per drawing**, with its measurements.

The exit status is 0 when every drawing ended cleanly (accepted, round budget reached, or
traced without a model), 1 when any drawing had a failed round or could not be read, and 2
for a usage error or a file that could not be written.

A drawing whose round fails for a reason the model cannot fix (a provider or network
error) still gets its SVG: the last committed trace already passed every check. The
outcome line and the exit status report the failure.

## What a drawing must be

inktrace traces **two-tone** art: one ink colour on one paper colour, with anti-aliased
edges. Dark on light and light on dark both work, and so does art on a transparent
background. The output is one colour on a transparent background, with paper areas inside
the art as cut-outs.

It rejects, with a message, a picture that has shaded areas or photographs in it, a single
flat tone, a side longer than 2048 px, or more than 400 separate shapes.

## Reading the measurements

- **Nodes and corners.** Fewer nodes are easier to edit. Corner nodes are true corners;
  every other node is smooth, with collinear handles.
- **Pixel agreement.** The share of source pixels that land on the same side of
  ink-or-paper when the SVG is drawn at the source's size.
- **Edge deviation.** How far the vector edge sits from the pixel edge, in source pixels:
  the 99th percentile and the single worst spot. The worst spot is usually a pointed
  corner, where the tracer restores the point that anti-aliasing rounded off.

Each drawing's limits are fixed from its own baseline trace: pixel agreement may fall at
most half a percentage point below the baseline, and the node count may reach at most
three times the baseline (never fewer than 60).

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

With [just](https://just.systems/), the same checks are `just test` and `just lint`, and
`just trace ARGS` runs the command.

The tests never call a provider and read no credential. A scripted model client stands in
for the real one and enters through the same entry point the command uses.

[docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) explains the design: the Scene, the four
Operations, the two model calls, where each risk is checked, and the tracing pipeline.

## License

inktrace is released under the [MIT License](LICENSE).
