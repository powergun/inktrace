# inktrace Knowledge

## The big picture

inktrace answers a question that Harvester, the picture example of the Sergent gallery,
leaves open. Harvester lets the model write a whole SVG document and keeps only the
document's well-formedness in code, because resemblance to a photograph cannot be scored
by a rule. A two-tone drawing is different: its edges are in the pixels, and a
deterministic tracer can follow them more exactly than any model can draw them. So here
the roles turn around. Code draws and measures. The model supplies the judgment that code
lacks: whether a trace is good enough, which way to turn the knobs, what a shape depicts,
and whether a small mark is dust.

This follows the [Sergent](https://sergent.build) pattern. The model only proposes typed
data over a small Programming Interface. The runtime derives, validates, rehearses, and
commits. Because every proposal is re-traced and measured before it can commit, the model
cannot make a drawing less faithful than the limits allow.

The loop lives in the application. One round is one Run: one observation, at most one
committed change. The round budget, the retry posture, and every file write sit above the
runtime, in the session.

## The interaction loop

You pass PNG files or folders and, unless you ask for no model, a `PROVIDER/MODEL`. Then
you wait; inktrace takes no further input. For each drawing you see the baseline
measurements, one line when a round starts and one when it ends, a line for each model
call and each re-trace, and a final outcome line.

A drawing's session ends in one of these ways:

- **accepted**: the model chose done, so the current trace is written;
- **round budget reached**: the last committed trace is written;
- **traced without a model**: `--rounds 0` writes the baseline trace;
- **failure**: a Run failed for a reason the model cannot fix, or the PNG was unusable;
  the last committed trace is still written when one exists;
- **output error**: the final write itself failed.

Reaching the budget says nothing about quality. The per-revision files in the log folder
let you compare rounds and keep an earlier one.

## The technical design

The command and its status lines are the user behavior layer. The round loop and the
Recipe are the agentic layer. The tracer, the Scene, and four Operations are the
algorithmic layer.

### The algorithmic layer

**The Scene** is one trace job. It holds the source's identity (name, digest, size, ink
colour), the limits, and two kinds of state:

- decisions: the trace settings, and for every numbered shape whether it is kept and what
  it is called;
- the result those decisions produce: the SVG text and the measurements.

The pixels themselves stay outside the Scene, in the tracer that the Scene Actions own, so
a Scene clone is cheap. The Scene starts from a baseline trace with built-in settings and
no model call. Its limits are fixed at that moment from the baseline's own measurements.

**Shape numbers are facts about the source, not about a trace.** A shape is a connected
area of ink, or an area of paper enclosed by ink (a cut-out), found once in the unsmoothed
pixels and numbered largest first. Every trace maps its outlines back to those numbers, so
"shape 4" means the same thing in every round whatever the settings. Shapes under 6 px² are
flagged as specks and start out discarded.

**The Target** is the whole Scene: one drawing, one Target, selected before the model sees
anything.

**The Programming Interface** has four calls, and none of them draws:

- `set_trace_settings` states the four bounded knobs: tolerance, pre-smoothing, corner
  angle, and corner sharpening;
- `name_shape` gives a kept shape its SVG id;
- `discard_shape` leaves a shape out as dust;
- `restore_shape` brings a discarded shape back as a real detail.

An Operation edits a decision. After the whole Patch has been applied in order, the Scene
Actions re-derive the trace once and advance the revision by one. The runtime applies a
Patch in the dry-run and again at commit, so the tracer memoises: each distinct pair of
settings and hidden shapes is traced once.

**Where each risk is checked, once:**

| Risk | Checked by |
| --- | --- |
| A knob outside its range, a malformed name, an unknown call | typed decoding of the proposal (the Operation definitions) |
| A shape number that does not exist; naming or discarding a discarded shape; restoring a kept one | Operation Admissibility, against the observed Scene |
| Two settings changes in one Plan; one shape addressed twice | the Recipe's whole-Plan validation |
| Two shapes with one name | the Scene, when the name is applied in the dry-run |
| A crossed outline, a kept shape the settings cannot trace, pixel agreement under the limit, a node count over the limit, no ink left, a revision that did not advance by one | Scene verification of the rehearsed result |

A failure at any of these leaves the Scene unchanged.

### The tracing pipeline

For one set of settings the tracer:

1. upsamples the normalised picture four times and applies the pre-smoothing;
2. extracts the 50 % contour with sub-pixel precision and resamples it every 0.2 px;
3. matches each contour to its numbered source shape by probing just inside it;
4. marks a corner wherever the outline turns more sharply than the corner angle;
5. with corner sharpening on, moves each corner towards the meeting point of its two
   edges, stopping where the vector holds as much ink around the corner as the pixels do
   (anti-aliasing preserves area, so that is the faithful spot);
6. fits cubic curves between corners by least squares, splitting where the fit is worst,
   then merges and re-places nodes so that as few remain as the tolerance allows;
   neighbouring curves share one tangent at each smooth node.

Measuring uses an in-process rasteriser, exact along x and averaged over sixteen
sub-scanlines along y, with the even-odd rule inside a path. It reproduces analytic areas
exactly in the tests, and it needs no SVG renderer, so the tool runs wherever NumPy, SciPy,
contourpy, and Pillow do.

### The agentic layer

**Both proposal phases, in order.** The Intent call answers work or done with a short
reason. Only a Continue Intent reaches the Execution Plan call. The Intent call is small
(low effort, a 1024-token cap); the Execution Plan call is larger (medium effort, a
6000-token cap). The two effort options move each one independently.

**What the model sees.** Both calls carry one comparison picture with four tiles: the
source, the current trace, their difference (red for ink only the vector has, blue for ink
only the source has), and the trace with shape numbers. The text beside it holds what a
picture cannot show: the settings, the measurements, the limits, and the shape list. The
Execution Plan call adds the validated Intent.

**The MindBuf** carries what the committed Scene cannot hold: the settings earlier rounds
tried with what each measured (the last five), and the one proposal that was last rejected,
stated as a fact. The rejection is cleared as soon as a later round succeeds.

**What the Recipe decides.** Deriving the Intent binds the decision to the observed
revision and applies two deterministic corrections. A done decision becomes work while no
round has committed yet and kept shapes are still unnamed, which guarantees one naming
pass. It also becomes work while the current trace has a crossed outline or a missing kept
shape.

**What the prompts ask for and code does not enforce.** That names describe what a shape
depicts, with left and right as the viewer sees them; that settings change only for a
reason and are not repeated; that only dust is discarded. Code enforces the limits, never
the taste.

**Retry posture.** Automatic and bounded by the round budget. A failed Run whose error
kind is `schema_validation_failed` or `validation_error` is the model's to fix: the round
is spent, the rejection goes into the MindBuf, and the next round is a fresh, full-strength
Run. Every other kind (transport, provider, internal, cancelled) ends that drawing's
session. The decision reads the structured error kind, never the message text.

**Writer model.** One serial writer per drawing. Several drawings run as independent
Scenes with bounded concurrency, so no Scene is ever shared. Re-tracing happens inside the
synchronous apply step and blocks the event loop while it runs; with `--jobs` above 1 the
drawings overlap during model calls, not during tracing.

### Outputs and evidence

- **The final SVG**, written from the last committed Scene. Every committed revision passed
  verification, so it is written after a failed round too, and the outcome names the
  failure.
- **Revision files** in the log folder, best effort: a write failure is reported and the
  loop continues.
- **The Run Record file**: the framework writes each Run's boundaries and complete Run
  Record; inktrace adds events for startup, round start and completion, every file write,
  session failure, and exit. Pictures are captured as a media type and a byte count.

## What has and has not been proven

The deterministic layer is tested against synthetic drawings with known geometry and
against a 334 px bull-head logo generated by GenAI (`tests/testdata/bull.png`). The Runs
are tested through the real command and the real sergent-py runtime with a scripted model
client: commits, every rejection path, a provider failure, the round budget, and a batch.
Both Proposal Schemas pass construction and Anthropic's schema lowering offline.

No test calls a live provider. How well a given model reads the comparison picture,
chooses settings, and names shapes is for a person to judge on real drawings, from the
output and the Run Record file.

## Further studying

- [Sergent Specification](https://github.com/sergentbuild/sergent-specification): the
  execution model, the trust boundaries, and the prompt-engineering guideline this tool
  follows.
- [sergent-py](https://github.com/sergentbuild/sergent-py): the public API guide and the
  provider catalog with each provider's credentials.
- [Harvester](https://github.com/sergentbuild/sergent-py-examples/tree/main/harvester): the
  nearest gallery example, where the model draws instead of steering.
