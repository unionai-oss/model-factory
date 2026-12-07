# Round 1: ideation

Brief: a 30 s and a 60 s teaser for the RightSize decision model (Qwen3-1.7B,
three pointer heads over memory / CPU / GPU cells, read out by expected cost),
usable on its own or through `rightsizer`. Close-up, angled view of a screen;
music and SFX only; hype in tone, honest in content.

Constraints taken from the sources before ideating:

- `rightsizer` is a **design spec**. Only show commands and APIs the spec
  defines: `pip install rightsizer`, `rsz apply FILE --diff`, `rsz audit
  PLATFORM --since`, `rsz suggest PATH... --pr`,
  `rs.flyte.RightsizedEnvironment(...)`, `rs.flyte.with_runcontext(rightsize=...)`,
  an estimator member with a `url` in `rightsizer.toml` (SPEC §6.5).
- The model on its own is the Hub repo's standalone file:
  `RightSizePointer.from_pretrained(...)`, `.probabilities(messages)`,
  `.request(messages)` (`resource_tuner/bench_all/hub_pointer.py`). The
  release is staged, not public: say so in the README/caveats.
- Numbers: only the ones in the brief, all checked against `paper.md` and
  `research_log/2026-12-04-round-26-k8s3/results/rt3-train-2.md`
  (new-heldout/job: 12.4 vs 21.5 regret, 0.9 vs 4.0 first-attempt fails).
  No dollar figures anywhere (the spec's `rsz shadow` sample has dollars; we
  drop that column).

## Concept A: "Mission control"

A dark ops room. The screen is a cluster dashboard: red OOMKilled pods,
grey idle capacity. The model is introduced as a co-pilot that resizes pods
live on the dashboard; a heat map cools from red/grey to green.

- + very visual, immediately reads as "Kubernetes".
- − the model's actual mechanism (reading code, three distributions) is
  hidden behind a dashboard; it implies a live production controller, which
  neither the paper nor the spec's status supports (no production results).
- − dashboards full of numbers invite fabricated metrics.

## Concept B: "The code knows" (developer POV)

Everything happens on one developer's monitor, shot like a product film:
macro lens, slow dolly across the glass, shallow depth of field. The story is
the user's actual journey: a pod dies (OOMKilled) or idles; `pip install
rightsizer`; the model reads the task code, inputs and history; three
distributions bloom; an expected-cost read-out locks a request (the drop);
then the same thing from inside rightsizer (Flyte env, `rsz apply`, `rsz
audit`, `rsz suggest --pr`); then the results; then the brand.

- + shows the real mechanism and the real APIs, which is the point of a
  teaser for a developer tool.
- + the "lock-in" of the request is a natural music drop.
- + one visual language (angled monitor) carries both cuts; the 30 s is a
  strict subset with tighter shots.
- − risk of looking like a screen recording; needs aggressive camera, cuts,
  kinetic type and post (bloom, grain, leaks) to feel "hype".

## Concept C: "Abstract data sculpture"

No UI at first: probability mass as glowing particles falling into memory /
CPU / GPU grids, an orbiting camera, typography; the terminal only appears at
the very end for `pip install rightsizer`.

- + most "trailer-like" and abstract.
- − violates the brief's "close-up angled view of a computer screen showing
  the functionality"; does not show how to use it with rightsizer.
- − particle simulation in DOM per frame is expensive to render.

## Decision: Concept B, borrowing from A and C

B is the only concept that shows *how to use it* and *what you get*, which is
the brief. Borrow from A the 1-bar "problem" open on a `kubectl` screen (red
OOMKilled rows), and from C the glowing look of the distributions on the
model shot (bars with bloom, a cost curve that "finds" its minimum). Tone
anchors: Apple-style macro product film for the camera, modern festival EDM
for the edit (hard cuts on the beat, a riser into the drop at the lock-in).
