# Round 25, H-2: pre-registration of the private holdout

Written and committed **before** any private family was generated, measured or scored. Nothing below may change after
the first look; any deviation is logged in the results entry as a deviation, with its reason.

## Question

Does a residual on the rule, the G-9 trees (`g9-trees`, `joint-emp` read-out, novelty quantile q = 0.9,
shrinkage kappa = 0.3, as frozen in [round-25-g8-g9](2026-12-03-round-25-g8-g9.md)), beat `rules-sized` on task
families that no model, read-out, threshold or rule in this project has ever seen?

On the seven reused held-out families it reached 32.2% against 43.5% (−11.4 points), but the family-clustered
interval {−24.0, +2.9} includes zero, and those families had been looked at since round 17 (E6).

## Data

- **6–8 new families** of generated Python tasks that run on CPU nodes. Each one reuses libraries and identifiers
  that already appear in training ("familiar tokens"), but its memory or CPU is decided by a mechanism that no
  existing family has ("new mechanism"). No GPU families: the multi-GPU part of the ladder does not schedule reliably
  (big-2), and the single-GPU part alone would not test a new mechanism.
- The families are chosen, and their generators committed, before anything is measured. They are chosen for their
  mechanism, never for how any approach does on them.
- About 3,000 runs in all: at least 250 tasks per family, each run at least twice on inputs of different sizes (so
  later runs have a history), with the same history protocol as k8s-2.
- Measured with RightSizeCPU big-1's harness: peak memory and the busiest 15 seconds of CPU per run, with the k8s-2
  label rules (70 MiB Flyte runtime, the four Job stagings, the Flyte twin).
- Published only to `rt-private-*` artifacts. Per-pod rows are read only by a `score_private` station, which emits
  aggregates with family-clustered intervals. No per-pod row, prompt or request is downloaded to a laptop or shown
  in the paper.

## Approaches (all frozen; nothing is refitted, retuned or re-selected on the private families)

Primary:
1. `g9-trees`, `joint-emp` (q 0.9, kappa 0.3).
2. `rules-sized`.

Secondary, in this order:
3. the supervised decision model, seed 1, read by expected cost (`jev-pointer|joint-emp`);
4. trees pooled with the decision model, read by expected cost;
5. the gate (`gate-rl-pointer`), as stored;
6. RL read by argmax, as stored;
7. trees (`gbt-dist`), stored read-out and `joint-emp`;
8. `rules` and the static request.

Seeds 2 and 3 of the language models are scored if they run in the same session. They do not change the primary
analysis.

## Metrics

- **Primary metric:** mean per-pod regret against the cheapest request, Job pods, six-attempt scorer, `x2`
  escalation, default `k8s-2` calibration.
- **Primary comparison:** the paired difference `g9-trees` − `rules-sized`. The family-clustered 95% bootstrap
  interval (10,000 resamples of families) and the exact sign-flip test across families (two-sided).
- **Secondary:**
  - the same difference under the recalibrated scorer (`rt-k8sval-3`), on Flyte pods, and on first runs only;
  - each secondary approach against `rules-sized` and against `g9-trees`, under the same tests;
  - per-family regret for every approach, as aggregates;
  - dollar regret;
  - first-attempt failure rate.

## Decision rules

1. **The residual beats the rule on new code** if and only if the primary interval lies entirely below zero **and**
   the sign-flip p < 0.05. With 6 families the smallest two-sided p is 2/64 = 0.031, so this requires every family
   to go the same way.
2. **The residual is level with the rule** if the interval includes zero. The paper then says that no trained
   approach is shown to beat the rule on new code, private holdout included.
3. **The residual is worse than the rule** if the interval lies entirely above zero.
4. The recalibrated scorer is reported beside the primary result. If it flips the sign of the point estimate, the
   paper says so in the same sentence as the primary result.
5. No secondary result is promoted to a headline claim, whatever it shows.

## Looks

One look, after all approaches have been scored on all families. It is logged in the results entry with the run URL
and time. A second look needs a new pre-registration.
