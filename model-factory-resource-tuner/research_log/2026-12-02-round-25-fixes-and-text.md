# Round 25, F and P0: code fixes and paper corrections that need no new data

## Context

Work packages F (code fixes, each with a unit test) and the no-data part of P0 (paper text) from the round-25 plan
([2026-12-01-round-25-methodology-review.md](2026-12-01-round-25-methodology-review.md)). No cluster runs; the only
data-dependent change (P0.5) uses O-17 from [round-25-o0-o17](2026-12-02-round-25-o0-o17.md).

## Code changes (F)

All in `resource_tuner/`; tests in `tests/test_round25_fixes.py` (22 tests). Full suite: 524 passed, 1 skipped.

| id | change |
|---|---|
| F-1 | `bench_all/k8s_probe.py`: the probe's label helpers use the 70 MiB Flyte runtime (`k8s.flyte_need_mib`) instead of `required_mib`'s 180 MiB; generous-limit sizing too. No published number used the old helpers. |
| F-2 | `k8s_probe.py`: new `label_and_below_mib`; no "one cell below" pod at the bottom cell (V-1), and the report's n counts only pods with a cell below. |
| F-3 | `bench_gpu/scoring.py`: `MAX_ATTEMPTS = 6` (the ladder T4 → L4 → L40S → 4xL4 → 8xT4 → 4xL40S has 6 shapes), so an exhausted request can no longer score below a succeeding one (B-07). `paper/scripts/analyze.py` `regret()` gains `fail_rate`. |
| F-4 | `bench_all/scoring.py`: the cheapest request breaks ties toward the smaller request (B-09). 209 rows change their released cheapest request; regret is unchanged. |
| F-5 | `bench_all/k8s.py`: Job URIs carry `_run_key(task, k)` (crc32) instead of `run-{k}` (E8). Affects future prompts only. |
| F-6 | `bench_gpu/dataset.py`: `torch_max_allocated_mib` is kept (nullable). The offline GPU re-label is still to do. |
| F-7 | `bench_all/scoring.py`: `reward_tensor(row, escalation)` → `[17,16,18]` cost / cheapest-cost ratios; matches `cost()` cell by cell (rtol 1e-12). |
| F-8 | `bench_all/scoring.py`: `observe(row, action, escalation)`: what monitoring records for a request (OOM at the limit with no peak; CUDA OOM at capacity; CPU capped at the limit; throttling). Agrees with `cost()` attempts. |
| F-9 | `bench_all/scoring.py`: `escalation` ∈ {`x2` (default), `x1.5`, `x4`, `human`, `same`} through every cost path. Default results are byte-identical on 763k (row, request) pairs. `human` = one failure, then the label, plus `HUMAN_DELAY = 2.0` oracle costs; `x1.5` gets 17 attempts; GPU `x1.5`/`x2` climb one shape per retry, `x4` two. `k8s.twin()` now drops cached `_cheapest*` fields so a twin cannot inherit a stale oracle. |
| F-10 | `bench_all/hub.py` (`decoder_config`, `select_readout`), `hub_pointer.py`, `hub_cards.py`: `rightsize_config.json` carries the validation-chosen read-out and the decoder matrices; `RightSizePointer.request` follows it (configs without `readout` keep argmax). Not yet checked against a re-staged release (R0). |

Also: `bench_all/paper.py`'s O-17 helper imported `k8s.SUFFIX` inside a function, which the bundler test rejects; hoisted.

**Open decision (for O-15).** Under `same` and `human`, a request that never succeeds pays only for its attempts, so
a GPU task given no GPU under `same` scores about 1.001x the cheapest request: the B-07 shape again. O-15 must report
`fail_rate` beside regret or add a failure penalty.

## Paper changes (P0)

`paper/paper.md`, synced to `sections/*.tex` with `make sync`; `make report` rebuilt the HTML and PDF in
`benchmarks/`. `tests/test_mdsync.py` passes. TODOs in `paper.md` are `\iffalse … \fi` blocks (an HTML comment would
leak into the LaTeX).

| item | status |
|---|---|
| P0.1 | done: release in the future tense until R0 |
| P0.3 | done: per-approach changes on unseen; bold on unseen labelled task-clustered (switch to family-clustered waits for O-5) |
| P0.4 | done for the text: "mean per-pod regret" named; dollar regret beside each headline ranking; §res-sens fixed |
| P0.5 | **done**, after O-17: the "drawn independently, 40% more workloads" sentence replaced (same 13,968 runs; the same sample for all seeds); §res-training says the unseen gain (8.4 / 9.3 / 12.5 points) is a Flyte twin against a second epoch |
| P0.7, P0.9, P0.10, P0.13–P0.17, P0.19 | done |
| P0.8 | done except the distinct-programs column, which went into the new appendix table @tab:vocab (`tab_families.tex` has no generator) |
| P0.11 | done; stale `generated/fig_leaderboard.dat` and `fig_leaderboard_ticks.tex` deleted (unreferenced, not recreated) |
| P0.12 | partial: the "seed 1 slightly optimistic" sentence corrected; the 3-seed headline needs the seed-2/3 analysis JSONs, which are not local |
| P0.18 | caveats added; the RL curve figure is a TODO |
| P0.20 | done: `probes/e_vocab.py` and `probes/progs.py` run locally; @tab:vocab added |
| P0.21 | done; the per-corpus update waits for O-2 |
| P0.2, P0.6 | waiting for O-12(d) and O-18 |

Numbers left for later items: "fewer than 0.4% exhaust" (B-07), "a third of labels one cell high" (A-B1/V-1, O-1),
the adapter sentence (P0.6), the manifest claims (P0.2), contribution 3's intervals (D16, O-22), and zero-shot's 30.5
in the unseen dollar column (dagger only).
