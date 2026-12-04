# Round 25, O-4 / O-5 / O-6 / O-7 / O-21 / O-22: metrics, statistics and memorization

## Context

Six offline items from the round-25 plan
([2026-12-01-round-25-methodology-review.md](2026-12-01-round-25-methodology-review.md) §1: D4/B-02, B-04, D3, B-06,
E7, D16, D8/A-M5/B-05, D12, B-07; §2 rows O-4..O-7, O-21, O-22; decision rules 5-6), on the three k8s-2 trainings
(rsk-k8s-2, -s2, -s3):

- **O-4** a metric companion to the leaderboard (dollar regret with joint per-cluster intervals, capped/geometric
  regret, median, tail quantiles, CVaR, failure, exhaust and over-provision rates, the >10x tail by cause) and dollar
  regret for every approach on the zero-shot sample;
- **O-5** per-family results for all 33 families, family-clustered inference on unseen, reweightings and rank
  intervals, and the rule "no 'best' unless P(top-1) >= 0.8 and it holds by family";
- **O-6** program-clustered intervals on test, seen/new code by corpus, first runs x seen/new, usable-pod shares;
- **O-7** a `code-lookup` memorization baseline, and decision rule 6;
- **O-21** per-axis decomposition, the top 1% of pods, calibration (NLL, ECE, quantile coverage);
- **O-22** intervals for every quoted cell of tab_cold, tab_corpus, tab_staging, tab_sens and tab_cf.

Headline numbers are the **3-seed mean** (P0.12): each pod's regret ratio averaged over the seeds, then the cluster
bootstrap over that average (training variance is not in the interval; per-seed numbers are in the JSON). Zero-shot
ran once (seed 1). Regret is against the cheapest request (round 24), Job pods, unless noted.

**Cost model.** The working tree has F-3 (GPU `MAX_ATTEMPTS` 4 -> 6). Every pick was costed under both: "fixed" (F-3)
and "HEAD" (the paper's, which reproduces every leaderboard macro checked: 11.7, 44.5, 42.7, 42.8, $30.2, $18.1,
$86.9, $119.4, zero-shot 58.5 / 45.8 / $30.5). Results below are under the fixed model unless marked HEAD; the
difference only touches GPU pods whose request exhausted 4 attempts.

## Run ledger

| run | what | outcome |
|---|---|---|
| [rt-omet-k2s1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-omet-k2s1) | `offline_metrics` on rsk-k8s-2 (corpus, 14 arm dirs, counterfactual output) | succeeded, 4.5 MB inline bundle. Superseded by -2: the code-lookup margin was chosen at its grid edge (1.5) |
| [rt-omet-k2s2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-omet-k2s2) | the same on rsk-k8s-2-s2 (12 arm dirs) | succeeded; superseded by -2 |
| [rt-omet-k2s3](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-omet-k2s3) | the same on rsk-k8s-2-s3 | succeeded; superseded by -2 |
| [rt-omet-k2s1-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-omet-k2s1-2) | rerun with the code-lookup margin grid extended to 3.0 (chose 2.0, interior) | succeeded (waited ~40 min for spot capacity); **used** |
| [rt-omet-k2s2-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-omet-k2s2-2) | the same, seed 2 | succeeded; used |
| [rt-omet-k2s3-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-omet-k2s3-2) | the same, seed 3 | succeeded; used |

All six are read-only CPU tasks (4 CPU / 24 Gi, `interruptible=True`, `max_runtime` 3 h, 2 retries, at most 3 at a
time). Everything else ran on the laptop from the bundles (`paper/scripts/o_metrics.py`, about 40 s).

**Checks.** In-cluster, 60 random (pod, variant) lookups per seed against `scoring.cost / scoring.min_cost`: max
relative error 5e-8. Unit tests pin every tensor lookup, the penalty settings and the HEAD model against `scoring`.
HEAD reproduces the paper's seed-1 numbers (above). The two rt-omet generations differ only in the code-lookup rows.

**Failure (local, no cluster cost).** The first local analysis ran the exact sign-flip test on the test split's 26
families (2^26 sign vectors, 24 GB) and was killed; G > 12 now uses 20,000 Monte Carlo flips. A second local bug
reported mean ratios as regret in a few tables; fixed before any number here was read. A third: the Poisson cluster
bootstrap scores a replicate that draws no cluster as 0 (analyze.boot does the same), which pinned family-clustered
corpus intervals with 2-3 families at exactly 0; such replicates are now dropped.

Outputs: [2026-12-02-round-25-o-metrics/o-metrics.json.gz](2026-12-02-round-25-o-metrics/o-metrics.json.gz) (every
number, per seed and 3-seed mean) and `paper/generated/tab_o*.tex` (13 tables). The per-pod bundles (4.5 MB each)
stay on the cluster as the runs' outputs.

## Findings

### 1. O-4: dollars, tails and risk (3-seed mean; HEAD in parentheses where it differs)

| approach | test mean | test $ [task CI] | unseen mean | unseen $ [task] [family] | 1st-attempt fail test / unseen | over-provisioned test / unseen |
|---|---|---|---|---|---|---|
| static | 98.0 | 194.6 [181.9, 208.7] | 121.9 (120.7) | 279.9 (260.7) | 28.6 / 44.2 | 70.1 / 54.0 |
| rules | 49.3 | 63.5 (60.0) | 54.1 (53.3) | 135.3 (121.8) | 9.0 / 14.0 | 67.6 / 55.5 |
| rules-sized | 44.6 (44.5) | 62.5 (59.0) | 43.5 (42.7) | 132.9 (119.4) [122.9, 142.5] [34.1, 186.3] | 7.2 / 10.3 | 67.5 / 60.0 |
| trees | 16.8 | 33.2 [27.1, 40.1] | 73.8 | **86.9** [81.0, 92.9] [39.6, 120.9] | 4.6 / 16.6 | 37.2 / 58.5 |
| decision | 18.9 | 45.8 | 53.9 (53.6) | 116.3 (111.9) | 5.3 / 19.3 | 35.7 / 42.9 |
| RL, argmax | 13.4 | 40.5 | 49.3 (49.0) | 109.6 (104.5) | 5.5 / 19.5 | 32.1 / 38.8 |
| pool x decision | **11.9** | 31.1 [25.2, 37.9] | 59.9 | 88.1 [82.2, 93.9] [38.7, 109.5] | 4.2 / 16.7 | 31.3 / 50.2 |
| pool x RL, argmax | 14.0 | **17.8** [13.6, 22.4] | 94.6 | 106.7 (106.3) | 4.6 / 20.4 | 34.0 / 52.9 |
| gate | 15.0 | 23.0 [17.9, 28.7] | **41.7** (41.1) | 131.2 (120.5) [122.1, 140.7] [40.6, 174.5] | 4.9 / 14.0 | 35.4 / 43.7 |

- **Dollars pick other winners on both splits, on all three seeds.** Test: pool x RL argmax 17.8% (seeds 18.1 / 17.7
  / 17.8) and the gate 23.0% lead; pool x decision, the mean-regret leader, is 31.1%. Unseen: the trees (86.9%) and
  pool x decision (88.1%) lead in dollars, while the gate (131.2%) and rules-sized (132.9%) lead in mean regret. By
  family the unseen dollar intervals all overlap (rules-sized [34.1, 186.3], trees [39.6, 120.9]).
- **F-3 changes levels, not mean-regret rankings.** It raises unseen mean regret by at most 0.8 points (rules-sized
  42.7 -> 43.5, gate 41.1 -> 41.7, seed-1 gate 42.8 -> 43.6) and unseen dollar regret by up to 19 points (static);
  the one dollar order it flips is gate vs rules-sized on unseen (HEAD 120.5 > 119.4; fixed 131.2 < 132.9), a 1-2
  point gap inside every interval. Exhaust rates under HEAD: at most 0.56% (static, unseen), 0.41% for rules and
  rules-sized, 0.32% for the gate, 0.15% or less for every trained model; zero under F-3 by construction. The
  paper's "<0.4%" is wrong for static (0.56%) and borderline for both rules (0.41%).
- **The >10x tail B-02 worried about does not occur for trained models.** No trained approach has a single Job pod
  above ratio 10 on either split; GPU-for-a-CPU-task rate is at most 0.11% (decision, unseen). The rules do: 26-27
  test pods (cpu:io_bound, CPU over-asks) carry 16% (rules) and 18% (rules-sized) of their mean regret. Capped (20)
  regret therefore equals mean regret for every trained approach.
- **Medians are 0 for most approaches** (the median pod gets the cheapest request) except static, the trees on
  unseen (20.5%), pool x RL argmax on unseen (17.1%) and code-lookup on test (9.7%). Mean regret is a tail statistic:
  CVaR(0.9) ranges 85% (pool x decision, test) to 493% (pool x RL argmax, unseen); p99 ratio 2.9-8.8.
- **Risk.** On test the trained approaches fail their first attempt on 4-6% of pods against 7-9% for the rules; on
  unseen the trained models fail 17-20% and the gate 14%, against 10.3% for rules-sized. Rules-sized buys that with
  over-provisioning on 60-68% of pods (trained approaches 31-37% on test).
- **Zero-shot sample (seed 1, 130 test / 150 unseen Job pods; tab_o4_zs).** Dollar regret on test: zero-shot 89.6%,
  rules-sized 72.3%, pool x RL argmax 33.6%. Unseen: zero-shot has the lowest dollar regret (30.5%, family CI
  [21.0, 68.3]) against rules-sized 91.3% [28.9, 147.5], RL argmax 79.5% [49.9, 106.9], gate 122.2% [38.4, 173.4];
  by family it separates from none of them except, marginally, static. In mean regret on that sample it is 45.8%
  against 40.4% (rules-sized), 43.5% (gate).

### 2. O-5: families, family-clustered inference, reweighting

- **Per family (tab_o5_family_*).** On unseen every approach wins somewhere: the trained models win both DuckDB
  families, image_batch and llm_generate (decision 94.6%), the gate knn_search, rules-sized pyarrow_csv (31.6% vs
  52.9-184.6% for trained) and recsys_train (45.0%). **Worst-family regret on unseen**: rules-sized 99.2%
  (llm_generate), gate 101.2%, RL argmax 108.7%, decision 114.2%, pool x decision 134.5%, trees 162.7%, pool x RL
  argmax 223.7% (all pyarrow_csv or llm/recsys). On test, worst family: pool x RL argmax 33.5%, pool x decision 45.3%,
  trees 51.0%, gate 70.8% (all gpu:lm_finetune), rules 438% / rules-sized 391% (cpu:io_bound).
- **The decision rule (P(top-1) >= 0.8 and holds by family) passes for no approach on either split.**

  | split | approach | P(top-1): task / program / family bootstrap | Dirichlet: family / cold-warm / joint | holds by family? |
  |---|---|---|---|---|
  | test | pool x decision | 1.00 / 0.98 / 0.77 | 0.74 / 0.76 / 0.80 | no: vs RL argmax +1.5 [-1.7, +5.1] (sign-flip p = 0.38), vs pool x RL argmax +2.2 [-0.5, +4.5] (p = 0.12) |
  | test, per seed | pool x decision | task 0.93 / 0.69 / 0.98 | Dir-family 0.48 / 0.37 / 0.77 | no on every seed |
  | unseen | gate | 1.00 / 0.80 / 0.41 | 0.38 / 0.62 / 0.58 | no: rank interval 1-4; best is rules-sized on seed 1 |
  | unseen | rules-sized | 0.00 / 0.20 / 0.34 | 0.49 / 0.38 / 0.36 | no: rank 1-7 |

  What survives on test: pool x decision is in the top 3 under every reweighting (P(top-3) 1.00) and is separated by
  family from the gate (+3.2 [+0.7, +5.5], p = 0.017), the trees, decision and the rules. On unseen, by family, only
  static separates from the best (exact sign-flip p = 1/64 on 7 families; 1/32 with DuckDB merged), and pool x RL
  argmax marginally (p = 0.047; 0.062 merged). The trees' family interval against the gate barely excludes 0
  ([+0.7, +73.3]) but its sign-flip p is 0.125.
- **Rank intervals by family (3-seed mean):** test pool x decision 1-2, pool x RL argmax 1-4, RL argmax 1-5, gate 3-5;
  unseen gate 1-4, RL argmax 1-5, decision 2-5, rules-sized 1-7, rules 1-8.
- **DuckDB merged** (6 clusters) changes no conclusion; p-values rise slightly (e.g. static 0.016 -> 0.031).

### 3. O-6: program clustering and seen code

- **Clusters on test:** 2,186 tasks, 1,107 distinct programs, 26 families. Program-clustered intervals are about
  1.3x the task-clustered width (pool x decision 11.9 [10.7, 13.1] vs [10.9, 12.8]); family-clustered about 2.6x
  ([9.5, 14.4]). The seed-1 claim "pool x RL argmax cannot be separated from pool x decision" (+0.8 [-0.6, +2.1] by
  program) holds; on the 3-seed mean the gap is +2.2, separated by program [+0.8, +3.6] but not by family.
- **Seen-code shares on usable test pods** (recomputed, P0.8): RightSizeMem 90.2% of pods (90.2% of tasks),
  RightSizeCPU 97.1% (97.1%), RightSizeGPU 40.2% (40.1%); all Job pods 81.2% (79.2% of tasks). New-program pods are
  **71.4% GPU** (685 of 960; the paper's 76% is from regenerated tasks before the usability filter).
- **Seen/new by corpus** (pool x decision, program-clustered): mem 11.4 / 19.8, CPU 9.0 / 9.0 (only 48 new CPU pods),
  GPU 9.0 / 19.5. The rules go *down* on new code (52.0 -> 37.3) because new code is mostly GPU, where rules are good
  (26.7%). The seen/new contrast is a GPU contrast.
- **First runs x seen/new** (pool x decision): first/seen 13.7%, first/new 25.9%, history/seen 7.7%, history/new
  13.0%; decision alone 20.9 / 54.7 / 11.4 / 15.7.

### 4. O-7: code-lookup, and decision rule 6

`code-lookup` copies the nearest-in-size training run with identical task code (memory scaled by input size through
the platform's accounting, x a validation-chosen margin of 2.0; that run's label CPU and GPU), and falls back to
rules-sized; 81.2% of test Job pods match, no unseen pod does. Variants: `-cheap` copies the training run's
cheapest-request CPU cell; `-hist` uses rules-sized wherever the pod has history.

| test, seen code (4,135 pods) | regret [program CI] | vs pool x decision 10.2 | vs RL argmax 11.3 | vs gate 14.4 |
|---|---|---|---|---|
| code-lookup | 28.4 [25.1, 31.9] | +18.2 [+15.3, +21.5] | +17.1 | +14.0 |
| code-lookup-cheap | 22.4 [18.8, 26.1] | +12.2 [+8.9, +15.6] | +11.1 | +8.0 [+4.7, +11.5] |
| code-lookup-hist | 20.7 [18.8, 23.0] | +10.5 [+8.5, +12.9] | +9.5 | +6.4 [+3.7, +9.0] |

**Decision rule 6 is not triggered for the familiar split as a whole**: the best lookup (code-lookup-hist, 20.7%) is 5-11 points
behind every trained approach on seen code (trees +5.0, decision +5.3, gate +6.4, pool x decision +10.5), with
program-clustered intervals that exclude 0. **It is triggered for
RightSizeCPU**: on the 1,586 seen-code CPU pods `code-lookup-cheap` scores 8.2% [5.6, 11.0], inseparable from pool x
decision (-0.8 [-3.7, +2.2]) and RL argmax (+1.3 [-1.5, +4.3]) and better than the trees, decision, pool x RL argmax and
the gate (-3 to -5 points, intervals exclude 0). On memory (models 11-17% vs lookup 25-34%) and GPU seen code (pools
and gate 5.7-9.0% vs lookup 19-27%) the trained models do much better than copying. Caveat: this is one crude
memorizer; a per-program size regression could close more of the gap, so "not memorization" is not shown either.

### 5. O-21: where the regret is, and calibration

- **Per axis (regret removed by fixing one axis to the cheapest cell, 3-seed mean, tab_o21_axis).** Test: pool x
  decision 11.9 = mem 3.3 / CPU 5.2 / GPU 3.4; RL argmax mem 6.4 / CPU 2.1 / GPU 4.9; rules-sized mem 14.6 / CPU 24.0.
  Unseen: the trained models lose mostly on memory and GPU (pool x decision mem 23.4, GPU 28.7 of 59.9; pool x RL argmax
  GPU 51.6 of 94.6); the gate's is spread (mem 11.5, CPU 12.2, GPU 18.6 of 41.7); rules-sized mem 10.6, CPU 14.0,
  GPU 18.2 of 43.5.
- **Top 1% of pods** carry 5-25% of mean regret. Unseen: cpu:pyarrow_csv (CPU axis) and gpu:llm_generate /
  recsys_train for every trained model; test: mem:tfidf_text, pandas_join and gpu:lm_finetune for the models, and
  cpu:io_bound CPU over-asks for both rules. On test, init-disk pods are over-represented (43-53% of the
  top 1% against 30% of pods); no top-1% pod is caused by a GPU on a CPU task, a missing GPU, or an OOM
  cascade above ratio 10.
- **Calibration (Job pods; label cell as target; tab_o21_calib).** On test the decision model is well calibrated
  (ECE mem 1.6%, CPU 1.8%, GPU 3.0%; 80% central coverage 95-97%: its intervals are conservative); the trees and pools
  have ECE 3-10%. RL at T = 5 is not: CPU ECE 31%, 80% coverage of the CPU label 68% (RL moved CPU mass below the label,
  toward the cheapest request). On unseen every model is overconfident on memory (80% coverage 45-56%, 95% coverage
  68-91%, NLL 2.7-3.3 nats vs 0.5-1.0 on test). Needs-a-GPU is perfectly separated on both splits (Brier <= 0.001).

### 6. O-22: intervals for the quoted cells

- **tab_cold** (3-seed mean). Unseen with history: rules-sized 16.9 [15.5, 18.4] by task, [7.1, 23.7] by family;
  trained 23.2-37.6. Rules-sized minus each trained approach: -6.2 to -20.7 by task (intervals exclude 0), but by
  family every interval includes 0 (closest: gate -6.3 [-15.4, +1.5], sign-flip p = 0.17). Per seed the smallest gap is
  6.5 (seed 1), 6.9 (seed 2), **2.3** (seed 3, RL argmax). Test first runs: pool x decision 16.2 [14.7, 17.9]; rules
  75.0, rules-sized 81.8.
- **tab_corpus**, unseen, family-clustered (2-3 families per corpus, so these are close to min-max ranges): trees CPU
  87.2 [11.8, 162.7], trees GPU 103.3 [47.5, 158.9], rules-sized CPU 24.5 [17.4, 31.6].
- **tab_sens**, unseen at penalty 20 (3-seed mean): rules-sized 400.2 [121.3, 831.7] by family, gate 454.2 [166.9,
  855.9], RL argmax 552.2. Rules-sized minus gate: seed 1 -113.7 [-130.2, -97.7] by task (as the paper) and
  [-257.4, +21.1] by family; seed 2 -16.4 [-35.9, +3.3] by task; seed 3 -31.8 [-44.0, -19.9]. At penalty 5, seed 2
  is -2.4 [-7.7, +3.0]. The sign holds on all three seeds; the task-clustered interval excludes 0 on two of three; the
  family one on none.
- **tab_staging** (test CPU-node pods, task / program CIs): every trained approach 9-20% on every staging, with
  overlapping intervals; no staging cell is quoted in the prose.
- **tab_cf** (seed 1, cluster = the sampled run; family on unseen). Moved-right on test: decision 73.6 [69.3, 77.6],
  trees 74.7 [70.6, 78.3], RL 72.2 [67.9, 76.2], pool x decision 77.3 [73.0, 80.9], pool x RL argmax 77.6 [73.8, 81.3];
  unseen by family: 72.6 [55.3, 85.9], 78.1 [55.3, 86.3], 71.6 [52.6, 78.7], 77.4 [55.3, 93.5], 72.7 [61.1, 79.7].
  Flyte-only 21.3 [18.2, 24.3]. Unmoved-kept on unseen (the "57-80% change" sentence is 1 minus these): 20.6 [14.3,
  53.7] (trees) to 42.6 [23.4, 59.8] (RL). Fetcher moved-right on test: 30.8 [25.1, 37.0] (trees) to 46.7 [39.9,
  52.9] (pool x RL argmax). `moved_exact` (medium, test) is 43-63%.

## Code changes

- `resource_tuner/bench_all/offline_metrics.py` (new): `cost_tensor` (every request's cost from
  `scoring.reward_tensor`, without the 272-call `min_cost` search), `cheapest_of`, penalty-setting re-pricing, per-pick
  lookups (ratio, per-axis replacement, flags, cause), the `code-lookup` baseline, calibration records, `build` /
  `pack` / `unpack`, and the task `offline_metrics`.
- `paper/scripts/o_metrics_collect.py` (new): finds a training's corpus, arm dirs and counterfactual output and runs
  `rt-omet-<tag>`.
- `paper/scripts/o_metrics.py` (new): every analysis above and `paper/generated/tab_o{4,5,6,7,21,22}_*.tex`.
- `tests/test_offline_metrics.py` (new, 6 tests): tensor lookups == `scoring.cost`, cheapest == `scoring.min_cost`
  and `cheapest_action`, HEAD vs F-3 GPU costs, penalty settings == `analyze._total`, code-lookup scaling, calibration,
  build/pack round trip.

No existing file changed.

## Proposed paper changes

For the lead to integrate (paper.md is not edited here). Numbers are 3-seed means under the F-3 cost model; give HEAD
in parentheses if the paper stays on HEAD.

1. **Abstract and §res-lead: no "best".** Replace "the trees pooled with the decision model are best at 11.7%" with:
   "the trees pooled with the decision model have the lowest mean regret on familiar programs (11.9% over three
   trainings), but by family they cannot be separated from RL read by argmax (+1.5 points [-1.7, +5.1]) or from the
   pooled RL model (+2.2 [-0.5, +4.5]); all three are in the top three under every reweighting of families and of first
   runs (O-5)." On unseen: "no approach is best: the gate has the lowest mean regret (41.7%) but a family-clustered
   rank interval of 1-4 and P(top-1) 0.38 under family reweighting; by family only the static request (and, marginally,
   the pooled RL model, p = 0.047) is worse than it."
2. **Abstract, dollars (D4, P0.4).** Add: "In total dollars the order changes on both splits: on familiar programs the
   trees pooled with RL read by argmax spend 17.8% more than the cheapest requests and the gate 23.0%, against 31.1% for
   the mean-regret leader; on held-out families the trees (86.9%) and the pooled decision model (88.1%) spend least, and
   the gate (131.2%) and rules-sized (132.9%) most among trained and rule approaches; by family these dollar intervals
   all overlap." Fix §res-sens "mostly agree".
3. **New table in the body: tab_o4_metrics** (+ tab_o4_risk in the appendix), with the caption sentence "No trained
   approach has a pod above 10x the cheapest cost; the rules' tail (26 cpu:io_bound pods) is 16-18% of their test
   regret. The median pod is at the cheapest request for every approach but static." Replace "<0.4% exhaust" with
   "under the paper's cost model at most 0.56% (static), 0.41% (rules), 0.32% (gate); none after F-3".
4. **tab_zs gains two columns** (tab_o4_zs): "on its sample zero-shot has the lowest unseen dollar regret (30.5%,
   family interval [21.0, 68.3]) but its mean regret (45.8%) is level with rules-sized (40.4%) and the gate (43.5%)."
5. **§res-code (D8/P0.8).** Use the usable-pod shares: "81% of test Job pods (90% RightSizeMem, 97% RightSizeCPU, 40%
   RightSizeGPU) run code identical to a training task's; 71% of the new-program pods are GPU." Add the code-lookup
   sentence: "Copying the nearest training run with the same code, scaled by input size, scores 20.7-28.4% on seen code,
   5-18 points behind every trained leader (program-clustered intervals exclude 0), so the familiar leaderboard is not
   explained by lookup alone, except on RightSizeCPU, where a lookup of the cheapest CPU cell (8.2%) matches the best
   models." Report test intervals clustered by program (tab_o6_clusters) and say in the leaderboard caption that they
   are about 1.3x the task-clustered width, and the 26-family ones 2.6x.
6. **§res-cold (D16, P0.19).** Keep "on new families with history the rule beats every model" but give it as "by 6-21
   points on the 3-seed mean (2-25 across seeds), clustered by task; by family no gap separates (closest: the gate,
   -6.3 [-15.4, +1.5], p = 0.17)".
7. **§res-sens.** "rules-sized has the lowest regret at penalties 5 and 20 on new code" holds in sign on all three
   seeds; add "clustered by task on two of three seeds (seed 2: -16.4 [-35.9, +3.3] at 20), by family on none".
8. **tab_cf caption/§res-manifest**: quote the moved-right ranges with intervals ("72-78% [68-81] on familiar code;
   72-78% on new families, family intervals reaching down to 53-61%") and `moved_exact` (43-63% on test).
9. **Calibration appendix (tab_o21_calib)** and one sentence: "on familiar code the decision model's distribution is
   calibrated (ECE <= 3%); RL at its temperature bound is not on CPU (ECE 31%); on held-out families every model's 80%
   memory interval covers the label only about half the time."
10. **Per-family appendix tables (tab_o5_family_*)** with the worst-family row, and the sentence "rules-sized has the
    lowest worst-family regret on held-out families (99.2%, llm_generate), the gate next (101.2%)".

## Open

- Bootstraps with 7 families still undercover (B-04); the exact sign-flip test is the inference to quote for unseen.
- Training variance is not in any interval (3 seeds); per-seed values are in the JSON for every cell.
- O-11 (LOFO-33) may replace the 7-family analysis as the headline (decision rule 5); not run here.
