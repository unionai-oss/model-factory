# Round 25, H-2: the private holdout

## Context

H-2 asks one pre-registered question
([2026-12-03-round-25-h2-preregistration.md](2026-12-03-round-25-h2-preregistration.md), commit cad1f69):

> Does a residual on the rule (`g9-trees`, `joint-emp`, q 0.9, kappa 0.3) beat `rules-sized` on task families
> that no model, read-out, threshold or rule in this project has ever seen?

The seven reused held-out families gave −11.4 points, but the family-clustered interval {−24.0, +2.9} included
zero, and those families had been looked at since round 17. H-2 measures new families, scores every frozen
approach on them once, and applies the pre-registered decision rules.

**Order of work (auditable in git):**

1. Pre-registration committed (cad1f69).
2. **Generators committed before any measurement**: 8abd17a, "H-2: private-holdout generators (7 families) and
   measurement driver, committed before any measurement". No generator changed after that commit.
3. Pilot measurements (28 runs, not published, not scored), then the full measurement.
4. The sealed scorer (ec6775c, 0d4b918, then fixes) and a dry run on k8s-2 test rows. The dry run is not private
   data, and it checks that the scorer reproduces the stored k8s-2 picks.
5. One look.

## Families and mechanisms

All seven are CPU-node families of generated Python tasks (`resource_tuner/bench_private/workloads.py`). Each uses
libraries and identifiers that already appear in training (numpy, pandas, polars, pyarrow, scipy, sqlite3, zlib/bz2,
concurrent.futures, multiprocessing), but memory or CPU is set by a mechanism no existing family has. None of the
names collides with an existing family (`tests/test_bench_private.py`).

| family | memory driver | mechanism (what sets peak memory / CPU) |
|---|---|---|
| `arrow_scan` | pushdown | pyarrow.dataset scans: filter/projection pushdown vs `to_batches` vs `read_all`; selectivity and projected columns decide what is materialized; `pa.set_cpu_count`, `use_threads` |
| `polars_join` | build_side | polars joins: which side is the build side (small dimension vs large fact table), streaming vs in-memory, inner/left/semi, pre-aggregation; `POLARS_MAX_THREADS` |
| `sqlite_query` | db_storage | sqlite3: `:memory:` vs shared-cache URI vs a file DB, `cache_size`, batched vs list loading, an index or not; group/top-n/filter/join queries; reader threads |
| `sparse_cooccur` | fill_in | scipy.sparse co-occurrence: fill-in of `X.T @ X` (gram), blocked in a thread pool or serially |
| `shm_reduce` | shared_memory | a process pool over one matrix: `multiprocessing.shared_memory`, pickled chunks, or an mmap; moments / sort-median / covariance |
| `stream_compress` | backpressure | compression pipelines: map-all vs a bounded window (deque) vs read-all vs serial; zlib-1/6/9 and bz2 |
| `fft_filter` | fft_padding | FFT filtering: numpy vs scipy `workers=k`, chunked, `oaconvolve`, `fftconvolve`; padding to pow2 / fast length / circular |

**Sizes (pre-registered: >= 250 tasks per family, >= 2 runs per task at different input sizes).**
- 250 tasks per family x 2 runs = 3,500 runs (`dataset.generate_runs`, seed 2512, split `private`).
- The two runs of a task draw their input scale from two bands, 0.5-0.85x and 1.15-2.0x of the base, in random
  order. A task's two sizes therefore differ by at least 1.35x. The second run has the first as its history, with
  k8s-2's history protocol.
- The big-1 profile: pools of 1-6 workers, time budgets 30/45/60 s.

**Rows.** Measured with RightSizeCPU big-1's harness (`bench_cpu.stations.measure_cpu_pair_shard`). Two workloads
run per spot 15-CPU pod, each pinned to its own 7 cores. Peak memory is `ru_maxrss`; peak CPU is the busiest 15 s
of the per-process CPU series. Rows are built in the k8s-2 format with `bench_all.dataset.unify_row` and
`with_k8s`: need = (peak + 70 MiB Flyte runtime) x the label headroom, the four Job stagings by task crc, a Flyte row
and its Job twin per run, and k8s-2 histories.

## Run ledger

Base URL: `https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/`.

| run | what | outcome |
|---|---|---|
| [rt-private-pilot-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-pilot-1) | pilot: 2 tasks per family (28 runs), not published, not scored | succeeded, but **26/28 ok**. Both runs of one `shm_reduce` task died with "no status (killed?)" at ~0 cores, leaking `/psm_*` segments: the `multiprocessing.shared_memory` transport SIGBUSes on Kubernetes' default 64 MiB `/dev/shm`. Three shard attempts were spot-reclaimed and retried. Fixed in 0d4b918: the measurement pods get `shm="auto"`, and H-2 has its own measurement cache version. |
| [rt-private-pilot-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-pilot-2) | the same pilot after the fix | **28/28 ok**, 56/56 rows usable, 10.8 min |
| [rt-private-corpus-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-corpus-1) | the full measurement: 3,500 runs in 584 shards of 6, 24 in flight; published `rt-private-runs`, `rt-private-measured`, `rt-private-corpus` | succeeded, 22:11-06:42 UTC (509 min; the spot c5.4xlarge pool sat at its max node group size most of the night, ~1 shard/min). 0 shards lost. **3,462 / 3,500 runs measured ok** (all 38 failures are `sqlite_query`). 7,000 rows, **6,924 usable** (3,462 Flyte + 3,462 Job). |
| [rt-private-dry-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-dry-1) | scorer dry run on 200 k8s-2 test runs + twins (not private) | aborted. The sequential `gbt-dist` refit was reclaimed twice on spot. |
| [rt-private-dry-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-dry-2) | the same, gbt-dist refit in worker processes | aborted after 24 min without output. `arms._matrix` calls `row_features` once per feature (209 x 36,106 calls). Fixed (feature matrix once per row, `score_stations.feature_matrix`, equality pinned by a test). |
| [rt-private-dry-3](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-dry-3) | the same | aborted. `private_gbt` waited 46 min for spot capacity (H-2's own measurement held the pool). |
| [rt-private-dry-4](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-dry-4) | the same, CPU steps on demand | aborted. On-demand was at max node group size for 46 min. |
| [rt-private-dry-5](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-dry-5) | the same, CPU steps on demand at 3 CPU / 12 GiB | **succeeded**. Reproduces the stored k8s-2 picks (below). [dryrun-k8s2-test.json](2026-12-03-round-25-h2-private-holdout/dryrun-k8s2-test.json) |
| [rt-private-look-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-private-look-1) | **the one look**: `score_private` on `rt-private-corpus-1`'s corpus, CPU steps on demand at 3 CPU / 12 GiB, LM on on-demand T4; launched 2026-12-04 06:42:52 UTC from commit 9268214 | **succeeded**, 06:42:52-06:59:36 UTC. gbt-dist refit 438 s; G-9 arrays; 2 x 5 LM chunks on T4; aggregate 58 s. Published `rt-private-score`. Read once at 06:59:41 UTC into [h2-score.json](2026-12-03-round-25-h2-private-holdout/h2-score.json) / [h2-score.md](2026-12-03-round-25-h2-private-holdout/h2-score.md). |

**Dry-run reproduction (rt-private-dry-5, 400 k8s-2 test pods).** These are pick agreements with the stored k8s-2
arms, or differences from them:

- G-9 trees' rule, quantiles, P(GPU) and kNN distance: max abs difference 0.0 from `rt-g9-trees-2`.
- `g9-trees` picks equal the picks decoded from the stored arrays on 100% of pods. The novelty scale recomputed from
  the val rows equals the stored one (2.602).
- `gbt-dist` (refit), `rules-sized`, `rules` and `static`: 100% equal.
- `gate-rl-pointer`: 99.5% equal. `rl-pointer-argmax`: 98.5% equal.
- Language models: the decision models' distributions from fresh T4 inference differ from the stored ones by up to
  0.05 (`jev-pointer`) and 0.11 (`rl-pointer`) in probability. Argmax agrees on 99.25% / 98.5% of pods. This is
  inference-time numerics (fp16 on a T4, different batch padding), not different weights. On private rows there are
  no stored distributions, so fresh inference with the frozen weights and stored temperatures is the only option.

## Deviations

All of these were decided and written before the look's results were read. The look's code is commit 9268214.

1. **Seven families and 3,500 runs.** The plan allowed 6-8 families and "about 3,000" runs. With 7 families, the
   smallest two-sided sign-flip p is 2/128 = 0.016, not 2/64.
2. **Measurement pods get a `/dev/shm` sized to the pod** (`shm="auto"`). This is a change to big-1's pod spec.
   The pilot showed that `shm_reduce`'s shared-memory transport dies on Kubernetes' default 64 MiB `/dev/shm`, so
   half of that family's tasks would otherwise be unusable for an infrastructure reason. Memory, CPU sampling and
   the label rules are unchanged. The fix was made before the full measurement, and no generator changed.
3. **38 runs (all `sqlite_query`) failed measurement** and are dropped by k8s-2's `usable` rule, as k8s-2 drops
   failed runs. Before the look, only their count and family were read. A task whose first run failed has no
   history for its second run, as in k8s-2.
4. **Seeds 2 and 3 are not scored.** They are optional in the pre-registration. Only seed 1 (the `rsk-k8s-2`
   release) is used.
5. **Two models are refit, not loaded.** The k8s-2 arms store predictions, not fitted trees.
   - `gbt-dist` is refit on k8s-2's training rows with the arm's estimators (`random_state=0`), in worker processes,
     with the stored no-GPU threshold (0.3).
   - G-9 trees' final model is refit on k8s-2's training rows exactly as `g9_trees_run` fit it.
   - Both reproduce the stored picks and arrays exactly on k8s-2 test pods (dry run). The novelty scale (the val rows'
     q-0.9 kNN distance, 2.602) and the selection (q 0.9, kappa 0.3) are read from `rt-g9-trees-2`, not re-derived.
6. **`rules-sized`, `rules` and `static`** are applied from their stored knobs (k8s-2 arm meta). Nothing is refit.
   **Pools and gate** use their stored knobs: tree weight 0.5 for `pool-jev-pointer` and 0.6 for `pool-rl-pointer`,
   RL's no-GPU threshold 0.3, and the gate's kNN threshold tau = 3.497, i.e. the k8s-2 val q95.
7. **Language-model inference is fresh** (on-demand T4, frozen weights, stored temperatures). See the dry-run note:
   argmax agreement with the stored distributions is 98.5-99.25%.
8. **`joint-emp` tables are per calibration.** They are the k8s-2 validation pods' mean cost ratio per label cell
   under that calibration (`g8_g9.g89_eval`'s convention). Under `rt-k8sval-3` the `joint-emp` read-outs (`g9-trees`,
   `jev-pointer|joint-emp`, `pool-jev-pointer|joint-emp`, `gbt-dist|joint-emp`) are re-decoded with that
   calibration's tables. The stored-style read-outs make the same requests under both calibrations.
9. **Statistics, as implemented.**
   - The point estimate is the pod-weighted mean of the per-pod paired difference.
   - The 95% interval is the percentile interval of 10,000 multinomial resamples of the 7 families, with the
     estimate pod-weighted within each resample.
   - The sign-flip test is exact over the 2^7 assignments of the equal-weight family-mean differences, two-sided:
     |mean| >= observed.
   - "First runs" means each task's first run (`run_idx` 0), whose history is empty.
   - Dollar regret is sum(cost) / sum(cheapest cost) - 1.
   - The first-attempt failure rate is the share of pods whose first attempt does not fit.
10. **Scoring shape.** The scorer's CPU steps ran on demand at 3 CPU / 12 GiB, a shape that fits next to the
    measurement pods. The spot and on-demand 8-CPU pools were full for over an hour during the dry runs. This affects
    run time only.
11. **Per-pod data never left the cluster.** Probabilities, requests and per-pod costs stay in task outputs in the
    cluster's blob store. Only `score_private`'s aggregate JSON was read locally. `tests/test_bench_private_score.py`
    pins that the output holds no run id and no per-pod list.

## Results (the one look)

Every number below is from the one look ([h2-score.md](2026-12-03-round-25-h2-private-holdout/h2-score.md) has
every table: Job, Flyte, all pods, Job first runs, both calibrations, paired against `rules-sized` and against
`g9-trees`). The scored set is 6,924 pods (3,462 Job + 3,462 Flyte) in 7 families. Regret is in %, differences in
points.

### Primary result and decision

**`g9-trees` − `rules-sized`, Job pods, k8s-2: −11.9 points [−15.6, −8.1], sign-flip p = 0.016 (7 of 7 families
below zero). Decision rule 1 fires: the interval lies entirely below zero and p < 0.05, so the residual beats the
rule on new code.** Under the recalibrated scorer (`rt-k8sval-3`) the difference is −6.6 [−11.1, −1.6],
p = 0.047, with 6 of 7 families below zero (`stream_compress` +6.2). The sign does not flip (rule 4 does not apply),
but the effect is about half as large.

### Mean regret, Job pods

| approach | k8s-2 | rt-k8sval-3 | dollar regret k8s-2 | first-attempt failure k8s-2 | vs rules-sized, k8s-2 |
|---|---|---|---|---|---|
| **g9-trees** (joint-emp, q 0.9, kappa 0.3) | **12.6** | **16.8** | 13.4 | 0.03% | −11.9 [−15.6, −8.1], p 0.016 |
| **rules-sized** | **24.6** | **23.4** | 21.8 | 1.3% | — |
| jev-pointer\|joint-emp (SFT, seed 1) | 24.5 | 28.6 | 20.4 | 0.2% | −0.0 [−13.6, +22.7], p 1.000 |
| pool-jev-pointer\|joint-emp | 14.3 | 18.4 | 14.5 | 0.0% | −10.3 [−16.1, −3.0], p 0.062 |
| gate-rl-pointer (stored) | 68.4 | 71.9 | 52.1 | 22.5% | +43.9 [+6.7, +101.7], p 0.125 |
| rl-pointer-argmax (stored) | 82.6 | 78.6 | 59.0 | 27.3% | +58.0 [+8.8, +131.8], p 0.125 |
| gbt-dist (stored read-out) | 79.3 | 76.2 | 62.8 | 26.8% | +54.8 [+16.9, +101.1], p 0.031 |
| gbt-dist\|joint-emp | 12.9 | 16.3 | 14.9 | 0.0% | −11.7 [−16.3, −5.9], p 0.031 |
| rules | 22.9 | 22.2 | 21.0 | 0.8% | −1.7 [−4.6, +0.6], p 0.344 |
| static | 77.7 | 127.6 | 128.3 | 0.8% | +53.1 [+25.0, +82.3], p 0.016 |

Secondary slices of the primary difference (`g9-trees` − `rules-sized`):

| slice | k8s-2 | rt-k8sval-3 |
|---|---|---|
| Job pods (primary) | −11.9 [−15.6, −8.1], p 0.016 | −6.6 [−11.1, −1.6], p 0.047 |
| Flyte pods | −9.5 [−12.9, −5.9], p 0.016 | −4.3 [−7.7, +0.1], p 0.109 |
| all pods | −10.7 [−14.2, −7.2], p 0.016 | −5.4 [−9.3, −0.8], p 0.078 |
| Job pods, first runs | −15.3 [−22.4, −8.9], p 0.016 | −8.5 [−15.1, −0.7], p 0.078 |

### Per family, Job pods (regret %)

| family | pods | g9-trees k8s-2 | rules-sized k8s-2 | diff | g9-trees rt-k8sval-3 | rules-sized rt-k8sval-3 | diff |
|---|---|---|---|---|---|---|---|
| arrow_scan | 500 | 22.9 | 40.3 | −17.4 | 32.0 | 40.3 | −8.3 |
| fft_filter | 500 | 0.0 | 10.2 | −10.2 | 0.0 | 7.6 | −7.6 |
| polars_join | 500 | 9.4 | 16.1 | −6.8 | 13.6 | 16.6 | −3.0 |
| shm_reduce | 500 | 16.3 | 27.8 | −11.5 | 19.9 | 26.3 | −6.4 |
| sparse_cooccur | 500 | 3.4 | 21.1 | −17.8 | 4.2 | 18.6 | −14.3 |
| sqlite_query | 462 | 13.3 | 30.0 | −16.7 | 14.9 | 28.4 | −13.5 |
| stream_compress | 500 | 23.1 | 26.9 | −3.8 | 32.5 | 26.3 | +6.2 |

The other approaches' per-family numbers are in h2-score.md.

### Findings

1. **Primary, pre-registered: the residual on the rule beats `rules-sized` on seven never-seen families.** The
   difference is −11.9 points [−15.6, −8.1] with every family below zero, p = 0.016 (decision rule 1). The
   recalibrated scorer keeps the sign but halves the size (−6.6 [−11.1, −1.6], p = 0.047; `stream_compress` reverses).
   Per rule 4, the paper should say "beats the rule; about half as large under `rt-k8sval-3`" in the same sentence.
2. **Every private pod is novel to both novelty detectors.** The gate's kNN signal exceeds its k8s-2 val q95 on
   100% of private pods, so `gate-rl-pointer` reduces to RL everywhere. G-9's novelty is positive on 100% of pods
   too, and the mean shrinkage s is 0.62: the residual is applied at 62% of its learned size on average, not shut off.
3. The following are secondary results and, per rule 5, not headlines:
   - **The expected-cost decode carries most of the gain.** `gbt-dist|joint-emp` (plain trees, no rule) is
     level with `g9-trees`: +0.2 [−2.5, +3.0] on Job pods, and −0.4 under `rt-k8sval-3`. Against `rules-sized` it is
     −11.7 [−16.3, −5.9], p = 0.031. The same trees read out by the paper's stored decode are 79.3%. These results
     do not show what the rule residual adds beyond expected-cost decoding.
   - **The decision model does not transfer to these families.** `jev-pointer|joint-emp` is level with
     `rules-sized` (−0.0 [−13.6, +22.7]). It loses badly on `fft_filter` (75.4%) and `arrow_scan`, and does about as
     well as G-9 elsewhere. Pooled with the trees it is 14.3% (−10.3, p = 0.062).
   - **The stored read-outs that under-request fail on new code.** RL argmax, the gate and stored `gbt-dist` fail
     the first attempt on 22-27% of Job pods. Their regret is 68-83%, worse than `rules-sized` (+44 to +58 points).
   - **Plain `rules` is level with `rules-sized`** (−1.7 [−4.6, +0.6]).
4. **Dollar regret and failures move the same way.** `g9-trees` has 13.4% dollar regret against 21.8% for
   `rules-sized`. Its first attempt fails on 0.03% of Job pods, against 1.3% for `rules-sized`.

### What this does not show

- One seed of the LMs. The tree approaches are deterministic.
- One measurement harness: big-1's pinned pairs on spot c5.4xlarge, with the `/dev/shm` deviation.
- Seven CPU families of one generator author. There is no GPU or memory-bench family.
- The families were written by the same project that wrote the training families. "Never seen" means no
  model, threshold or rule was fit or selected on them; it does not mean independent authorship.

## Code changes

- `resource_tuner/bench_private/`:
  - `workloads.py` and `dataset.py`: the seven families and the k8s-2 row pipeline (8abd17a, before measurement).
  - `stations.py`: the measurement driver; `rt-private-*` publishing only.
  - `score.py` (pure): the frozen read-outs, the statistics and the decision rules.
  - `score_stations.py`: the sealed scorer tasks.
  - `report.py`: aggregates to Markdown.
- `bench_private.py`: launcher (`corpus`, `dry`, `look`, `report`).
- Tests:
  - `tests/test_bench_private.py`: generators and rows.
  - `tests/test_bench_private_score.py`: statistics; parallel gbt-dist equals the arm; the call shapes of
    `g9_arrays` -> `score_rows` -> `aggregate` -> `report`; nothing per pod in the output.
  - `tests/test_bench_cpu.py::test_no_lazy_package_imports` covers `resource_tuner.bench_private`.
