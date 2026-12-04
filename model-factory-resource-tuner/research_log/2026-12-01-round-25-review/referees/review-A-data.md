# Referee A: benchmark construction, labels, splits, twin accounting

Scope: synthetic data, task families, labels, measurement validity, splits and leakage, and the Job/Flyte twin
accounting. Cost-model statistics, models/RL and claims-vs-evidence go to the other referees; I note where my
findings affect them.

Inputs: `paper/paper.md`, `paper/generated/*.tex`, code under `resource_tuner/`, research logs for rounds 17–24.
I did not re-raise items that rounds 23 and 24 already fixed: the oracle against the label, the 81% seen-code
disclosure, the "six of seven new libraries" claim, read-out selection, family-clustered CIs, the 180 MiB
runtime, the flat 256 Mi init container, the adapter CPU leak, the Flyte-only calibration and the kNN scaling.
I raise an already-known item only where I can show that its fix or its disclosure falls short.

What I ran locally (all `PYTHONPATH=. uv run python …` from the subproject root; scripts are in `../probes/`):
- `progs.py` / `novel.py`: regenerate the three corpora's tasks with the release settings (seed 0; 400 / 450
  `big` / 500 tasks per family) and apply the real split hash. This reproduces the paper's split sizes closely:
  CPU test runs 1,634, the same as @tab:splits. Mem test is 2,346 generated vs 2,316 usable, and GPU 1,414 vs
  1,145 usable. Novel-code share is 21% of test runs, against the paper's 19% of usable pods. So the statistics
  below describe the released corpus up to the usability filter.
- `chk1.py`: exercises `k8s.twin_need_mib` together with the probe's label function.
- `comp.py`: writes the generators' own Parquet inputs and compares file size with in-memory size.
- `stg.py`: staging balance by split, and (program, staging) overlap between test and train.
- `mm.py`: mmap share and input sizes for `image_batch` and `numpy_linalg`.

---

## B1. The simulator's memory failure boundary disagrees with the paper's own real-pod data in about 3 of 4 near-boundary cases. **Severity: blocking**

**Evidence.**
- Paper, @sec:validation "Labels as limits": "One cell below the label, 25 of the 97 runs that started were
  OOM-killed." The same section adds: "72 of the 97 Job pods that started one cell below their label still
  ran". @tab:limits gives per-staging counts.
  - If I drop init-tmpfs (confounded, see M1), disk and boto3 stagings ran 48 of 66 pods one cell below
    (17+16+15 ran; 5+6+7 OOM). That is 73% survival.
- Paper, same section: labels are "higher for 26–48% of runs", and "together they make about a third of labels
  one cell larger than necessary".
- Code: `bench_all/scoring.py:90`, `if mem >= need:`, where `need_mib` already includes the 1.05 headroom
  (`k8s.py:156`, `bench_all/dataset.py:71`). So any request one cell below the label is an OOM in the simulator
  by construction, and is charged a retry at double memory plus `OOM_PENALTY` times the label cost.
  - Simulated survival one cell below the label: 0%. Observed in real pods: 73–74%.
- The paper's explanation, the ru_maxrss floor plus mmapped inputs affecting "about a third", does not account
  for the gap.
  - Round 22 (`research_log/2026-11-06-round-22-k8s-twins.md` §2) found that the floor "moves no cell" for K8s
    labels.
  - If "a third" of labels were one cell high, survival one cell below should be about 35–45%: the over-labelled
    third plus the few runs whose peak sits in the 5% headroom band.
  - Two mechanisms the paper does not name probably explain the rest. UNVERIFIED, but checkable from the
    probe's `file` peaks (`pod_probe.Sampler` records `file`):
    1. `ru_maxrss` counts `RssFile`, which is touched shared-library pages (torch, pyarrow and numpy `.so`
       files run to hundreds of MiB). cgroup v2 charges those as reclaimable file cache, not anon.
    2. Allocator pages freed with MADV_FREE or retained by jemalloc count as anon under a generous limit and are
       reclaimed under a tight one.
- The ru_maxrss floor is also not the constant 158 MiB the paper states. Round 22 recorded four RightSizeCPU runs
  that read 290–414 MiB against own peaks below 375, so the floor depends on the parent process.

**Why it matters.**
- The cost model is the benchmark's central claim. The abstract says "each request is replayed against a
  measured run … compared with the cheapest request that would have run it".
- For most CPU-node pods, the cheapest request that would actually have run is one cell below what the
  simulator calls cheapest.
  - Every regret in @tab:leaderboard is measured against an inflated floor.
  - Requests that go one cell under the label are charged an OOM and a retry that would not happen in about 73%
    of real cases.
- This biases the comparison between approaches, not just the absolute level:
  - It rewards approaches that copy the RSS-biased label (trees, and history rules whose history carries the
    same bias).
  - It favours memory-over-asking read-outs. The paper's "Cost-aware decoding over-asks memory on purpose" and
    the decoded-vs-argmax choice are both shaped by an OOM boundary that is too strict.
  - It penalizes any approach that reads the code correctly (for example `mmap_mode`, streaming engines) and
    asks for less.
- The absolute headline numbers ("within 11.7% of the cheapest request") are not interpretable as dollars until
  the boundary is calibrated.

**Remedy.**
1. *Offline re-analysis* (about 2 CPU-hours; uses the `rt-paper-k2s*` exports and the rt-k8spod-1 results JSON).
   - In `paper/scripts/analyze.py`, add a `boundary` sensitivity:
     - Re-score every approach with `need_mib` replaced by `need_mib / 1.05`, which removes the headroom from
       the failure test only.
     - Separately, re-score with need lowered by one cell for a random 73% of CPU-node pods, using 20 draws.
   - Report the leaderboard and the decoded-vs-argmax choice under each.
   - Acceptance: report whether any top-5 ranking or read-out choice changes. If none does, state it with
     numbers. If some do, the headline must carry the caveat.
2. *Label fix plus new cluster experiment.* This is the real fix.
   - Write `k8s_probe.boundary_probe`. For about 300 CPU-node runs, family-stratified (about 13 per family) and
     covering every need decile up to 24 Gi, run primary-less Jobs (see M1) at the label, one cell below and
     two cells below.
   - Record OOM or success, and the cgroup anon, shmem and file peaks.
   - Fit `P(survive | request / ru_maxrss-need, family features)`. Either relabel the need as the smallest cell
     that survives, or make `scoring._cpu_task` probabilistic over that fit.
   - Acceptance: the simulator's survival rate one cell below the label matches the probe within ±10 pp on a
     held-out half of the probe runs.
   - Cost: about 900 pods of seconds to minutes each on spot c5, so about 15–25 node-hours over 1–2 cluster runs.
     Then a re-score of every approach from the exports, with no retraining unless the labels change. If they
     do, retraining is about 3 L4-days per seed.
   - Dependencies: M1's primary-less pod template. Coordinate with the cost-model referee.

---

## M1. The real-pod check is lower-fidelity and lower-power than the paper says, and its code no longer reproduces the released labels. **Severity: major**

**Evidence.**
1. *Extra container in the "Job" pod.*
   - Paper @tab:podprobe: "Job, generous limit: the pod the manifest describes".
   - Code `k8s_probe.py:520-528`: every Job pod is launched as a Flyte task whose primary container waits with
     a 256 Mi limit (`PRIMARY_MIB = 256`). The code's comment says this is "slack a pod-level charge can hide in".
   - Kubernetes sets the pod cgroup limit to max(sum of app-container limits, largest init limit).
   - Init-tmpfs pages are reparented to the pod cgroup (the paper's own finding). They are therefore checked
     against `label + 256 Mi`, not against `label`.
   - So the init-tmpfs results are biased toward survival by up to 256 Mi:
     - "at label 30/31", "one below 24 ran / 7 OOM";
     - "label minus staged bytes: 9 of 31 OOM", that is, 22 of 31 survived without the staged bytes.
   - A real `batch/v1` pod from the manifest in @fig:twin has no such container.
   - The paper's conclusion that the pages are enforced through the pod's limit is directionally right, but the
     22/31 survival is probably slack, not physics.
2. *Power and coverage.*
   - `validate_pods(n_per_source=48)` with `sample_rows(... max_need_mib=12288, max_input_mib=3072)`
     (`k8s_probe.py:546-557`) takes `48 // n_families`, which is 4 runs per family.
   - It covers no GPU runs, no runs needing more than about 12 GiB, and no inputs over 3 GiB.
   - With 4 runs per family, a family-specific at-label failure rate of 25% is missed with probability
     0.75^4 = 0.32. `process_pool` failed 2 of 4.
   - The large-memory end, which drives dollar regret (@sec:res-sens: "dollar regret is dominated by large
     jobs"), is unvalidated.
3. *Reproducibility bug.*
   - `k8s_probe._twin_label_mib` (`k8s_probe.py:514-515`) computes
     `k8s.twin_need_mib(row.get("required_mib") or _flyte_need(...))`.
   - Both `required_mib` (`bench/grid.py:86-88`) and `_flyte_need` (`k8s_probe.py:326-328`) add the old 180 MiB
     runtime. `twin_need_mib` now subtracts `FLYTE_RUNTIME_MIB = 70` (`k8s.py:66,137`).
   - I ran it (`chk1.py`, peak 300 MiB, 50 MiB input):

     | staging | released need | released cell | current probe need | current probe cell |
     |---|---|---|---|---|
     | init-disk | 315.0 | 384 | 430.5 | 512 |
     | init-tmpfs | 367.5 | 384 | 483.0 | 512 |
     | boto3-disk | 365.4 | 384 | 480.9 | 512 |
     | boto3-tmpfs | 417.9 | 512 | 533.4 | 768 |

   - The constant offset is +115.5 MiB.
   - If rt-k8spod-1 ran before `FLYTE_RUNTIME_MIB` changed, its labels were consistent, which is likely given the
     single commit 98b852e. Re-running it today validates labels 115 MiB more generous than the release. Any
     follow-up such as "Flyte pods at label", listed as not done in round 24, would inherit this. Whether the
     historical run was consistent is UNVERIFIED: the run's `meta[*].twin_label_mib` must be compared with the
     released `label_mem`.

**Why it matters.**
- @sec:validation is the paper's contribution 2 ("Labels checked in real pods"). The init-tmpfs evidence is
  confounded.
- The sample cannot certify per-family label correctness, and it says nothing about the large-memory pods that
  dominate dollars.

**Remedy.**
1. *Offline* (minutes).
   - Join rt-k8spod-1 `meta` to the k8s-2 Job rows by run id and staging. Report the share where
     `mem_cell(twin_label_mib) == label_mem`.
   - Fix `_twin_label_mib` to use `k8s.twin_need_mib(k8s.flyte_need_mib(peak_rss_mib), …)`.
   - Add a unit test pinning probe label equal to released label (`tests/test_k8s.py`).
   - Acceptance: 100% agreement, or the paper's at-label numbers recomputed for the disagreeing runs.
2. *New cluster experiment*, which can be the same run as B1.
   - Launch probe pods as plain `batch/v1` Jobs through the `kubernetes` client already in `k8s_pod_image`.
     The image comes from the twin manifest, with the job container as the only app container, and the result
     is read back by a sidecar-free reader task (for example the init container writes to a hostPath, or the
     job uploads `result.json` as its manifest already does).
   - Stratify by family, with about 13 runs per family. Include need deciles up to 24 Gi and inputs up to
     12 GiB, which needs the 24 Gi measure pool.
   - Acceptance:
     - per-family at-label success with a 95% Wilson lower bound of at least 90%;
     - init-tmpfs "label minus staged" OOM rate reported without the primary slack.
   - Cost: about 300 runs × 4 pods, roughly 20–30 node-hours, 1–2 runs. Shares pods with B1.

---

## M2. Job and Flyte histories are the label formula applied to the same measurement, which is not what cAdvisor reports. **Severity: major**

**Evidence.**
- Paper @sec:problem: histories "are reported the way the platform's monitoring would show them, which means
  the container's own peak for a Job".
- Paper @sec:accounting: "A Job's history is computed with the same accounting as its label, so an earlier run's
  reported peak is exactly its need without the headroom. Real cAdvisor peaks are noisier, and `max_usage` also
  counts page cache."
- Code:
  - `k8s._twin_history` (`k8s.py:322-342`) applies `container_peak_mib` (`k8s.py:145-148`) to the earlier run's
    `ru_maxrss`.
  - The label (`k8s.py:160-161`) is `1.05 ×` the same function. Flyte history is the raw `ru_maxrss`
    (`bench_all/dataset.py:47`), and the prompt adds exactly `FLYTE_RUNTIME_MIB` (`bench_all/prompting.py:50`).
  - For a run with history, `label = 1.05 × f(history_peak × size_ratio)` up to the workload's own nonlinearity.
- GPU: peak GPU memory does not scale with input size (round 20, "RightSizeGPU's vpa == size-rule"), and
  training is deterministic.
  - The GPU label of a run with history is the previous run's measured peak, mapped through the ladder.
  - `rules` and `rules-sized` score identically on GPU (26.2 / 48.6 in `tab_corpus.tex`), which is consistent
    with this.
- What real monitoring would show, for the disk stagings:
  - boto3-disk: the job writes its inputs, so their page cache is charged to the job container's cgroup.
  - `container_memory_max_usage_bytes` and `working_set` (active file) would then report about `w + B`, close
    to the tmpfs staging's number. The benchmark's disk history reports `w`.
- So the clean disk/tmpfs separation that M-models learn from history is cleaner than a real metrics stack
  provides. The probe recorded `file` peaks per container, so this is quantifiable.
- `tab_cold.tex`: rules-sized "with history" reaches 16.8% (test) and 16.9% (unseen, the best of any approach).
  RL with history reaches 6.2%.

**Why it matters.**
- The "with history" half of the benchmark (50–67% of each split) measures how well an approach inverts a known
  deterministic transform of a noiseless repeat measurement.
- @sec:res-cold's conclusion that "history does most of the work" on new code is partly true by construction.
- This also inflates rules-sized relative to learned models on unseen families, which bears on the paper's main
  unseen-family claim.

**Remedy.**
1. *Offline* (about 1 CPU-hour plus a re-score; no retraining for rules, trees refit about 1 h).
   - Build a "realistic history" variant in `k8s._twin_history`:
     - (a) multiplicative noise with the test–retest dispersion measured in M9;
     - (b) for disk stagings, add the page-cache term the probe measured (`file` peak per staging from rt-k8spod-1);
     - (c) remove the ru_maxrss floor from history only, using the probe's own-peak vs corpus-peak relation.
   - Re-score rules, rules-sized, trees and the pools on Job pods with history. LLMs need re-prompting, which is
     a scoring-only GPU job of about 2 L4-hours per model.
   - Acceptance: report the with-history regret change per approach, and whether rules-sized still ties the best
     approach on unseen.
2. *Paper text.*
   - Replace "the way the platform's monitoring would show them" with an exact description.
   - Move the circularity caveat from @sec:accounting into @sec:problem and the limitations.

---

## M3. The "Flyte pod" is a constant offset of the same measurement, and a quarter or more of its labels are in the wrong cell. **Severity: major**

**Evidence.**
- Paper @sec:validation, "The Flyte runtime": the real peak is "a median 70 MiB above the same run's peak as a
  plain Job (p10 53, p90 242 MiB)". With R = 70 the label "matches for 58%, is one cell high for 33% and one cell
  low for 9%".
- Limitations: "no Flyte pod was run with its limit at its label".
- Code: `bench_all/dataset.py:71` gives Flyte need `= (ru_maxrss + 70) × 1.05` for every run.
  - No Flyte measurement enters any label.
  - Flyte's own `File.download()` CPU is not modelled. The measured harness has no download, and `_twin_cpu`
    (`k8s.py:164-180`) prepends a download window only for boto3 Jobs.
  - So a light Flyte task with a large input has no download in its busiest 15 s, while its boto3 twin does.
- The 9% that are one cell low are process pools, DuckDB and polars: real OOMs that the simulator scores as
  successes.

**Why it matters.**
- @sec:res-training and @tab:gap compare Job vs Flyte training and transfer. With both pod types derived
  deterministically from one measurement, the conclusions are close to tautological:
  - "Flyte data does not make the models better on Jobs": no new measurement is added.
  - "a Flyte task is closer to a Job with a small fixed runtime added than the other way around": that is how
    the labels are built.
  - The adapter results.
- The abstract's framing of 64,164 pods "as a raw Kubernetes Job … and as a task submitted through Flyte" invites
  readers to treat these as two measured populations. They are one measured population and two formulas.
- Flyte regret numbers (`rF*`) are scored against labels that disagree with real containers in at least 42% of
  cells, and at least 9% are optimistic.

**Remedy.**
1. *Label fix, offline* (about 1 CPU-hour).
   - Replace the constant R with a fitted runtime model `R(family features, w)` from the 100 rt-k8spod-1 Flyte
     measurements. The family-level effect matters: process pools and DuckDB sit at about p90.
   - Recompute Flyte labels and re-score. Report how many Flyte labels move.
2. *Paper text.*
   - State in the abstract and the intro that both pod types are derived from one measurement.
   - Recast @sec:res-training as a test of learning the accounting, not of platform transfer.
3. *New cluster experiment*, already listed as not done in round 24: Flyte pods at their label.
   - About 200 runs, ideally drawn from the same B1/M1 sample so one run covers it.
   - Acceptance: Flyte at-label success at least 95%, or the share of failures reported per family.
   - Cost: about 10 node-hours.
   - Dependency: M1's label-function fix.

---

## M4. The synthetic inputs make input bytes an almost exact proxy for memory, so size-scaling rules and size features are favoured by construction. **Severity: major**

**Evidence.**
- Paper @sec:dataset: inputs are "normal floats, uniform integers, dictionary-encoded categories, random strings,
  Zipf-distributed word ids"; "Each run scales the leading dimension".
- Code: `bench/measure.py:42-66` (column generators) and `bench/workloads.py:63-72` (`scale_input` scales only
  `rows` / `shape[0]`; schema, cardinality and distribution are fixed per task).
- I ran the generators' own writer (`comp.py`, 500k rows). In-memory Arrow / Parquet file size:

  | schema | in-memory / file |
  |---|---|
  | 8 × f64 | 0.95 |
  | f64 + cat + str16 | 1.08 |
  | i64 + f64 | 1.08 |

- The pandas deep memory matched the Arrow size. Real Parquet commonly compresses 3–10×, and the ratio varies
  between runs of the same job, for example by day or tenant.
- So in this corpus `input bytes × constant ≈ in-memory bytes`, with the constant fixed per task.
- Effects:
  - The rules-sized cold start (`512 MiB + 4 × input MiB`, @tab:hyper) is well-posed.
  - History scaling by size ratio (`features.history_features`' `log_hist_mem_scaled`, and rules-sized) is
    nearly exact.
  - The tmpfs `+B` term equals the decompressed footprint.
- The CPU and GPU families loop on a time budget (`bench_cpu/workloads.py:21-24,79-85`). Their peak CPU and GPU
  memory is set by code literals (pool size `k`, model width), not data.

**Why it matters.**
- The paper's main unseen-family finding ("a rule that scales earlier runs by input size … is as good as anything
  we trained") may be an artifact of incompressible, iid, single-axis-scaled data.
- The trees' 27 numeric features get the same advantage.
- On real data, the ranking between rules-sized and the learned models is unknown.

**Remedy.**
1. *Offline* (about 1 CPU-hour).
   - Per family, report R² of `log(label need)` on `log(input bytes)` within task and across tasks.
   - Report rules-sized regret when input sizes in the prompt, features and rules are replaced by sizes multiplied
     by a random per-run compression factor (log-uniform [1, 8]) while labels are unchanged. This simulates
     compressed storage of the same in-memory data.
   - Acceptance: report the rules-sized vs gate / RL gap under that perturbation.
2. *New synthetic data plus measurement.*
   - Add a `realistic` input profile to `measure._column`: Zipf-skewed keys, low-entropy and repeated strings,
     sorted or clustered numerics, and nulls. Vary compressibility and cardinality *per run* within a task, not
     just the row count.
   - Re-measure two memory families (pandas_groupby, polars_pipeline) and one held-out family (duckdb_sql) at
     about 200 tasks × 3 runs each, around 1,800 runs.
   - Score the existing models without retraining.
   - Acceptance: the regret gap between rules-sized and the best trained approach on the new profile, with CIs.
   - Cost: about 1,800 runs × 4 per pod, roughly 8–12 spot c5 node-hours.

---

## M5. "New tasks from familiar families" are mostly exact repeats, the "new programs" are one-line edits, and three quarters of them are GPU. **Severity: major**

**Evidence.**
- Paper abstract: "On new tasks from familiar families, the trees pooled with the decision model come within
  11.7%".
- Paper @sec:res-code: "The decision model goes from 14.0% to 34.3% … the pooled RL model … barely move (12.4% to
  13.2%)".
- @sec:discussion: "New programs from familiar families cost the decision model the most and the pooled RL model
  almost nothing."
- My regeneration (`progs.py`, `novel.py`, reproducing the release splits). Test tasks whose exact code is in
  training: mem 90%, CPU 97%, GPU 39%.
  - 10 of 12 RightSizeMem families and 9 of 11 RightSizeCPU families have 100% (or at least 97%) seen test code.
  - Novel-code test runs: mem 231, CPU 48, GPU 868. GPU is 76% of the "new programs" slice, but only 22% of test
    pods.
  - Nearest-training-program distance for novel test programs, by `difflib.ndiff` changed lines: median 2 in
    every family with novel programs, that is, one line replaced (a literal such as width, depth or batch size).
- The task id determines the split (`bench/dataset.py:37-45`). 82% of RightSizeMem test tasks have the *same
  (program, staging) pair* in training (`stg.py`), so the Job code and manifest are identical up to URIs.
- The manifest's image tag is `crc32(task_code)` (`k8s.py:284`), a program fingerprint shared by every task of a
  program.

**Why it matters.**
- The test headline is an interpolation-in-size result for about 81% of pods.
- The seen/new contrast in @tab:code is confounded by corpus. @tab:corpus shows pool × RL argmax at 8.1% on GPU
  test against 15.8% on mem, so its flat seen→new line is largely a GPU composition effect.
- "New programs" do not test reading new code. They test sensitivity to one literal.

**Remedy.**
1. *Offline* (about 1 CPU-hour, from the exports).
   - (a) Stratify @tab:code by corpus (seen/new × mem/CPU/GPU) with task-clustered CIs.
   - (b) Add a program-grouped split: group by normalized `task_code` hash and re-score on test programs absent
     from training. No retraining is needed for this analysis. The exports already mark `task_code`, and the
     paper's `code_audit` exists.
   - (c) Report the distribution of edit distance to the nearest training program.
   - Acceptance: tab:code by corpus, plus a sentence stating the median edit distance.
2. *Paper text.*
   - Rename the familiar-family test to "familiar programs at new sizes" in the abstract.
   - State that the new-program slice is one-literal variants and mostly GPU.
3. *Next release, synthetic data change.*
   - Make the split assign whole programs (hash of the knob tuple) rather than task ids.
   - Enlarge the knob spaces of `python_grouping` (3 programs), `jsonl_records` (4), `pandas_join` (8),
     `image_batch` (8) and `polars_pipeline` (9).
   - Cost: generator changes plus a full re-measure, which is the same cost as a release.

---

## M6. Memory-mapped inputs are counted in full by `ru_maxrss` and counted twice on tmpfs, which inflates labels by several cells in one held-out family. **Severity: major**

**Evidence.**
- Paper @sec:validation: "memory-mapped input files, which RSS counts but the kernel can reclaim; `numpy_linalg`
  and `image_batch` both map their inputs. Neither effect makes a run fail at its label, and together they make
  about a third of labels one cell larger than necessary."
- Limitations: "on tmpfs stagings a mapped input may be counted twice."
- Code: `bench/workloads.py:576-578`, where `image_batch` mode `mmap_batched` uses
  `np.load(images_path, mmap_mode="r")` and iterates over the whole file. `bench/workloads.py:389-392` does the
  same for `numpy_linalg`.
  - Every touched page stays mapped, so `RssFile`, and therefore `ru_maxrss`, approaches the file size.
  - `k8s.container_peak_mib` then adds `B` again on tmpfs (`k8s.py:147`).
- `mm.py`:

  | family | mmap runs | share | input MiB p10 / p50 / p90 |
  |---|---|---|---|
  | image_batch (held out) | 306 | 26% | 125 / 704 / 2,998 |
  | numpy_linalg (training) | 417 | 35% | 73 / 331 / 1,905 |

- For small-batch configurations the true anon need is about one batch, so the label can be several cells high,
  not one. The real-pod probe had about 4 runs from each of these families, so it could not see this.
- The error also makes those labels exactly proportional to input bytes.

**Why it matters.**
- About 4–5% of unseen pods, and much of the unseen-family memory signal, have labels that reward
  "scale by input size" and penalize a model that reads `mmap_mode="r"` correctly.
- This feeds directly into the unseen claim that rules-sized is as good as anything.
- It also helps explain why the tmpfs counterfactual "moves the label" in 74.2% of unseen pairs against 48.6% of
  test pairs.

**Remedy.**
1. *Offline* (minutes). The corpus keeps `knobs_json`, which the scorers can read.
   - Re-score @tab:leaderboard (unseen) and @tab:cf with `image_batch` `mmap_batched` and `numpy_linalg` mmap runs
     excluded.
   - Acceptance: the unseen ranking with and without them.
2. *Label fix.* Re-measure those runs, about 1,700 in total, with cgroup v2 anon + shmem as the label instrument,
   one workload per pod so the cgroup is the workload's.
   - Alternatively, compute `RssAnon + RssShmem` from `/proc/<pid>/status` polled at 20 ms, which
     `measure._rss_mib` almost does already. Switch it from VmRSS to RssAnon + RssShmem and keep the max.
   - Cost: about 1,700 runs at 1 per pod. Many are short, so about 10–15 spot node-hours.
   - Dependency: B1 decides whether every label moves to the cgroup instrument anyway, which is better done once.

---

## M7. Process-pool labels are the largest single process, not the pool, and are systematically too low. **Severity: major** (known since round 23, not fixed and not quantified)

**Evidence.**
- Paper @sec:validation: "Both failures were process pools, where the label records the largest single process
  but the cgroup counts all of them together." Limitations repeat this.
- Code:
  - `os.wait4` in `bench/measure.py:264` and `bench_cpu/measure.py` returns the maximum `ru_maxrss` over the
    child and its waited-for descendants, not the sum.
  - `bench_cpu/workloads.py:237` uses `ProcessPoolExecutor(max_workers=k)` with k up to 6 (`PROFILES["big"]`).
  - CPU was already fixed to sample the whole tree (`TreeCpu`). Memory was not.
- In rt-k8spod-1, 2 of the 4 sampled process_pool runs OOMed at their label. Round 24's "not done" list includes
  "Fix the `process_pool` labels".
- The family is about 900 runs, about 1,800 pods, all in training, validation and test. The simulator scores
  at-label requests for these pods as successes, although about half would OOM in reality.
- The Flyte label is "one cell low" for the same reason.

**Why it matters.**
- A training family teaches every model the wrong memory for process pools.
- At least a few percent of test CPU-corpus pods are scored with an optimistic oracle.

**Remedy.**
1. *Label fix plus measurement.*
   - In `bench_cpu/measure.run_workload`, add a tree-memory sampler alongside `TreeCpu`: the sum of PSS, or of
     RssAnon + RssShmem, over the tree every 50 ms, recorded as `peak_tree_mib`.
   - Re-measure the process_pool family (900 runs, about 4 node-hours) and relabel.
   - Re-score from the exports. Retraining is optional, but needed if claims about process pools stay in the paper.
   - Acceptance: process_pool at-label success of at least 95% on 20 real pods (fold into the M1 probe).
2. *Offline now:* report process_pool's share of test pods and the leaderboard with the family excluded.

---

## M8. The CPU half of the benchmark is not validated in real pods, and RightSizeMem has no CPU window label at all. **Severity: major**

**Evidence.**
- Paper contribution 1 claims "CPU use at the 15-second resolution of cluster monitoring". In fact:
  - RightSizeMem (14,234 of 32,082 usable runs, 44%) has only mean cores
    (`bench_all/dataset.py:72`, `cores = avg_cores`).
  - Its throttling is `max(1, mean/limit)` (`bench_all/scoring.py:77`). Any request at or above the mean is
    never throttled, even though workloads cap their own threads at up to 3 (`bench/envs.py` comment) and could
    burst far above the mean.
  - The RightSizeMem mean is computed over a run that shared a 12-CPU pod with 3 other workloads
    (`MEASURE_CONCURRENCY = 4`).
- Real-pod validation (@tab:podprobe) tested memory only. Nothing checks that a pod limited to `c` cores takes
  `throttled_seconds(series, c)`. CFS-quota throttling of bursty multi-thread pools at a 100 ms period is often
  worse than proportional.
- That model is why "the label is not the cheapest request" (@sec:cost: "one CPU cell below the busiest window is
  often cheaper"). That conclusion rests on an unvalidated simulator.
- The paired-slot measurement used for RightSizeCPU big-1 agreed with single-pod cgroup measurements "43/44 in
  the same CPU cell, range 0.97–1.45" (round 20 log). Measurement reproducibility is therefore about one cell at
  the tail, and the test–retest dispersion of labels is unreported (see M9).
- Round 24 does not list CPU validation as not done; it is simply absent.

**Why it matters.**
- @tab:corpus shows the CPU corpus has the largest spread between approaches (trees 12.7% against rules-sized
  59.5% on test; 87.3% against 24.5% on unseen).
- The CPU throttle model drives a large share of regret. Neither it nor the mean-cores shortcut for 44% of runs
  has been checked against a real CFS quota.

**Remedy.**
1. *New cluster experiment*, `k8s_probe.cpu_probe`.
   - Take about 150 runs, 100 RightSizeCPU and 50 RightSizeMem, family-stratified.
   - Run each as a primary-less Job at CPU limits {label, one cell below, two below, 0.5× label}, logging wall
     time and cgroup `cpu.stat` `nr_throttled` / `throttled_usec`.
   - Compare the measured slowdown with `scoring.stretch(row, cores)`.
   - Acceptance: the median ratio of measured to simulated slowdown is within [0.9, 1.1] and the p90 is reported.
     If not, recalibrate `stretch`.
   - Cost: about 600 pods × 30–90 s, about 10 node-hours.
2. *Offline.* Report the leaderboard with CPU-axis cost removed for RightSizeMem rows (memory and GPU axes only),
   to bound how much of the mem corpus's CPU regret is an artifact of the mean-cores model.
3. *Paper text.* Correct contribution 1. The 15 s resolution applies to RightSizeCPU only.

---

## M9. GPU labels: about 9% are modelled on machines the run never used, and selection removes the hard cases. **Severity: major** (partly known; the offline disclosure is still missing)

**Evidence.**
- Paper @sec:dataset: "For machines a run was not measured on, we model the fit … their L4 labels come from that
  peak." @tab:corpora caption: 1,569 censored, 51 failed, and 432 "filled the device" excluded.
- Round 21 log: of 8,380 usable runs,
  - T4 74.7%;
  - L4 548, all modelled from single-L40S peaks;
  - 4xL4 214, all modelled because no 4xL4 shard ran;
  - 8xT4 74.
- Censoring is concentrated in lm_finetune (433), llm_generate (358, held out), encoder_infer (211) and
  recsys_train (210, held out).
- Code:
  - `bench_gpu/grid.py:99-108`: `per_gpu_need` with `DEFAULT_IMBALANCE = 1.25` when a sharded run was measured on
    one GPU.
  - `fits` requires `per_gpu_need ≤ capacity` with zero headroom.
- The L4 labels come from L40S peaks. On a device with 44 GiB free, cuDNN workspace search and the caching
  allocator can reserve more than they would on a 22 GiB L4. The round 18 pilot saw cuDNN try 3–8 GB workspace
  allocations and fall back. This plausibly biases runs at the L4/L40S boundary toward L40S. UNVERIFIED.
- Dropping the 432 device-filling runs and the capacity-censored runs removes the runs nearest each boundary.
  This makes the GPU axis easier, and it does so differently for the held-out GPU families, which are 36% of
  unseen pods.

**Why it matters.**
- GPU dominates dollar regret. "Familiar vs held-out" differences include a corpus-mix effect the paper already
  notes, and the GPU labels at the expensive end are partly a model.
- Selection bias differs by family, so held-out GPU numbers come from a non-representative subset.

**Remedy.**
1. *Offline* (minutes, from the corpus). Add a table: per GPU family and split, the share of usable runs whose
   label device was (a) measured, (b) modelled from an L40S peak, or (c) modelled through the sharding
   imbalance, plus the censored and fills-device counts. Re-score the leaderboard with (b) and (c) removed.
   - Acceptance: the table, plus the ranking with and without modelled labels.
2. *New cluster experiment.* Re-measure about 150 runs whose L40S peak is 12–30 GiB on an A10G (22 GiB; listed
   in @tab:ladder, so the image works) to test the modelled 22 GiB fit directly.
   - Acceptance: the agreement rate of modelled vs measured fit, at least 90% or reported.
   - Cost: about 150 runs × about 2 min on A10G, around 5 GPU-hours plus queueing (A10G can queue for more
     than an hour).
   - The 4xL4 re-measure is already on round 24's list.

---

## M10. There is no test–retest noise floor for any label. **Severity: major**

**Evidence.**
- No section reports what regret a perfect model would have if the run were measured again.
- The only reproducibility evidence:
  - CPU: 44 runs, slot vs single pod, ratio range 0.97–1.45.
  - Memory: rt-k8sval-2's sibling-process rerun of 176 runs ("measured over predicted 0.999–1.000 at the median";
    the tails are not reported in the paper).
  - GPU: none.
- The top approaches differ by about 1 pt on test (pool × decision 11.7, pool × RL argmax 12.5, gate 13.4).
  Seed ranges are 11.7–12.0 and 12.1–17.5.

**Why it matters.** Without a measurement-noise floor, nobody can tell whether 11.7% is near the irreducible
regret, or whether differences of 1–2 points between approaches exceed label noise.

**Remedy.** *New cluster experiment plus offline analysis.*
- Re-measure about 300 random evaluation runs (100 per corpus) with the original harness at the original seeds,
  using the same pod shapes and, for CPU, the same slot setup.
- Score the replicate's label as a predictor through `scoring.cost` with `oracle="cheapest"`.
- Acceptance: report the noise-floor regret per corpus with a CI. Add it as a "re-measure" row on the leaderboard.
- Cost: about 6 CPU node-hours plus about 3 GPU-hours (T4).
- Dependencies: none. It can run alongside B1 and M8.

---

## m1. Held-out families have few distinct programs. **Severity: minor**

**Evidence.** My regeneration gives distinct programs per held-out family:

| family | distinct programs |
|---|---|
| image_batch | 8 |
| pyarrow_csv | 30 |
| knn_search | 36 |
| duckdb_sql (CPU) | 45 |
| duckdb_sql (mem) | 76 |
| recsys_train | 339 |
| llm_generate | 417 |

- The paper's family-clustered intervals (round 24) address the 7-cluster problem.
- Within mem/CPU, the held-out evidence rests on about 190 programs, and one family is 8 programs.

**Remedy.** *Paper text plus offline.* Add the distinct-program count per family to @tab:families, using
`paper.paper_audit`, which already computes it. Acceptance: the column is present.

## m2. `t_peak_frac` is 1.0 for small workloads because of the ru_maxrss floor. **Severity: minor**

**Evidence.**
- `bench/measure.py:276`: `t_peak = next((t for t, r in samples if r >= 0.9 * peak), wall)`. `samples` are the
  child's own VmRSS, but `peak` includes the parent's inherited high-water mark (about 158 MiB or more).
- So any workload whose own peak is below about 142 MiB never reaches the threshold, and its `t_peak_frac = 1.0`.
- The simulator then charges a failed attempt for the whole run (`scoring.py`,
  `st * max(tpf, .05)`), overstating OOM cost for the smallest jobs.

**Remedy.**
- *Offline label fix.* Recompute `t_peak_frac` against `max(samples)` instead of `ru_maxrss` from stored samples.
  If the samples were not kept, set `tpf = 0.5` for rows where `peak_rss_mib < 170` and re-score.
- Acceptance: the share of rows with `tpf == 1.0` before and after, and the regret change.

## m3. Failed or censored earlier runs vanish from history. **Severity: minor**

**Evidence.**
- `bench/dataset.py:112` adds an earlier run to history only `if r.get("ok")`. The same pattern is used in the
  CPU and GPU dataset modules.
- A real platform's history shows an OOMKilled earlier run, which is very informative.
- Censored GPU runs (CUDA OOM on the largest machine) are therefore invisible to the later run of the same task.

**Remedy.** *Synthetic data change.* Include failed earlier runs as `{status: "OOMKilled at <request>"}` entries,
or at least report how many rows lost a history entry. Offline, minutes.

## m4. The paper's monitoring-fidelity statements are inaccurate in several places. **Severity: minor**

1. GPU history peaks are NVML at 0.5 s (`bench_gpu/measure.py`), while the platform's DCGM exporter samples every
   30 s (`bench_gpu/grid.py:69`).
2. Flyte history is `ru_maxrss + 70` (a constant), not "as Flyte's UI would" report it.
3. The trees see Flyte history *without* the runtime (`features.history_features` reads raw `peak_mem_mib`),
   while the LLMs see it with the runtime.
4. RightSizeMem history has no busiest-window CPU.

**Remedy.** Paper text in @sec:problem and @sec:accounting.

## m5. Staging balance (checked, no issue). **Severity: none; recorded for completeness**

- `stg.py`: the staging shares by split are within ±3 pp of 30/20/30/20 for train, test and unseen. Validation has
  14% init-tmpfs against the target 20%, because n is small.
- The staging hash (`k8s-staging:` salt) is independent of the split hash.
- No family or split correlation found.

---

## Ranking summary

| ID | title | severity |
|---|---|---|
| B1 | Simulator OOM boundary contradicts the real-pod one-cell-below survival rate (73% vs 0%) | blocking |
| M1 | Real-pod check: extra 256 Mi primary container, 4 runs/family, no large/GPU, probe code now mislabels by +115 MiB | major |
| M2 | Histories are the label formula on the same measurement; not cAdvisor | major |
| M3 | Flyte pods are a constant offset of the Job measurement; ≥42% wrong cell; no Flyte download CPU | major |
| M4 | Incompressible iid synthetic inputs make input bytes ≈ memory; favours size rules | major |
| M5 | Familiar test is about 90–97% seen code (mem/CPU); "new programs" are one-line edits, 76% GPU | major |
| M6 | mmap inputs: RSS counts the whole mapped file (and twice on tmpfs); multi-cell labels in held-out image_batch | major |
| M7 | process_pool memory labels are the largest process, not the pool | major |
| M8 | CPU throttle model never validated; RightSizeMem CPU is mean-cores only (44% of runs) | major |
| M9 | GPU labels partly modelled (L4 from L40S, 4xL4 fit), with selection bias from censoring | major |
| M10 | No test–retest noise floor | major |
| m1 | Held-out families have few distinct programs | minor |
| m2 | `t_peak_frac` = 1 for small workloads because of the floor | minor |
| m3 | Failed earlier runs dropped from history | minor |
| m4 | Monitoring-fidelity statements inaccurate | minor |

Suggested execution order:
1. The offline items: B1-1, M1-1, M5-1, M6-1, M7-2, M8-2, M9-1, m1, m2. All run from existing exports in under a
   day of CPU.
2. One combined cluster probe of primary-less Jobs covering B1-2, M1-2, M3-3, M7 and M8-1, plus M10. Roughly 60
   CPU node-hours and 3 GPU-hours.
3. Then M4-2 and M9-2 as separate small measurements.
4. Then relabel, re-score, and retrain only if labels move by more than a cell for more than 5% of pods.
