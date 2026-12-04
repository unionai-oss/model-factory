# Area chair E: second-round review of RightSize Bench (k8s-2)

Scope. I read `paper/paper.md`, the code under `resource_tuner/{bench,bench_cpu,bench_gpu,bench_all}`, the
research-log index and rounds 7, 16, 20–24, and the four round-1 reports (A data, B cost/stats, C models/RL,
D claims). This report does not re-check their findings. It has two parts: what all four missed (mainly
methodology), and next-generation research proposals for downstream agents.

What I ran locally (scripts in `../probes/`, run with `PYTHONPATH=. uv run python …` from the subproject root):
- `../probes/e_vocab.py` regenerates 60 tasks per family for all 33 families. Per family, it measures the "core" code
  vocabulary (identifiers, attributes, keyword names and short string literals that appear in at least 20% of
  the family's tasks), how much of it other families share, and how many function names the family uses.
- `../probes/e_escalate.py` prices under- and over-asks of memory on hand-built rows through `bench_all/scoring.cost`.

What I did not re-raise. Everything in A (B1, M1–M10, m1–m4), B-01…B-13, C1–C12 and D1–D16. Where a finding below
touches one of those, I name it and say what is new.

---

# Part 1. New findings

## Leakage audit (requested; mostly negative)

The task asked for a hard look at every path from measurement into the prompt or features. Results:

| path | verdict |
|---|---|
| Result file in B | **No leak.** `RESULT_BYTES = 4096` is a constant (`bench_all/k8s.py:92`), so B carries nothing measured. It does mean no task ever writes real output (E9). |
| Init-container limit = 256 Mi + ⌈B⌉ | Not a measurement leak, because B is computed from input sizes the prompt already shows (`k8s.py:269-276`). It does print the tmpfs label increment, but only for init-tmpfs (D2(d) already raises this). |
| Input metadata | Clean. `describe_input` (`bench/workloads.py:741ff`) shows only format metadata. The features read `inputs_json` but use only kinds, column counts and npy shape (`bench/features.py:42-70`). Cardinalities (`distinct`, `len`) never reach any approach. |
| History | No leak of the *current* run's measurement: run k sees runs 0..k-1 (`bench/dataset.py:98-120`). The real problem is that history is an *oracle* history, measured as if no limit had ever been applied (E1). |
| Run index in the Job URIs | **A minor side channel** (E8). |
| Image tag `crc32(task_code)` | A program fingerprint (A M5 already raises it). It is an exact lookup key between train and test pods of the same program, and it exists only in Job prompts. |

## E1. History is an oracle history: earlier runs are measured as if no limit had applied. In deployment they are generated, and censored, by the policy's own earlier requests. **Major**

**Evidence.**
- `bench/dataset.py:98-120` (`attach_history`) gives run k the *measured* peak of runs 0..k-1. The CPU and GPU
  dataset modules do the same. Every measurement ran under a generous pod: a 24 GiB pod for RightSizeMem
  (`bench/envs.py:66-80`), 7-core slots for RightSizeCPU (`bench_cpu/measure.py:103-115`), and the largest device
  reached for GPU.
- `k8s._twin_history` (`k8s.py:322-342`) re-expresses that uncensored peak in the twin's units. Nothing in the
  data path depends on the request any approach made for runs 0..k-1.
- In a real cluster, what the monitoring shows for run k-1 depends on the request made for it:
  - **Memory under-ask:** the run is OOMKilled and there is no peak, only "need > r". A retried run's peak is
    the peak at the doubled request.
  - **CPU under-ask:** usage is capped at the CFS quota, so the busiest 15 s reads at most the limit. The
    simulator's own cheapest request deliberately throttles one cell below the busiest window (round 24,
    Finding 1). So the history *that request* would leave behind understates the need, and a history rule
    re-asks for the throttled value.
  - **GPU:** a CUDA OOM on device d reveals only "peak > capacity(d)".
- The rules show the ratchet. `rules` and `rules-sized` take `max(history cores) × margin`
  (`bench_all/arms.py:104-108`). The CPU margin grid is (1.0, 1.25) (`arms.py:121`), and validation picks 1.0
  (tab:hyper). Under censored history, a margin-1.0 CPU rule that once under-asks can never recover: it reads
  its own limit back as the need. The benchmark cannot show this, because its history ignores the rule's own
  earlier requests.
- How much this matters: runs with history are 50–67% of each split (tab:splits text). Rules-sized with history
  is the best of any approach on unseen families (16.9%, tab:cold), and the paper's main unseen-family
  conclusion rests on that cell.

**Why it matters.**
- The "with history" half of the benchmark measures an approach that reads a history no deployed approach
  produces. Approaches that over-ask (decoded pools, padded rules) leave clean histories. Approaches that
  under-ask or throttle on purpose (RL argmax, the cheapest request itself) would degrade their own future
  inputs.
- So the ranking between them on history pods is not what a deploying team would see. The oracle is not
  self-consistent across a task's lifetime either: the cheapest request for run 1 spoils run 2's history.
- A covers part of this ground: M2 (history equals the label formula) and m3 (failed earlier runs vanish). E1 is
  a different mechanism: *policy-dependent censoring and feedback*.

**Remedy (offline re-analysis; then part of the Evaluation-v2 deployment simulation, proposal E-d).**
1. Add `observe(row, action) -> dict` to `bench_all/scoring.py`. It returns what monitoring would record for
   that request:
   - memory: `{"status": "OOMKilled", "limit": r}` on the failed attempts, and the peak at the request that
     finally succeeded;
   - CPU: `busiest_window(min(series, limit))` and the mean of the capped series;
   - GPU: OOM at capacity(d), or the peak on the device that succeeded.
   Unit-test it against `cost()` so the attempts agree.
2. Write `paper/scripts/selfhist.py`, which replays each test and unseen task's runs in `run_idx` order. For
   each approach, it rebuilds the history of run k from that approach's own requests on runs < k, then
   re-predicts:
   - rules, rules-sized and the trees: CPU only, minutes;
   - the pointer models: re-prompting about 11.5k Job pods per model, about 1–2 L4-h each.
   Report the with-history regret for oracle history and for self-generated history, per approach, with
   task- and family-clustered intervals.
3. Acceptance:
   - a two-column (oracle / self) version of tab:cold;
   - a statement of whether rules-sized still leads on unseen-with-history;
   - for each rule, the count of tasks stuck in a CPU ratchet.
- Dependencies: per-pod requests for the LMs (the `rt-paper-k2s*` exports), plus the probs re-export
  (C's E0) for the decoded read-outs.

## E2. The replay simulator assumes the run's trace does not depend on the request. Several workloads change their memory use to fit the limit they get, and about a fifth of the unseen pods are such workloads. **Major**

**Evidence.**
- *DuckDB without a memory limit.*
  - In RightSizeMem, `memory_limit` is `None` in 2 of 5 draws (`bench/workloads.py:257`). RightSizeCPU's DuckDB
    never sets it (`bench_cpu/workloads.py:141-156`).
  - DuckDB's default buffer-pool limit is 80% of the memory it detects. Recent releases take the cgroup limit
    into account (UNVERIFIED for the pinned 1.5.6; a 5-minute probe settles it). DuckDB spills hash aggregates,
    sorts and joins to disk when it reaches that limit.
  - Those runs were measured alongside three other workloads in a 24 GiB pod (`bench/envs.py:66-80`), or alone
    on a 7-core slot. So their `ru_maxrss` is "what DuckDB used when it thought it had about 19 GiB", not "the
    smallest limit at which it completes".
  - The simulator OOM-kills any request below that peak (`bench_all/scoring.py:90`). In reality DuckDB would
    usually finish more slowly.
- *Scale.* DuckDB is two of the seven held-out families. From tab:splits and the generator draws, DuckDB is
  about 2,050 of the 6,416 unseen runs (about 32%), and the runs with no explicit limit are about 1,360 (about
  21% of unseen pods). These are estimates from generator shares, not counted in the corpus.
- *GPU.* The label is NVML `memory.used` (`bench_gpu/measure.py:7`), which includes PyTorch's caching
  allocator and cuDNN's workspace search, and both grow into whatever the device has.
  - The measurement code says so ("such a peak is the device's size, not the task's need",
    `bench_gpu/dataset.py:85-89`).
  - PyTorch frees its cached blocks and retries before it raises a CUDA OOM, so the minimum device is set by
    *allocated* memory plus context, not by *reserved* memory.
  - The harness records `torch_max_allocated_mib` (`bench_gpu/measure.py:54, 206`), but the dataset keeps only
    `torch_max_reserved_mib` (`bench_gpu/dataset.py:75`). So the gap cannot be measured from the released
    corpus.
  - A M9 raised the L40S→L4 case as UNVERIFIED. E2 is the general mechanism, across all GPU labels.
- *Link to A B1.* A found that 73% of real pods survive one cell below their label and offered RSS-file pages
  and allocator retention as explanations. Elastic engines are a third explanation that nobody named. It goes
  the same way (labels too high), but it changes the *failure model*: an under-ask causes a slowdown, not an
  OOM.

**Why it matters.**
- For elastic workloads, the right request is the cheapest point on a cost(limit) curve that includes the
  slowdown from spilling, not a threshold.
- The benchmark scores these rows with a cliff. That favours approaches that scale the (inflated) peak by input
  size, which is the unseen-family winner, and it penalizes any model that reads `duckdb` and asks for less.
- The headline unseen conclusion leans on these rows. On unseen families, rules-sized is strongest on the CPU
  corpus (24.5%, tab:corpus), and DuckDB is half of that corpus's held-out set.

**Remedy.**
1. *Probe* (new cluster experiment, about 2 spot node-hours).
   - `k8s_probe.elastic_probe`: 20 DuckDB runs with no memory limit from each corpus and 10 with
     `memory_limit` set. Run each as a Job with no extra containers (see A M1) at the label, one cell below,
     two cells below and the label ÷ 4.
   - Record success, wall time and cgroup `memory.peak`. Also run `SELECT current_setting('memory_limit')`
     inside the pod.
   - Acceptance: a per-limit success rate and slowdown. If more than 50% complete two cells below the label,
     the DuckDB labels are wrong as thresholds.
2. *Label and simulator change, if the probe confirms it.*
   - Add `elastic: bool` and a measured `slowdown(limit)` curve to the row.
   - In `scoring._cpu_task`, an elastic row below its peak runs with the slowdown and is not OOM-killed, down to
     a measured floor.
   - Re-score from the exports; no retraining is needed.
3. *GPU.* Keep `torch_max_allocated_mib` in `bench_gpu/dataset.py`, re-derive the device labels as
   allocated + CUDA context (measure the context once per device), and report how many labels move.
   - The GPU corpus would have to be re-joined. If the raw measurement files still hold the field, this is CPU
     work only.

## E3. What is scored is the first request plus a fixed, free escalation policy. That policy makes the cost non-monotone, and it is not what Kubernetes does. **Major**

**Evidence.**
- `scoring._cpu_task` (`bench_all/scoring.py:86-96`) retries an OOM at `mem_cell(2 × mem)` for up to 8
  attempts. GPU tasks walk up the device ladder, and a GPU task with no GPU is retried on a T4
  (`scoring.py:102-106`).
- No Kubernetes controller does this. A `batch/v1` Job re-creates the *same* pod template, and the manifest every
  Job prompt shows says `backoffLimit: 0` (`k8s.py:289`). B-01 and D10 vary the *price* of a retry; nobody
  questioned that the escalation exists, its factor, or that it is free and automatic.
- `../probes/e_escalate.py` (one-core RightSizeMem-style rows, with the regret ratio taken against `min_cost`):

  | need (t_peak_frac) | −4 cells | −3 | −2 | −1 | label | +1 | +2 | +3 |
  |---|---|---|---|---|---|---|---|---|
  | 3,000 MiB (0.5) | 4.02 | 4.02 | 2.51 | 2.51 | 1.00 | 1.00 | 1.50 | 2.00 |
  | 12,000 MiB (0.5) | **3.42** | 3.84 | **2.25** | 2.67 | 1.00 | 1.33 | 2.00 | 2.67 |

  Two things follow:
  - **Cost is non-monotone in the under-ask.** For a 12 GiB need, asking 6 Gi (−2) beats asking 8 Gi (−1),
    because 6→12 lands on the label while 8→16 overshoots. RL against this simulator, and the decoded read-out's
    cost matrix, can learn these aliasing artefacts of the doubling ladder.
  - **Under-asking is cheap.** A 4× under-ask costs 4× regret, about the same as a 3-cell (2.8×) over-ask.
    The paper's "Cost-aware decoding over-asks memory on purpose" and "asking for too little costs more than
    asking for too much" (§methods) both depend on this 2× ladder.

**Why it matters.**
- An approach's regret is the regret of the pair (its first request, ×2 escalation). Different escalation
  policies would reorder approaches whose under-asks differ in depth. That is exactly the RL argmax read-out
  (validation-chosen) against the decoded read-outs.
- The real design question for a platform is the pair (first request, escalation rule). The benchmark fixes the
  second half arbitrarily.

**Remedy.**
1. *Offline* (CPU, about half a day).
   - Add an `escalation` setting to `paper/scripts/analyze.py` `SETTINGS` and thread it through
     `scoring._cpu_task` and `_gpu_task`. Settings:
     - ×1.5 and ×4;
     - `human`: one failed attempt, then a resubmission at the label after a fixed delay penalty;
     - `same`: the failure repeats; cap it at 2 attempts and add the `human` cost.
   - Recompute the cheapest request under each.
   - Acceptance: the leaderboard (test and unseen, Job pods) under each escalation, Kendall τ against the
     default, and the regret-versus-cells-from-label curve for each.
2. *Simulator*: add a unit test that regret is monotone in the under-ask depth under `human` and `same`. Report
   the share of pods where the ×2 ladder makes it non-monotone.
3. Then the multi-step formulation (proposal C-d), where escalation is learned or derived.

## E4. Request equals limit, and every run gets its own request. Neither is how most teams size pods, and the paper does not say what changes otherwise. **Major (framing; offline remedies)**

**Evidence and argument.**
- "In this paper a request also sets the limit" (§background). Under that assumption the CPU cost model
  throttles any request below use (`scoring.stretch`). That throttling is the mechanism behind "the cheapest
  request is often below the label" (round 24, Finding 1), and B-01 shows it carries 40–45% of familiar-code
  regret.
- Three common deployments break the assumption:
  1. **No CPU limit, which many clusters run.** The request only reserves capacity. A pod below its use runs at
     full speed while the node has spare cycles. The "deliberate throttle" optimum disappears, and the CPU
     axis becomes a packing and price question.
  2. **Burstable memory (request below limit).** The price follows the request, an OOM follows the limit, and
     node-pressure eviction follows the sum of usage. The decision is then two numbers per axis, which the grid
     cannot represent.
  3. **Requests declared once per task.** In Flyte, resources live on `@env.task` (or `TaskEnvironment`), and a
     Job template is reused. Most teams size a task once and re-run it many times. The benchmark lets every run
     get its own request, which assumes a per-run sizing service (the project's `tune_service.py`), and the paper
     never says so.
- Grid quantization is hidden. Regret is measured against the best *grid* cell. Memory cells are 1.33–1.5×
  apart, so the cheapest grid request can sit up to 50% above the need. "Within 11.7% of the cheapest request"
  is not "within 11.7% of what the job needs". Round 16 measured a 36.1% median over-provisioning forced by an
  earlier grid.

**Why it matters.** A systems reviewer will ask which of these the conclusions survive. The CPU-axis results
probably do not survive the first. A per-task constant request is the realistic baseline for "with history"
claims.

**Remedy (offline, CPU).**
1. `analyze.py` setting `cpu_nolimit`: `stretch ≡ 1`, price by request. Recompute the cheapest request.
   Report the leaderboard.
2. A `per-task` protocol: each approach's first-run request is reused for every run of that task, and so is
   the request chosen on run 2. Report it as a new tab:cold column.
3. Report regret against a continuous oracle (need × 1.05 priced exactly) beside regret against the grid oracle,
   so readers see the quantization floor.
4. Burstable memory needs the cluster simulator (proposal D-b).
- Acceptance: three new columns, and a sentence in §problem stating which conclusions depend on request = limit.

## E5. Each family owns a unique vocabulary, and the held-out families are no more lexically novel than the training families are from each other. Every family has exactly one function name. **Major (design)**

**Evidence** (`../probes/e_vocab.py`; core vocabulary = tokens in ≥20% of a family's tasks):

| | share of core vocabulary that appears in some *training* family's core (other than itself) |
|---|---|
| held-out families | cpu:duckdb_sql 0.54, mem:duckdb_sql 0.63, cpu:pyarrow_csv 0.62, gpu:knn_search 0.70, mem:image_batch 0.74, gpu:recsys_train 0.76, gpu:llm_generate 0.85 |
| training families | from 0.50 (mem:python_grouping) and 0.53 (mem:pandas_join) to 0.98–0.99 (cpu:torch_cpu, gpu:mlp_tabular); median ≈ 0.77 |

- Every one of the 33 families renders exactly **one** function name (`func_names = 1` for all).
- Every family has core tokens that no other family uses. These are its fingerprint: `ledger_path` and
  `.fetchall` for cpu:duckdb_sql, `clicks_path` and `.SparseAdam` for recsys_train, `prompts_path` and
  `caches` for llm_generate.
- The family also names the `TaskEnvironment` (`bench/workloads.py:697`), and through it the Job name.

**Why it matters.**
1. The seven held-out families are a typical draw, not an especially hard one. A leave-one-family-out (LOFO)
   over all 33 families is an equally valid test of new code with 4.7× the families. D12.1 proposed LOFO as an
   extra analysis; this table argues it should *replace* the fixed seven-family split as the primary
   generalization result.
2. The gate's AUROC of 0.999 is a fingerprint detector. It would fire on any new family, including one whose
   resource mechanism is familiar. The paper's diagnosis ("held-out code announces itself through new tokens")
   is right, but it is a property of *every* family, so no split of the current corpus can fix it.
3. With family, vocabulary and mechanism in one-to-one correspondence, the corpus cannot separate a new
   mechanism from new tokens. That is a generator-design limit, and synthetic data v3 is built to remove it
   (proposal a). D9 (de-identification) addresses names only, not the mechanism-and-vocabulary confound.

**Remedy.**
- Offline: put the table above, with the distinct-program counts, into the appendix.
- Make LOFO-33 the primary unseen-code analysis (proposal E-a).
- Treat v3's compositional splits as the remedy.

## E6. The unseen split is a reused holdout. Approaches, read-outs and the winning baseline were designed after seeing it, and there is no fresh holdout. **Major**

**Evidence.**
- The same held-out families have been scored and discussed in rounds 17 (RightSizeMem duckdb/image_batch),
  18–20 (CPU), 21 (GPU), 22, 23 and 24 (research_log README tl;drs).
- Decisions made with those numbers in view:
  - the gate's members and signal (round 22; the paper concedes this);
  - RL's decoded read-out as the gate's outer member (round 24, Finding 4);
  - the switch to the cheapest-request oracle;
  - and `rules-sized` itself, which was added in round 23 in response to review ("The rules baseline is weak for
    K8s"; round 23 l.167, 182) after unseen-family results had been examined for six rounds.
- Rules-sized uses the label generator's own constants (paper §methods). Its cold-start grid also sits at an edge
  (512 MiB is "the grid's largest base", tab:hyper).
- The §Release "Contamination" paragraph says there is no private held-out set.

**Why it matters.**
- The abstract's generalization sentence ("the rule (42.7%) is as good as anything we trained") compares
  baselines and gates that were *selected* against the test it is reported on.
- This is adaptive data analysis. The family-clustered intervals (B-04, D3) do not account for it. It is distinct
  from C9 (gate selection) and B-06 (multiplicity within a table): it concerns the whole research programme's
  reuse of one holdout.

**Remedy.**
1. Paper text: list in §limitations which design choices were made after unseen results were seen.
2. Freeze the current unseen split as a *development* holdout.
3. Build a private holdout (proposal E-b): new families, measured, never looked at, scored once per release by a
   sealed station, with the analysis pre-registered in the research log before the first look.

## E7. The headline averages over an arbitrary mix of families and runs, and no conclusion is checked against a different mix. **Minor**

**Evidence.**
- The mix comes from the generators: tasks per family (400 / 450 / 500), runs per task (3 / 2 / 2), corpus
  shares (GPU is 22% of test pods and 36% of unseen), and cold-start shares of 33–50%.
- B-02 covers mean-of-ratios against dollars, D11 covers the cold-start share, and the paper notes the corpus mix
  once. No analysis asks whether the *ranking* survives another plausible mix.

**Remedy (offline, minutes).**
- Report the worst-family regret.
- Draw 2,000 Dirichlet(1) reweightings of `source:family` (and of cold vs warm runs), and report P(approach is
  top-1) and P(top-3) on test and unseen.
- Acceptance: a column in the leaderboard. No sentence calls an approach "best" unless P(top-1) is at least 0.8.

## E8. The URIs in the Job manifest reveal earlier runs that failed and were dropped from history. **Minor**

**Evidence.**
- `k8s._uri` writes `run-{run_idx}` into every input and output URI (`k8s.py:265-266, 294, 306`).
- History keeps only successful earlier runs (`bench/dataset.py:112`; the same pattern in the CPU and GPU modules).
- So a Job prompt with `run-1/` and "none -- this is the first run" tells the model that run 0 failed.
- Failures concentrate at the expensive end: GPU censoring (1,569 runs) hits large lm_finetune and
  llm_generate tasks, and RightSizeMem's guard kills large runs. The signal therefore correlates with the label.
- Only the language models can read it. The trees and rules cannot, and Flyte prompts carry no URIs.
- Magnitude UNVERIFIED. Up to about 1 in 6 GPU run-1 Job pods if censoring were independent within a task.

**Remedy.**
- Count the rows with `run_idx > n_history` per split.
- Either show the failed run in history explicitly (A m3 wants this anyway, and it is what a platform would
  show), or replace `run-{k}` with a hash.
- Re-score the LMs on the hashed prompts (about 1 L4-h per model, inference only).

## E9. No task writes output. Writing results is a large and common memory phase in batch work, and it is missing. **Minor (generator)**

**Evidence.**
- Every task returns a small dict, and `job.py` writes a 4 KiB `result.json` (`k8s.py:92, 246-252`).
- Real batch tasks build and encode output tables: Parquet encoding buffers row groups, and `to_pandas` before a
  write copies the data. They stage outputs on the same volume, which on tmpfs is charged like inputs, and they
  upload them.
- Output size is often decided by the code (joins, explodes) rather than by the input. That is exactly where
  code reading should beat size scaling.

**Remedy.** Add output primitives to v3 (proposal a): write Parquet, CSV or npy, with a size set by the
program, and charge staged outputs on tmpfs.

---

# Part 2. Research proposals

Constraints the proposals respect:
- **Cluster capacity** (CLAUDE.md; research log):
  - about 30 concurrent actions per project;
  - spot c5.4xlarge reachable with `interruptible=True`;
  - T4:1 admits quickly, L4 is often unavailable, and 4×L4 never scheduled (round 21);
  - one decision-model training plus evaluation is about 8 L4-h, and an RL stage about 3.6 L4-h (r22 ledger);
  - trainers have a 12 h `max_runtime`.
- **What the log shows was tried and did not pay:**
  - reward-shape menus (r7);
  - model scale (4B gives at most a few points on unseen, within seed range; r17–r21);
  - full fine-tuning (r11, r15);
  - generative SFT, which lost to the pointer head at 1/9–1/17 of the latency (r17–r20);
  - the trees' estimate in the prompt ("stacked"; best in distribution, worst on unseen, r21);
  - a cost-asymmetry loss on an MLP over an older corpus (r16).
- None of these is proposed again as the main lever.
- **Every item below is an experiment under CLAUDE.md.** Its run ledger, findings and code changes go in
  `research_log/` on the same branch (use the `run-experiments` skill).

## Priority by expected information per unit cost

| # | proposal | cost | what it settles | depends on |
|---|---|---|---|---|
| 1 | **E-f sim-to-real replay**: real Jobs at each approach's request | ≈40 spot pod-h | Whether simulated regret, and the *ranking*, match reality. This gates every number in the paper | A M1's container-free pod template |
| 2 | **E-d / E1 self-generated-history deployment simulation** (offline) | CPU ≈1 day + ≈1–2 L4-h per LM | Whether "with history" and the unseen-family winner survive feedback | per-pod exports |
| 3 | **C-d Bayesian escalation + E3 escalation sweep** (offline) | CPU ≈1 day | Whether the first request or the escalation rule is the lever | C's reward tensor (R0) |
| 4 | **E2 elastic probe** (DuckDB, PyTorch allocated vs reserved) | ≈2 spot node-h + ≈2 T4-h | Whether a fifth of unseen labels are thresholds at all | none |
| 5 | **D-d global sensitivity** (LHS over the cost constants, re-decoded) | CPU ≈1 day | Which conclusions are properties of the constants | probs export (C E0), R0 |
| 6 | **B5 conformal OOM control** | CPU hours | Whether any approach can guarantee an OOM rate on new families | probs export |
| 7 | **E-a LOFO-33** (trees and rules now, LMs as 5 folds) | CPU ≈1 day; ≈40 L4-h | Generalization with 33 families instead of 7 | none |
| 8 | **B1 density head + exact Bayes decoding** | ≈16 L4-h | Whether need-space modelling beats cell classification and RL | R0, E0 |
| 9 | **C-b offline logged-bandit learning with censoring** | CPU + ≈8 L4-h | The deployment-realistic learning problem; where RL-type estimators belong | E1's `observe()` |
| 10 | **B2 numeric fusion, B3 leave-family-out retrieval** | ≈20 L4-h | Closing the numbers gap without stacked over-trust | none |
| 11 | **D-b cluster simulator** (bin-packing, spot, burstable) | ≈3 days of engineering, CPU | Whether per-pod dominant-share pricing ranks approaches as a cluster would | none |
| 12 | **(a) Synthetic data v3 + E-b private holdout** | ≈2–4 cluster days + ≈60 L4-h | A benchmark whose held-out code does not announce itself | items 1, 4, A's label instrument |
| 13 | **C-f on-cluster online learning** | ≈1 week, ≈2,000 real pods | Ground truth for the deployment simulation | items 2, 9 |

Items 1–6 are cheap and can each overturn a headline claim, so they come before any new corpus or model. Item 12
is the largest expected gain, but it should be built on what items 1, 4 and 5 teach about the simulator and the
labels.

---

## (a) Synthetic data v3

**Hypotheses.**
- H-a1: With realistic data (compressed, skewed, nested), file size stops predicting memory, and size-scaling
  rules lose their unseen-family advantage.
- H-a2: When held-out programs reuse familiar tokens but combine them in new ways, token-novelty gates fail
  (AUROC ≤ 0.7), and approaches that read code semantics separate from those that memorize templates.
- H-a3: With histories that drift (data growth, code versions), the with-history regime is no longer solved by
  scaling the nearest run.

**Design.** Add a new package `resource_tuner/bench_v3/` with the same shape as `bench_cpu/`: `data.py`,
`primitives.py`, `compose.py`, `pipelines.py`, `measure.py`, `splits.py`, `dataset.py`, `envs.py`, `stations.py`
and `factory.py`. Reuse `bench_all/k8s.py` for the twins and `bench_all/dataset.py` for unification. Publish
under new artifact names (`rt3-*`), because partition schemas are immutable (CLAUDE.md).

1. **Data generators (`data.py`).**
   - Column kinds:
     - numeric: normal, log-normal, or sorted/clustered runs (so RLE and dictionary encoding bite);
     - integer keys: Zipf(s), s ∈ {0, 1.1, 1.5}, cardinality from 10 to 10⁷;
     - categorical: dictionary-encoded;
     - strings: log-normal length and vocabulary size V (repetition drives compressibility);
     - timestamps;
     - null rate ∈ {0, 5, 40}%;
     - nested JSON: list<struct>, fan-out F ∈ {1, 8, 64}, depth ∈ {1, 2, 3}.
   - Writers:
     - Parquet: codec ∈ {none, snappy, zstd}, dictionary on or off, row-group size;
     - CSV and JSONL, optionally gzip;
     - npy;
     - JPEG and PNG images, which are compressed on disk and decoded in memory.
   - Target: the in-memory to on-disk ratio spans about 1–20× across tasks and varies across a task's runs.
   - Scheduler-visible metadata is what each format really exposes:
     - Parquet footer: rows, schema, per-column `total_uncompressed_size`, `null_count`, min and max;
     - CSV header; JSONL first record; npy header.
   - This keeps a fair path to the answer: a model *can* read the uncompressed size from the footer, but the
     raw byte count misleads.
2. **Primitives (`primitives.py`).**
   - About 40 operators, each with several engine implementations: pandas, polars (eager and lazy/streaming),
     DuckDB, pyarrow, and pure Python.
   - Operators: read (with or without projection and filter pushdown); cast/downcast; filter; derive; group-by
     aggregate; hash join, including skewed keys; window; sort; dedup; explode/unnest; string normalization and
     regex; pivot; top-k; sample; *write output* (E9); and engine conversions such as `to_pandas` and
     `from_arrow`, which are large memory multipliers.
   - ML segment: hashing / TF-IDF / one-hot featurization; linear, tree-ensemble (`n_jobs`) and k-means fits; a
     small PyTorch train or inference loop.
   - Each operator carries its own knobs: threads, chunk size, memory limit, precision.
3. **Composition (`compose.py`).**
   - A program is a DAG of 3–8 operators, with an engine chosen per segment.
   - **Identifiers come from one shared pool**: function names, variable names, input and column names.
     Vocabulary is then decoupled from mechanism (E5). Comments are optional.
   - Code mutations (add a column, change a projection, swap an engine, insert a join) create program versions.
4. **Recurring pipelines (`pipelines.py`).**
   - Each pipeline has 20–40 runs on a simulated daily clock:
     - volume trend of 0–3% a day, plus weekly seasonality;
     - content drift: cardinality growth, a change in skew;
     - schema additions;
     - a code-version bump with probability 0.1 per run.
   - History entries carry the code-version hash, so "the same task" can mean a different program.
5. **Measurement (`measure.py`).** This folds in A's label fixes.
   - The memory label is RssAnon + RssShmem summed over the process tree, sampled every 20 ms. This fixes A M6
     and M7 (mmap and process pools) and the inherited floor in `ru_maxrss` (A B1).
   - Store 1 s memory and CPU time series for every run, so in-flight resizing can be simulated (C-e).
   - Store `torch_max_allocated_mib` beside `reserved` (E2).
   - Run up to 4 workloads per pod on disjoint `sched_setaffinity` slots of 3 cores, as `bench_cpu` does.
   - **Survival-curve subsample:** 10% of runs, stratified by mechanism, run alone in Jobs with no extra
     containers at {label, −1, −2 cells}, recording completion and slowdown. This gives an elastic `slowdown(limit)`
     per row (E2) and calibrates P(survive | request) for the simulator (A B1).
   - **Test–retest:** 300 runs measured twice (A M10).
6. **Splits (`splits.py`).** Assign by *program hash*, not task id (A M5).
   - S0 in-distribution: 70/10/20 by program.
   - S1 **compositional holdout**:
     - hold out about 15% of (operator, engine) pairs and about 10% of operator bigrams;
     - every program containing them is held out;
     - every *token* of S1 code must appear in S0 train. `splits.check_vocab` enforces at least 95% core-token
       overlap.
     - This is the familiar-vocabulary, new-mechanism cell.
   - S2 **lexical holdout**: one engine never trained on (for example DataFusion, or Daft through its DataFrame
     API), used only for familiar operators. This is the new-vocabulary, familiar-mechanism cell. S1 and S2
     together give the 2×2.
   - S3 **data-regime holdout**: nested-JSON fan-out 64 and Zipf s = 1.5 are never seen in training.
   - S4 **temporal**: for recurring pipelines, the first 60% of runs train and the last 40% evaluate, plus 50
     wholly new pipelines.
   - S5 **private**: 20% of the S1–S3 generator seeds are measured and sealed (proposal E-b).
7. **Sizes and budget.**
   - CPU nodes: 8,000 programs × 3 runs = 24,000 runs, plus 300 pipelines × 30 runs = 9,000 runs.
     - At about 60 s per run and 4 per pod, that is about 140 pod-h, or about 6 h of wall time at about 25
       concurrent spot c5.4xlarge pods. Budget a day with reclaims.
   - Survival subsample: about 2,400 runs × 3 limits ≈ 7,200 single-workload pods ≈ 180 pod-h ≈ 8 h.
   - GPU: 1,500 PyTorch programs composed from blocks (MLP, conv, attention, embedding × optimizer × precision
     × batch), 2 runs each, on T4 (L4 where it admits).
     - About 75 T4-h. Keep the models at or below 22 GiB, since multi-GPU capacity did not come in round 21.
   - Retraining on v3: trees take CPU-hours; decision model + RL at about 12 L4-h per seed, so about 36 L4-h for
     three seeds; LOFO folds come on top.
   - Fan out by shards of 3–4 runs per action, as `bench_cpu/stations.py` does. Set `max_runtime` near the
     expected duration for spot (CLAUDE.md).
8. **Success criteria.**
   - The median within-task R² of log need on log input bytes is below 0.5. Today it is near 1 by construction
     (A M4).
   - On S1, the kNN-token novelty AUROC is at most 0.7, and rules-sized cold-start regret on S1 is at least 1.5×
     its S0 value.
   - At least 20 held-out (operator, engine) groups, so family-level intervals can separate approaches.
   - A reported test–retest noise floor.
9. **Dependencies.**
   - E-f and E2 first, so the simulator's failure model is right before 30k runs are labelled with it.
   - A's cgroup label instrument.
   - External validation (E-g) for realism.

---

## (b) Modelling alternatives

### B1. Predict a distribution over need, not over cells, and decode with the simulator
- **Hypothesis.** The problem is cost-sensitive with a cost function of the *continuous* need that is known
  exactly. A calibrated p(need | x), decoded by the exact Bayes act argminₐ E[cost(a, need)], beats cell
  cross-entropy (which ignores order), hand decoders (C4) and RL. It transfers better too, because the
  accounting is additive in need space.
- **Design.**
  1. Add `scoring.cost_given_need(row, need_mib, cpu_scale, peak_gpu, a)`, vectorized over K need draws and all
     candidate actions (it extends C's `reward_tensor`).
  2. Trees: draw from the existing 19-quantile CDF (`arms.distributions`) and decode with (1). New arm
     `gbt-bayes`.
  3. Pointer models: add a `NumericHead` to `bench_all/policy.py`. It is a 4-component mixture of log-normals
     per axis on the last-token state, trained by the NLL of log₂ need (the CPU target is the busiest window,
     the GPU target the peak), with cell cross-entropy kept as an auxiliary loss. New arm `pointer-density`.
  4. Variant `pointer-density-acct`: predict the *workload* peak w, and apply the staging accounting
     analytically from the manifest: need = 1.05(w + 48·[boto3] + B·[tmpfs]). This is what a platform that knows
     its own staging would do. It should remove the counterfactual over-reaction on unseen code (D2(b)). Caveat:
     it is circular with the label generator (A M2), so report it as an upper bound on manifest reading.
- **Steps.** `bench_all/scoring.py` (1); `bench_all/arms.py` (`gbt-bayes`); `bench_all/policy.py` and
  `stations.py` (`train_all_policy(arm="pointer-density")`); `paper/scripts/analyze.py` (rows).
- **Budget.** Trees: CPU, about 2 h. Pointer: about 8 L4-h per variant per seed, so about 16 L4-h for seed 1.
- **Success.**
  - On validation, `pointer-density` (one model, no pool) is at or below pool × decision on test.
  - On unseen it beats RL argmax by more than the seed range.
  - Calibration (PIT histogram, 80% interval coverage) is reported per split.
- **Dependencies.** C R0 (reward tensor) and E0 (probs export).

### B2. Numeric late fusion
- **Hypothesis.** The language model's weakness on numbers ("treat numbers as tokens", §methods) is better
  fixed by giving its head the raw numbers than by putting a *model's estimate* in the prompt. That was the
  stacked arm of round 21, which learned to over-trust the trees.
- **Design.** Head input = [LN(a); MLP(f)], where f holds the 27 numeric tree features plus log input bytes,
  rows, the history-scaled peak and `log_hist_size_ratio`, standardized on train. In `policy.head_module`, add
  `fusion="late"`.
- **Budget.** About 8 L4-h, seed 1.
- **Success.** The decision model alone at or below pool × decision on test, and no worse than the decision
  model on unseen by more than 2 points. If both hold, the pools become unnecessary.

### B3. Retrieval of measured neighbours, trained with leave-family-out retrieval
- **Hypothesis.** Showing raw measurements of similar programs (their inputs and peaks, scaled to this input)
  helps on new programs. Round 21's over-trust can be avoided if, in training, half the neighbours come from
  *other* families, so the model learns when they are relevant.
- **Design.**
  - An index over train runs: tree features plus a code embedding. The embedding can be the frozen decision
    torso's last-token state (about 1 L4-h for 36k rows) or AST bag-of-operators.
  - A prompt block "### Similar measured runs" lists k = 4 neighbours.
  - In training, with p = 0.5, neighbours are drawn only from other `source:family` keys.
  - Two baselines: a non-LM kNN regressor over the scaled neighbour peaks (round 24's untried "kNN on
    history") and the same regressor pooled with the trees.
- **Files.** New `bench_all/retrieval.py`; `prompting.user_prompt(row, evidence=...)`; a new arm in `stations.py`.
- **Budget.** About 10 L4-h plus CPU.
- **Success.** On LOFO-33 (E-a) and unseen, better than the decision model by more than the seed range, and
  no loss on test.

### B4. Residual on the accounting rule for cold starts, with shrinkage tied to novelty
- **Hypothesis.** A model that predicts a *correction* to rules-sized inherits the rule's robustness on new code
  and its own accuracy on familiar code. This extends C6 (residual trees with history) to first runs and to
  the LMs.
- **Design.**
  - request = rule(x) · exp(r), with r ~ model(x).
  - The residual variance gets a shrinkage factor s(x) = 1 / (1 + κ·novelty(x)), with κ tuned on LOFO, not on
    validation.
  - Trees: target log₂ need − log₂ rule.
  - Pointer: a numeric residual head (shared with B1).
- **Budget.** Trees CPU; pointer about 8 L4-h.
- **Success.** At least as good as rules-sized on unseen (family-clustered paired difference ≤ 0) and within
  2 points of pool × decision on test.

### B5. Conformal risk control of the OOM rate
- **Hypothesis.** Teams state OOM budgets, not regret targets. Conformal risk control (CRC) on any
  distributional model gives a finite-sample guarantee of E[1{OOM}] ≤ ε on exchangeable data. Calibrating on
  LOFO-held-out families extends the guarantee to new families, and the regret paid for it measures the price
  of the shift.
- **Design.**
  - A single λ shifts each model's memory quantile, chosen by CRC on (i) validation and (ii) the
    out-of-family residuals of LOFO, for ε ∈ {1, 2, 5}%.
  - Mondrian variants by source and by pod type.
  - Code in `paper/scripts/conformal.py`, using exported probs or quantiles.
- **Budget.** CPU, hours.
- **Success.**
  - Realized OOM on test is within ε + 1 point.
  - On unseen, the LOFO-calibrated version is within ε + 3 points while the validation-calibrated one violates.
  - Report the regret cost of each ε.

### B6. Ensembles for uncertainty
- Mix the 3 seeds × {decision, RL} with 5 bootstrap refits of the trees.
- Use the spread (i) as C9's gate signal and (ii) as variance inflation for B5.
- CPU only once the probs are exported.

### B7. Joint (m, c) head
- Low priority. First measure from the reward tensor how often the joint argmin differs from independent
  per-axis decoding when the marginals are perfect. Build a 272-way bilinear head only if that share exceeds 10%.

### Not recommended as main levers, given the log
- 4B/7B scale. If anything, use a 0.6B for latency (C8).
- Full fine-tuning.
- Stacked estimates in the prompt.
- Generative SFT.
- Reward-shaping menus.

---

## (c) RL and training-method alternatives

Framing. With the full per-example cost vector known at train time, the benchmark's problem is cost-sensitive
classification. Sampled policy gradients are dominated by exact expected-cost minimization (C1–C3, whose R1–R5
experiments should run first). RL-type estimators earn their place where feedback is *partial*: logged
deployment data (C-b) and multi-step escalation (C-d). The proposals put RL there.

### C-a. Exact expected cost (C's R3)
- This is the gate for everything below. If it matches RL, drop sampled RL from the paper's method claims.

### C-b. Offline contextual bandits from logged, censored requests
- **Hypothesis.** A deploying team has logs of requests made by a behaviour policy, and sees only those requests'
  outcomes, censored as in E1. A doubly robust learner whose direct method is a censored-likelihood (Tobit)
  model of need recovers at least 80% of the full-information model's improvement over the behaviour policy
  from logs at ε = 0.1 exploration. Inverse propensity scoring (IPS) alone does not, because 272 actions have
  poor support.
- **Design.**
  - `bench_all/logged.py` simulates the logs on train rows:
    - π_b = rules-sized, with probability ε a ±1–2-cell perturbation per axis (ε ∈ {0, 0.1, 0.3});
    - record the action, its propensity, and `scoring.observe()` (E1): success and peak, or "OOM at r";
      throttled cores capped at c; the cost.
  - Learners:
    1. DM: a censored log-likelihood on need, log p(y) for observed peaks and log P(need > r) for OOMs (CPU:
       log P(cores ≥ c) when capped), using the B1 heads or the trees' quantile model fitted with
       censored-quantile loss;
    2. IPS and self-normalized IPS (SNIPS) counterfactual risk minimization (POEM) on the pointer policy, with
       clipped weights;
    3. DR (doubly robust).
  - Evaluate with the full-information test.
- **Files.** `bench_all/logged.py` (new); `policy.train_offline(mode="dm"|"ips"|"dr")`; `arms.py` (`gbt-tobit`).
- **Budget.** Trees and DM: CPU, hours. Pointer: 3 modes × about 4 L4-h.
- **Success.** A regret-recovery curve against ε, and off-policy estimates (DR) of each learned policy that fall
  within ±2 points of its true test regret. That last check is what a team needs before a safe rollout.

### C-c. Risk-sensitive and constrained objectives
- **Design.** Starting from the SFT checkpoint, with exact enumeration through the reward tensor:
  - CVaR₀.₉ of the cost ratio (Rockafellar–Uryasev auxiliary variable);
  - a Lagrangian on P(OOM) ≤ ε with dual ascent on λ.
- **Budget.** 2 × 3.6 L4-h.
- **Success.** The (mean regret, OOM rate, p95 ratio) frontier, plotted against the existing read-outs and B5.
  A method is kept only if it dominates them.

### C-d. Multi-step formulation: first request plus escalation
- **Hypothesis.** Once escalation is part of the decision (E3), the optimal first request is more aggressive,
  and an escalation step that updates on failure information (OOM at r, time to OOM) cuts unseen cold-start
  regret by at least 10 points against single-shot decoding under the same cost model.
- **Design.**
  1. The **episode** is attempts until success, at most 8. The state is (x, failures so far, the time to each
     failure), and the time to failure is t_peak_frac × stretch, which locates the peak. The action is the next
     request. The cost is the sum over attempts, plus penalties.
  2. **No learning first: Bayesian escalation.**
     - With a density model (B1 or the trees' CDF), update to p(need | need > r) after each OOM.
     - Choose the next request by exact dynamic programming over ≤17 cells × ≤8 attempts.
     - Compare against the fixed ×2 policy and E3's `human` and `same` policies.
  3. **The LM reads the failure.** A multi-turn prompt with "OOMKilled at 2Gi after 41 s". Train by
     distillation from the step-2 DP targets. Use PPO with the pointer torso *only* if distillation is clearly
     worse than the DP.
- **Files.** `bench_all/escalation.py` (new); `scoring.simulate_policy(row, policy)`; `analyze.py` rows.
- **Budget.** Steps 1–2 on CPU. Step 3: about 8 L4-h.
- **Success.** Total-cost regret per approach under single-shot and under Bayesian escalation, on test and
  unseen, cold and warm.

### C-e. In-flight resizing
- RightSizeCPU already has 1 s CPU series. Simulate a controller using in-place pod vertical resize that raises
  the CPU limit after W seconds of throttling (W ∈ {15, 60}) at a fixed per-resize overhead.
- **Hypothesis.** With in-place CPU resizing, CPU-axis regret collapses, and pre-start CPU prediction is worth
  little. That would tell the project to stop investing in that axis.
- Memory resizing needs v3's memory time series.
- **Budget.** CPU, about half a day. **Success.** Regret per axis with and without the controller.

### C-f. On-cluster online learning
- **Design.**
  - Use `tune_service.py` (it serves proposals and caches by code digest) and `tune_store.py` (an append-only
    outcome ledger) as the loop.
  - Stream benchmark programs (v2 test plus v3 S0) as real Jobs at the policy's request.
  - Explore by Thompson sampling from the B1 posterior, under a B5 OOM cap.
  - Refit the trees nightly and the LM head weekly.
- **Budget.** About 2,000 real pods over a week (about 40 pod-h), plus one scale-to-zero L4 for serving.
- **Success.** A cumulative-regret curve within the E-d simulation's prediction interval. That validates the
  deployment simulation itself.

---

## (d) Reward and cost model

### D-a. Measured constants
- **Steps.**
  - Mine `Action.details()` → `pb2.attempts[-1].clusterEvents` timestamps for the measurement runs
    (`rsb-v2-corpus-2`, `rsc-big-1`, `rsg-big2-1`) and the probes.
  - For each attempt: queue → initializing → running gives image pull plus start time, by image size and node
    type.
  - Spot reclaims per node-hour come from the "imminent node shutdown" events.
  - Replace `ATTEMPT_OVERHEAD` (`scoring.py:44`) and `NO_GPU_FAIL_HOURS` with measured distributions, either
    per-image means or per-pod draws.
- **Budget.** CPU scripting, about 1 day; no new pods.
- **Success.** The measured constants with intervals, and the leaderboard under them.

### D-b. A cluster simulator with bin-packing, spot pricing and burstable QoS
- **Design.** `bench_all/cluster_sim.py`, an event simulation:
  - an arrival stream drawn from the test mix;
  - node pools: c5.4xlarge, m6i.xlarge, m6i.4xlarge and r6i, at on-demand or spot prices (a fixed discount
    plus an interruption hazard from D-a);
  - first-fit or most-allocated scheduling;
  - each pod runs its measured duration × stretch;
  - OOM when need > limit; with request < limit, node-pressure eviction when the summed usage exceeds node
    memory.
  - The output is cluster $, eviction count and completion latency.
- **Hypothesis.** Rankings under per-pod dominant share (B-01c) differ from cluster-level cost for approaches
  that pad the free axis.
- **Budget.** About 3 days of engineering, CPU only.
- **Success.** Kendall τ between per-pod and cluster rankings, and a burstable-memory variant of the decision:
  choose (request, limit).

### D-c. Train on the metric you deploy on
- Train with exact expected cost (C-a) under three objectives: mean ratio (today's), dollar-weighted (row
  weight = cheapest cost) and CVaR.
- Evaluate each under all three metrics, which gives a 3×3 table.
- **Budget.** 3 × 3.6 L4-h.
- **Success.** The diagonal dominates. If it does not, the reported metric choice matters less than B-02 fears.

### D-d. Global sensitivity, not a one-at-a-time grid
- **Design.**
  - 256 Latin-hypercube settings over: OOM_PENALTY [0, 20] (log scale); DELAY_PENALTY [0.1, 10] (log);
    ATTEMPT_OVERHEAD [0.005, 0.5] h; node shape {m6i, c5, r6i, Fargate}; escalation {×1.5, ×2, ×4, human};
    headroom [1.0, 1.2]; a throttle inflation [1.0, 1.5] (from E-f or B-01.3); and the GPU attempt overhead.
  - For each setting: recompute the cheapest request, *re-decode* every distributional approach, re-tune θ and
    w on validation, and score.
  - Vectorize with C's reward tensor: about 8×10⁸ cost evaluations is minutes in numpy, and impossible in
    `scoring.cost`'s Python loop.
- **Output.**
  - P(top-1) and P(top-3) per approach and split;
  - the distribution of Kendall τ;
  - Sobol indices for the contrast "rules-sized minus best trained, on unseen".
- **Budget.** About 1 CPU node-day. **Dependencies.** E0, R0.
- **Success.** Every abstract-level ranking claim states the share of the constant space where it holds.

### D-e. QoS and limit variants
- E4's `cpu_nolimit` and `per-task` settings are offline.
- Burstable memory needs D-b.

---

## (e) Evaluation protocol v2

### E-a. LOFO over all 33 families, with nested selection
- **Design.**
  - For each `source:family`: refit the trees and rules-sized without it, and re-tune θ, w, read-outs, the gate
    and its q by an *inner* LOFO over the remaining families. Then score the held-out family.
  - LMs: 5 family-grouped folds (D12.1, C9), seed 1.
- **Files.** `paper/scripts/lofo.py`; `stations.train_all_policy(exclude_families=...)`.
- **Budget.** CPU about 1 day; LMs 5 × 8 L4-h = 40 L4-h.
- **Success.**
  - Family-level paired comparisons with n = 33 (or n = 5 folds for the LMs).
  - The per-family distribution as the primary generalization figure (E5).

### E-b. A private holdout and pre-registration
- **Design.**
  - Generate and measure 6–8 new families. Take them from v3 S5 or, before v3, write them by hand with
    familiar tokens and new mechanisms. About 3,000 runs, about half a cluster day.
  - Publish them to a private artifact (`rt-private-*`), read only by a sealed `score_private` station. The
    station emits aggregates with family-clustered intervals, never per-pod rows.
  - Pre-register the members, read-outs, metrics and decision rules as a research-log entry *before* the first
    look. Allow one look per release, and log each look.
- **Success.** The next paper's generalization claim rests on this set (E6).

### E-c. Per-family and mixture-robust reporting
- A per-family table (D3 asks for the seven held-out families; do it for all 33).
- Worst-family regret.
- Dirichlet reweighting (E7). Offline.

### E-d. Deployment simulation
- **Design.** `bench_all/deploy_sim.py`:
  - Tasks arrive in a random interleaving, and each task's runs come in order. v2 has only 2–3 runs per task,
    so run v3's S4 pipelines here for 20–40 runs.
  - Each approach sees history generated by `scoring.observe` from *its own* past requests (E1), together
    with its escalation policy (C-d).
  - Retraining cadence: the trees refit every 1,000 runs on *observed* (censored) data, as naive and as Tobit
    (C-b); LMs stay frozen, or their heads are refit every 5,000 runs.
- **Metrics.** Cumulative regret, OOM count, regret as a function of run index k (the per-task learning curve),
  and time to the first success.
- **Budget.** Rules and trees on CPU, about 1 day; LMs 1–2 L4-h per pass.
- **Success.** A deployment leaderboard beside the static one, and a statement of which approach a team should
  deploy *in steady state* versus at cold start.

### E-e. Risk metrics as first-class columns
- First-attempt OOM rate, failure rate, p95 and p99 ratio, CVaR₀.₉, and the GPU-for-a-CPU-task rate (B-02, D12.3).
- Report every approach also at a B5 OOM budget, so approaches are compared at equal risk.

### E-f. Sim-to-real replay: score real pods at the approaches' requests
- **Hypothesis.** The simulator's predicted regret per approach matches realized regret within ±3 points, with
  the same ranking. If not, every downstream number needs recalibration. This one experiment covers the
  decision-level consequences of A B1, A M8, B-01.3 and E2.
- **Design.**
  - Take 300 evaluation runs, stratified to over-sample DuckDB, process_pool, mmap, boto3-tmpfs and
    CPU-throttle-sensitive runs.
  - For each, launch real Jobs with no extra containers (A M1) at the requests of rules-sized, the trees,
    pool × decision, the gate, and the cheapest request.
  - Record success, OOM, wall time, `cpu.stat` throttling, and the attempt sequence under a real escalation
    controller that implements ×2.
  - Price the realized attempts with the benchmark's price model, and compare them pod by pod with
    `scoring.cost`.
- **Files.** `bench_all/k8s_probe.py`: `replay_requests(rows, picks)`; analysis in `paper/scripts/sim2real.py`.
- **Budget.** About 1,500 pods (plus retries) × about 1.5 min, so about 40 pod-h, or about 2 h of wall time at
  25 concurrent spot pods.
- **Success.** A calibration plot (simulated against realized cost ratio), Spearman correlation, and
  per-approach realized regret with intervals. Run this before anything in (a) is labelled.

### E-g. External real-workload validation
- Build on D11 Item A. Add *recurring* real data: NYC-taxi monthly Parquet as natural drift, and TPC-H at scale
  factors 1, 3 and 10.
- Score every released model and rule without retraining, both through the simulator and through E-f's live
  replay.
- **Budget.** About 1 week of engineering, plus about 1–2 cluster days. GPU jobs only on T4 or single L4.

---

## Sequencing summary

1. **Week 1, offline**:
   - E1 / E-d on v2 (self-generated history);
   - E3 and C-d steps 1–2 (escalation);
   - E4 (no-limit, per-task and continuous-oracle columns);
   - E5 and E7 tables;
   - E8 count;
   - B5 and D-d once C's E0 and R0 land.
2. **Week 1–2, small probes**:
   - E2 elastic probe;
   - E-f sim-to-real replay, combined with A's boundary and CPU probes into one cluster run.
3. **Weeks 2–3, GPU**:
   - C's R1–R5 (the gate on RL claims);
   - then B1, B2, B3 and C-b;
   - then LMs on E-a LOFO.
4. **Weeks 3–6, new data**:
   - synthetic v3 with the S1–S5 splits;
   - E-b private holdout and pre-registration;
   - D-b cluster simulator;
   - then C-f online learning against the E-d prediction.
