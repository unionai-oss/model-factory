# Referee B: cost model, oracle, metrics and statistics (RightSize Bench, k8s-2 draft)

Scope: `paper/paper.md`, `paper/generated/*.tex`, `resource_tuner/bench_all/scoring.py`, `bench/grid.py`,
`bench_cpu/scoring.py`, `bench_gpu/{scoring,grid}.py`, `bench_all/{dataset,policy}.py`,
`paper/scripts/{analyze,tables}.py`, and research_log rounds 23 and 24. I did not re-raise what rounds 23/24
fixed (label-as-oracle, family clustering existing at all, read-out selection on validation, the OOM-penalty sweep,
the zero-shot sample) unless I can show the fix falls short.

What I ran (all local, synthetic rows, nothing on the cluster; scripts in `../probes/`):
- `probe1.py`: edge cases of `scoring.cost` / `cheapest_action` on hand-built rows.
- `probe2.py`: how the cheapest request moves with node shape, start-up overhead and delay penalty, on 400 synthetic
  bursty RightSizeCPU-style rows. These rows are illustrative only. They are not the corpus.
- `boot7.py`: coverage of the 7-cluster Poisson percentile bootstrap that `analyze.boot` uses.

Severity scale: **blocking** = undermines a headline claim; **major** = a reviewer would require a fix; **minor**.

---

## B-01: The oracle that every headline percentage is measured against depends on constants nobody varied, and on a throttling model nobody checked. **Blocking**

**Evidence**
- Paper §Cost model (paper.md l.634): "Two penalties price time... each hour of lateness from throttling adds the same
  amount per hour." The delay price is the *label request's hourly price* (`scoring.py:161-167`). That is a modelling
  choice: an hour of delay on a 0.25-core pod costs $0.012, and on an 8-core pod $0.38.
- Paper §The cheapest request (l.645): the cheapest request "is often cheaper than the label... one CPU cell below the
  busiest 15 seconds only throttles that window". Round-24 log, Finding 1: some cell beats the label on 46.5% of
  CPU-node rows. Moving from the label oracle to the cheapest oracle raised pool×decision from 6.6% to 11.7% and the gate
  from 8.1% to 13.4%. So **about 40–45% of the headline familiar-code regret is the gap between the label and a
  deliberately throttled request.** That gap is set entirely by (a) the throttle model, (b) the delay-penalty constant,
  (c) the node shape used for pricing, and (d) the start-up overhead under the one-nominal-hour normalization.
- (a) Throttle model: `bench_cpu/scoring.py:58-63` charges max(1, u/L) per **1-second sample**. CFS enforces quota per
  100 ms period, so sub-second bursts make E[max(1,U/L)] ≥ max(1,E[U]/L) (Jensen). Throttled multi-threaded programs
  also lose time to lock-holder stalls. The model is therefore **optimistic about throttling**, and the oracle is the one
  request that uses that optimism on purpose. The real-pod validation (rt-k8spod-1) checked memory only. No pod was run
  at the cheapest request's CPU limit. For RightSizeMem rows the series is a constant (mean cores, `scoring.py:72-77`),
  so throttling there is a pure linear stretch with no burst structure.
- (b) Delay penalty: `analyze.py:34` already computes a `delay3` setting for every approach (`out["sens"]`), but
  `tables.py:259-272` reports only `oom0/base/oom5/oom20`. The sweep exists and is not shown. On my synthetic rows
  (`probe2.py`), the label's own regret against the cheapest request is 12.7% at delay 1, 3.9% at delay 3 and 28.8% at
  delay 0.3. The cheapest request's CPU cell matches the default's on only 32% (delay 3) and 40% (delay 0.3) of rows.
- (c) Node shape: `bench/grid.py:115-121` prices CPU pods as a dominant share of an m6i.xlarge (4 vCPU / 16 GiB,
  4 GiB per core). The CPU corpora were measured on c5.4xlarge (16 vCPU / 32 GiB, 2 GiB per core; paper §Release
  "Environment"). Under dominant share, the non-dominant axis is **free** up to the node's ratio. Verified in
  `probe1.py`:
  - On a 4-core pod with a 768 MiB label, asking 1.5, 4, 8 or 16 GiB all score ratio 1.000.
  - On a 3 GiB / 0.5-core RightSizeMem pod, 0.75 cores scores 1.000.
  - On the synthetic population, asking three memory cells (~2.8×) above the label is free on 16% of rows under
    m6i and 11% under c5.4xlarge. Under c5.4xlarge pricing the cheapest CPU cell changes on 28% of rows.

  The paper calls the cost model a dollar measure but never shows that its conclusions survive a different node shape.
  The code already has a `fargate` per-resource model (`bench/grid.py:119-122`), and it is unused in `bench_all`.
- (d) Nominal hour: `ATTEMPT_OVERHEAD = 0.02` h per attempt (`scoring.py:44`) is 72 s against a normalized hour. The
  measured runs last 30–90 s, so the real start-up overhead is about as long as the run. With overhead 1.0 nominal hour,
  the cheapest CPU cell moves on 30% of synthetic rows (`probe2.py`). An under-ask lowers the rate, which also
  multiplies the overhead, so a larger overhead favours throttling.
- The unseen ranking is already a knife-edge on the one constant that *was* swept (`tab_sens`, unseen column):
  - penalty 0: the gate 19.0% beats rules-sized 24.9%;
  - penalty 1: 42.8% against 42.7%, tied;
  - penalty 5 and above: rules-sized leads.

**Why it matters.** The abstract's numbers ("within 11.7% of the cheapest request", "44.5%", "58.5%") are distances to
the optimum of a model. Close to half of the familiar-code distance comes from one mechanism, deliberate throttling,
whose cost rests on an unvalidated 1-second fluid model and an arbitrary delay price. Which approach "wins" on unseen
families changes with the penalty constants.

**Remedy (work items)**
1. *Offline re-analysis* (about 1 h of CPU, no dependencies):
   - In `paper/scripts/tables.py`, add `delay3` to `tab_sens`. Add a `delay0.3` setting to `analyze.SETTINGS`.
   - Add pricing settings to `analyze.py`: in `raw()` and `cheapest()`, take a `pricing` argument threaded through
     `scoring._cpu_task` (`dollars_per_hr(mem, cores, pricing)`), with `packed-m6i`, `packed-c5.4xlarge` (16, 32,
     $0.68) and `fargate`.
   - Add overhead settings 0.02 and 0.5.
   - Recompute the cheapest request per setting (as `cheapest()` already does for penalties).
   - Acceptance: a table of regret for every leaderboard approach under each setting, plus Kendall τ of the ranking
     against the default on test and on unseen. The abstract states the familiar-code winner and the unseen
     tie/flip only if they hold under every setting, or says where they do not.
2. *Offline*: report regret against the **label** oracle beside regret against the cheapest request (both are already
   computable: `scoring.score(..., oracle="label")`). Split by corpus so readers see that the CPU corpus carries the
   throttle gap. Acceptance: one extra column in `tab_corpus`.
3. *New cluster experiment* (small; reuses `bench_all/pod_probe.py` / `k8s_probe.py`):
   - Take about 60 RightSizeCPU test runs where the cheapest CPU cell is below the label.
   - Run each as a Job with the limit at the cheapest CPU cell, at the label cell, and one cell below the cheapest.
   - Record wall time and cgroup `cpu.stat` (`nr_throttled`, `throttled_usec`).
   - Acceptance: report measured over predicted stretch (median and p90). If the median is above 1.1, change
     `throttled_seconds` (for example a per-100 ms model or a fitted inflation factor) and rerun item 1.
   - Cost: about 180 small pods, around 2 cluster-hours on spot.
4. *Paper text*: state that the denominator throttles by design, give the share of regret attributable to it
   (label-oracle regret against cheapest-oracle regret), and state the delay-price convention as an assumption.

---

## B-02: Mean-of-ratios against dollars flips the winner on both splits, the tail is driven by tiny pods, and the abstract dropped the dollar metric. **Major**

**Evidence**
- `tab_leaderboard`, Job $ regret, test column:
  - pool×RL argmax 18.1, gate 21.9, pool×decision 30.2, trees 33.2, RL argmax 38.0, decision 42.4.
  - By mean regret the order is pool×decision 11.7 first, then pool×RL argmax 12.5, gate 13.4.
  - The headline winner is third in dollars, and 1.7× the dollar regret of pool×RL argmax.

  Paper §Dollars (l.1085): "On familiar code the two mostly agree". **This sentence is not supported.**
- Unseen, $ regret:
  - trees 86.9, pool×decision 96.4, RL argmax 107.9, rules-sized 119.4, gate 129.5. The gate is the second-worst
    trained approach.
  - So "the rule is as good as anything we trained" (abstract l.43, discussion l.1223) is true for mean-of-ratios only.
    In dollars the trees beat rules-sized by 32 points; no CI is reported.
  - The zero-shot model's unseen $ regret is 30.5% on its sample, the lowest number in the table. "Dollars rank the
    trees first" (l.1086) silently excludes it.
- The round-23 log (§6, last row) promised "both metrics in the abstract" in response to the earlier review. The
  current abstract has only mean regret. **This is a regression.**
- Tail. Verified in `probe1.py`: on a 256 Mi / 0.25-core pod, a CPU task given a T4 has ratio 43.8, and one given the
  176 GiB cell (4×L40S) has ratio 874. One such pod among 5,095 adds 17 points to mean regret. RL is trained with the
  ratio capped at 20 (`scoring.py:52,174-176`) but evaluated uncapped. `analyze.regret` already computes
  `capped_regret` and `geo_regret` (`analyze.py:147-148`) and never reports them. `scoring.score` computes
  `gpu_for_cpu_task` and `fail_rate` (`scoring.py:240-247`), and the paper never reports them either.
- No risk metrics on the leaderboard:
  - first-attempt success appears only in `tab_training`;
  - there is no OOM rate, no failure rate, no CVaR or p95 ratio, and no cost–failure Pareto view.

  For a decision where under-asking kills pods, a reader cannot tell whether a 12% approach gets there by over-asking
  safely or by under-asking with occasional disasters.

**Why it matters.** The paper's ranking claims on both splits change with a defensible change of aggregate. Mean-of-ratios
gives a $0.012/h pod the same weight as a $4.60/h GPU pod. That weighting is a choice the paper states, but its
consequences are not shown.

**Remedy**
1. *Offline* (`analyze.py`, `tables.py`; under an hour):
   - Add a leaderboard companion table with these columns: median ratio, 90th-percentile ratio, capped mean (cap 20),
     geometric mean, $ regret with its task-clustered CI (`boot_ratio` already returns it), OOM rate (attempts > 1 on
     CPU nodes), fail rate, GPU-for-CPU-task rate, and mean over-provisioning ratio of successful first attempts.
   - Add paired $ differences against the column's best (extend `diff()` with a `dollar=True` mode that bootstraps
     Σcost_a/Σcheapest − Σcost_b/Σcheapest).
   - Acceptance: the table exists, and every ranking claim in the abstract, intro, results and conclusion is checked
     against it.
2. *Offline*: a decomposition of each approach's mean regret into the share from pods with ratio > 10, and which error
   produced them (GPU on a CPU task, OOM cascade, missing GPU).
3. *Paper text*:
   - Rewrite l.1085 ("mostly agree").
   - Put both metrics back in the abstract, or say in the abstract that the unseen conclusion holds for per-pod
     regret only.
   - Add the cost-versus-first-attempt-failure Pareto figure (`figures.py`).

---

## B-03: Seed-1 reporting is biased in both directions, and the inseparability claims ignore training variance. **Major**

**Evidence**
- Paper §Setup (l.861): "Seed 1 is the best or tied-best test seed for most trained approaches, so its numbers are
  slightly optimistic." From `tab_seeds`:
  - Seed 1 is strictly best or tied on test for 6 of 11 trained rows.
  - It is *not* best for RL argmax (13.5 against 13.1), pool×RL argmax (12.5 against 12.1), the gate (13.4 against
    13.3), decision Job-only (18.5 against 17.5) or decision Flyte-only (43.6 against 40.1).
- On **unseen**, seed 1 is the *worst* seed for the gate and for decoded RL: 42.8, against 41.7 and 38.7.
  - The abstract's "the rule (42.7%) is as good as anything we trained" therefore compares a deterministic rule with
    the gate's worst training.
  - The gate's 3-seed mean is 41.1% and its seed 3 is 38.7%.
  - Seed 3's paired difference against rules-sized is not computed. Given seed 1's task-clustered paired width of
    about ±1.5 points, seed 3's 4-point lead is likely "significant" by task (UNVERIFIED: needs `k2s3-analysis.json`).
- Bold and "cannot be separated" use seed-1 bootstrap intervals only (`tables.py:102-112`), but trained models vary by
  more than those intervals across seeds:
  - pool×RL argmax on test: 12.1–17.5, against an interval half-width of about 1.2;
  - pool×RL argmax on unseen: 83.5–116.0.

  "pool×RL argmax cannot be separated from pool×decision" is a seed-1 statement. On seed 3 it is about 5.5 points
  worse.
- Three seeds give no usable interval for training variance (paper §Limitations admits this).

**Why it matters.** Headline numbers and the ranking statements mix sampling uncertainty over tasks with one draw of
training randomness. The direction of the seed-1 bias depends on the split, so "slightly optimistic" is wrong for the
unseen headline.

**Remedy**
1. *Offline* (`tables.py`; the `k2s2`/`k2s3` analysis JSONs exist):
   - Make the leaderboard's primary column the **seed mean**.
   - Compute intervals by a two-level bootstrap that resamples seeds (uniform over 3) and task clusters jointly, or
     report the per-seed paired difference against the best for all three seeds.
   - Bold only when the paired difference includes zero on a majority of seeds.
   - Acceptance: `tab_leaderboard` headline cells are seed means, and l.861 is rewritten with the actual counts per
     split.
2. *Offline*: run `diff("rules-sized", "gate-rl-pointer")` and `("rules-sized", "rl-pointer")` for seeds 2 and 3
   (`analyze.py` already supports this per tag). Report all three in §Results. Acceptance: the abstract's unseen
   sentence reflects all three seeds.
3. *New cluster experiment (optional)*: two more seeds of `rsk-k8s-2` (decision, RL, pools, gate). That makes 5 seeds
   and allows a t-interval on seed means. Cost: 2 × the k8s-2 training budget on L4s.

---

## B-04: The 7-family inference undercovers, counts DuckDB twice, and most unseen claims quote the task-clustered interval instead. **Major**

**Evidence**
- `analyze.family_cluster` (`analyze.py:80-81`) clusters on `source:family`, so `mem:duckdb_sql` and `cpu:duckdb_sql`
  are two of the seven clusters. The paper itself calls them two DuckDB families from different corpora (Limitations).
  The effective number of independent "kinds of code" is closer to 6.
- `analyze.boot` (`analyze.py:96-104`) is a Poisson percentile bootstrap. With 7 clusters it undercovers.
  - I simulated 7 families with the unseen pod counts and log-normal family means (`boot7.py`). Nominal 95%
    intervals covered **87.2%** (σ=0.5) and **78.4%** (σ=1.0). A t(6) interval on family means did only slightly
    better (90.5% / 81.7%).
  - About 0.09% of replicates draw all-zero weights and return an estimate of 0, i.e. regret −100%. This is harmless
    at the 2.5% quantile but shows the method's fragility.
  - The intervals the paper reports already show the instability: `sdFamTwentyUnseenSizedTrees` is −48.3
    [−690.3, +579.1], and `sdFamTwentyUnseenSizedPoolRL` is −25.9 [−413.7, +349.1] (`num_main.tex`). These are a few
    replicates dominated by one or two families.
- Paper §Uncertainty (l.664) says that for claims about new kinds of code "we also cluster by family". The results
  section then makes unseen claims with **task-clustered** intervals only:
  - "the model trained on both pod types is ahead by −8.4 [−10.5, −6.3]" (l.960); by family [−31.2, +10.2];
  - the gate's "saving of −41.4 [−45.2, −37.6]"; by family [−88.1, −4.1];
  - "decision model and its pool do about five points worse on Jobs than on Flyte tasks" on new code (l.977,
    `tab_gap`, task-clustered only);
  - "validation would have chosen that model's argmax read-out, about eight points worse (+7.8 [+6.2, +9.5])";
    by family [−7.5, +26.9].
- The leaderboard's bold on the unseen column uses the task-clustered paired difference (`tables.py:109` reads
  `d["diff"]`, not `d["diff_fam"]`). Only rules-sized and the gate are bold. By family, every leaderboard approach
  except static is inseparable from the best (`vbFamUnseen*`). The caption does not say which clustering the bold uses.

**Why it matters.** The paper's main message about new code rests on seven (really about six) clusters. The method it
uses overstates precision. The paper also routinely quotes the interval it says is wrong for the question.

**Remedy**
1. *Offline* (`analyze.py`):
   - Add a family-level **sign-flip randomization test** for every unseen paired difference: 2^7 = 128 exact flips of
     the 7 family-mean differences; minimum two-sided p = 1/64.
   - Add a **leave-one-family-out** table: each approach's unseen regret, and the rules-sized minus gate difference,
     with each family dropped.
   - Add a per-family table of unseen regret (7 rows × leaderboard).
   - Merge the two DuckDB families into one cluster as a sensitivity check.
   - Replace the percentile Poisson bootstrap for family clustering with a wild cluster bootstrap (Rademacher or Webb
     weights) or a t(G−1) interval on family means, and say so.
   - Acceptance: every unseen claim in §Results cites the family-level test, and the per-family table is in the
     appendix.
2. *Paper text and `tables.py`*:
   - Bold the unseen column by the family-clustered paired difference, or state that it uses task clustering.
   - Rewrite l.960, l.977 and the gate-saving sentence with family-level inference, or label them "by task, i.e. for
     new tasks of these seven families".

---

## B-05: Test intervals treat tasks that share code as independent. **Major**

**Evidence**
- Clusters are tasks: `analyze.cluster` = `task_id` without `@k8s` (`analyze.py:76-77`). I checked that a Job pod's
  `task_id` is the Flyte `task_id` + `@k8s` (`k8s.py:353`), so the two pods of a run do share a cluster. That part is
  correct.
- Many tasks share code:
  - 81% of test Job pods run code identical to some training task (`tab_code`);
  - `python_grouping` has 3 distinct programs across 400 tasks, `jsonl_records` 4, `pandas_join` 8 (round-24 log,
    Finding 2).

  Test tasks with the same program are near-replicates. Their errors are correlated (same code tokens, same tree
  leaves), but each gets an independent Poisson weight.
- The paper (l.663) says task clustering "measures uncertainty about new tasks from the same families". With repeated
  programs, it measures uncertainty about new *input sizes of the same programs*. The headline familiar-code intervals
  (pool×decision [10.8, 12.7]; vs-best differences of ±1 point) are therefore too narrow by an unknown factor.

**Remedy**
- *Offline*: the `rt-paper-k2s1-audit` export has the code identity. In `analyze.py`, add `program_cluster(r)` =
  hash(source, family, normalized `task_code`), and report test intervals and paired differences clustered by
  program. Also add a 26-family clustering for the test split, which has enough clusters to be usable.
- Acceptance: the leaderboard caption states the program-clustered interval for test, and the bold on test is
  recomputed with it.
- Cost: minutes.

---

## B-06: Bolding is a winner's-curse test with no multiplicity control. **Minor**

**Evidence**
- `analyze.py:280-285` picks the column's best by point estimate, then tests each other approach against it at 95%,
  with no correction. There are 10 to 12 comparisons per column, and 4 columns.
- The "best" is itself selected on the evaluation data. With ten comparisons, a Holm or max-T correction widens the
  intervals, so more approaches would be bold, not fewer. That matters for statements such as "the gate and RL argmax
  are about two points behind".

**Remedy**
- *Offline*: compute simultaneous intervals (max-|T| over the bootstrap replicates of all paired differences in a
  column), or the bootstrap probability that each approach is best, or rank intervals (the 2.5–97.5% rank over
  replicates). Recompute the bold from them. Acceptance: the `tab_leaderboard` caption names the procedure.

---

## B-07: An approach that never finishes the run can score better than one that does. **Minor (correctness bug)**

**Evidence.** Verified in `probe1.py`, on a sharded GPU row with a 100 GiB peak (oracle 4×L40S):
- Asking 1–15 GiB (T4) walks T4 → L4 → L40S → 4×L4, hits `MAX_ATTEMPTS = 4` (`bench_gpu/scoring.py:41,49-56`), and
  **fails** with ratio **3.114**.
- Asking 22 GiB fails at 3.213.
- Asking 32 or 44 GiB *succeeds* on the 4th attempt at ratio **4.200**.
- Asking 64 or 88 GiB succeeds at 3.169.

A failed request (no output) is cheaper than every request that succeeds after retries. "No GPU" also fails, at 4.114.
CPU nodes have the same structure (`scoring.py:86-96`: a failed run pays only partial attempts plus penalties). Memory
labels stop at 24 GiB, so I could not construct a CPU-node case. The paper (l.631) says this affects under 0.4% of
pods. That figure is UNVERIFIED, and the failure mode lands on exactly the large sharded GPU tasks that dominate $
regret.

**Remedy**
- *Simulator change* in `scoring.raw_cost`: when `failed`, add the cost of the cheapest successful completion
  (`min_cost(row)`) plus one OOM penalty, i.e. a human resubmits at the right size. Alternatively, raise
  `MAX_ATTEMPTS` until the ladder top is reachable from any cell (7 for GPU).
- Add a unit test: `cost(failed) ≥ cost(any successful request)` for every candidate on a grid of synthetic rows.
- Rerun `analyze.py` and report the fail rate per approach.
- Acceptance: the test passes, and the leaderboard changes by less than 0.5 points or the change is reported.

---

## B-08: "OOM at the measured fraction of its runtime" is imputed for the whole RightSizeCPU corpus. **Minor**

**Evidence.**
- `bench_cpu/measure.py` / `bench_cpu/dataset.py:60-85` record no `t_peak_frac`.
- `bench_all/dataset.py:73` fills it with `float(r.get("t_peak_frac") or 0.5)`, i.e. a constant 0.5 for every
  RightSizeCPU row, about 28% of runs. The same `or` turns a measured 0.0 into 0.5.
- The boto3 twins then derive their `t_peak_frac` from this imputed value (`k8s.py:171`).
- Paper l.620 says "measured".

**Remedy.** *Paper text*: say that it is imputed (0.5) for RightSizeCPU. *Offline*: re-score with 0.1 and 0.9 for
those rows and report the leaderboard delta. Acceptance: the delta is reported. Cost: minutes.

---

## B-09: The released "cheapest request" breaks ties toward the largest request, so it over-asks the free axis. **Minor**

**Evidence.**
- `scoring.py:151` breaks cost ties by `act > best[1]`, which compares lexicographically, memory first.
- Because the non-dominant axis is free (B-01c), the cheapest request for a 4-core pod with a 768 MiB label is
  **16 GiB / 4 cores** (`probe1.py`).
- The release ships "the cheapest request and its cost" per row (§Release). Anyone who trains on or compares against
  that column learns to ask 20× the memory. Regret itself is unaffected.

**Remedy.** *Simulator change*: break ties toward the **smallest** memory, then the smallest CPU (the label-nearest
request). Regenerate the dataset column and add a unit test. Cost: minutes, plus a re-stage of the Hub dataset.

---

## B-10: The RL reward claim holds, but RL optimizes a different objective from the one it is scored on. **Minor**

**Evidence.**
- I checked the caption claim (l.791): `policy.py:236-237` computes `R = scoring.reward(...)` (capped at 20 in label
  units) and `adv = (R − mean)/(std + 1e-3)` within each prompt's group of 16. Dividing by a per-row constant leaves
  the within-group ordering and the standardized advantage unchanged, except for the cap. So "the best request is the
  cheapest whichever denominator" is **correct**.
- Two caveats the paper should state:
  - Per-group standardization removes the per-row weighting entirely, so RL weights a prompt where every action costs
    within 1% the same as a prompt where one action costs 40×. The objective is not mean regret.
  - The cap at 20 flattens every catastrophic action: a T4 (44×) and a 4×L40S (874×) for a tiny CPU task get the same
    reward. The evaluation is uncapped, so these are exactly the pods that dominate the metric (B-02).

**Remedy.** *Paper text*: one sentence on each. *Offline*: report capped mean regret (already computed) next to the
uncapped figure for RL.

---

## B-11: Several tuned settings sit at the edge of their search grids, not only the RL temperature. **Minor**

**Evidence.** `tab:hyper`:
- θ = 0.3 is "the grid's smallest" for the trees, the decision model and the pools;
- the rules-sized cold start is "512 MiB (512 is the grid's largest base)";
- RL T = 5.0 is at its bound (this one is acknowledged).

Validation optimizes mean regret, so the true optimum lies outside each grid, and the reported numbers understate
what these approaches can reach.

**Remedy.** *Offline* for the trees, pools and rules (the trees are deterministic; θ and w need the exported `probs`,
which round 24 lists as not exported). Widen each grid until its optimum is interior, and report the new validation
choice and the test/unseen deltas. If the `probs` are unavailable, this needs the `rsk-k8s-2` stations to rerun
decoding with `probs` exported (cluster CPU time only).

---

## B-12: The cost model's text and code disagree about GPU nodes. **Minor**

**Evidence.**
- §Problem (l.210) says "On a GPU node the host memory and cores come with the instance, so they are not scored". §Cost
  model says "A CPU task given a GPU runs normally and pays the GPU node's price."
- In code, a CPU task given a GPU is still OOM-killed at its *requested* memory, and throttled at its requested CPU
  (`scoring.py:80-96`). It is priced at the whole GPU node regardless of whether the node could hold it. For example,
  24 GiB and 8 cores on a g4dn.xlarge, which has 4 vCPU and 16 GiB.
- I checked whether this can be exploited. It cannot for the evaluated rows: every CPU-node label is at most
  24 GiB / 8 cores, which costs at most $0.384/h, less than a T4 at $0.526/h. So no regret can go negative. The text
  should still match the code.

**Remedy.** *Paper text*: describe what the code does. *Simulator change (optional)*: reject (treat as unschedulable)
requests that exceed the GPU node's host capacity.

---

## B-13: Numbers and claims that do not match the generated tables. **Minor**

Each was checked against `paper/generated/*.tex`:
1. l.861, "Seed 1 is the best or tied-best test seed for most trained approaches": 6 of 11 on test. On unseen it is
   the worst seed for the gate and decoded RL (see B-03).
2. l.1149, "zero-shot is worse than the rules (39.1% and 34.0%)": against rules the paired difference is +19.4
   [−1.5, +41.2] (`diffTestZSRules`), which includes zero. Only the rules-sized comparison excludes zero.
3. l.931, "new programs from familiar families stay within 13–35% of the cheapest request": `tab_code` "new" has
   rules-sized at 44.4, rules at 36.7 and static at 148. The range holds for trained approaches only.
4. l.1085–1086, "mostly agree" and "dollars rank the trees first": see B-02. Zero-shot's $ regret is 30.5% on unseen
   (sample).
5. l.1098, "ahead of RL and the gate (140.1% and 505.1%)": these are *decoded* RL (`pFiveUnseenRL`), which is not the
   read-out the leaderboard shows (RL argmax: 162.8 / 583.9). The comparison is fine, but name the read-out.
6. Intro l.107, "within 12–14%": the four leaders are at 11.7–13.5, so this is fine. Abstract and conclusion are
   consistent.

**Remedy.** *Paper text* edits as listed. Each is a one-line change.

---

### Items checked and found sound
- A run's Job pod and Flyte pod are in the same bootstrap cluster (`task_id@k8s` → split on `@`).
- `analyze.cheapest` recomputes the denominator under each penalty setting, with the penalty base held at the label
  cost, as the paper says.
- The cheapest request cannot be beaten by a GPU for a CPU task on the evaluated rows (B-12), so "regret is never
  negative" holds.
- The paired-difference macros quoted in the prose match `num_main.tex` (spot-checked about 25).
