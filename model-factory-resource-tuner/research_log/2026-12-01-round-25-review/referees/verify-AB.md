# Second-round verification of referee reports A (data) and B (cost/stats)

Verifier stance: try to refute each finding. All paths are relative to
`model-factory-resource-tuner/`. Local checks were run with `PYTHONPATH=. uv run python ../probes/<script>`:
- I re-ran the referees' `chk1.py`, `comp.py`, `novel.py`, `progs.py {mem,cpu,gpu}`, `probe1.py` and `boot7.py`. Every
  number the referees quote from them reproduced exactly.
- The rt-k8spod-1 per-pod results and the `rt-paper-k2s*` exports are not available locally. Claims that need them are
  marked UNVERIFIABLE-LOCALLY.

## Summary table

| ID | verdict | referee severity → corrected | duplicates |
|---|---|---|---|
| A-B1 | PARTLY | blocking → **major** | B-01 (oracle realism), A-M8 |
| A-M1 | PARTLY | major (unchanged; carried by item 2) | D15 (wording) |
| A-M2 | PARTLY | major (unchanged) | D12 (partly) |
| A-M3 | CONFIRMED | major (unchanged) | D5, D6 |
| A-M4 | PARTLY | major → **minor** unless the offline test moves the ranking | C6 (partly) |
| A-M5 | CONFIRMED | major (unchanged) | B-05, D8 |
| A-M6 | PARTLY | major → **minor** unless the offline exclusion moves the ranking | — |
| A-M7 | CONFIRMED (already disclosed) | major for the release, minor for the paper | — |
| A-M8 | PARTLY | major (unchanged) | **B-01(a) and B-01 item 3: merge** |
| A-M9 | PARTLY | major → **minor** (offline disclosure) | — |
| A-M10 | CONFIRMED | major (unchanged) | D12 (partly) |
| A-m1 | CONFIRMED | minor | D3 (partly) |
| A-m2 | CONFIRMED | minor | B-08 (same column, other corpus) |
| A-m3 | CONFIRMED | minor | — |
| A-m4 | CONFIRMED | minor | — |
| A-m5 | CONFIRMED (no issue) | none | — |
| B-01 | PARTLY | blocking → **major** | A-B1, A-M8, D4 (partly) |
| B-02 | CONFIRMED | major (unchanged) | **D4** |
| B-03 | PARTLY | major → **minor** | **D14** |
| B-04 | CONFIRMED (one piece of supporting evidence is weak) | major (unchanged) | **D3** |
| B-05 | CONFIRMED | major (unchanged; merge with A-M5) | A-M5, D8 |
| B-06 | CONFIRMED | minor | — |
| B-07 | CONFIRMED | minor | — |
| B-08 | CONFIRMED | minor | A-m2 |
| B-09 | CONFIRMED | minor | — |
| B-10 | CONFIRMED | minor | **C2** |
| B-11 | CONFIRMED | minor | **C11**, C5 |
| B-12 | CONFIRMED | minor | — |
| B-13 | CONFIRMED (items 1–5) | minor | **D15** |
| **V-1 (new)** | CONFIRMED in code; impact UNVERIFIABLE-LOCALLY | major (it decides how A-B1 reads) | — |

Counts:
- 29 rows in all: 15 in A, 13 in B, plus 1 new finding, V-1.
- CONFIRMED: 19 (A-M3, A-M5, A-M7, A-M10, A-m1–m5, B-02, B-04–B-13). V-1 is also confirmed in code.
- PARTLY: 9 (A-B1, A-M1, A-M2, A-M4, A-M6, A-M8, A-M9, B-01, B-03).
- REFUTED outright: 0.
- Both blocking findings are downgraded to major. Four majors are downgraded to minor: A-M4, A-M6, A-M9 and B-03.

---

## V-1 (new). The "one cell below" probe pod is clamped at the bottom cell, so it equals the label pod for every 256 Mi label

**Evidence**
- `resource_tuner/bench_all/k8s_probe.py:576` sets
  `below = MEMORY_GRID_MIB[max(mem_cell(_twin_label_mib(...)) - 1, 0)]`. The grid starts at 256 Mi
  (`bench/grid.py:19-21`). So for every run whose Job label is 256 Mi, the "below" pod runs **at its label**.
- The paper counts all 100 runs in @tab:limits: 72 ran + 25 OOM + 3 other = 100 (`paper/paper.md:563-575`). So any
  bottom-cell runs sit in the "72 of 97 still ran" numerator as trivial successes.
- How many there are: round 22 (`research_log/2026-11-06-round-22-k8s-twins.md:110-124`) reports that 27% of
  re-measured runs (RightSizeCPU 39%, RightSizeMem 17%) read the ~158 MiB parent floor. For K8s labels the floor
  "moves no cell" *because floor and own peak both fall in the bottom cell (256Mi)*. A 158 MiB floor, +48 MiB for
  boto3, times 1.05, gives 216 MiB, which is still 256 Mi.
- With the probe's 44 RightSizeCPU and 48 RightSizeMem runs, that plausibly puts on the order of 15–25 of the 97 in the
  bottom cell, all trivially "surviving one cell below". That is UNVERIFIABLE-LOCALLY: it needs `meta[*].twin_label_mib`
  from the rt-k8spod-1 output.
- The same population effect deflates the "higher" column of @tab:cells. A bottom-cell label can never be "higher" than
  the measured cell, so the share of labels that are one cell high *among non-bottom runs* is larger than 26–48%.

**Consequence.** The quantitative contradiction A-B1 builds (73% observed against about 35–45% expected) compares a
numerator inflated by clamped pods with a denominator diluted by bottom-cell runs. Both biases shrink the gap. The paper's
own sentence ("72 of the 97 … still ran") carries the same artifact.

**Remedy (decisive, cheap).**
- Run one small in-cluster reader task over the rt-k8spod-1 output. The laptop has no data-plane credentials.
- Drop the runs whose `below` and `label` limits are equal.
- Report one-cell-below survival on the rest, per staging. Next to it, report the share with
  `cg_peak < MEMORY_GRID_MIB[label_cell-1]` and with `need/1.05 < MEMORY_GRID_MIB[label_cell-1]`.
- Fix the paper sentence and @tab:limits ("n with a cell below").
- Fix `validate_pods` to skip the below pod when `label_cell == 0`.
- Cost: minutes.
- Acceptance: the survival rate on non-bottom runs is reported, and the residual gap after headroom and the
  measured-over-cell share is stated as a number.

---

## A-B1. The simulator's OOM line contradicts the real-pod one-cell-below survival — PARTLY; blocking → major

**What holds**
- One cell below the label always OOMs in the simulator, by construction:
  - The label is `grid.mem_cell(need)`, the smallest cell ≥ need (`bench_all/dataset.py:77`, `bench_all/k8s.py:359`).
  - A Job's need is `1.05 × (ru_maxrss + boto3 + tmpfs)` (`k8s.py:145-161`, R cancels).
  - The failure test is `if mem >= need` (`bench_all/scoring.py:90`).
  - So any cell below the label OOMs, pays `st·max(tpf, .05)` plus overhead, then a retry at 2× memory plus
    `OOM_PENALTY ×` the label cost (`scoring.py:92-95,166`).
- The paper's own explanation does not add up as written. "About a third of labels one cell high" cannot alone give 74%
  survival. The text at `paper.md:589-593` should be fixed.

**What does not hold, or is not apples to apples**
1. The bottom-cell clamp (V-1) inflates the 72/97 and deflates the "a third".
2. The comparators differ. The simulator compares the request with **need including the 5% headroom**. The probe tests
   survival against the **raw** cgroup peak. The headroom band alone (a peak within 5% under the lower cell) accounts for
   ln 1.05 / ln 1.5 ≈ 12% to ln 1.05 / ln 1.33 ≈ 17% of runs per cell under a log-uniform position. A referee should not
   expect the simulator to reproduce single-trial survival without headroom. A label with headroom is *designed* to sit
   above the lowest limit that happened to survive once.
3. The sample is not the corpus:
   - `sample_rows(..., max_need_mib=12288, ...)` keeps `peak+200 < 12 GiB`;
   - it is family-stratified at 4 per family;
   - 44 of 100 runs are RightSizeCPU, whose memory is small and floor-dominated.

   So "for most CPU-node pods the cheapest that would run is one cell below" extrapolates from a small-memory-skewed
   sample to the corpus.
4. The effect on regret is attenuated by the pricing. Under dominant-share packing (`bench/grid.py:119-122`), memory is
   priced only when it is the dominant axis (GiB/16 > cores/4). Lowering the label by one memory cell leaves the
   denominator unchanged for every CPU-dominant pod (`probe1.py` §2: memory from 1.5 to 16 GiB all score 1.000 on a
   4-core pod). The main channel is therefore the OOM penalty charged to under-askers, not an "inflated floor".
5. Round 22's "the floor moves no cell" is correct, but only because those runs are bottom-cell. That supports V-1 rather
   than refuting the paper.

**What remains after the corrections.** Some residual gap probably remains (survival under a tight limit below the
generous-limit anon peak). Plausible mechanisms:
- MADV_FREE or lazy-free allocator pages, as A suggests;
- **DuckDB, which reads the cgroup limit and sizes its buffer pool to it.** A's report does not mention this
  limit-adaptive runtime, and it is a real one for a held-out family.

This matters for the benchmark's realism, so the finding stays major. It is not blocking. The paper already states the
direction ("regret is measured against a slightly generous floor"), and nothing shows yet that a ranking changes.

**Remedy critique.**
- Item 1, offline re-score with `need/1.05`:
  - Good and cheap. Add a "bottom-cell-excluded, one-below = need/1.05 < lower cell" variant.
  - The "random 73% of CPU pods lowered a cell" variant should be dropped. It hard-codes the confounded 73%.
  - Replace it with the measured relation from V-1: per run, `cg_peak` against the cell, extrapolated through a
    per-family ratio `cg_peak / ru_maxrss` fitted on the 100 probe runs.
- Item 2, the probe plus `P(survive)` model:
  - Over-engineered. A probabilistic simulator makes the oracle stochastic and every regret noisier.
  - The decisive and simpler fix is to change the **instrument**: label from the container cgroup's anon+shmem peak
    (what the probe already reads), with the same 5% headroom.
  - It is validated by at-label success plus one-below survival on non-bottom runs.
- The acceptance criterion "simulator one-below survival within ±10 pp of the probe" is the wrong target. A
  headroom-bearing label *should* see some one-below survival. Use instead:
  - at-label success ≥ 98% pooled, Wilson 95% lower bound ≥ 95% (about 75 or more runs);
  - one-below survival on non-bottom runs ≤ the headroom-band share (about 20%), or reported per family.
- Ordering: do V-1's offline read first (minutes). Commission the cluster probe only if the corrected survival is still
  above about 40%.

---

## A-M1. The real-pod check is lower-fidelity, lower-power, and its code drifted — PARTLY; major

1. *The 256 Mi primary container*: CONFIRMED, with narrower scope than stated.
   - `k8s_probe.py:518-528` gives the waiting primary `memory=256Mi`.
   - The *job container's* own limit is still `limit_mib`, so for init-disk, boto3-disk and boto3-tmpfs (charges inside
     the job container) the container limit binds and the slack is irrelevant.
   - Only pod-level charges, the init-tmpfs pages reparented to the pod, see `label + 256`. The init-tmpfs at-label
     (30/31) and label-minus-staged (22/31 ran) results are therefore optimistic.
   - The paper's qualitative conclusion stands: pages count against the pod, and 9 OOMs prove it.
   - A real pod's limit is `max(label, 256+B)`, so the slack is truly 0 there.
2. *Power and coverage*: CONFIRMED.
   - `n_per_source=48` gives `48 // 12 = 4` per RightSizeMem family and `48 // 11 = 4` per RightSizeCPU family
     (`k8s_probe.py:351-364,546-557`).
   - Needs are under 12 GiB and inputs under 3 GiB. There are no GPU runs.
3. *The 180 MiB drift*: CONFIRMED as a **latent** bug. It does not affect published numbers.
   - `chk1.py` reproduces +115.5 MiB.
   - `_twin_label_mib` (`k8s_probe.py:514-515`) and `cell_corpus` (`k8s_probe.py:318-319`, which the referee missed)
     both add 180 through `_flyte_need` (`:326-328`). `k8s.workload_peak_mib` subtracts 70.
   - rt-k8spod-1 ran in round 23 *before* `FLYTE_RUNTIME_MIB = 70`, which was derived from that very run (round-23 log,
     Finding 4: "`k8s.FLYTE_RUNTIME_MIB = 70` for k8s-2").
   - The Job label is R-independent whenever the same R is added and subtracted, so the probe's labels equalled the
     released Job labels. The referee's own "likely consistent" is right.

**Remedy critique.**
- Item 1, offline:
  - The code fix plus a unit test (`tests/test_k8s.py`: probe label == `k8s.twin_need_mib(k8s.flyte_need_mib(peak), …)`)
    is right. Fix `cell_corpus` too.
  - The join of meta to k8s-2 rows is a nice-to-have, since the analysis above already shows consistency.
- Item 2, cluster:
  - The acceptance "per-family at-label 95% Wilson lower bound ≥ 90% with about 13 runs per family" is
    **unachievable**: 13/13 gives a Wilson lower bound of 13 / (13 + 1.96²) = 0.77. A lower bound ≥ 0.90 needs 35 of 35.
  - Rewrite: pooled at-label Wilson lower bound ≥ 95% (about 75 or more runs), with every per-family failure listed.
    Keep about 13 per family for coverage, not certification.
  - A cheaper fix for the primary slack, if the Flyte driver is kept: set `PRIMARY_MIB` to about 32 Mi (the primary only
    waits).
  - Merge the GPU leg with A-M9's A10G probe.

---

## A-M2. Histories are the label formula on the same measurement — PARTLY; major

**Evidence.**
- CONFIRMED in code:
  - `k8s._twin_history` applies `container_peak_mib` to the earlier run's `ru_maxrss` (`k8s.py:322-342`). The label
    is 1.05× the same function.
  - Flyte history is the raw `ru_maxrss` (`dataset.py:47`), plus `FLYTE_RUNTIME_MIB` in the prompt
    (`prompting.py:49-54`).
- **But it is disclosed**: `paper.md:473` ("A Job's history is computed with the same accounting as its label … Real
  cAdvisor peaks are noisier"). The defect is that the disclosure is placed in §accounting and is not quantified, and that
  §problem (`paper.md:200`) overstates it ("the way the platform's monitoring would show them").
- The page-cache point (boto3-disk inputs inflating `working_set`) is plausible but UNVERIFIED. Freshly written files
  start on the inactive list and become active when the job reads them.

**Remedy critique.**
- The noise injection is the right offline test. Note its dependency: (a) needs M10's test–retest dispersion. Until then,
  use rt-k8sval-2's 176 reruns.
- (c) "remove the floor from history only" creates a mismatch with the floor-bearing label. Do it only together with the
  A-B1 instrument fix.
- Acceptance is fine.

## A-M3. The Flyte pod is a constant offset of the same measurement — CONFIRMED; major

**Evidence.**
- `dataset.py:71`: Flyte need = `(ru_maxrss + 70) × 1.05`.
- Download CPU exists only for boto3 Jobs (`k8s.py:164-180`).
- The round-23 log, Finding 4, gives R=70 as 58% same cell, 33% over and 9% under against real Flyte containers.
- The abstract's "whose runtime we measure" and "Every run appears twice" (`paper.md:31-33`) are accurate but invite the
  two-populations reading.

**Remedy critique.**
- Fitting `R(family, w)` from 100 runs (about 4 per family) will overfit. Fit `R = a + b·w`, with a process-pool
  indicator only, and cross-validate.
- The text change (item 2) is the essential, cheap part.
- The Flyte-at-label probe should share A-B1/V-1's pod set.

## A-M4. The synthetic inputs make input bytes ≈ in-memory bytes — PARTLY; major → minor (conditional)

**Evidence.**
- `comp.py` reproduces the file/Arrow ratios: 0.95, 1.08 and 1.08. pandas deep memory matches Arrow.
- `scale_input` scales rows only (`bench/workloads.py:63-72`).
- Refutation side:
  - *Within* a real job, compressibility is usually stable from run to run (same schema and producer). History scaling
    by size ratio is therefore not unrealistically easy.
  - The npy inputs (numpy_linalg, image_batch, every GPU family) are exactly memory-sized in reality too, and csv/jsonl
    already vary the ratio.
- The real issue is narrower: parquet compressibility is nearly *uniform across tasks*, which flatters the rules-sized
  **cold start** (`512 + 4×input`) more than history.

**Remedy critique.**
- The proposed perturbation (a random compression factor *per run*) is miscalibrated. It destroys within-task stability,
  which real data has, and so unfairly punishes every history-based method.
- Use a per-*task* factor, log-uniform [1, 8], with small per-run jitter (σ ≈ 0.1 in log).
- Report cold-start and with-history regret separately.
- Keep the R² diagnostic.
- Upgrade to major only if the rules-sized against gate/RL ordering on unseen flips under the per-task perturbation.

## A-M5. The familiar test is mostly seen code; the new programs are one-literal variants and mostly GPU — CONFIRMED; major

**Evidence.**
- Reproduced `novel.py`: mem 231, CPU 48 and GPU 868 novel-code test runs. GPU is 75.7% of the novel slice before the
  usability filter.
- Reproduced `progs.py`: seen-code share mem 0.90, CPU 0.97, GPU 0.39.
- The median ndiff distance is 2 changed lines (one line replaced) in every family with novel programs.
- Distinct-program counts match: python_grouping 3, jsonl_records 4, pandas_join 8.
- Caveat: a "one-literal" variant is a new *combination* of knob values. It is a mild compositional test, not nothing.

**Remedy critique.**
- (b) "program-grouped split re-score" is essentially the existing `tab_code` "new" column. The new information is
  (a), stratification by corpus.
- Merge B-05 here: the program-clustered intervals belong to the same table.
- The text rename ("familiar programs at new sizes") is the cheap essential fix.
- The next-release split change is right.

## A-M6. Memory-mapped inputs are counted in RSS, and twice on tmpfs — PARTLY; major → minor (conditional)

**Evidence.**
- Mechanism CONFIRMED: `np.load(..., mmap_mode="r")` (`bench/workloads.py:389,576`); `_rss_mib` reads VmRSS
  (`bench/measure.py:175-180`); `container_peak_mib` adds B on tmpfs (`k8s.py:147`).
- Shares reproduced by `mm.py`: image_batch 26%, numpy_linalg 35%.
- **Already disclosed**: `paper.md:588-589` and the limitations ("counted twice" on tmpfs).
- "Several cells high" is UNVERIFIED. It needs the probe's per-run cell comparison for these two families (about 4 runs
  each).

**Remedy critique.** The offline exclusion (item 1) is decisive and costs minutes. Do it first. Re-measuring (item 2)
only makes sense as part of the A-B1 instrument change, as the referee notes.

## A-M7. Process-pool labels record the largest process, not the pool — CONFIRMED; major for the release, minor for the paper

**Evidence.**
- `os.wait4` (`bench_cpu/measure.py:176`); `ProcessPoolExecutor(max_workers=k)` (`bench_cpu/workloads.py:237`).
- Both at-label OOMs in rt-k8spod-1 were process pools (`paper.md:556-558`).
- The paper already says so. Round 24 lists the fix as not done.

**Remedy critique.**
- A tree sampler of RssAnon+RssShmem is right. PSS undercounts shared copy-on-write pages that the cgroup charges once,
  so prefer the cgroup reading in a dedicated pod.
- The offline item 2 (the family's test share, and the leaderboard without it) is the cheap first step.

## A-M8. The CPU throttle model is unvalidated; RightSizeMem CPU is mean-cores — PARTLY; major

**Evidence.**
- CONFIRMED: `dataset.py:72` (`cores = avg_cores`); `scoring.py:72-77` (a mean-only stretch); `bench_cpu/scoring.py:58-63`
  (a per-1-s fluid model). rt-k8spod-1 measured memory only.
- Partly disclosed: `paper.md:295` states that RightSizeMem's CPU label is mean cores. Contribution 1 (`paper.md:86`) is
  still imprecise.

**Remedy critique.**
- This is the same cluster experiment as B-01 item 3. Run **one** CPU-throttle probe:
  - about 100 RightSizeCPU runs, oversampling those whose cheapest CPU cell is below the label;
  - about 40 RightSizeMem runs;
  - limits {label, cheapest, one below cheapest, 0.5×label};
  - each run twice, for noise.
- Acceptance: as B states (median measured/predicted stretch in [0.9, 1.1], p90 reported), plus the share of rows whose
  cheapest CPU cell would change under the recalibrated model.

## A-M9. GPU labels are partly modelled, and selection removes the boundary runs — PARTLY; major → minor

**Evidence.**
- CONFIRMED in code: `per_gpu_need` with `DEFAULT_IMBALANCE` (`bench_gpu/grid.py:97-108`); `fits` has zero headroom.
- The modelled-label shares come from the round-21 log, not re-derived here.
- The cuDNN-workspace bias is UNVERIFIED speculation.
- The paper discloses the modelling (§dataset) and the exclusions (@tab:corpora caption). What is missing is the
  per-family breakdown.

**Remedy critique.** The offline table plus a re-score without modelled labels is sufficient for the paper. The A10G
re-measure is release work. Upgrade back to major only if dropping the modelled labels changes a ranking.

## A-M10. There is no test–retest noise floor — CONFIRMED; major

**Evidence.**
- Nothing in `paper.md` reports a re-measure regret.
- Top approaches differ by about 1 point (`tab_leaderboard.tex`).

**Remedy critique.** There is a cheaper first step that needs no cluster time:
- score rt-k8sval-2's 176 memory re-measures and round 20's 44 CPU slot/single-pod pairs as "predictors" through
  `scoring.cost(oracle="cheapest")`;
- that gives a provisional floor for memory and CPU now.

The proposed 300-run re-measure is then needed only for GPU and for the tails.

## A minor findings

| ID | verdict | evidence checked | remedy note |
|---|---|---|---|
| m1 | CONFIRMED | `progs.py` counts: image_batch 8, pyarrow_csv 30, knn 36, duckdb CPU 45 / mem 76, recsys 339, llm 417 | fine |
| m2 | CONFIRMED | `bench/measure.py:276`: `samples` are the child's VmRSS, while `peak` is `ru_maxrss` with the floor, so small workloads never reach 0.9×peak and get `t_peak_frac=1.0` | fine; merge with B-08 into one `t_peak_frac` sensitivity |
| m3 | CONFIRMED | `bench/dataset.py:112`, `bench_cpu/dataset.py:101`, `bench_gpu/dataset.py:114` | fine |
| m4 | CONFIRMED | items 2–3: `dataset.py:47`, `prompting.py:49-54` vs `features.py:47-51`. A constant offset is learnable by the trees, so item 3 is cosmetic | text only |
| m5 | CONFIRMED (no issue) | `stg.py` not re-run; the staging salt is independent (`k8s.py:105-112`) | — |

---

## B-01. The oracle depends on unvaried constants and an unchecked throttle model — PARTLY; blocking → major

**What holds**
- The arithmetic: pool×decision goes from 6.6 to 11.7 and the gate from 8.1 to 13.4 (round-24 log, Finding 1). Same
  read-outs, denominator change only.
- The label itself is therefore about 5% over the cheapest request on average across test pods. All of that comes from
  RightSizeCPU rows:
  - a lower memory cell always OOMs, and a higher one is never cheaper;
  - the GPU label is the cheapest fitting shape;
  - RightSizeMem rows throttle on a constant mean, so nothing below the label cell can beat it.
- `delay3` is computed (`analyze.py:34`) but not tabled (`tables.py:259-272`).
- Pricing is on m6i.xlarge while measurement was on c5.4xlarge, and the non-dominant axis is free (`probe1.py` reproduced:
  1.5–16 GiB on a 4-core pod all score 1.000).
- The 1-s fluid throttle model is optimistic about sub-second bursts (Jensen), and it is unvalidated.

**What is overstated**
- "40–45% of regret is deliberate throttling" reads as a defect. It is a level shift of the denominator, and its sign
  makes absolute regrets *conservative* (too high) if the throttle model is optimistic.
- The ranking concern is real but narrower. Approaches that learned to under-ask CPU (RL, trained against this very cost)
  benefit from an optimistic throttle model. That is testable offline, by bounding it.
- `probe2.py`'s rows are synthetic (uniform bursts, memory 0.3–8 GiB), so its 28–40% "cheapest CPU cell changes" figures
  say nothing about the corpus.
- The unseen penalty "knife-edge" is already in @tab:sens and the text.
- (d) The overhead argument conflicts with the paper's stated one-nominal-hour normalization. It is a modelling choice,
  not an error.

**Remedy critique.**
- Item 2 (a label-oracle column by corpus) is the most decisive and cheapest test. Do it first. It localizes the gap to
  RightSizeCPU.
- Item 1 (delay 0.3/3, pricing c5.4xlarge/fargate, overhead) is good. Kendall τ on rankings is the right acceptance.
  - Add an "optimistic-throttle bound": re-score with `throttled_seconds` inflated by 1.25× and 1.5× for limits below the
    busiest window. That bounds the ranking effect before any cluster run.
- Item 3: merge with A-M8 (one CPU probe).
- Item 4, the text: fine.

## B-02. Mean-of-ratios against dollars — CONFIRMED; major

**Evidence.**
- `tab_leaderboard.tex`, test $ regret: pool×RL argmax 18.1, gate 21.9, pool×decision 30.2. Pool×decision is the
  mean-regret leader, so "mostly agree" (`paper.md:1084-1085`) is not supported.
- Unseen $: trees 86.9 against rules-sized 119.4. Zero-shot is 30.5, on a sample.
- The round-23 log, Finding 6, last row, promised "both metrics in the abstract". The abstract (`paper.md:27-44`) has
  mean regret only, so this is a regression.
- `capped_regret` and `geo_regret` are computed (`analyze.py:147-148`) and not reported.
- `probe1.py` reproduced the 43.8× (T4) and 874× (4×L40S) ratios for a tiny CPU task.

**Remedy critique.**
- Sufficient.
- The paired $ difference bootstrap must resample costs and cheapest costs *jointly per cluster*, as `boot_ratio`
  already does.
- Acceptance is right.

## B-03. Seed-1 reporting — PARTLY; major → minor

**Evidence.**
- Counts verified from `tab_seeds.tex`. Seed 1 is best or tied for 6 of 11 trained rows on test. It is not best for RL
  argmax, pool×RL argmax, the gate, Job-only or Flyte-only. On unseen it is the worst seed for the gate and for RL
  decoded (42.8 against 41.7 and 38.7).
- Refutation side:
  - The leaderboard already prints the 3-seed mean and range for every trained row (`tab_leaderboard.tex`, last two
    columns), and `paper.md:1056-1058` discusses the gate's range.
  - The gate's 3-seed mean (41.1) is *below* rules-sized (42.7). So reporting seed 1 *understates* the trained model on
    unseen. It does not prop up the paper's claim, and it argues against the paper's "nothing trained beats the rule".
- What remains is text: "slightly optimistic" is split-dependent, and "cannot be separated" is a seed-1 statement.

**Remedy critique.**
- A two-level bootstrap over 3 seeds is not meaningful (3 draws).
- Instead, report per-seed paired differences for the 4–5 claim-bearing comparisons (the analyze tags already exist),
  and state a claim only when it holds on all 3 seeds.
- Making the seed mean the headline is fine.
- Item 3 (5 seeds) is optional.

## B-04. 7-family inference undercovers; DuckDB counted twice; unseen claims quote task intervals — CONFIRMED; major

**Evidence.**
- `analyze.py:80-81` clusters on `source:family`, so the two DuckDB families are 2 of the 7 clusters.
- Re-ran `boot7.py`: coverage 87.2% and 78.4%; t(6) gives 90.5% and 81.7%; all-zero draws 0.09%.
- Task-clustered intervals quoted for unseen claims:
  - `paper.md:960`: −8.4, task CI [−10.5, −6.3], family CI [−31.2, +10.2] (`num_main.tex:839-842`);
  - `paper.md:1060`: +7.8, family CI [−7.5, +26.9] (`:923-926`);
  - `paper.md:920`: −41.4, but by family it is [−88.1, −4.1], which still excludes 0. **That claim survives.**
- The bold uses `d["diff"]`, the task-clustered difference (`tables.py:101-112`). The caption does not say so.
- Weak evidence: the referee cites the penalty-20 family intervals (±600) as "instability". Those are on a 400%-scale
  metric, so their width is expected. They are not evidence of bootstrap pathology.
- The `boot7.py` estimand (a lognormal superpopulation mean) makes *every* 7-cluster method undercover, t included.

**Remedy critique.**
- Swapping in a wild-cluster or t interval will not fix the coverage the simulation shows (t still gives 82–90%).
- The decisive outputs are the per-family table, leave-one-family-out, and the exact sign-flip test (min p = 1/64).
  Together these say how many families carry each claim.
- Make those the acceptance, and bold the unseen column by family (or say it is by task).
- Merging DuckDB as a sensitivity check is good.

## B-05. Test intervals treat tasks that share a program as independent — CONFIRMED; major (merge into A-M5)

**Evidence.**
- `analyze.py:76-77`: the cluster is the task.
- 81% of test pods run seen code; python_grouping has 3 programs.

**Remedy critique.**
- Program-clustered intervals are right, and cost minutes from the audit export.
- The 26-family clustering on test is a useful bracket.
- If A-M5's text rename lands ("familiar programs at new sizes"), the task-clustered interval is the correct interval
  *for that estimand*. So this is partly a wording fix.

## B minor findings

| ID | verdict | evidence checked | remedy note |
|---|---|---|---|
| B-06 | CONFIRMED | `analyze.py:277-283`: best by point estimate, no multiplicity control | fine; rank intervals are the clearest presentation |
| B-07 | CONFIRMED | `probe1.py` re-run. A 100 GiB sharded row: asking 1–15 GiB fails at ratio 3.114; asking 32–44 GiB succeeds at 4.200. GPU `MAX_ATTEMPTS=4` (`bench_gpu/scoring.py:41,49-56`). The ladder T4→L4→L40S→4×L4→8×T4→4×L40S needs 6 attempts. CPU cannot fail: 8 doublings from 256 Mi exceed 24 Gi | the simplest fix is `MAX_ATTEMPTS = 6` on GPU (reach the ladder top from any cell), plus the proposed unit test. The "<0.4%" claim (`paper.md:631-632`) is UNVERIFIABLE-LOCALLY; add `fail_rate` to `analyze.regret` (`raw()` already returns `failed`) |
| B-08 | CONFIRMED | `bench_cpu/` records no `t_peak_frac`; `dataset.py:73` uses `or 0.5`; `k8s.py:171` derives the twin's from it; `paper.md:619` says "measured" | merge with A-m2 into one `t_peak_frac` sensitivity (0.1/0.5/0.9 for CPU; recompute for RightSizeMem rows under 170 MiB) |
| B-09 | CONFIRMED | `scoring.py:151` (`act > best[1]`, memory first); `probe1.py` gives 16 Gi/4c as the cheapest for a 768 Mi label; **shipped** via `hub.py:115` and the card (`hub_cards.py:171-172`). Regret is unaffected: `analyze.cheapest` takes a plain min | fine: use `act < best[1]` |
| B-10 | CONFIRMED | `scoring.py:52,174-176`; the claim at `paper.md:791` is correct | dup C2 |
| B-11 | CONFIRMED | @tab:hyper edges | dup C11 / C5 |
| B-12 | CONFIRMED | `scoring.py:80-96` prices a CPU task on a GPU node at the GPU price with requested memory/CPU; the maximum label price is 0.192·max(8/4, 24/16) = $0.384 < T4 $0.526, so regret is never negative | text fix |
| B-13 | CONFIRMED | `diffTestZSRules` +19.4 [−1.5, +41.2] (`num_main.tex:927-928`); `tab_code` "new" has rules-sized 44.4 and static 148; `paper.md:861,1085,1098` | dup D15 |

---

## Recommended order (verifier)

1. **Minutes, offline, no cluster.**
   - V-1: one in-cluster reader over the rt-k8spod-1 output. It settles whether A-B1 is major or minor.
   - B-01 item 2: a label-oracle column by corpus.
   - B-01 throttle-inflation bound.
   - B-02 companion table.
   - B-04 per-family, leave-one-family-out (LOFO) and sign-flip.
   - A-M5(a) / B-05 program clustering.
   - A-M6 mmap exclusion.
   - A-M7 process_pool exclusion.
   - A-M9 modelled-label exclusion.
   - B-07 fail rate.
   - A-M10 provisional floor from the existing reruns.
2. **Code fixes.**
   - The `_twin_label_mib` and `cell_corpus` 180 MiB drift, with a unit test.
   - The bottom-cell clamp.
   - B-07 `MAX_ATTEMPTS`.
   - B-09 tie-break.
3. **One combined cluster probe**, only if step 1 leaves the A-B1 gap above about 40% or moves a ranking:
   - plain or primary-light Job pods;
   - the CPU throttle legs (A-M8 + B-01);
   - the memory boundary on non-bottom runs;
   - Flyte at label;
   - process_pool.
