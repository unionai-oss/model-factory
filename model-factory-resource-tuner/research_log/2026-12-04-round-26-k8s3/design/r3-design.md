# k8s-3 round 3: adversarial review of the r2 draft (research design, statistics, validity)

Reviewer scope: research design, statistics and validity. Package and harness feasibility belong to another reviewer;
I mention them only where they change what a result means. Severity: **B** = blocker (as written, a positive or
negative result cannot be interpreted, or the experiment can fail silently), **M** = major, **m** = minor.

Sources read: r2-draft.md, r1-inventory.md, r1-survey.md; paper/paper.md (rules, trees, LOFO, private holdout, task
name); research_log 2026-12-01 methodology review (E5, A-M4, A-M7, H-1, D-5..D-7), H-2 pre-registration and results,
G-15, G-8/G-9; code: `bench/features.py`, `bench_all/features.py`, `bench_all/dataset.balanced`,
`bench_private/workloads.py`.

---

## 0. Bottom line

The dataset half of the draft is close (H-2 template, new module, own cache keys, sealed H-2). The experiment half is
not ready to pre-register. **Q1, as written, cannot be attributed to "more family diversity".** A k8s-3 win on the 12
new held-out families would be explained just as well by five other things:

1. more rows and more compute (the LM cap goes up by about 37%);
2. a measurement-campaign batch effect (same harness, image, date and node pool as the addendum train families);
3. a different memory label on the new rows;
4. input formats and tokens that the k8s-2 trees' features cannot represent at all;
5. "near transfer": every held-out family has a same-category sibling in training.

Each of these can be controlled cheaply. The biggest single fix costs nothing extra: **replace "3 seeds on one 24/12
split" with "3 fold models, one per seed, each holding out a different third of the 36 families"**. That is the same
3 LM trainings, but every new family is held out exactly once. Q1 then has 29 CPU-node families and 7 GPU families
as test units instead of 10 + 2. Add the **H-2 private families as an out-of-addendum test** (one more pre-registered
look) and a **rows-matched LM recipe**, and Q1 becomes interpretable.

---

## 1. Ranked issues

### Blockers

**B1. Q1 confounds family diversity with row count and compute.**
- The draft's LM budget is k8s-2's per-source cap plus all addendum training rows for cpu and gpu.
  - `balanced` caps each source and platform at 5,000.
  - k8s-2 binds at that cap for mem (8,457 train Job rows) and cpu (5,628). gpu (3,968) is under it.
  - The addendum adds about 19 x 150 x 2 x 0.7 ≈ 4,000 cpu rows and about 1,050 gpu rows per platform.
  - So the k8s-3 LM trains on about 38k rows against 27,936: about 37% more steps on one epoch. The source mix also
    shifts: mem falls from 36% to about 26%, and the decision model's only out-of-family lead is on mem
    (G-15: 10/10 mem wins, 0/7 gpu).
- A k8s-2 upsampling control does not work. The cpu source has only about 600 spare rows, so "k8s-2 at 38k rows" means
  repeated epochs, which is a compute control, not a rows control.
- **Fix.** Make the primary LM recipe **rows- and compute-matched**:
  - the same per-source cap (5,000, and gpu at k8s-2's 3,968), drawn from k8s-2 train plus addendum train;
  - within a source, sample uniformly over families, so new families are not swamped;
  - the same steps, epochs, max_len and seed protocol.
- The k8s-3 vs k8s-2 contrast then holds rows and compute fixed and changes only which families the rows come from.
  That is the diversity question.
- The draft's "+N rows" recipe becomes an optional secondary: one extra training on one fold, if budget allows.
- The trees carry the full decomposition, because it is cheap (§3).

**B2. The new memory label confounds Q1 and contradicts k8s-2 supervision.**
- Rows for new process-tree families get max(ru_maxrss, ΣPss). k8s-2's `process_pool` keeps ru_maxrss, which C-1b
  measured at 0.45–0.6x the container peak.
- Consequences:
  - (a) The k8s-3 LM and trees see `ProcessPoolExecutor`/subprocess code labelled small (old rows) and large (new
    rows). That is contradictory supervision on the same tokens.
  - (b) On held-out process-tree families (agent_sandbox, rl_vector_env, eval_harness, fork_cow), k8s-2 models were
    trained toward a label that under-counts trees. k8s-3 models have seen tree-Pss labels on sibling families. Q1
    would favour k8s-3 for a label-definition reason.
  - (c) The cost model's failure line and the `rt-k8sval-3` recalibration were fitted against ru_maxrss labels.
    Nothing shows they hold for Pss labels.
- **Fix** (details in §5):
  1. Store both raw peaks and a `label_kind` column on every addendum row.
  2. Pre-register a label-sensitivity re-score of Q1: test labels recomputed with ru_maxrss only, same predictions.
  3. Exclude k8s-2 `process_pool` **training** rows from k8s-3 training sets. The corpus stays byte-identical; only
     the training selection changes. Its test rows stay, flagged as a known-biased label.
  4. Run a C-1b-style limit probe on the new families before the look.

**B3. The tree features cannot see much of the addendum, and the draft does not freeze a feature set.**
- `bench/features.input_features` knows four formats (parquet, csv, jsonl, npy) and seven column kinds.
  - `kinds[c["kind"]] += 1` raises KeyError on any new kind (nested, timestamp, nullable).
  - xml, xlsx and gzip inputs add to `log_total_bytes` and to no per-format feature.
  - The Parquet footer's uncompressed size, the fix for A-M4, is not a feature at all.
- `CODE_TOKENS` is a fixed hand-picked list from k8s-2, plus the cpu and gpu lists. asyncio, subprocess, faiss,
  xgboost, `lru_cache`, `fork`, `heapq` and so on are invisible to the trees and to the kNN novelty signal.
- So Q1-trees would measure "more rows through a feature map blind to the new mechanisms". G-9's residual would have
  to correct a rules-sized request that compressed inputs break (Q2) without seeing compressed or uncompressed size.
- **Fix.** Before any measurement, commit `features_v3`:
  - per-format bytes for every new format;
  - Parquet uncompressed bytes, null counts and codec, as `describe_input` exposes them;
  - generic per-import-module flags, derived from the image's module list rather than from the families, so they do
    not become fingerprints;
  - unknown column kinds mapped to `other`.
- Refit the k8s-2 comparator trees **with `features_v3`** (CPU, minutes). Q1-trees then compares data, not feature
  maps. Report the original-feature k8s-2 trees beside them.
- Pin, with a test, that every addendum row featurizes without error.

**B4. No multiplicity control or decision rules for four primary tests, and GPU is pooled with 2 families.**
- Q1 names 3 approaches and Q2 adds one: four primary tests and no correction.
- The 12 held-out families mix 10 CPU-node and 2 GPU families in one pooled, pod-paired mean. GPU regret is dominated
  by device choice, and GPU behaved unlike CPU in G-15 (decision 0/7 against rules-sized).
- Two GPU families give a minimum two-sided sign-flip p of 0.5. No GPU statement is possible, but the 2 families
  still pull the pooled mean.
- **Fix.**
  - A fixed-sequence (gatekeeping) order: Q2 (`g9-trees` − `rules-sized`), then Q1 for `g9-trees`, then Q1 for
    `gbt-dist|joint-emp`, then Q1 for `jev-pointer|joint-emp`. Each is tested at alpha 0.05 only if the previous one
    passed. Alternatively, Holm across the four.
  - The primary population is **CPU-node families only**. GPU is a separate, pre-registered stratum with its own test.
    It becomes testable with the fold design (7 GPU units, minimum p 2/128).
  - Decision rules in H-2's style are in §4.

### Majors

**M1. One 24/12 split wastes the GPU budget. Use 3 folds (Q3).**
- 12 families give a minimum p of 2/4096, which is plenty of *resolution*. Power is the problem.
- How large Q1's per-family SD is, nobody knows.
  - Under H-2-like homogeneity (SD of differences about 5 points), 10 CPU families detect about 4–5 points.
  - Under G-15-like heterogeneity (per-family differences of tens of points; `io_bound` alone was 60% of one gap),
    10 families detect only effects larger than about 20 points.
- **Fix.** Make 3 fold models the LM's 3 seeds:
  - Deal the 36 families into 3 folds, stratified by category (agentic, RL, data/ML, GPU) and by the two flags in M3.
  - Each LM trains on k8s-2 train plus the other two folds' families.
  - All 36 families are held out once: 29 CPU-node and 7 GPU units, at the draft's GPU cost.
  - k8s-2 comparators are the stored rsk-k8s-2 seeds 1–3; every new family is unseen by them.
  - Seed noise is folded into family-level noise. For the k8s-2 test and k8s-2 unseen leaderboards, the 3 fold models
    serve as the 3 seeds.
  - A "release" model on all 36 families, if wanted, is a 4th training that carries no held-out claim.
- **Power analysis.** Before pre-registering, estimate the per-family SD of a "different training families" contrast
  from data that already exists. G-15's fold models 1–5 score the same 7 unseen families with different training
  families (`joint-emp` 33.5–38.6). O-11 trees can be refit on random subsets of training families.
  - Put the resulting minimum detectable effect in the pre-registration.
- **LOFO-69 as the primary** (the brief asked): it is the right primary for *trees and rules*, as in the paper.
  - But plain LOFO-69 answers "how does the recipe generalize", not Q1.
  - Use **LOFO-Δ** for trees instead (§3): for each held family f, trees trained on (k8s-3 train − f) against
    (k8s-2 train − f), paired per family. That gives 36 new-family units plus 26 old-family units, so it also measures
    transfer to old families.
  - LMs keep the 3-fold design: LOFO with an LM costs about 15 GPU-h per fold.

**M2. Q1 tests only transfer within the addendum. Add an out-of-addendum test (H-2, second look).**
- Every held-out family comes from the same author, the same session, the same generator idioms (`_budget`, `_loop`),
  the same new input writers, the same image and the same campaign as the addendum training families. The stratified
  draw also guarantees a same-category sibling in training.
- A k8s-3 win there is "near transfer". It is not evidence that diversity helps on *new code*, which is what the
  paper's readers care about.
- **Fix.**
  - Pre-register **Q1b**: the same k8s-3 − k8s-2 contrasts on H-2's 7 private families. They are sealed, from another
    campaign, never trained on by either model, and the scorer exists (`score_private`). H-2's pre-registration says
    a second look needs a new pre-registration, so write one.
  - The claim "diversity transfers beyond the addendum" requires Q1 **and** Q1b.
  - Document every overlap between addendum and H-2 mechanisms before the look: fork_cow and rl_vector_env vs
    `shm_reduce`; partitioned_write vs `arrow_scan`.
  - Also report the reverse direction: k8s-3 vs k8s-2 on the **26 old training families** via tree LOFO-Δ.

**M3. Family names, function names and the novelty gate (Q2 of the brief).**
- `render_task` writes `TaskEnvironment(name="<family>")`, and `k8s.job_name` copies it into the manifest.
- Several draft names say what sets the label: `malloc-arenas`, `memo-cache`, `fork-cow`, `alloc-fragment`,
  `onehot-expand`, `rl-replay-buffer`. They describe the mechanism more than k8s-2's names do (`io-bound` already
  does).
- **Who is affected.** Only the LMs and LM-based gates read names.
  - Trees and the kNN signal do not: no feature contains the name.
  - Neutral names therefore do **not** fix the 0.99 AUROC. The kNN fingerprint comes from input-format and API-token
    features, and the new formats and tokens will separate new families again (with B3's `features_v3`, more so).
  - Do not promise a working gate. Report the addendum AUROC as a secondary, expected to be high.
- **What each choice does to Q1.**
  - Descriptive names hand both LMs a label hint they can read from pretrained English. That can inflate LM Q1 and Q2
    on held-out families.
  - Neutral names remove the hint for both models. The k8s-3 model has seen neutral names on its training families;
    the k8s-2 model has not, but there is nothing in them to read.
- **Recommendation.** Use neutral names on every addendum family.
  - Environment and Job names: draw each task's name from one shared pool of plausible names (`nightly-etl`,
    `batch-step`, `worker`, …), seeded independently of family.
  - Function names: draw from one shared pool of about 30 generic names, used by several families. This is the E5
    remedy; today every family has exactly one function name.
  - Consistency with k8s-2 is not worth a label hint. The paper's name counterfactual shows k8s-2 name effects of
    −5.0 to +3.8, so the old rows keep their names and the text says why.
  - Optional: re-render held-out rows with family names and re-score them, an LM-inference-only bound like the
    paper's `tab:names`.
- **Lexical novelty.** The new families are lexically novel again: xgboost, lightgbm, faiss, openpyxl, lxml, asyncio,
  subprocess. Q1 and Q2 then partly test "new library", which H-2 deliberately avoided.
  - Tag every family on two binary factors, committed before the fold draw:
    - L (lexical): only libraries and API tokens present in k8s-2 training, or it introduces a new library. Measure
      it with `e_vocab`, extended to the addendum: core-token share vs k8s-2 train >= 0.8.
    - P (process tree): yes or no.
  - Stratify the fold draw on category x L, then balance P.
  - Report Q1 and Q2 per L stratum as **descriptive** (about 15 units each), plus an L x approach interaction.
  - Aim for at least 10 of the 29 CPU families to be "familiar tokens, new mechanism" (L = familiar), so that H-2's
    result can be replicated on that stratum.

**M4. Family selection: near-duplicates, weak families, and a memory-heavy mix (Q1 of the brief).**
- **Driver count.**
  - The draft adds about 22 memory-driven, 4–5 CPU-driven and 7 GPU families. k8s-2 has 12 mem, 11 CPU and 10 GPU.
  - Most new CPU-node families are serial Python at about 1 core, so their CPU label is close to constant, and the
    primary metric (joint regret) will be decided by memory.
  - G-15 found the learned approaches' out-of-family lead is entirely on memory families. The mix therefore tilts Q2
    toward `g9-trees` by composition. Pre-register per-axis regret (mem-only cost, CPU-only cost) as secondary.
- Pair-by-pair assessment:

| draft family | verdict | reason |
|---|---|---|
| lightgbm_train | **drop** | Same mechanism as xgboost_hist (histogram GBDT: bins x features x threads) and as sklearn HGB already in mem/cpu. Saves a package. |
| agent_tool_json | **merge** into agent_context as a knob | Python-object overhead of parsed JSON is `jsonl_records`/`python_grouping`; the agentic part is agent_context's history. |
| gc_cycles | **drop** | Same mechanism as memo_cache (growth with iterations unless bounded). With gc disabled the peak tracks elapsed time x throughput (M6). |
| regex_logs | **drop** | Catastrophic backtracking changes *time*, not cores. Busiest-15 s cores stay 1 per thread, so the CPU side is `python_threadpool` (GIL) plus `process_pool`. |
| serialize_roundtrip | **drop** | Peak = k x object bytes, a dtype-style multiplier on input size: weak, and favours rules-sized. |
| clip_contrastive | **drop** or keep as a GPU filler | The B x B logits matrix is `blocked_gemm`'s (block x N) similarity matrix. |
| dqn_gpu_buffer | **replace** | Buffer on device vs host is `mlp_tabular`'s `on_gpu`. Keep RL on GPU with R9 (below). |
| milp_solve | **pilot-gated** | HiGHS in scipy is single-threaded, and knapsack B&B memory is often a few hundred MiB. Both axes may be nearly constant. |
| malloc_arenas | **pilot-gated** | pymalloc serves objects of 512 B or less, so glibc arenas bite only on larger allocations from threads that release the GIL. The default arena cap is 8 x the node's online CPUs, not the 7-core slot, so the label depends on an invisible node property. The effect may be small or noisy. |
| blas_oversub | keep, with a cap | Cores = product capped at the 7-core slot, so the label is censored at the top. Keep products mostly at 7 or below, and flag rows at the cap as censored on the CPU axis. |
| xml_parse, excel_io | keep, labelled "old mechanism, new tokens" | Both are object-overhead multipliers with a streaming knob, like `jsonl_records`. Useful as the **lexical-novelty control**: new tokens, familiar mechanism. Say so; do not count them as new mechanisms. |
| seq_align, kmer_count, onehot_expand, record_linkage | keep | Each is driven by a quadratic, cardinality or skew effect, not linear bytes. Check that the driving data property (error rate, Zipf s, cardinality) is either visible in `describe_input` or deliberately hidden, and record which. A hidden property makes a family a pure with-history test. |
| rl_ppo | keep, note overlap | Phase alternation is `mixed_phases`. The memory side (rollout storage) is new. |
| agent_sandbox, rl_vector_env, eval_harness, fork_cow | keep, but they form a cluster | All four are "N interpreters x import cost / CoW", and all depend on the new label (B2). Spread them over folds. |
| grpo_lm, agent_memory_store | keep, but see M5 | They overlap k8s-2 unseen families (`llm_generate`, `knn_search`). |

- **Suggested swaps from r1-survey** (keeps 36 and the agentic/RL emphasis, and moves toward CPU-driven and distinct
  mechanisms):
  - **A6 agent_local_infer** (CPU torch: re-prefill vs KV reuse, quadratic in turns; intra-op threads). Agentic and
    CPU-driven.
  - **A8 synth_data_pipeline** (generate → filter → dedup → write; buffer vs stream). Agentic, and it writes output
    (E9).
  - **#32 hash_pipeline** (the GIL is released only for buffers above 2,047 bytes, so chunk size decides
    parallelism). A distinct CPU mechanism.
  - **#29 per_series_fit** with joblib/loky `n_jobs` (process backend: memory multiplies, CPU scales). A listed gap.
    Pin joblib.
  - **M3 monte_carlo** (paths x steps materialized vs streamed; BLAS threads). Memory and CPU.
  - **R8 es_population** (population x params, materialized vs seed-regenerated noise; process-pool fitness). RL,
    memory and CPU.
  - **R9 league_snapshots** on GPU (snapshot count x model size on device vs offload). RL on GPU, replacing
    dqn_gpu_buffer.
- Net: agentic 7, CPU RL 5, GPU RL 2, about 8–9 CPU-driven families instead of 4–5.

**M5. k8s-2 unseen stops being unseen for k8s-3 models.**
- `grpo_lm` (KV-cache generation) overlaps `gpu:llm_generate`. `agent_memory_store` (brute-force similarity, faiss)
  overlaps `gpu:knn_search`. `gnn_sampling`'s embedding gathers overlap `recsys_train`.
- The draft's secondary "full leaderboard on k8s-2 unseen" would credit k8s-3 models with near-seen transfer.
- **Fix.**
  - Before the fold draw, write an overlap table: each addendum family against the 7 k8s-2 unseen and the 7 H-2
    families, by mechanism and core tokens.
  - On k8s-2 unseen, report k8s-3 models only on the folds where the overlapping addendum families were held out.
    Alternatively, label that slice "near-seen".
  - Do not add a DuckDB or pyarrow-CSV training family (r1-inventory lists both as gaps), or the k8s-2 unseen
    comparison is gone.

**M6. A pilot gate and a reserve list, with the held-out (fold) draw after the pilot.**
- The draft draws held-out families "before any measurement", but the pilot will force generator changes: the 10 GiB
  cap, failures, flat labels.
- Changing a held-out family's generator after its pilot labels were seen is a researcher degree of freedom. Dropping
  a held-out family after the look is worse.
- **Fix.**
  - Pre-register **mechanical pilot gates**, applied to all candidate families:
    - ok rate >= 95%;
    - 2x-size peak <= 10 GiB (CPU) or <= 40 GiB (GPU);
    - memory label spanning >= 3 grid cells across tasks, or CPU >= 3 cells;
    - <= 30% of runs in the bottom cell;
    - within-family R²(log need ~ log bytes) < 0.8 (D-5's size-shortcut gate, applied per family);
    - test–retest (next item): >= 90% same cell.
  - Families that fail get one mechanical fix, or are replaced from a **pre-registered, ordered reserve list** (the
    next tier of r1-survey).
  - **Then** draw the folds with the committed seed, **then** freeze the generators (commit hash), **then** run the
    full measurement.
  - Pilot rows are never used for training or evaluation.

**M7. Time-dependent peaks make labels depend on throughput and the neighbouring slot.**
- These families' memory grows with work done inside `TIME_BUDGET_S`:
  - memo_cache ("peak grows with the time budget");
  - rl_replay_buffer (lazy page commit, so the peak tracks steps run);
  - des_simulation (a retained per-event log);
  - gc_cycles;
  - and any "results retained" knob.
- Work done in 30–60 s depends on node type and on the other pinned slot's memory bandwidth. The label is then partly
  a property of the machine, invisible to every approach and not reproducible.
- **Fix.**
  - Require the peak to be reached by a **code-visible bound** within the first pass: a capacity, steps or items
    literal. Growth must saturate before the budget, which a pilot assertion can check (t_peak_frac < 0.5 on all
    pilot runs).
  - Alternatively, bound the growth by an explicit iteration count, not by time.
- **Test–retest.** Measure 2 tasks x every family twice in the pilot, the D-5 label-noise gate. Families below 90%
  same-cell are redesigned or dropped before the draw.

**M8. Campaign (batch) effect.**
- All addendum rows come from one campaign (rt-bench3 image, pair harness with shm="auto", new sampler, its dates and
  nodes). k8s-2 cpu rows came from another.
- Any systematic offset, such as the sampler's observer overhead, the new image's interpreter baseline or the Pss
  label, is learnable from addendum train rows. It helps k8s-3 on addendum held-out families whatever the mechanisms.
- **Fix.** In the same campaign, re-measure a **bridge sample of k8s-2 families**: for example 25 tasks x 2 runs from
  each of the 11 cpu families, about 550 runs, on the new harness. This gives two things:
  - (a) the campaign offset (paired, same task: new label vs stored label);
  - (b) a cross-campaign test–retest.
- Bridge rows are analysis-only, never training. If the offset is larger than half a cell, Q1 must be read with it,
  and the pre-registration should say so in advance.

**M9. The fit-vs-freeze inventory for every arm must be explicit (Q4: hyperparameters).**
- Several components are re-derived from training or validation rows, so "k8s-3-trained" is ambiguous:
  - rules-sized a and k (fitted on validation first runs);
  - `joint-emp` tables (validation pods);
  - G-9's novelty scale (validation q-0.9 kNN distance);
  - G-9's q and kappa (k8s-2 LOFO folds);
  - LM temperatures and the no-GPU threshold (validation);
  - gate and pool knobs.
- **Recommendation.**
  - Primary: q 0.9 and kappa 0.3 **frozen**, for parity with H-2 and to keep researcher degrees of freedom down.
  - Everything that is "fit on train/val by fixed code" (a, k, tables, novelty scale, temperatures) is **re-derived
    per fold** from that fold's train/val only.
  - Secondary: re-run G-9's kappa selection on each fold's training families. That is the full recipe.
  - Secondary: decode the k8s-3 models with k8s-2's `joint-emp` tables, to separate the model from the tables.
  - Q2's `rules-sized` is the per-fold refit, and the stored k8s-2 `rules-sized` is reported beside it.

**M10. A label-validity probe for new families before the look (Q5).**
- The paper's labels-as-limits result (C-1b: 93.8% at the label, process pools at fault) was measured on ru_maxrss
  labels.
- The addendum introduces families whose cgroup charge can differ from ΣPss:
  - pipe and socket buffers (vector envs);
  - kernel memory;
  - unmapped page cache from partitioned_write;
  - tmpfs.
- **Fix.** A C-1b-style probe on a sample of addendum families: about 3 runs x 36 families at {label, −1 cell}, x2
  repeats, single-workload Jobs with the cgroup peak recorded.
  - Gate: survival at the label >= 95% (Wilson lower bound), per family group.
  - Families that fail have their label marked as not a safe limit, and the pre-registration says how they are scored
    (included, with a flag).

**M11. The agentic stub LLM decides the CPU axis.**
- A "deterministic in-process text generator" costs whatever its implementation costs. The CPU label of agentic
  families is then an artifact of the stub, not of agentic workloads. Real agent orchestration is mostly waiting on
  the network (`io_bound`-like).
- **Fix.**
  - The stub's cost is latency (`asyncio.sleep` or `time.sleep`, with a visible `latency_ms` literal), plus
    byte-for-byte realistic response *sizes*.
  - Its CPU cost is negligible and fixed.
  - The generated code calls a client-shaped API (`client.complete(messages)`), not `fake_llm(...)`. A token like
    `stub` should not identify the family.
- State in the paper that agentic families measure orchestration memory and CPU, not inference.

### Minors

- **m1. Split the addendum by program hash, not task hash (A-M5).** 81% of k8s-2 familiar test pods repeat a training
  program. The addendum need not inherit that. Report three in-distribution slices separately (Q6):
  - k8s-2 test;
  - addendum test (new training families, programs not seen in training);
  - addendum test restricted to programs whose code appears in training.
  Pooling them hides both a regression on old families and memorization on new ones.
- **m2. Tasks per family (Q6).**
  - 150 x 2 is enough for evaluation: the unit is the family, and the within-family SE is small next to the
    between-family spread.
  - For training it is thin: 105 train tasks against 315 for k8s-2 cpu families, with 5–7 knobs each.
  - With the fold design every family is both trained on and held out, so keep 150. If the budget grows, spend it on
    more families (power), not more tasks.
  - If the draft's single split is kept anyway, spend 200 tasks on training families and 100 on held-out families.
- **m3. Statistics.**
  - A family-cluster percentile bootstrap under-covers with few clusters (78–87% at 7 families, methodology review).
    Make the exact sign-flip test the decision test, and report a sign-flip-inverted or t interval as the CI.
  - Pre-specify the estimand: equal-weight family mean as primary, pod-weighted as secondary. H-2 mixed the two (point
    estimate pod-weighted, test on family means).
  - LM contrasts: per family, the mean over the 3 k8s-2 seeds against that family's fold model.
  - Add an **equivalence margin** (for example ±3 points, TOST), so "no useful benefit" can be concluded rather than
    only "not shown".
- **m4. Prompt length.**
  - Agentic and RL code (stub, loop, tools, history) can exceed the 2,048/3,072-token budget, and prompts are
    truncated from the left, so imports go first.
  - Add a generator test: every addendum prompt fits at the k8s-2 max_len with history. Otherwise the LM arms lose
    their key tokens on exactly the new families, which favours the trees in Q1.
- **m5. Sampler observer effect.**
  - `smaps_rollup` walks page tables under the mmap lock, about tens of ms on a 10 GiB process. At 50 ms per process
    this can slow the workload and perturb the CPU label.
  - Measure the overhead in the pilot: the same task with the sampler on and off.
  - Validate ΣPss against the cgroup peak on process-tree families in single-slot pods (within 10%).
  - A 50 ms sampler misses short subprocess spikes. Record and report the share of runs where tree-Pss < Σ(children's
    ru_maxrss of concurrently alive processes).
- **m6. Analysis tag.**
  - `unify_row(r, "cpu")` makes addendum memory families `source=cpu`, so the per-source analyses (G-15's mem / cpu /
    gpu split) misattribute them.
  - Add an analysis-only `bench="k8s3x"` column and a `driver_axis` tag, never a feature (extend the leakage tests to
    poison them).
- **m7. Size bands.** The H-2 bands (0.5–0.85x, 1.15–2.0x) always give a size ratio of at least 1.35 between a task's
  two runs. k8s-2 cpu runs are uniform over 0.5–2x. The with-history regime of the addendum is therefore easier for
  history scaling than k8s-2's. Report with-history and first-run results separately, as the paper does.
- **m8. The learning curve (0/6/12/24 families)** as drafted is one subset per dose. Make it 10 random family subsets
  per dose, at fixed total rows and at all rows (trees only), and pre-register a slope test (§3).
- **m9. Non-inferiority on k8s-2 test.** Per D-7, k8s-3 models must not be worse on k8s-2 test by more than the seed
  range. That is about 1 point for LMs. The trees are deterministic, so use a task-cluster CI. Pre-register it as a
  condition on the headline.

---

## 2. Answers to the brief's questions in one place

1. **Families.** Seven near-duplicates or weak families (lightgbm, agent_tool_json, gc_cycles, regex_logs,
   serialize_roundtrip, clip_contrastive, dqn_gpu_buffer) and two that need a pilot gate (milp_solve,
   malloc_arenas). The mix is memory-heavy. The swaps in M4 keep the agentic and RL emphasis the user asked for.
   xml and excel are honest "new tokens, old mechanism" controls, not new mechanisms.
2. **Name leak.** Use neutral, pooled names for environments, Jobs and functions on all addendum families (M3). This
   affects only the LMs. The kNN gate stays a fingerprint detector because of input and token features, and the
   pre-registration should expect that. Stratify the folds on lexical novelty, and analyse that stratum
   descriptively.
3. **Held-out design.** One 12-family split has the resolution (2/4096) but likely not the power, and its 2 GPU
   families cannot be analysed. Use 3 folds (all 36 held out once, the same GPU cost). The primary is CPU-node (29
   units), with a separate GPU stratum (7). Trees use LOFO-Δ over 62 families. Plain LOFO-69 is reported as the
   generalization figure, not as Q1.
4. **Q1 and Q2.** Q1 is the right *practical* question. It becomes a diversity question only with rows and compute
   matched (B1), a fixed feature set (B3), label sensitivity (B2), a campaign bridge (M8) and an out-of-addendum test
   (M2). Q2 replicates H-2 on new families; add `gbt-dist|joint-emp` vs `rules-sized` and `g9-trees` vs
   `gbt-dist|joint-emp` as secondaries, since H-2 found that the decode carries the gain.
5. **Label.** Mixing is acceptable only with both raw values stored, a `label_kind` column, k8s-2 `process_pool`
   training rows excluded, a pre-registered ru_maxrss sensitivity re-score, and a limit probe (B2, M10).
6. **150 x 2** is fine with folds. Report the new in-distribution test separately, split by program hash (m1, m2).
7. **The pre-registration** is §4.

---

## 3. The minimal run set that makes Q1 interpretable

| id | what | units | cost | answers |
|---|---|---|---|---|
| L1–L3 | **LM fold models**: Qwen3-1.7B, k8s-2 recipe, rows- and compute-matched cap, seed = fold, each trained on k8s-2 train (minus `process_pool`) plus 2 of 3 addendum folds | 36 new (29 CPU + 7 GPU) | 3 x ~15 GPU-h (same as the draft) | Q1-LM (diversity at fixed rows); also the k8s-3 "3 seeds" for the leaderboards |
| L0 | stored rsk-k8s-2 s1–s3, fresh inference on addendum and H-2 rows | — | T4 inference, a few h | the Q1 comparator |
| L4 (optional) | fold 1 with the draft's +N cap | 12 | ~20 GPU-h | rows given diversity (descriptive) |
| T1 | trees and G-9, with `features_v3`, per fold, rows-matched **and** all rows; k8s-2 trees refit with `features_v3` | 36 | CPU, minutes | Q1-trees, Q2 |
| T2 | **LOFO-Δ**: for every f among 62 (36 new + 26 old training families), trees on (k8s-3 train − f) vs (k8s-2 train − f) | 62 | CPU, about 1–2 h on spot, split per family (G-15 lesson) | does diversity help, in both directions |
| T3 | **dose-response**: k ∈ {0, 6, 12, 24} addendum families x 10 random subsets, rows-fixed and all-rows; scored on the held fold | 36 x 40 fits | CPU | rows vs families; slope test |
| S1 | Q1b: score L0–L3 and T1 on H-2's 7 private families (sealed, `score_private`) | 7 | T4 inference plus CPU | out-of-addendum transfer |
| B | campaign bridge: about 550 runs of k8s-2 cpu tasks on the new harness | 11 families | about 1.5 h CPU | batch offset, test–retest |
| P | C-1b-style limit probe on the addendum | 36 | about 400 Job pods | label validity |

GPU: 3 trainings plus inference, the same as the draft (plus the optional L4). Everything else is CPU.

T3's analysis:
- Within each held family, regress the paired regret difference (subset model − k8s-2 model) on log2(k + 1). The
  slope is aggregated across held families with the sign-flip test.
- Same-category effect: is a sibling from the held family's category in the subset (0/1)? This separates near
  transfer from breadth.

---

## 4. What the pre-registration must contain

Commit it before any addendum generator is measured, and freeze the pilot gates before the pilot.

1. **Questions and estimands.**
   - Q1 per approach, Q1b (H-2 families) and Q2, each with its direction.
   - The estimand: equal-weight family mean of the paired per-pod regret difference. Job pods, six-attempt scorer,
     x2 escalation, k8s-2 calibration.
   - Primary population: addendum CPU-node families. GPU is a separate stratum.
2. **Data definition.**
   - The family list with category, driver axis, lexical-novelty and process-tree tags.
   - The reserve list and its order.
   - Pilot gate thresholds (M6).
   - The fold-draw procedure and seed (draw after the pilot gate, before the full measurement).
   - Generator freeze: the commit hash is recorded before the full measurement.
   - Tasks, runs and size bands.
   - The usable filter and how failures are handled. A family with fewer than 80% usable runs stays in, with all its
     failures reported.
3. **Labels.** The primary label (max(ru_maxrss, ΣPss) on addendum rows), `label_kind`, the alternative-label
   sensitivity, the `process_pool` training exclusion, and the limit-probe gate (M10).
4. **Features and prompts.** The `features_v3` definition (hash); the `describe_input` for every new format; the
   name pools; prompt-length checks.
5. **Recipes.** For each arm, what is frozen and what is re-derived per fold (M9). The LM recipe: cap, steps, seeds,
   max_len. RL training is out of the primary.
6. **Tests and decision rules**, in fixed sequence: Q2 → Q1 `g9-trees` → Q1 `gbt-dist|joint-emp` → Q1
   `jev-pointer|joint-emp`, each at alpha 0.05, stopping at the first failure. Q1b has its own sequence.
   1. **k8s-3 helps** iff the exact two-sided sign-flip p < 0.05 across the 29 CPU-node families **and** the
      sign-flip-inverted 95% interval lies below 0 **and** k8s-2-test non-inferiority holds (m9).
   2. **No useful difference** iff the 90% interval lies within ±delta. Fix delta in advance from the power analysis,
      proposed as 3 points.
   3. **k8s-3 hurts** iff the interval lies above 0.
   4. Otherwise **inconclusive**, and the paper says "not shown".
   5. The headline "diversity helps on new code" requires rule 1 on Q1 **and** on Q1b.
   6. If the label-sensitivity re-score (ru_maxrss), the rows-matched-vs-+N contrast or the `rt-k8sval-3` scorer flips
      the sign of a primary estimate, the paper says so in the same sentence. This is H-2's rule 4, extended.
   7. Secondary results are never promoted to headlines (H-2 rule 5).
7. **Power.** The per-family SD assumed (from G-15 fold models and O-11 subset refits) and the minimum detectable
   effect at 29 and at 7 units.
8. **Blinding and looks.**
   - Before the look, only counts and failure reasons of held-out rows are read: per fold, per family.
   - The scorer is dry-run on k8s-2 test rows and must reproduce the stored picks, as in H-2.
   - One look after every arm is scored; the time and run URL are logged.
   - Fold models are trained and scored by code committed before the look.
   - Deviations are logged with reasons, before results are read.
9. **Reported regardless of outcome.**
   - Per-family tables.
   - Per-axis regret.
   - First runs vs with history.
   - Flyte and Job pods.
   - Dollar regret and first-attempt failure.
   - The kNN AUROC on addendum families.
   - The bridge offset.
   - T2 and T3 curves.

**What would convince a skeptical referee.**
- An improvement on H-2's sealed families (out-of-addendum), not only on addendum siblings.
- The effect holding at matched rows and compute, and growing with the number of families at fixed rows (T3).
- The sign holding under the ru_maxrss label, the recalibrated scorer and the campaign bridge.
- No regression on k8s-2 test.
- Neutral names and shared function names, so the gain cannot come from reading a family name.
- Labels that survive as limits (probe P).
- Every failure reported.
- One look, with a commit trail: pre-registration → generators → pilot gate → fold draw → freeze → measurement →
  scorer dry run → look.
- If possible, one stratum of held-out-only generators written by an isolated agent from a mechanism spec, without
  sight of the training generators. That answers "same author".
