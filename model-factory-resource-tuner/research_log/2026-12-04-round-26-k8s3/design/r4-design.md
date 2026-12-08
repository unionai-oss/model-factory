# k8s-3 round 4: revised design (supersedes r2-draft.md; answers r3-feasibility.md and r3-design.md)

## 1. Dataset

- **k8s-3 = the k8s-2 corpus, byte-identical, same splits + the k8s-3 addendum.** All addendum code lives in a new
  module `resource_tuner/bench_k8s3/` with its own images, writers, harness copies, cache versions and artifact names
  (`rt3-*`). No module in any existing corpus cache key is edited. H-2's seven private families stay sealed and are
  not in k8s-3.
- **33 new families** (27 CPU-node, 6 single-GPU), plus an ordered **reserve list** used only if a family fails the
  pilot gates. 150 tasks per family x 2 runs (two disjoint size bands, as H-2), ~8,100 CPU + ~1,800 GPU runs.
- **Neutral names.** Addendum tasks render their TaskEnvironment / Job name and function name from a shared neutral
  pool (e.g. `batch-job-<hash>`, `run_task`, `process`, `main_step`...), never the family name (r3-design §names).
- **Three folds.** The 33 families are drawn (fixed seed, committed before measuring) into 3 folds, stratified by
  category (agentic / RL / data-systems / GPU), by process-tree vs single process, and by "familiar tokens" vs "new
  library". Fold k's training uses k8s-2's training rows + the addendum's training-split rows of the other two folds;
  fold k's families are held out (all their tasks evaluated). Every new family is held out exactly once.
- Within a family, tasks split 70/10/20 train/val/test **by program hash** (normalized code hash), so a test task never
  repeats a training program. New-family test rows are reported separately from k8s-2 test.
- Row format: k8s-2 (`unify_row` + `with_k8s`, four stagings, k8s-2 history protocol: CPU-source rows carry CPU
  history only, as in k8s-2 and H-2; logged as a known limitation). Extra columns: `fold`, `category`, `label_kind`,
  `peak_rss_mib_raw` (ru_maxrss), `tree_peak_mib`, `program_hash`, `uncompressed_bytes_json`.

## 2. Measurement (copies in bench_k8s3, never edits)

- CPU: the big-1/H-2 pinned-pair harness (15 CPU / 24Gi, 2 slots x 7 cores, shm="auto"), with:
  - each workload in its own session (`start_new_session=True`), `killpg` of the whole group after every run and on
    timeout; leftover-process check before the next run;
  - a per-slot memory guard (10 GiB tree total) -> the run is censored (`guard`), the co-tenant survives;
  - the tree sampler: total RSS over the tree every 20 ms (cheap); walk `smaps_rollup` only when it exceeds the best
    peak so far; tree memory = sum of `Pss_Anon + Pss_Shmem` + the largest file-backed RSS in the tree.
  - **Label: `need` from max(ru_maxrss, tree memory)** (`label_kind = "tree"` when the tree term wins, else
    `"ru_maxrss"`). Pre-registered sensitivity: every analysis re-scored with ru_maxrss-only labels.
- GPU: the bench_gpu harness copy (NVML peak, `torch_max_allocated_mib`, CUDA OOM = censored); T4 on demand first,
  climb to single L40S only; host memory < 10 GiB; attention backend pinned where relevant.
- Writers/describe/features for new formats live in the new module: Parquet codec/dictionary/row-group, Zipf skew and
  nulls as extra keys on existing kinds, nested JSON, xml, xlsx, gz CSV/JSONL. `describe_input` shows what a scheduler
  can read (Parquet footer incl. uncompressed size, CSV header, first record, xml root, xlsx dims).
- Images: `rt-bench3` = rt-bench pins + xgboost-cpu==3.4.1, lightgbm==4.7.0 (+libgomp1), openpyxl==3.1.5, lxml==6.2.1,
  faiss-cpu==1.16.0. `rt-gpubench3` = rt-gpubench pins + xgboost==3.4.1, scipy==1.18.1.
- Validation runs: **pilot** (3 tasks/family, both runs) with gates; **test-retest** (300 runs measured twice); a
  **campaign offset** re-measure of ~550 stratified k8s-2 CPU runs on the new harness; ~40 single-slot runs against
  cgroup `memory.stat` to validate the tree label.

## 3. Families (driver)

Agentic (CPU; stub LLM = deterministic generator whose cost is latency (sleep), not CPU):
1. `agent_context` history_growth: multi-turn loop, history re-serialized each turn, checkpoints full/delta/none,
   truncation window, tool-output size (absorbs the JSON tool-output mechanism).
2. `agent_fanout` task_fanout: asyncio sub-agents, eager task creation vs semaphore-gated creation, per-agent state,
   results retained vs streamed.
3. `agent_sandbox` interpreter_count: tool code run in subprocesses (python -c with numpy/pandas imports), thread-pool
   concurrency, fresh process per call vs persistent workers.
4. `agent_memory_store` index_structure: numpy brute force fp32/fp16 vs faiss Flat/IVF/HNSW; dim, vectors, query batch.
5. `eval_harness` retention: items x samples, exec-based scoring in a process pool, transcript retention vs scores only.
6. `agent_local_infer` prefill_reuse (CPU): a small random-init torch transformer as the agent's local model;
   re-prefill full history each turn vs KV-cache reuse; torch threads.
7. `synth_data_pipeline` stage_buffering: generate -> filter -> dedup -> write; whole-stage buffering vs streaming
   generators; output written.

RL (CPU):
8. `rl_replay_buffer` lazy_commit: numpy buffer, capacity x obs x dtype, next_obs dup vs indexed, frame-stack dedup,
   PER sum-tree; growth capped by a step limit written in the code.
9. `rl_ppo` phase_alternation: rollout (numpy envs, in-process or subprocess vector envs) vs learner (torch intra-op
   threads); rollout length x n_envs; epochs.
10. `mcts_selfplay` tree_growth: MCTS on a synthetic board game; simulations, tree reuse, node repr; capped moves.
11. `evolution_strategies` population: population x params; fitness in a process pool; antithetic sampling.

Data / ML / systems (CPU):
12. `xgboost_hist` quantile_sketch; 13. `malloc_arenas` arena_retention (pilot-gated); 14. `fork_cow` cow_touch;
15. `blas_oversub` nested_threads; 16. `onehot_expand` densification; 17. `record_linkage` pair_explosion (Zipf
blocks, capped); 18. `minhash_dedup` signature_index; 19. `xml_parse` tree_materialization; 20. `excel_io`
cell_objects; 21. `partitioned_write` writer_buffers (writes output); 22. `seq_align` dp_matrix; 23. `kmer_count`
distinct_cardinality; 24. `hash_pipeline` gil_release (CPU: hashlib buffer size vs threads); 25. `perseries_fit`
many_models (joblib/loky process tree, CPU); 26. `montecarlo_risk` path_materialization; 27. `kdtree_pairs`
radius_pairs (scipy cKDTree query_pairs / workers).

GPU (single device, random-init, torch unless noted):
28. `grpo_lm` rollout_kv; 29. `alloc_fragment` allocator_fragmentation; 30. `diffusion_infer` attention_resolution;
31. `gnn_sampling` fanout_explosion; 32. `xgboost_cuda` ellpack; 33. `league_snapshots` snapshot_pool (self-play
policy snapshots resident on device).

Reserve (in order): `lightgbm_train`, `des_simulation`, `rl_vector_env`, `dqn_gpu_buffer`, `clip_contrastive`,
`memo_cache`.

**Pilot gates (per family):** all pilot runs ok; peak <= 10 GiB host (CPU) or <= 40 GiB device (GPU); the peak (or
busiest-window cores) varies across the pilot tasks by >= 1.5x; no run overruns its budget by > 50%; process-tree
families show tree memory > ru_maxrss. A family that fails is replaced by the next reserve.

## 4. Quality checks

Everything in r1-inventory §4, applied to the addendum: compile/parity, import whitelist against rt-bench3 /
rt-gpubench3, CUDA/K8S token rules, declared pools <= 6, TIME_BUDGET_S loop, smoke tests at the smallest input,
leakage poisoning (hidden knobs / family / fold / measurements never change features or prompts; and the neutral names
never contain the family name), split hygiene (by program hash), usable filters, failure accounting, name collisions vs
all 40 existing names, row format, pilot, test-retest (>= 90% of repeats in the same memory cell), vocabulary probe.

## 5. Training and experiments

- Tree features **v3** (new formats, column kinds, uncompressed size, extended token list), committed before
  measurement. The k8s-2 comparison trees are refit with v3 on k8s-2 rows.
- **LM row budget held at k8s-2's** (5,000 per source x platform); the cpu and gpu sources are drawn from k8s-2 rows
  plus the fold's addendum training rows, so k8s-3 models differ from k8s-2 models by family composition, not by
  rows or steps. k8s-2 `process_pool` training rows (ru_maxrss under-labelled) are excluded from k8s-3 training and
  the exclusion is reported.
- Per fold: the k8s release recipe, seed 1, arms static / rules / rules-sized / gbt-dist / jev-pointer, the RL node,
  pool and gate; then the round-25 analyses (joint-emp expected-cost read-outs, G-9 residual trees with frozen
  q 0.9 / kappa 0.3, recalibrated simulator rt-k8sval-3, dollar regret, first-attempt failures). Trees also fit
  rows-matched (subsampled to k8s-2's training row count).
- The k8s-2 seed-1 models (stored) and v3-refit k8s-2 trees are scored on every new family with the H-2 scorer
  machinery.
- **Pre-registered (committed before the full measurement):** primary population = the 27 CPU-node new families
  (each held out once); GPU = separate stratum (6). Ordered tests (fixed-sequence):
  1. Q-A: g9-trees (k8s-3 fold model) - rules-sized.
  2. Q-B: gbt-dist|joint-emp, k8s-3 fold model - k8s-2 model (does family diversity help the trees?).
  3. Q-C: jev-pointer|joint-emp, k8s-3 fold model - k8s-2 model (does it help the LM?).
  Each: paired per-pod differences averaged per family, family-clustered 95% bootstrap, exact sign-flip across 27
  families; a test is reported as confirmed only if every earlier test in the sequence was.
- Secondary: GPU stratum; leaderboards on k8s-2 test, k8s-2 unseen (noting overlaps), new test, new held-out;
  recalibrated scorer; ru_maxrss-label sensitivity; family-count learning curve for the trees (random subsets of 0, 6,
  12, 22 addendum training families); **one look at H-2's sealed families** with the k8s-3 models (aggregates only).
