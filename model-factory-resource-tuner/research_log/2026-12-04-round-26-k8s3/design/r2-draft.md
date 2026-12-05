# k8s-3 round 2: draft design (to be critiqued)

Inputs: r1-inventory.md (existing 40 families, harness constraints, quality checks) and r1-survey.md (64 candidate
mechanisms incl. agentic, RL, modern). User direction: preserve the k8s-2 dataset; add an addendum of workload families
not currently represented; include agentic workflows, RL workloads, and others; same quality checks; then retrain and
rerun the experimental setup end to end.

## A. Dataset shape

- **k8s-3 = k8s-2 corpus rows, byte-identical, same splits + an addendum** (`resource_tuner/bench_k8s3/`, artifacts
  `rt3-*`, its own images and cache versions so no existing corpus cache key moves).
- H-2's seven private families stay sealed and are NOT part of k8s-3.
- Addendum: **36 new families** (29 CPU-node, 7 single-GPU). **150 tasks per family x 2 runs** (two disjoint size bands,
  as H-2: 0.5-0.85x and 1.15-2.0x; run 2 has run 1 as history). About 8,700 CPU runs + 2,100 GPU runs.
- **Splits.** About two thirds of the new families are training families: their tasks split 70/10/20
  train/val/test by task hash, as k8s-2. About one third (**12 families: 10 CPU, 2 GPU**) are **new held-out
  families** (`ood`). Held-out set drawn by a fixed seed, stratified by category (agentic / RL / data-ML / GPU),
  **committed before any measurement**.
- Rows in the k8s-2 format: `unify_row` + `with_k8s` (Flyte row + Job twin with the four stagings), k8s-2 history
  protocol. Run/task ids carry a new salt (`x3`) so nothing collides.

## B. Measurement

- CPU families: RightSizeCPU big-1 pinned-pair harness as H-2 (15 CPU / 24Gi pod, 2 slots x 7 cores, shm="auto"),
  **copied into the new module** (no edit to bench_cpu/measure.py, which is in every corpus cache key).
- **Memory label fix for process trees (A-M7).** ru_maxrss records the largest single process. Several new mechanisms
  ARE process trees (subprocess sandboxes, subprocess vector envs, fork copy-on-write, eval harness subprocess
  scoring). Add a sampler of the workload's process tree: sum over the tree of `Pss` from `/proc/<pid>/smaps_rollup`
  (proportional, so CoW-shared pages count once) every 50 ms. **Label peak = max(ru_maxrss, tree-Pss peak).** For a
  single process ru_maxrss dominates, so the label is k8s-2-compatible; for a tree it is the real footprint. Record
  both raw values on every row.
- Design every CPU family to peak at <= 10 GiB at the 2x size (pair pod is shared, no guard).
- GPU families: the bench_gpu harness (NVML peak, `torch_max_allocated_mib`, CUDA OOM = censored), copied into the new
  module; T4 first, climb to single L40S only; no multi-GPU shapes (never schedule). Host memory well under 13 GiB.
  Design peaks to span ~1-40 GiB device memory.
- **New input writers** in the new module (no edit to bench/measure.py): skewed (Zipf) keys, nulls, sorted/clustered
  numerics, nested JSON, xml, xlsx, gzip CSV/JSONL, Parquet with codec + dictionary knobs. Each new format gets a
  `describe_input` that shows only what a scheduler could read (Parquet footer incl. uncompressed size, CSV header,
  first JSONL record, xml root/first element, xlsx sheet dims). Makes on-disk size stop equalling in-memory size (A-M4).
- Images: new `rt-bench3` CPU image = rt-bench pins + xgboost, lightgbm, openpyxl, lxml, faiss-cpu (verify py3.13
  wheels; drop any without one). New `rt-gpubench3` = rt-gpubench pins + xgboost (CUDA wheel). Pinned versions.

## C. Families (driver = the mechanism that sets the peak)

Agentic (CPU; stub LLM = deterministic in-process text generator seeded by the prompt hash, no network):
1. `agent_context` - history_growth: multi-turn loop, full history re-serialized to JSON each turn, per-turn full-state
   checkpoints (full copies vs deltas vs none), summarization/truncation window knob, turns, tool output size.
2. `agent_fanout` - task_fanout: asyncio sub-agents; tasks created eagerly vs gated by the semaphore; per-agent state
   size; results retained vs streamed to an aggregate; concurrency.
3. `agent_sandbox` - interpreter_count: tool calls execute generated code in subprocesses (`python -c` with numpy /
   pandas imports), concurrency via a thread pool; fresh process per call vs a persistent worker pool.
4. `agent_memory_store` - index_structure: agent memory/RAG store: numpy brute force fp32/fp16 vs faiss Flat / IVF /
   HNSW; dim, vectors, query batch; add batching.
5. `agent_tool_json` - object_overhead: large JSON tool outputs parsed and kept as raw + parsed + truncated copies in
   history vs parse-and-drop; nesting fan-out.
6. `eval_harness` - retention: items x samples, exec-based scoring in a process pool, full transcript retention vs
   scores only, batch auto-halving on simulated failure.

RL (CPU):
7. `rl_replay_buffer` - lazy_commit: DQN-style numpy buffer; capacity x obs shape x dtype (uint8 frames vs f32);
   next_obs duplicated vs indexed; frame-stack dedup; np.zeros lazy page commit so peak tracks steps run; PER sum-tree.
8. `rl_vector_env` - per_process: subprocess vector envs (multiprocessing Pipe workers stepping numpy physics); n_envs;
   shared-memory obs buffer vs pickled obs; start method.
9. `rl_ppo` - phase_alternation (CPU): rollout phase (single-thread env stepping) vs learner phase (torch intra-op
   threads); rollout length x n_envs storage; epochs, minibatches.
10. `mcts_selfplay` - tree_growth: MCTS on a synthetic board game; simulations per move; tree reuse; node repr
   (objects vs flat arrays).

Data / ML / systems (CPU):
11. `xgboost_hist` - quantile_sketch: DMatrix vs QuantileDMatrix, max_bin, depth, nthread.
12. `lightgbm_train` - histogram_pool: binning, num_leaves, histogram_pool_size, col-wise vs row-wise, num_threads.
13. `malloc_arenas` - arena_retention: threads building and freeing many small objects; `mallopt(M_ARENA_MAX)` via
   ctypes as a knob; `malloc_trim` knob.
14. `fork_cow` - cow_touch: build a large Python object structure, then a fork process pool that iterates it
   (refcount writes) vs spawn vs forkserver vs `gc.freeze()` before fork.
15. `blas_oversub` - nested_threads (CPU): process or thread pool x BLAS threads (threadpoolctl or env preamble) on
   matmul / sklearn; cores used = product capped by the slot.
16. `onehot_expand` - densification: get_dummies dense vs sparse, OneHotEncoder sparse_output, pivot/unstack to wide;
   cardinality.
17. `record_linkage` - pair_explosion: blocking on keys with Zipf skew; block key choice; max block cap; string
   similarity (difflib / numpy) on candidate pairs.
18. `minhash_dedup` - signature_index: numpy MinHash; num_perm, bands x rows, shingle size; band buckets dict growth.
19. `memo_cache` - unbounded_growth: lru_cache(None) vs maxsize, memo dicts, results list vs running aggregate; peak
   grows with the time budget.
20. `xml_parse` - tree_materialization: ElementTree / lxml full parse vs iterparse + clear; xpath.
21. `excel_io` - cell_objects: openpyxl normal vs read_only/write_only; pandas read_excel; sheets x cells.
22. `partitioned_write` - writer_buffers: writes output: pyarrow.dataset write_dataset / pandas partition_cols;
   partition cardinality x open writers; max_open_files, row group size, codec.
23. `serialize_roundtrip` - serialize_copies: pickle protocol 4 vs 5 (out-of-band buffers), joblib compress,
   mmap_mode load.
24. `milp_solve` - branch_and_bound: scipy.optimize.milp knapsack / assignment / set cover with hardness knobs;
   time_limit; node tree.
25. `des_simulation` - queue_growth: heapq discrete-event queueing sim; utilization (arrival/service) drives queue
   length nonlinearly; per-event log retained vs aggregated.
26. `seq_align` - dp_matrix: DP alignment score-only O(m) vs full traceback O(nm) vs banded; numpy.
27. `regex_logs` - regex_backtrack (CPU): log parsing; patterns with nested quantifiers vs anchored; precompiled; thread
   pool (GIL-bound) vs process pool.
28. `kmer_count` - distinct_cardinality: k-mer counting on synthetic reads; k and error rate set distinct count; dict /
   Counter vs numpy unique on packed ints.
29. `gc_cycles` - cyclic_garbage: graphs of objects with reference cycles; gc.disable / thresholds / periodic collect;
   __del__.

GPU (single device; torch only unless noted; random-init models, no downloads):
30. `grpo_lm` - rollout_kv: GRPO-style step: G generations per prompt with a KV cache, reference model copy (on/off),
   vocab size, completion-window logits vs full; bf16/fp16 by capability.
31. `alloc_fragment` - allocator_fragmentation: variable-length batches; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`
   preamble knob; length bucketing; empty_cache.
32. `dqn_gpu_buffer` - buffer_placement: off-policy learner with the replay buffer on GPU vs host (pinned) memory.
33. `diffusion_infer` - attention_resolution: small random-init UNet with self-attention; resolution, batch, attention
   slicing, fp16.
34. `gnn_sampling` - fanout_explosion: GraphSAGE-style neighbor sampling on a power-law graph in pure torch; fanout per
   layer, layers, seed batch.
35. `xgboost_cuda` - ellpack: xgboost device=cuda; QuantileDMatrix vs DMatrix; max_bin, depth.
36. `clip_contrastive` - pairwise_logits: B x B logits; batch size, embed dim, gradient accumulation vs large batch.

## D. Quality checks (all the k8s-2 / H-2 ones; see r1-inventory section 4)

Generator compile/parity, import whitelist against the new image, CUDA/K8S token rules, declared pools <= 6, time-budget
loop, real-run smoke tests at the smallest input, leakage poisoning test (hidden knobs / family / measurements do not
change features or prompts), split hygiene, `usable` filters, failure accounting, name-collision tests (vs all 40
existing names), row-format test, pilot measurement (2 tasks per family) before the full run, vocabulary probe
(e_vocab) on the addendum. New: a test that the tree-Pss label equals ru_maxrss within noise for single-process
families on the pilot, and exceeds it for the process-tree families.

## E. Training and experiments (end to end)

- `rsk-k8s-3`, `-s2`, `-s3`: the k8s-2 release recipe on the k8s-3 corpus, 3 seeds, every arm but zero-shot
  (static, rules, rules-sized, gbt-dist, gbt-dist-flyte/k8s, jev-pointer, jev-pointer-flyte/k8s, rl-pointer, pool,
  gate). LM training budget: k8s-2's per-source cap (5,000) **plus the addendum's training rows** for the cpu and gpu
  sources, so the k8s-2 share is unchanged and the new families are added on top.
- Round-25 analyses on k8s-3: expected-cost read-outs (joint-emp), G-9 residual trees (frozen hyperparameters q 0.9,
  kappa 0.3), LOFO, recalibrated simulator (rt-k8sval-3), dollar regret, first-attempt failure.
- **Pre-registered primary questions** (committed before measuring):
  - Q1: on the 12 new held-out families, do models trained on k8s-3 beat the same approaches trained on k8s-2?
    (paired by pod, family-clustered CI, sign-flip test) for gbt-dist|joint-emp, g9-trees, jev-pointer|joint-emp.
  - Q2: on the 12 new held-out families, g9-trees (k8s-3) - rules-sized.
- Secondary: full leaderboard on k8s-2 test, k8s-2 unseen, new test, new unseen; learning curve for the trees over
  0 / 6 / 12 / 24 new training families; recalibrated scorer.
- The k8s-2-trained models are scored on new rows with H-2's scorer machinery (`score_private`, not sealed here).

## F. Budget

CPU measurement ~8,700 runs at H-2's ~7 runs/min = ~21 h; GPU ~2,100 runs on T4 on demand ~8-12 h; training 3 seeds x
~15 h on T4/L4 in parallel; offline analyses ~ a few hours.
