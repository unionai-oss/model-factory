# k8s-3 round 3: adversarial review of r2-draft.md for feasibility and measurement

Reviewer focus: whether the families can be measured, and whether the measurements are correct. Evidence comes
from the repo (branch `resource-tuner-round-26-k8s-3`, read-only), wheel downloads and a local smoke venv, and a
local Docker probe (Linux 6.12, cgroup v2, uid 1000, unprivileged). Probe scripts and wheels are in `scratchpad/k8s3/wheels`,
`venvtest/` and `probe/`. No repo file was edited and nothing ran on the cluster.

Severity: **B** = blocker (stop before measuring), **M** = major (fix before the pilot), **m** = minor.

---

## 0. Summary of issues, ranked

| # | sev | issue | fix |
|---|---|---|---|
| B1 | B | The pair harness has **no memory guard** and **kills only the direct child on timeout** (`bench_cpu/measure.py:181-184`, `proc.kill()`). For the process-tree families (agent_sandbox, eval_harness, rl_vector_env, fork_cow, blas_oversub, partly agent_fanout), an orphaned pool or sandbox keeps running on the slot's pinned cores. It holds memory into the next run, and the TreeCpu of the next run cannot see it. Data-dependent explosions (record_linkage under Zipf skew, kmer_count, onehot_expand, xml_parse full parse, fork_cow) can OOM the 24Gi pod, and the shuffled shard (`bench/common.py:106-111`) then loses a random co-tenant run of a different family. | In the copied harness: `Popen(..., start_new_session=True)`. `os.killpg` on timeout and after every run (a sandbox can leak even on success). Assert that the session is empty before the next run. Add a per-slot tree guard (kill at about 10.5 GiB of the sampler's tree memory) that marks the run `censored`, so it is not counted as a "shard lost". The sampler in B2 gives the guard for free. |
| B2 | B | **The tree-Pss sampler as specified (every process, every 50 ms) is too costly and couples the slots.** Docker probe: one `smaps_rollup` pass over a 5-process fork tree with 8.1 GiB summed RSS took **28 ms**. At 10-20 processes and about 10 GiB it takes about 50-70 ms, so a 50 ms sampler spends about a full core. That core is one of the slot's 7, because the sampler thread inherits `_slot`'s affinity (`bench_cpu/stations.py:85-89`). It also takes `mmap_lock` on the workload. Raw `Pss` splits shared library pages with the **other slot's** processes, so the label moves with whatever the neighbour imports. | Use the definition in §2.4: prune with `statm` (67 µs), and walk `smaps_rollup` only when ΣRSS exceeds the best tree peak so far (Pss ≤ RSS, so no peak is missed). Use `Pss_Anon + Pss_Shmem` plus the **max** `RssFile` in the tree, not raw `Pss`. In the pilot, measure the sampler's overhead with it on and off. |
| B3 | B | **New input formats cannot flow through the H-2 template unchanged.** `prepare_inputs` runs `_PREP`, which hard-imports `resource_tuner.bench.measure.write_input` (`bench/measure.py:173-181`). That writer raises on any new fmt. `bench_cpu.dataset.attach_measurement` calls `bench.workloads.describe_inputs` (`bench_cpu/dataset.py:71`), which falls through to the **jsonl** branch for any unknown fmt (`bench/workloads.py:733-743`): an xml or xlsx input would be described as "jsonl, first record keys". `bench.features.input_features` does `kinds[c["kind"]] += 1` (`bench/features.py:58-60`), which raises **KeyError** for a new column kind such as `zipf_i64` or `nullable_f64`. All three modules are in cache keys (`bench/versioning.py:39,47,49,80-82`). | Own `_PREP` and `write_input` in the new module. Own `attach_measurement` (or overwrite `inputs_desc` **before** `attach_history`, which copies it into history, `bench_cpu/dataset.py:96-104`). Never add a column `kind`: express skew, nulls and sorting as extra keys on an existing kind (`{"kind": "i64", "dist": "zipf", "a": 1.2, "null_frac": 0.1}`). Keep `fmt` to a closed set, then test that `row_features` and `user_prompt` run on every new fmt and kind. |
| M1 | M | **CPU-source history carries no memory at all**, so the draft's "run 2 has run 1 as history" gives no memory history. `bench_cpu.dataset.attach_history` writes only `input_bytes`, `inputs_desc`, `peak_cores`, `mean_cores` and `wall_s` (`bench_cpu/dataset.py:98-104`). `bench_all.dataset._history` copies memory only `if "peak_rss_mib" in h` (`bench_all/dataset.py:48-49`). Checked by building H-2 rows locally: the history entries have no `peak_mem_mib`. This is already true of every k8s-2 RightSizeCPU row and of H-2, and the round-25 review does not list it (A-m4 lists only the converse for RightSizeMem). For 29 families whose whole point is memory, the memory axis is history-free, and the tree-Pss label never reaches a prompt. | Decide and pre-register it before measuring. (a) Keep k8s-2 semantics (no memory history for new CPU rows) and say so in the paper. Or (b) add `peak_rss_mib` to the new module's history entries (new rows only, so k8s-2 rows are unchanged), and report that the "cpu" source then has two history schemas. (b) is what a deployed scheduler would see. Either way, also log the k8s-2 gap as a methodology finding. |
| M2 | M | **The training-budget arithmetic does not close.** (1) The draft's "5,000 per source" is per source **and platform** (`bench_all/dataset.py:125-138`; `K8S_ARM_KNOBS`, `bench_all/factory.py:153`), chosen to fill the trainer's **12 h `max_runtime`** (`bench_all/stations.py:254`) at 0.9 s per sample (`factory.py:144-147`). The addendum's train rows are about 4,000 cpu and about 1,000 gpu per platform, so about 10,000 more samples, which is about +2.5 h of training. About 11,500 more val/test/ood rows to score adds about +0.8 h. That takes 7.5 h + 2.5 h + 0.8 h + the existing scoring to about or beyond 12 h, and the trainer is killed. (2) "k8s-2's share unchanged" cannot hold as written. If the new rows are `source="cpu"`, `balanced()` shuffles **all** cpu rows (`Random(seed).shuffle(mine)`) before cutting, so the k8s-2 sample changes even if the cap is raised. If they get a new source label, `balanced()` loops over the hard-coded `SOURCES = ("mem","cpu","gpu")` (`bench_all/dataset.py:34,132`) and **silently drops them**. (3) Editing `balanced`, `SOURCES` or `TRAIN_PER_SOURCE` changes `_ALL_CORPUS`, `_ALL_TRAIN` and `_ALL_TRAIN_DEFS` (`versioning.py:80-97`), so re-materializing k8s-2 later would retrain it. | Sample in the new module: k8s-2 rows by the unchanged `balanced(k8s2_rows, 5000)`, plus all new train rows, passed as an already-sampled corpus with `per_source=0`. Either raise `max_runtime` to about 16 h for k8s-3 (a stations override, not an edit) after an L4 timing run, or hold the total at 5,000 and accept a smaller k8s-2 share. Pre-register which. |
| M3 | M | **The family-name token in code and manifest names the mechanism.** `render_task` writes `TaskEnvironment(name="<family>")` (`bench/workloads.py:697`), and `k8s.job_name` copies it into `generateName`, labels, image and S3 URIs (`bench_all/k8s.py:201-203,288-295`). k8s-2 names were library-ish (`pandas-groupby`). The draft's names say the answer: `fork-cow`, `malloc-arenas`, `blas-oversub`, `onehot-expand`, `memo-cache`, `gc-cycles`, `alloc-fragment`. The LM arms read this, and no leakage test poisons it. | Render the env name from a neutral pool (for example from `func_name`, or `batch-job-<hash>`) in the new module's own `render_task`. Keep the `env = flyte.TaskEnvironment(name="...")` prefix that `module_code` and `job_name` parse. Add a test that no family name or driver string appears in `task_code` or `manifest`. |
| M4 | M | **Families whose peak does not depend on input.** Every k8s-2 family's work scales with input bytes, which is why a task's two runs sit in disjoint size bands. In mcts_selfplay, des_simulation, milp_solve, malloc_arenas, gc_cycles, memo_cache, agent_context, agent_fanout, rl_ppo and rl_replay_buffer, the peak is set by literals (sims, turns, horizon, capacity), not by an input. So run 2 equals run 1, history is an oracle, and the size bands measure nothing. | Each such family reads a **seed or work-list input whose row count scales** (episodes, prompts, items, arrivals, games) and derives its work from `len(input)`. In the pilot, check that peak(2x)/peak(0.5x) is not about 1 for every task of a family (or accept up to about 30% of tasks as deliberately input-flat). |
| M5 | M | **Peak tied to wall-clock or throughput (a noise floor) in families that accumulate across loop passes.** memo_cache ("peak grows with the time budget"), rl_replay_buffer ("np.zeros lazy commit so peak tracks steps run"), gc_cycles with `gc.disable`, des_simulation per-event log, eval_harness retention, agent_context with checkpoints kept across episodes. Their passes per run depend on node speed and on co-tenant memory bandwidth in the pair pod, so ±15-25% of throughput moves the label by the same amount. A half-power-of-two grid cell is ±19%. | Accumulate within a pass over a **literal-bounded** count (`for step in range(N_STEPS)`), and reset (or `gc.collect()`) at the end of the pass, so the steady state comes in pass 1 and the budget loop only repeats it. Add a **repeatability pilot**: 2 tasks per family measured twice at identical inputs. Require the peak CV across the repeats to be under 10% and the cell to agree on at least 90% of repeats, else fix or drop the family. |
| M6 | M | **The asyncio body cannot be shared between the two renders.** `render_task` emits `async def task(...)` and `render_harness` emits `def main(...)` with the same body (`bench/workloads.py:687-706`). `await` in the body is a SyntaxError in the harness, and `asyncio.run(...)` in the body raises "cannot be called from a running event loop" in the Flyte task an arm reads. The k8s twin converts it to a sync `def`, so only the shown Flyte code is broken. If someone instead emits `async def main`, the copied `_CHILD` calls `main(...)`, gets a coroutine back, and writes `ok=True` with a `"<coroutine ...>"` result (`json.dump(default=str)`). That is a silent no-op measurement. | Put the orchestration in a module-level `async def run_agents(...)`, and in the body drive it from a one-shot thread: `ThreadPoolExecutor(1).submit(asyncio.run, run_agents(...)).result()`. This is valid in both renders and in the twin. In the copied `_CHILD`, mark the run failed when `inspect.iscoroutine(result)`. |
| M7 | M | **Pool declarations the features and tests cannot see.** `declared_pools` reads only `n_jobs=`, `max_workers=`, `set_num_threads(`, `limits=`, `set_cpu_count(`, `NUM_THREADS"] = "` and `MAX_THREADS"] = "` (`bench_cpu/features.py:28-32`). xgboost `"nthread": k`, lightgbm `num_threads`, `faiss.omp_set_num_threads(k)`, `asyncio.Semaphore(k)`, `mp.Pool(k)`, `Pool(processes=k)` and the product in blas_oversub (processes x BLAS threads) all pass the "pools ≤ 6" test vacuously (`tests/test_bench_private.py:97-102` checks only declared pools and the `threads/processes/readers` knobs). A product above 7 saturates the slot. The label is then the slot cap, not the job's demand: censored, but recorded as uncensored. | Declare pools in the parsed forms (the sklearn-API `n_jobs=` for xgboost and lightgbm; `os.environ["OMP_NUM_THREADS"] = "k"` preamble for faiss). Add a knob-level test of the **effective** core demand (for blas_oversub, procs x BLAS threads ≤ 6). Make every pool explicit: in 3.13 the default `ThreadPoolExecutor`/`ProcessPoolExecutor`/`Pool` size follows `os.process_cpu_count()`, which is 7 in the slot and 16 on a real node, so an unsized pool is measured at a different size than it runs at. |
| M8 | M | **Label semantics split inside `source="cpu"`.** k8s-2's process_pool (and H-2's shm_reduce) are labelled by ru_maxrss, which is the largest single process (A-M7). New process-tree rows are labelled by the tree. A model trained on both sees the same mechanism with two definitions. The probe shows the gap is not small: fork pool, 4 workers, 2M-6M dicts. ru_maxrss is 554/1,629 MiB, tree ΣPss is **1,298/3,842 MiB (2.3-2.4x)**, and ΣRss would be 2,764/8,135 MiB (overcounted). | In the pilot, measure about 20 k8s-2 process_pool tasks with the new sampler, and report the ru_maxrss vs tree gap in the paper. Do not relabel k8s-2. Consider an indicator in the measured file (not a feature) so analyses can slice by label definition. |
| M9 | M | **Five families are weak or invisible to the labels.** regex_logs: catastrophic backtracking changes **wall time** only. CPU stays at 1 core under the GIL, memory is tiny, so neither label sees the mechanism, and an unbounded pattern can blow the 400 s run timeout. milp_solve: HiGHS through `scipy.optimize.milp` is serial (CPU constant 1), the node tree stays under about 100 MB at feasible sizes, and `time_limit` termination makes memory speed-dependent. des_simulation: an M/M/1 queue at ρ<1 holds about ρ/(1-ρ) entries (KBs); only the retained event log has memory, which duplicates retention. rl_vector_env: n_envs ≤ 6 interpreters x about 50 MB gives about 0.2-1 GB, a narrow band, and the CPU duplicates process_pool. agent_tool_json: copies of parsed JSON duplicate jsonl_records and python_grouping. | Drop regex_logs and milp_solve. Fold des_simulation, agent_tool_json and memo_cache's retention into knobs of agent_context and eval_harness. Replace them with mechanisms the current image already supports that the inventory lists as gaps: **duckdb spill/COPY TO in training** (every duckdb family is OOD today; inventory §2), **scipy.sparse.linalg.splu fill-in** (`permc_spec`), and **scipy.spatial cKDTree query_pairs** (radius explosion, `workers=k`). |
| M10 | M | **Clear duplicates of existing mechanisms**, which inflate "new family" counts and blur Q1. rl_ppo is mixed_phases: serial then BLAS-k phases. Its rollout and learner alternation is also invisible to the 15 s busiest-window label unless each phase lasts 15 s or more, which allows only 1-2 cycles in a 30-60 s budget (`bench_cpu/grid.py:51-64`). onehot_expand is tfidf_text's `.toarray()` densification. xgboost_hist and lightgbm_train are close to sklearn HGB (mem and cpu). clip_contrastive's B x B logits are blocked_gemm's block x N matrix. kmer_count's Counter mode is python_grouping. | Either drop them, or label them openly as **compositional** holdouts (new domain, known mechanism) and put them in the held-out set on purpose, scored separately from "mechanism-new" holdouts. Q1 means different things for the two kinds. |
| M11 | M | **partitioned_write and serialize_roundtrip can fill the pod disk.** Every loop pass writes again: about 200 MB/s x 60 s is about 12 GB per run. Two slots share a 60Gi pod disk (`PAIR_RESOURCES`), which already holds the inputs, and ephemeral-storage eviction loses the shard. The written bytes are also page cache charged to the pod cgroup but invisible to RSS or Pss (E9). | Overwrite a fixed output path each pass (`existing_data_behavior="delete_matching"`, `shutil.rmtree` first). Cap bytes per pass. Record the bytes written as a measured column. Write to the cwd, never next to the inputs: in `-tmpfs` stagings the inputs sit on `/data` (`medium: Memory`, `bench_all/k8s.py:318`), and `container_peak_mib` would not count the output. |
| M12 | M | **GPU tail and climbing.** "Design peaks to span about 1-40 GiB" sends runs above 15 GiB to single L40S, which admits slowly (big-2: 1,324 runs on L40S, and the 4xL40S and 4xL4 passes never scheduled; round-21 log). Runs at 95% of device or more are **dropped** (`fills_device`, `bench_gpu/dataset.py:96`). grpo_lm, alloc_fragment (expandable_segments fills the device on purpose) and clip_contrastive will sit there, which is selection bias. diffusion_infer changes mechanism when it climbs: on T4, SDPA uses the memory-efficient kernel (no quadratic attention); on L40S it uses flash. The same task measured on two devices tests different code paths. | Target 85% or more of GPU runs at 14 GiB or less on T4, with a tail of 10% or less up to 40 GiB. Pin the attention backend in code (`sdpa_kernel(SDPBackend.MATH)` vs `EFFICIENT_ATTENTION` as a visible knob). Count `fills_device` drops per family in the pilot, and resize any family with more than 5% dropped. |
| m1 | m | **Packages: all five exist for cp313 manylinux x86_64**, with details (§1). The plain `xgboost` wheel is the **CUDA 13 build** (86 MB libxgboost.so with static cudart) and **requires `nvidia-nccl-cu13`** (185 MB), which bloats the CPU image. The faiss-cpu 1.16.1 wheel's files are dated today (2026-12-04): too new to pin. | CPU image: `xgboost-cpu==3.4.1` (5.5 MB, same `import xgboost`). GPU image: `xgboost==3.4.1`. It matches torch 2.14's CUDA 13 / `nvidia-nccl-cu13` stack, which already runs on these T4s; add `scipy==1.18.1`, which xgboost requires and rt-gpubench lacks. `faiss-cpu==1.16.0` (wheel files dated 2026-11-10). |
| m2 | m | xgboost 3.4 raises `Inconsistent max_bin (256 vs 64)` when a `QuantileDMatrix(max_bin=k)` trains a booster without the same `max_bin` (reproduced locally). | The generator passes `max_bin` to both. The real-run smoke test catches it, but only if it covers that knob. |
| m3 | m | lightgbm's `lib_lightgbm.so` NEEDs the system `libgomp.so.1`; the other wheels vendor theirs (ELF NEEDED, §1). Flyte's `from_debian_base` adds `build-essential` (`flyte/_image.py:827`), which installs `libgomp1` (checked with `apt-get -s`), so it should import. Nothing pins it, though. | Add `.with_apt_packages("libgomp1")` to rt-bench3, and add an in-image import smoke test for every new package (one tiny CPU task) before the pilot. |
| m4 | m | malloc_arenas: `ctypes.CDLL("libc.so.6").mallopt` does not exist on macOS, and the real-run smoke tests run on the laptop (`tests/test_bench_private.py:111-119`). `MALLOC_ARENA_MAX` cannot be set from a preamble, because glibc reads it at process start. CPython allocations under 512 B go to pymalloc arenas (mmap), not glibc, so the mechanism shows only for 1 KB-32 MB buffers (bytes or numpy) allocated and freed across threads. | Size the allocations in that band. Skip that family's real-run test on non-glibc. It is the only family that needs a platform skip. |
| m5 | m | Families that need more than 64 MiB of `/dev/shm` (rl_vector_env's shared obs buffer, any `shared_memory`, torch DataLoader workers) are measured with `shm="auto"`. Their Job twin uses the Kubernetes default (64 MiB) and would SIGBUS as written, which is H-2's pilot failure. | Keep new families' shm use at 64 MiB or less, or record it as a twin-realism caveat. Do not edit `k8s.py`, which is in the corpus key. |
| m6 | m | `t_peak_frac` is imputed at 0.5 for cpu rows (`bench_all/dataset.py:73`). The sampler can supply the real value, which `unify_row` would then use (`r.get("t_peak_frac")`). That is good for cost realism, but the cpu source becomes inconsistent. | Pre-register which (I would supply the real one and note the mix). |
| m7 | m | The xlsx description "sheet dims" exposes the row count (`<dimension ref="A1:T100000">`), unlike csv and jsonl, whose no-row-count test exists (`tests/test_bench.py:113-121`). That is legitimate metadata (like the parquet footer). | Decide it and pin it with a test either way. |
| m8 | m | Snippet code inside agent_sandbox and eval_harness strings (for example `import pandas`) escapes the AST import whitelist (`tests/test_bench_private.py:80-94`). `RLIMIT_AS` on a child that imports numpy or pandas fails on virtual reservations. | Whitelist imports in snippet strings too. Use `RLIMIT_DATA` or no limit. |

---

## 1. Packages (Python 3.13, linux x86_64)

`pip download --no-deps --only-binary=:all: --python-version 3.13 --platform manylinux_2_28_x86_64 ...` into
`scratchpad/k8s3/wheels/` (and `wheels/alt/`):

| package | pin | wheel | Requires-Dist | native libs (ELF NEEDED) |
|---|---|---|---|---|
| xgboost (GPU image) | **3.4.1** (files 2026-08-15) | `py3-none-manylinux_2_28_x86_64`, 55 MB | numpy, scipy, **nvidia-nccl-cu13** (Linux) | libxgboost.so (86 MB, static cudart, `libcuda.so.1`), vendored `libgomp-e985bcbb` |
| xgboost-cpu (CPU image) | **3.4.1** | `py3-none-manylinux_2_28_x86_64`, 5.5 MB | numpy, scipy | vendored libgomp |
| lightgbm | **4.7.0** (2026-07-18) | `py3-none-manylinux_2_27/2_28`, 3.3 MB | numpy≥1.21.3, scipy, **narwhals≥1.15** (new transitive dependency: pin it, `uv.lock` has 2.25.0) | **system `libgomp.so.1`** |
| openpyxl | **3.1.5** | `py2.py3-none-any` | et-xmlfile (pin 2.0.0) | none |
| lxml | **6.2.1** | `cp313-cp313-manylinux_2_26/2_28`, 5 MB | none | self-contained (libxml2 static) |
| faiss-cpu | **1.16.0** (2026-11-10); 1.16.1 is from today | `cp310-abi3-manylinux_2_27/2_28`, 19 MB | numpy≥1.25, packaging | vendored **OpenMP OpenBLAS** (`libopenblaso`), libgomp, libgfortran |

- **Compatibility with numpy==2.5.2 and scipy==1.18.1.** A local py3.13 venv (macOS arm64 wheels as an ABI proxy)
  resolved all pins together with pandas 3.0.5 and pyarrow 25.0.1. It imported and ran
  `QuantileDMatrix` + hist training, `lgb.train(histogram_pool_size=...)`, faiss IVFFlat and HNSWFlat,
  openpyxl write_only, read_only and normal, `pd.read_excel`, lxml iterparse, and `scipy.optimize.milp`
  (`venvtest/smoke.py`). One caveat is macOS only: xgboost and lightgbm each load their own `libomp` there
  ("OMP Error #15"). On Linux they use GNU libgomp copies with distinct sonames, so the error does not apply,
  but the in-image smoke test (m3) should import xgboost, lightgbm, faiss and torch together.
- **Threading.** All OpenMP libraries (xgboost, lightgbm, faiss and faiss's own OpenBLAS) read
  `OMP_NUM_THREADS`, which the harness floors to 1 (`bench/measure.py:205-212`). An "unsized" call is
  therefore single-threaded in both the measurement and the twin (the manifest carries the floor). That is
  consistent, but the knob must be in the code (M7).
- **Image hygiene.** joblib is an unpinned transitive dependency through sklearn, and serialize_roundtrip
  depends on it. Pin `joblib==1.6.0` in rt-bench3 (inventory §3.1). Do not touch `bench_image` or
  `WORKLOAD_PINS` (`bench/envs.py:23-40`), because they define the k8s-2 ground truth.

## 2. Tree memory label

### 2.1 Access (verified)
- In an unprivileged container (Docker, Linux 6.12, cgroup v2, uid 1000), a non-root parent reads
  `/proc/<child>/smaps_rollup` of its fork-pool children (`probe/probe.py`). Reading needs a ptrace-read check
  that same-uid descendants pass. No capability is needed. Flyte's debian base runs as the `flyte` user
  (`flyte/_image.py:595`), and the harness and workload share that uid.
- Fields present: `Rss, Pss, Pss_Anon, Pss_File, Pss_Shmem, Pss_Dirty, Anonymous, Swap, SwapPss, ...`.
  `Pss_Dirty` needs Linux 6.0 or later. The EKS node kernel must be checked in the pilot: log the `uname -r` and
  the smaps_rollup keys once per pod.

### 2.2 Cost (measured)
- `statm`: 67 µs.
- `smaps_rollup` on a THP-backed 3.7 GiB numpy array: 3.2 ms.
- `smaps_rollup` on a 5-process fork tree with 8.1 GiB ΣRSS of 4 KiB Python-heap pages: **28 ms per pass**.
- At 10-20 processes it is about 50-70 ms, which saturates a 50 ms tick on one of the slot's own cores. It
  also contends on `mmap_lock` with pymalloc's arena mmap/munmap.

### 2.3 Is max(ru_maxrss, ΣPss peak) sound?
- **For a single process it equals ru_maxrss exactly.** Pss ≤ Rss ≤ hiwater, so the draft's planned pilot check
  ("equals ru_maxrss within noise") is a tautology. The informative check is the sampler's **catch ratio**:
  sampled peak Pss / ru_maxrss on single-process families. It should be 0.9 or more, otherwise the tick is too
  coarse.
- **For trees it is the right direction.** The probe shows 2.3x over ru_maxrss on a fork CoW pool, while ΣRss
  overcounts by 2.1x on top of that.
- **Pitfalls and how they compare with what the cgroup charges:**

| quantity | in ΣPss? | charged to the pod cgroup? | effect |
|---|---|---|---|
| anon heap, CoW copies | yes, pro-rated | yes, once | correct |
| shared library and file-mapped pages | pro-rated **across every mapper in the pod, including the other slot's workload and the harness** | once, to whoever faulted them first | cross-slot noise of about ±50-300 MB (torch, pandas .so) → use max RssFile, not Pss_File |
| `/dev/shm` and shared_memory that is mapped | Pss_Shmem | yes | correct |
| shm segments created but unmapped, files in tmpfs | **no** | yes | under-count (rl_vector_env, shared buffers) → also sample the `/dev/shm` usage delta (`statvfs`) per slot |
| page cache from writes (dirty and writeback) | no | yes, reclaimable after writeback | under-count for partitioned_write and serialize_roundtrip. Record bytes written (M11) |
| mmap'd input pages that were touched | yes (A-M6) | yes, but reclaimable | over-count vs OOM need (existing bias, keep it consistent) |
| kernel: page tables, sockets, pipes | no | yes | small (page tables are about 0.2% of anon) |
| a process that exits between ticks | missed unless it is the largest one (ru_maxrss covers that one) | yes | under-count for short-lived sandboxes at about a 1 s lifetime. Sampling at 50 ms catches them |

### 2.4 Proposed definition (feasible in pair mode)
- **Every 50 ms**, for each live process in the slot's tree (psutil children, about 1 ms):
  - read `statm` (resident).
  - `rss_sum` = Σ resident. This is a cheap upper bound.
- **Only when `rss_sum` > `tree_peak`** (the best so far), walk `smaps_rollup` for every process, and set
  `tree_now = Σ(Pss_Anon + Pss_Shmem) + max_p(RssFile_p)`. The last term counts shared code once and makes the
  label independent of the other slot. Then `tree_peak = max(tree_peak, tree_now)`.
- `peak_rss_mib = max(ru_maxrss, tree_peak)`. Write it **into `peak_rss_mib`** before `unify_row`: `unify_row`
  reads only that field (`bench_all/dataset.py:69`), and editing it changes all-corpus. Keep `ru_maxrss_mib`,
  `tree_peak_mib`, `rss_sum_peak_mib`, `n_procs_peak`, `shm_peak_mib`, `t_peak_frac`, `sampler_cpu_s` and
  `sampler_walks` in the measured parquet. `unify_row`'s `KEEP` drops them from the corpus, which is fine.
- The same sampler is the guard of B1.
- **Per-workload cgroup is not available.** In the probe, `/sys/fs/cgroup` is mounted `cgroup2 ro`, and
  `mkdir` returns `EROFS`. Kubernetes and containerd mount it the same way for non-privileged pods, so no
  sub-cgroup per slot is possible. Pod-level `memory.peak` exists (5.19 or later), but it sums both slots, the
  harness and the input prep's page cache.
- **Validation instead.** Measure about 2 tasks x 10 tree families once more in a **single-slot** pod
  (`measure_cpu_shard`'s 9 CPU / 14Gi env with a new cache). There, sample cgroup `memory.stat`
  (`anon + shmem + kernel`) minus the harness baseline every 50 ms, and require agreement with the tree label
  within about 10%. That justifies the pair-mode label without paying single-slot throughput for 8,700 runs.

## 3. The 36 families

Columns: fits = fits the slot or T4 at 2x. Varies = memory or CPU varies with the knobs. Visible within the budget.
Risk = noise or harness breakage. Overlap = duplicate of an existing mechanism. Verdict.

| # | family | fits | varies (mem / cpu) | visible in 30-60 s | noise / harness risk | overlap | verdict |
|---|---|---|---|---|---|---|---|
| 1 | agent_context | yes. Cap turns²x output so one pass is ≤ budget | mem: yes (turns, checkpoints, window). cpu: 1 core always | yes, if turns are a literal | quadratic time: a pass can overrun the budget. Input-flat (M4) | jsonl/python objects (partial) | **fix** (M4, M5); absorb agent_tool_json's retention knobs |
| 2 | agent_fanout | yes | mem: N x state, eager vs gated. cpu: ≤1 (single loop) | yes | asyncio render (M6); deterministic | backpressure resembles H-2 stream_compress (sealed, not in k8s-3) | **fix** M6, M4 |
| 3 | agent_sandbox | yes. C ≤ 6; pandas child about 100 MB | mem: C x imports x working set. cpu: up to C | yes | orphans and zombies on timeout (B1); short-lived procs; `sys.executable` is fine in the harness, Flyte and the twin; snippet imports unchecked (m8) | process_pool (partial) | **keep** after B1 and B2 |
| 4 | agent_memory_store | yes | mem: index type x n x d (Flat n·d·4, HNSW +M·8/vec, IVF). cpu: faiss threads | yes | faiss threads floored to 1 by the harness unless `OMP_NUM_THREADS` preamble (M7) | GPU knn_search (OOD) and blocked_gemm for brute force | **keep**; held-out candidate (compositional) |
| 5 | agent_tool_json | yes | mem: copies x parsed size | yes | needs nested-JSON writer (B3) | **jsonl_records, python_grouping** | **merge** into 1 |
| 6 | eval_harness | yes | mem: retention x items x samples + pool. cpu: pool | yes | pool timing noise; "simulated failure" must be seeded; several mechanisms with no single driver | process_pool + retention | **keep, simplify** to pool + retention |
| 7 | rl_replay_buffer | yes | mem: capacity x obs x dtype, dedup, lazy commit | **only if steps are literal-bounded** | lazy commit ∝ steps run = speed noise (M5) | none (new) | **fix** M5, M4 |
| 8 | rl_vector_env | yes | mem: narrow, 0.2-1 GB. cpu: ≤ n_envs | yes | shm > 64 MiB breaks the twin (m5) | **process_pool** | **drop or merge** (M9) |
| 9 | rl_ppo | yes | mem: rollout storage. cpu: phase alternation | **no**: phases shorter than 15 s vanish in the busiest-window label | | **mixed_phases**, torch_cpu | **drop**, or a compositional holdout with phases of 15 s or more (M10) |
| 10 | mcts_selfplay | yes. Cap sims x moves x node size | mem: sims x reuse x node repr. cpu: 1 | yes, if the game is bounded | input-flat (M4); a pass can overrun | none | **fix** M4 |
| 11 | xgboost_hist | yes | mem: DMatrix vs Quantile, depth x bins histograms. cpu: threads | yes | max_bin mismatch (m2); declare `n_jobs=` (M7) | sklearn HGB (partial) | **keep** (pairs with #35) |
| 12 | lightgbm_train | yes | mem: binning, pool size, col/row-wise. cpu: threads | yes | libgomp (m3) | xgboost_hist, HGB | **keep as a compositional holdout** |
| 13 | malloc_arenas | yes | mem: threads x retained per-arena high water | yes (plateaus in seconds) | **thread-interleaving noise**, needs a repeatability check; glibc-only (m4); pymalloc covers allocations under 512 B | none | **keep, gated by the repeatability pilot** |
| 14 | fork_cow | yes. Structure ≤ about 2.5 GB x (1+workers) Pss ≤ 10 GiB | mem: start method, container type, gc.freeze, touch fraction | yes (probe: 2.3x in 1.5 s) | the reason the tree label exists; sampler cost is highest here (B2) | process_pool (data shape is new) | **keep** |
| 15 | blas_oversub | yes, if the product is ≤ 6 | cpu: procs x BLAS threads | yes | a product above 7 is censored at the slot (M7) | numpy_blas, sklearn_ensemble | **fix**: product ≤ 6 |
| 16 | onehot_expand | yes. Cap rows x cardinality | mem: dense vs sparse x cardinality | yes | none | **tfidf_text densification** | **compositional holdout** |
| 17 | record_linkage | yes, **with the guard** (B1); Zipf tail explodes | mem: Σ block², cap. cpu: 1 or pool | yes | difflib about 20 µs per pair, so materialize the pairs and score a sample | none | **keep** (needs the Zipf writer, B3) |
| 18 | minhash_dedup | yes | mem: n x num_perm x 8 + bucket dicts | yes | none | python_grouping (buckets) | **keep** |
| 19 | memo_cache | yes | mem: grows with **time** | only as noise (M5) | speed-dependent | python_grouping | **merge** into eval_harness and agent_context as a retention knob |
| 20 | xml_parse | yes, if xml ≤ about 400 MB at 2x | mem: about 12x file (ET full, measured 60 MB to 751 MB) vs iterparse+clear 108 MB; lxml differs | yes (about 40 MB/s) | needs the xml writer and describe (B3) | jsonl_records (parse multiplier) | **keep** |
| 21 | excel_io | yes. ≤ about 12M cells per pass (measured 240k cells/s read; normal mode about 470 B per cell: 2M cells gave 933 MB vs 61 MB read_only; xlsx 5 MiB) | mem: mode x cells | yes | prep is about 470k cells/s (20-30 s per input), so shard time grows | none | **keep**; best A-M4 contrast (file is about 1/190 of memory) |
| 22 | partitioned_write | yes, **if output is overwritten** | mem: open writers x row-group buffers | yes | disk fill (M11); pyarrow jemalloc decay noise | to_parquet (partial) | **fix** M11 |
| 23 | serialize_roundtrip | yes | mem: protocol 4 vs 5, mmap load | yes | disk; mmap pages count (A-M6); pin joblib | none | **keep** |
| 24 | milp_solve | yes | mem: small and narrow. cpu: 1 | no | `time_limit` = speed noise | none | **drop** (M9); replace with splu or cKDTree |
| 25 | des_simulation | yes | mem: only the event log | queue growth needs ρ ≥ 1 and is horizon-bound | | retention | **merge or drop** (M9) |
| 26 | seq_align | yes. n·m ≤ about 2.5e9 cells at 1-4 B | mem: O(nm) vs O(m) vs band. **Quadratic in the size factor** | yes, with a vectorized row DP (`np.maximum.accumulate` for linear gaps) | per-row Python loop speed | none | **keep** (rare non-linear input scaling) |
| 27 | regex_logs | yes | **neither label sees backtracking** | no | can blow the 400 s timeout | python_threadpool, process_pool | **drop** (M9) |
| 28 | kmer_count | yes, **with the guard**. Distinct k-mers x about 100 B can pass 10 GiB | mem: k, error rate (hidden in the data) | yes | none | python_grouping (Counter mode) | **keep** |
| 29 | gc_cycles | yes | mem: garbage between collections | yes, if collected per pass | gc.disable across passes = speed noise (M5) | none | **fix** M5 |
| 30 | grpo_lm | T4 at small d. Full-vocab logits at G x L x 151k OOM | GPU: G, ref copy, logits window | yes (fixed `max_new_tokens`, no EOS) | build weights on device (host 13Gi) | gpt_train, llm_generate (KV) | **keep**, cap at 14 GiB or less (M12) |
| 31 | alloc_fragment | yes | GPU: reserved minus allocated gap | yes; deterministic for seeded shapes | `fills_device` drops (M12); the preamble env must come before `import torch` (render puts the preamble first: fine) | none | **keep** |
| 32 | dqn_gpu_buffer | yes | GPU: buffer placement | yes | a pinned host buffer counts in host RSS: keep it at 6 GiB or less (host is not labelled; a pod OOM loses the shard) | none | **keep** |
| 33 | diffusion_infer | yes | GPU: resolution x attention backend | yes | **backend changes with the device** (M12) | encoder_infer (attention activations) | **fix**: pin the backend |
| 34 | gnn_sampling | yes. Host graph ≤ about 2 GB | GPU: fanout product | yes | seed torch RNG | none | **keep** |
| 35 | xgboost_cuda | yes (CUDA 13 build, same as torch 2.14) | GPU: ELLPACK x bins x depth | yes | needs scipy in the image | xgboost_hist (same library, other device: a useful pair) | **keep** |
| 36 | clip_contrastive | yes. B ≤ about 24k at fp16 | GPU: B² logits | yes | none | **blocked_gemm** | **compositional holdout** |

Tally: about 20 keep or fix as new mechanisms. 5 are compositional (lightgbm, onehot, rl_ppo, clip,
agent_memory_store). 6 should be merged or dropped (agent_tool_json, memo_cache, des_simulation, regex_logs,
milp_solve, rl_vector_env). 3 replacements need no new dependency: duckdb spill/COPY TO (training), splu
fill-in, cKDTree query_pairs.

## 4. Budget and capacity

- **CPU.** H-2 measured 3,500 runs in 509 minutes, about 6.9 runs/min, with 24 shards of 6 in flight. The spot
  c5.4xlarge pool sat at its maximum. 8,700 runs therefore take about 21 h at best. Prep-heavy formats (xlsx at
  about 20-30 s per input) and pass overruns lower the rate. Plan for 24-30 h plus the pilots.
  - Shard 6 (3 per slot) with `max_runtime` 1,800 s and retries 4, as H-2. Keep the shuffle (already done).
  - Check in the pilot that 3 x (prep + budget + overrun) ≤ 15 min per slot.
- **GPU.** 2,100 runs at 6 per T4 shard is 350 shards of about 10-15 minutes each.
  - About 6-9 h at 6-8 shards in flight, which the draft's 8-12 h covers, **if the L40S tail is under 10%**
    (M12). Every 100 runs past a T4 add hours of L40S queueing.
  - **The project's ~30-action cap is shared.** CPU (24 shards + driver) and GPU cannot both run at full
    concurrency. Run the GPU first, or split CPU 18 / GPU 8.
- **Training.** 3 seeds x (about 15 h, plus 2.5-3 h if the addendum rows are added) on L4/T4.
  - Each seed trains several LLM arms (jev-pointer, -flyte, -k8s, rl-pointer, and so on). Three seeds in
    parallel therefore need about 9 single-GPU trainer pods at once. L4:1 is admitted in about 20 minutes on a
    good day.
  - Expect about 2 days of wall time, not 15 h. Check this against the k8s-2-s<k> replicate releases' wall
    times before pre-registering the schedule.
- **Recommended sizes** (power for Q1/Q2 is set by the 12 held-out **families** and their family-clustered CIs,
  not by tasks per family):

| families | count | tasks/family | runs |
|---|---|---|---|
| training, CPU | 19 | 150 | 5,700 |
| held-out, CPU | 10 | 90 | 1,800 |
| training, GPU | 5 | 150 | 1,500 |
| held-out, GPU | 2 | 90 | 360 |

  - Total about 7,500 CPU runs (about 18-22 h) and 1,860 GPU runs.
  - Plus the repeatability pilot: 2 tasks x 36 families x 2 repeats, about 150 runs.
  - Plus the single-slot validation: about 40 runs.

## 5. Cache versions, partition schemas, row formats

- **Do not edit**:
  - `bench/measure.py`, `bench/workloads.py`, `bench/dataset.py`, `bench/grid.py` (`_CORPUS`)
  - `bench_cpu/{workloads,measure,dataset,grid}.py` (`_CPU_CORPUS`)
  - `bench_gpu/*` and `bench_cpu/measure.py` (`_GPU_CORPUS`)
  - `bench_all/{dataset,grid,k8s}.py` (`_ALL_CORPUS`)
  - `bench_all/{features,prompting,arms,...}` (`_ALL_TRAIN`)
  - The `_ALL_TRAIN_DEFS` names in `bench_all/stations.py` (`TRAIN_PER_SOURCE`, `paired_subsample` and so on)
  - `bench/envs.py:WORKLOAD_PINS` and `bench_image`

  The draft respects this for the harness and the writers. It is violated **implicitly** by the training plan
  (M2) and would be by any feature or format support (B3). The k8s-2-trained models are scored on the new rows,
  so features **must** stay frozen. New formats then get no `log_bytes_<fmt>` feature, only
  `log_total_bytes`. That is acceptable, but say so.
- **Artifacts.**
  - `rt3-*` names are new, so there is no partition-schema conflict.
  - Train k8s-3 through a **new factory** (`build_graph(name="rightsize-k8s3-bench", prefix="rt3-k8sbench", ...)`
    with a corpus override). A `k8s-3` release partition on `rightsize-k8s-bench` would require changing that
    graph's corpus station, which pins new station versions for k8s-2's graph (CLAUDE.md).
  - Measurement uses its own `flyte.Cache(version_override="k8s3-measure-v1")`, the H-2 pattern
    (`bench_private/stations.py:56`). Bump it, never reuse it, after any harness or generator fix.
- **`unify_row` and `with_k8s` on the new rows** (CPU rows as `source="cpu"`, GPU rows as `"gpu"`):
  - `unify_row` reads `peak_rss_mib` (CPU) and `peak_gpu_gib` (GPU) only. Put the tree label in `peak_rss_mib`
    (§2.4).
  - GPU rows must go through `bench_gpu.dataset`'s attach functions (censoring, `fills_device`, folded peak),
    and the ladder `_climb` with a new cache.
  - Task-id salt `x3` plus new family names: no collision with `cpu:` run ids.
- **`k8s.module_code`, `manifest` and staging of new formats.**
  - The extension comes from `fmt` (`_file_name`, `k8s.py:193-194`), so `x.xlsx`, `x.xml` and `x.csv.gz` stage
    fine through `aws s3 cp` and boto3.
  - tmpfs twins add the **on-disk** bytes (`staged_bytes`), which is right: a 5 MiB xlsx stages 5 MiB.
  - `module_code` needs the exact `env = flyte.TaskEnvironment(` / `@env.task` / `async def f(...) -> dict:` /
    `x_path = await x.download()` shape (`k8s.py:206-229`). A custom `render_task` (M3) must keep it.
  - Run `tests/test_bench_k8s.py`'s every-staging parse on the new module.
- **Prompting.**
  - `inputs_desc` is clipped at 1,600 characters (`bench/prompting.py:27`) and the prompt at 2,048 or 3,072
    tokens, cut from the left.
  - Families with long helpers (MCTS node classes, the asyncio orchestrator, sandbox snippets, the PPO loop)
    can push the start of the code out of a 2,048-token prompt, together with a manifest of about 390 tokens.
  - Pilot: tokenize the longest task_code + manifest + history per family, and cap helpers at 3,072 tokens or
    less.
- **CUDA and K8S token rules.** CPU torch code in rl_ppo, dqn and the stub LLM must not contain `device =`
  (`bench_all/features.py:19`). Write `torch.device("cpu")` inline, or the `rules` arm asks for a GPU. GPU
  families: xgboost_cuda needs `device="cuda"`, which matches `'"cuda"'`.
