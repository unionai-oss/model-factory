# k8s-3 round 1: inventory of RightSize Bench workload families

Repo: `model-factory-resource-tuner`, branch `resource-tuner-round-26-k8s-3`. Read-only survey. All paths are relative to
`resource_tuner/` unless they start with `tests/` or `research_log/`. "mem", "cpu", "gpu" and "priv" mean
`bench/`, `bench_cpu/`, `bench_gpu/` and `bench_private/`.

k8s-2 = RightSizeMem v2 (12 families, 3 runs/task, size factor 0.25-4x) + RightSizeCPU big-1 (11 families, 450 tasks,
2 runs, 0.5-2x) + RightSizeGPU big-2 (10 families, 500 tasks, 2 runs, 0.5-2x), joined by `bench_all/dataset.unify`
(`bench_all/dataset.py:99`) and twinned into Job rows by `k8s.with_twins` (`bench_all/k8s.py:390`). H-2 adds 7 private
families (sealed, scored once). Total: 33 + 7 = **40 families**.

---

## 1. All 40 families

Conventions:
- **Split.** `train` means the task-hashed 70/10/20 train/val/test split (`bench/dataset.py:37-46`, the same in
  `bench_cpu/dataset.py:23`, `bench_gpu/dataset.py:24`). `OOD` means a held-out unseen family (whole family in `ood`).
  `PRIV` means split `private` (`bench_private/dataset.py:30`).
- **Mem.** What sets the measured peak (ru_maxrss of the child process for mem, cpu and priv).
- **CPU.** For mem families the CPU label is mean cores over the run (`avg_cores`), not a 15 s window. The harness pins
  `OMP/OPENBLAS/MKL_NUM_THREADS=1` unless a preamble overrides it (`bench/measure.py:205-212`).
- **Len.** Run length. For mem it is one pass, bounded only by the per-run timeout of 900 s (`bench/stations.py:80`).
  For cpu it is `TIME_BUDGET_S` default 60/75/90 s, big profile 30/45/60 s (`bench_cpu/workloads.py:53,62-65`). For gpu
  it is 120/150/180 s, big profile 45/60/90 s (`bench_gpu/workloads.py:43,49`). For priv it is 30/45/60 s
  (`bench_private/workloads.py:56`).
- **Out.** Whether the task writes output. Every task returns a small dict. Only one family writes a file.

### 1a. RightSizeMem (`bench/workloads.py`; FAMILIES :637, HELDOUT :658)

All mem families scale 0.25-4x (`:107`) over 3 runs per task.

| family (gen line) | split | libs | what sets peak memory | what sets CPU | inputs | knobs (hidden) | out |
|---|---|---|---|---|---|---|---|
| pandas_groupby (:132) | train | pandas, pyarrow | Full `read_parquet` materialization. Projection, `dtype_backend=pyarrow`, float32 downcast and op choice set the multiplier (`transform` adds columns, `rank` filters a copy, `describe`). | serial pandas | parquet 4e5-4e6 rows: i64 key (1k-500k distinct), cat, 4-40 f64, 0-4 str(8-32) | project, backend, downcast, op, sort, write, n_float, n_str | **yes, 50%**: `out.to_parquet("features.parquet")` to the cwd (:170) |
| pandas_join (:186) | train | pandas, pyarrow | merge blowup: dimension duplicates (dup 1-8x) multiply the joined rows; dedup-before-join; project-after | serial | 2 parquets: orders 3e5-3e6 rows (scales); catalog skus x dup (`scales=False`) | dup_factor, dedup, how, project_after | no |
| polars_pipeline (:224) | train | polars | eager read, lazy collect or streaming engine (code-driven) | `POLARS_MAX_THREADS` 1-3 (preamble) | parquet 1e6-1.2e7 rows, 4-32 f64 | mode, threads, n_float, users | no |
| duckdb_sql (:253) | **OOD** | duckdb, pandas | `memory_limit` (None, 512MB, 1GB or 2GB), query kind (aggregate, filter+fetch to `.df()`, window), selectivity | `SET threads` 1-3 | parquet 1e6-1.5e7 rows | memory_limit, threads, query, selectivity | no |
| csv_chunked (:293) | train | pandas | whole `read_csv` or `chunksize`; usecols; float32 dtype | serial | csv 3e5-4e6 rows (scheduler sees size and header only) | chunked, chunk, usecols, f32, n_float, n_str | no |
| jsonl_records (:334) | train | json, pandas | Python-object list vs streaming dict vs `read_json` vs chunked | serial | jsonl 2e5-3e6 rows (size and first-record keys) | mode, n_float, n_str | no |
| numpy_linalg (:384) | train | numpy | X load (eager or mmap) plus op temporaries (gram, svd, standardize copies, pairwise sample^2, chunked moments) | `OMP_NUM_THREADS=2` preamble | npy (n, d=16-512), f64/f32 | op, mmap, dtype, d, sample | no |
| sklearn_fit (:424) | train | pandas, sklearn | `to_numpy` copy plus model internals (RF trees, KNN, KMeans, HGB bins) | `n_jobs` 1-3, OMP=2 | parquet 2e4-2e6 rows, 8-64 f64 + label | model, n_jobs, n_feat, spec | no |
| tfidf_text (:470) | train | pandas, sklearn | sparse TF-IDF vs `.toarray()` dense blowup, ngram, max_features, TruncatedSVD | serial | parquet text (20-150 Zipf words) | dense, svd, max_features, ngram, words | no |
| torch_train (:505) | train | torch(cpu), pandas, pyarrow | full tensor copy vs `iter_batches`; Embedding table vocab (0-4M) x emb plus AdamW state; MLP width/depth | `set_num_threads(2)`, OMP=2 | parquet 1e5-2e6 rows | hidden, depth, vocab, emb, batch, full_tensor | no |
| image_batch (:573) | **OOD** | numpy | uint8 to float32 4x blowup (full) vs batched vs mmap+batched vs uint8 bincount | OMP=2 | npy (n, side, side, 3) uint8, 0.2-3 GB base | mode, side, batch | no |
| python_grouping (:604) | train | stdlib csv, collections | Python object overhead: Counter vs dict of row lists vs dict of floats; key cardinality | serial (GIL) | csv 2e5-3e6 rows | mode, keys, n_str | no |

### 1b. RightSizeCPU (`bench_cpu/workloads.py`; FAMILIES :331, HELDOUT :350)

All cpu families loop until `TIME_BUDGET_S` (`_loop` :83), use pools from `_POOLS` (big profile 1-6) and scale 0.5-2x
over 2 runs. Their memory (ru_maxrss) is the k8s-2 memory label for `source=cpu` rows. Memory is mostly "input loaded
whole + working set".

| family (gen line) | split | libs | what sets CPU (driver) | what sets memory | inputs | knobs | out |
|---|---|---|---|---|---|---|---|
| numpy_blas (:92) | train | numpy | `OPENBLAS/OMP_NUM_THREADS=k` or unsized (1 thread) | X whole plus W (d^2) plus temporaries | npy (2e4-1.5e5, 64-512) f32/f64 | threads (incl. None), op (gram, project, svd_sample, solve), d | no |
| polars_groupby (:118) | train | polars | `POLARS_MAX_THREADS` (threads) | lazy scan + agg, window or sort | parquet 1e6-6e6 rows | threads, op, keys | no |
| duckdb_sql (:141) | **OOD** | duckdb | `SET threads` | no `memory_limit`: buffer pool sized to the machine (E2) | parquet 1e6-6e6 rows | threads, kind (aggregate, window, join_self) | no |
| sklearn_ensemble (:162) | train | pandas, sklearn, threadpoolctl | `n_jobs=k` (capped by trees: 4 trees on 8 jobs) or `threadpool_limits` for HGB | X copy plus forest | parquet 2e4-2e5 rows | threads, model, trees | no |
| pandas_serial (:187) | train | pandas | serial | df whole plus op | parquet 5e5-3e6 rows | op (groupby, merge, apply_rows, string_ops) | no |
| python_threadpool (:207) | train | numpy, zlib, hashlib, concurrent.futures | GIL: pure Python is 1 core; zlib, hashlib and np.sort release the GIL | blob whole | npy uint8 (200-2000 chunks x 64 KiB) | threads, work | no |
| process_pool (:230) | train | concurrent.futures ProcessPool | processes, capped by `n_chunks` | `f.read().splitlines()` plus pickled parts per worker. **The label only sees the largest process (A-M7).** | csv text 2e5-2e6 rows | processes, chunks | no |
| torch_cpu (:250) | train | torch(cpu), pandas | `torch.set_num_threads(k)`; tiny batches do not parallelize | tensors whole | parquet 2e4-2e5 rows | threads, width, batch | no |
| pyarrow_csv (:275) | **OOD** | pyarrow csv, compute | `pa.set_cpu_count(k)` and `use_threads` | table whole | csv 5e5-3e6 rows | threads, use_threads | no |
| io_bound (:292) | train | json, ThreadPool | `time.sleep(latency)` simulates an API, so the job runs well under one core | records list | jsonl 5e4-5e5 rows | threads (1-16), latency_ms | no |
| mixed_phases (:313) | train | numpy | a serial Python phase (fraction 0.2-0.8), then BLAS k threads, so peak differs from mean | X whole + Gram | npy (5e4-3e5, 256) f64 | threads, serial_frac | no |

### 1c. RightSizeGPU (`bench_gpu/workloads.py`; FAMILIES :534, HELDOUT :555, SHARDED :558)

GPU label = NVML `memory.used` peak, folded single-GPU equivalent (`bench_gpu/measure.py:113-142`). Host memory and
CPU are not labelled (the instance's). AMP is fp16 + GradScaler. All gpu families loop until the budget, scale 0.5-2x
over 2 runs, and write no output.

| family (gen line) | split | libs | GPU memory driver | utilization driver | inputs | knobs |
|---|---|---|---|---|---|---|
| mlp_tabular (:82) | train | torch, pandas | params: width 1k-16k x depth 2-8, Adam (2 extra copies) vs SGD; whole dataset `.to(device)` on_gpu | batch size | parquet 2e5-3e6 rows, 32-256 f32 | width, depth, batch, amp, on_gpu, opt |
| cnn_train (:119) | train | torch, numpy | activations: side 96-384 x base x blocks x batch; channels_last; preload uint8 to the GPU; cuDNN workspace (fills_device) | conv size | npy uint8 images | side, base, blocks, batch, amp, channels_last, preload |
| gpt_train (:162) | train | torch, numpy | activations: seq x batch (<= 32k tokens) x layers; logits over vocab (8k-50k); checkpointing; AdamW vs SGD | | npy int32 tokens (`high`=vocab) | d, layers, vocab, seq, batch, amp, ckpt, opt |
| encoder_infer (:220) | train | torch, numpy | data: batch x seq activations; half; `inference_mode` vs grad on (saved activations); outputs kept on device up to `flush` | | npy int32 tokens | d, layers, seq, batch, half, no_grad, keep_on_gpu, flush |
| recsys_train (:265) | **OOD**, sharded | torch, pandas | params: row-sharded embedding tables (users 1M-20M, items 0.5M-5M) x dim; SparseAdam vs Adam | | parquet clicks 1e6-6e6 rows | users, items, dim, sparse, batch |
| loader_bound (:317) | train | torch, numpy | small | **input bound**: per-sample Python augmentation in a DataLoader, workers 0-2, so the GPU is starved | npy uint8 images (mmap in the Dataset) | workers, batch, aug, width |
| blocked_gemm (:361) | train | torch, numpy | blocks: (block x N) similarity matrix; X resident; half | | npy f32 vectors | d, block, half |
| knn_search (:386) | **OOD** | torch, numpy | blocks: `cdist` (q_chunk x N) plus base resident; fp16 storage upcast to float | | npy f32 index | d, q_chunk, k, dtype |
| lm_finetune (:421) | train, sharded | torch, numpy | params 0.6-7B over layer placement on every GPU; trainable (all, last4, head); AdamW, SGD or Adafactor; ckpt; vocab up to 128k | | npy int32 tokens | d, layers, vocab, seq, batch, opt, trainable, amp, ckpt |
| llm_generate (:484) | **OOD**, sharded | torch, numpy | kv_cache: preallocated (batch x heads x (prompt+new) x d) per layer, fp16 weights over GPUs | | npy int32 prompts | d, layers, vocab, prompt, new, batch |

### 1d. H-2 private (`bench_private/workloads.py`; FAMILIES :415) — sealed

All priv families run in the big profile with pools 1-6 and 30-60 s budgets, over 2 runs in disjoint size bands
0.5-0.85x and 1.15-2x (`SIZE_BANDS` :436). They are measured with the cpu big-1 pinned pair, with `shm="auto"`
(`bench_private/stations.py:54`). The split is `private` and the data is sealed: only aggregates leave the cluster.

| family (gen line) | libs | what sets memory | what sets CPU | inputs | knobs | out |
|---|---|---|---|---|---|---|
| arrow_scan (:79) | pyarrow.dataset, parquet, compute, pandas | filter and projection pushdown (selectivity x projected columns) vs `read_all` and filter in pandas; `to_batches`; ArrowDtype | `pa.set_cpu_count`, `use_threads` | parquet 5e5-4e6 rows | threads, use_threads, mode, selectivity, projection, arrow_dtypes, batch | no |
| polars_join (:128) | polars | join build side (dim right vs fact right); streaming vs in-memory; pre-aggregation; semi | `POLARS_MAX_THREADS` | 2 parquets (customers `scales=False`) | threads, build, engine, how, pre_agg, customers, n_attr | no |
| sqlite_query (:166) | sqlite3, csv | `:memory:` DB (all rows plus index) vs file DB with `cache_size`; `list(reader)` vs batched load; `fetchall` of a filter | reader threads (parallel on a file DB, serialized on shared-cache memory) | csv 3e5-3e6 rows | store, cache_kib, load, index, query, readers, threads, selectivity | **writes `events.db` to the cwd when store=file** (a DB, not output) |
| sparse_cooccur (:234) | scipy.sparse, numpy | fill-in of `A.T @ A` (quadratic in interactions until items^2) vs column blocks | thread-pool blocks (scipy releases the GIL) | npy int32 pairs (n, 2) | threads, mode, users, items, dtype, binary, width | no |
| shm_reduce (:278) | multiprocessing.shared_memory, ProcessPool, numpy | shm segment copy, release of the loaded copy, pickled slices vs mmap | processes capped by chunks | npy f64 (n, d), 150-800 MB base | processes, chunks, mode, release, work, d | no |
| stream_compress (:328) | zlib, bz2, ThreadPool, deque | backpressure: `map` submits all chunks (file resident) vs a bounded window vs `read()` | zlib and bz2 release the GIL, so cores = min(threads, window) | csv logs 1e6-6e6 rows | threads, codec, mode, chunk, window, msg | no |
| fft_filter (:372) | numpy.fft, scipy.fft, scipy.signal | numpy upcasts to complex128 and pads (pow2, fast or circular); chunked; oaconvolve; fftconvolve | `workers=k`, `scipy.fft.set_workers` | npy (n, length) f32/f64 | threads, mode, pad, dtype, length, taps, rows_per_chunk | no |

**Function names.** Each family renders one function name (E5). `train_classifier` is shared by mem sklearn_fit, cpu
sklearn_ensemble and gpu cnn_train. `duckdb_sql` is a family name in both mem and cpu, and it is held out in both.

**Family-name leak (check this before naming a new family).** `render_task` writes the family name into the code the
models read: `TaskEnvironment(name="{family with dashes}")` (`bench/workloads.py:697`). `k8s.job_name` copies it into
every Job manifest: `generateName`, labels, image and S3 URIs (`bench_all/k8s.py:201-203,288-295`). The leakage tests
poison the row's `family` field. They do not test this baked-in token.

---

## 2. Coverage map

### Libraries

| library | covered by | absent usage (concrete gaps) |
|---|---|---|
| pandas 3.0.5 | groupby, join, csv (whole or chunked), read_json, describe, `to_parquet` (1 family), serial ops, `.apply` | pivot, melt, explode, rolling, resample, datetime parsing, `str.contains`/regex, `read_csv(engine="pyarrow")`, CoW/`copy()` semantics, the pandas-3 default string dtype as a mechanism, `concat` of many frames, `to_csv`/`to_json` writes, MultiIndex |
| pyarrow 25 | parquet read, csv read (OOD), dataset pushdown (priv), compute | IPC/Feather, `pq.write_table`/`ds.write_dataset` (partitioned writes), memory pool (jemalloc/mimalloc retention), `Table.combine_chunks`, `concat_tables`, nested types (list/struct), dictionary decode, ORC |
| polars 2.0 | eager, lazy, streaming group-by (mem, cpu); join build side (priv) | `sink_parquet`/`write_*`, explode, pivot, rolling, `join_asof`, sort-heavy, string ops, `read_csv`/`scan_ndjson`, out-of-core spilling |
| duckdb 1.5.6 | aggregate, filter-fetch, window, self-join (both OOD) | `COPY TO`, large ORDER BY or join with `temp_directory` spill, `preserve_insertion_order`, Arrow/pandas replacement scans of in-memory frames, `read_csv_auto`/`read_json`, persistent file DB. **Every duckdb family is OOD: none is in train.** |
| numpy 2.5.2 | BLAS, linalg, mmap, chunked moments, uint8 to float, sort | einsum, argsort/unique on large arrays, fancy-indexing copies, `np.memmap` writes, structured arrays, `savez` (zip) |
| scipy 1.18.1 | sparse matmul, fft, signal (priv only, so not in k8s-2 training) | `scipy.linalg` (LAPACK threads), `scipy.optimize`, `scipy.spatial` (cKDTree `workers`), `ndimage`, `stats`, sparse solvers (fill-in in LU) |
| scikit-learn 1.9.0 | RF, ET, HGB, LogReg, KMeans, KNN, TF-IDF, TruncatedSVD, threadpoolctl | joblib/loky process backend (`n_jobs` with process workers: memory multiplies), Pipeline/ColumnTransformer, OneHotEncoder dense blowup, GridSearchCV/cross_val (n_jobs x folds), PCA, NearestNeighbors brute pairwise, `predict_proba` on large data, model pickling |
| torch 2.14 (cpu in bench_image) | CPU train (mem, cpu), all GPU families | CPU inference, DataLoader on CPU with workers (fork copies), `torch.compile`, quantization, `torch.save`; on GPU: DDP/FSDP (multi-process), bf16 (no T4), LoRA/PEFT, HF transformers models, CUDA graphs, variable-length padding, gradient accumulation, CPU offload |
| stdlib | csv, json, sqlite3, zlib, bz2, hashlib, collections, itertools, concurrent.futures, multiprocessing.shared_memory | `multiprocessing.Pool` with fork copy-on-write, gzip/lzma/tarfile/zipfile, pickle/shelve, `re`, xml/html parsing, asyncio, `functools.lru_cache`/memo caches, `mmap` module, subprocess (external binaries), `tempfile` writes |
| not installed in the workload image | — | Pillow, opencv, h5py, zarr, xarray, dask, ray, numba, xgboost, lightgbm, statsmodels, networkx (only as an unpinned torch dependency), transformers (only in the LLM-arm image), datasets, orjson, zstandard, fastparquet |

### Operators

| operator | covered | absent or thin |
|---|---|---|
| read formats | parquet (snappy default, dictionary for cat), csv, jsonl (flat), npy | gzip/zstd CSV or JSONL, Parquet codec, row-group or dictionary variation (A-M4), nested JSON, Arrow IPC, HDF5, images (JPEG/PNG decode), text files, multi-file directories (`flyte.io.Dir`), tar/zip |
| projection and pushdown | pandas `columns=`, csv `usecols`, arrow dataset (priv) | polars predicate pushdown as a knob, duckdb projection |
| filter | duckdb, arrow (priv), pandas rank-filter | — |
| groupby/agg | pandas, polars, duckdb, csv chunked, python dicts | high-cardinality skewed keys (keys are uniform; `_column` draws ints uniformly, `bench/measure.py:51-53`) |
| join | pandas merge (dup blowup), duckdb self-join (OOD), polars build side (priv) | skewed-key joins, many-to-many explosion beyond dup<=8, asof, cross |
| sort | pandas `sort_values` (knob), polars `sort_agg`, duckdb window ORDER BY | external sort/spill, top-k |
| window | duckdb, polars `over` | pandas rolling, time windows |
| ML fit | sklearn (6 estimators), torch MLP and Embedding (CPU), all GPU training | gradient-boosting libraries, hyperparameter search, CV folds |
| inference | GPU encoder_infer, llm_generate, knn_search; KNN predict | CPU batch inference (sklearn/torch/onnx), embedding-model inference on CPU |
| compression | zlib in `python_threadpool`; zlib/bz2 streaming (priv) | decompression of inputs, lzma, gzip file I/O, zstd |
| hashing | hashlib | — |
| text | TF-IDF, word count in a process pool | tokenization, regex extraction, dedup (minhash) |
| linear algebra | gram, svd, solve, cov, pairwise | eig, large dense solve, sparse solve |
| **writing output** | **only `pandas_groupby` write=True** (`to_parquet`, ~50% of its tasks); sqlite file DB in priv | **E9**: no CSV/JSON/parquet/npy writes, no partitioned writes, no model checkpoint saves, no result accumulation then serialize. The result is a constant ~4 KiB dict (`k8s.RESULT_BYTES`, `bench_all/k8s.py:93`) |

### Memory mechanisms

| mechanism | covered by | gap |
|---|---|---|
| full materialization x dtype multiplier | most mem families | — |
| dtype blowups and casts | image_batch (u8 to f32), pyarrow vs numpy backend, f32 downcast, fft complex128 (priv) | pandas object strings vs ArrowDtype as the main knob (only priv) |
| redundant copies | pandas transform, `to_numpy`, torch tensor copies | explicit `.copy()`, chained assignment under CoW |
| chunking and streaming | csv chunks, jsonl stream, polars streaming, arrow batches, numpy chunked, image batched | generators that accidentally hold references (leak-by-list) |
| sparse fill-in | sparse_cooccur (priv) | — |
| mmap | numpy `mmap_mode`, loader_bound, shm mmap mode | mmap pages counted in RSS (A-M6) |
| shared memory / shm | shm_reduce (priv) | — |
| tmpfs | Job staging only, analytic (`bench_all/k8s.py:115-148`); no task writes to `/dev/shm` or a tmpfs itself | task-written tmpfs files (charged to the cgroup) |
| page cache | **not measured**: ru_maxrss excludes page cache, but the cgroup charges dirty and written file pages | writes of large outputs, reading big files repeatedly |
| process pools | process_pool, shm_reduce (priv) | **label = largest process, not the sum** (`os.wait4` ru_maxrss; A-M7, `bench/measure.py:264-269`) |
| caches and leaks over time | none (encoder_infer's unbounded accumulation was removed in round 19, `bench_gpu/workloads.py:230-231`) | `lru_cache`, growing global dicts, memory growing with run length |
| fragmentation and allocator retention | none | glibc arenas with threads, `MALLOC_ARENA_MAX`, Arrow pool retention |
| GC and ref cycles | none | cyclic garbage with gc disabled or freeze |
| engine self-sizing | duckdb with no memory_limit (E2: sizes to the detected machine) | polars/duckdb spill-to-disk under a limit |
| hash build side and join explosion | pandas_join, polars_join (priv) | — |
| in-process DB | sqlite (priv) | — |
| backpressure queues | stream_compress (priv) | asyncio queues, producer/consumer threads |
| data-dependent memory | key cardinality (uniform), selectivity | skew (Zipf keys), nulls, string-length variance, compressibility variance across tasks (A-M4: parquet size ~ in-memory size, 0.95-1.08) |
| distinct memory phases | t_peak_frac recorded (mem only; imputed 0.5 for cpu, `bench_all/dataset.py:73`) | phase-structured pipelines (load, then transform, then write) |

### CPU mechanisms

| mechanism | covered | gap |
|---|---|---|
| explicit BLAS/OMP pools | numpy_blas, mixed_phases; OMP=2 preambles (mem) | **oversubscription**: nested `n_jobs` x BLAS threads |
| library thread knobs | polars, duckdb, sklearn n_jobs, threadpoolctl, torch, arrow `set_cpu_count`, scipy `workers` (priv) | unsized pools defaulting to `os.cpu_count()`: the node's 16 cores, while affinity gives 7 (`bench_cpu/measure.py:108-113`) |
| GIL | python_threadpool (pure vs zlib/hashlib/numpy), sqlite readers (priv) | free-threaded Python, asyncio CPU-bound |
| process pools | process_pool (capped by chunks), shm_reduce | `multiprocessing.Pool` maxtasksperchild, joblib/loky |
| IO wait | io_bound (`time.sleep` stands in for an API) | real disk IO wait, decompression-bound reads |
| phases | mixed_phases (serial, then parallel) | bursty spikes shorter than 15 s (the label is the busiest 15 s window, `bench_cpu/grid.py:51-64`) |
| serial | pandas_serial, mem defaults | — |

### GPU mechanisms

- **Covered.** Params, gradients and optimizer state (Adam/AdamW/SGD/Adafactor/SparseAdam); activations (batch, seq,
  depth, logits); AMP fp16; gradient checkpointing; dataset on device; on-device accumulation with flush; blocked
  matmul/cdist; KV cache; layer/row sharding across all visible GPUs; DataLoader starvation; partial freezing.
- **Absent.** DDP/FSDP/torchrun (multi-process); bf16; quantized weights (int8/4-bit); LoRA adapters; HF
  `transformers` models (not in `gpu_workload_image`); `torch.compile` and CUDA graphs; variable-length or padded
  batches; gradient accumulation; CPU offload; allocator fragmentation (measurement uses the default allocator, while
  `expandable_segments` is set only for the LLM-arm env, `bench/envs.py:128`); `empty_cache` patterns; cuDF/cupy;
  host-RAM-heavy GPU jobs (host memory is not labelled); utilization from multiple concurrent streams.

### Splits and coverage holes

- **Held-out families (7).** mem duckdb_sql and image_batch; cpu duckdb_sql and pyarrow_csv; gpu recsys_train,
  knn_search and llm_generate.
- **Engines with no training family.** DuckDB has no training family in any bench. pyarrow CSV appears only as OOD.
  scipy, sqlite and shared_memory appear only in the sealed private families.

---

## 3. Constraints a new family must satisfy

### 3.1 Images and packages

| image | definition | packages |
|---|---|---|
| `rt-bench` (CPU workloads: mem, cpu, priv measurement) | `bench/envs.py:23-40` | **pinned**: numpy==2.5.2, pandas==3.0.5, pyarrow==25.0.1, polars==2.0.0, duckdb==1.5.6, scikit-learn==1.9.0, scipy==1.18.1, psutil>=7.0, torch==2.14.0 (CPU wheel), flyteplugins-union>=0.12.0, flyte>=2.10.0; Python 3.13 |
| `rt-gpubench` (GPU measurement) | `bench_gpu/envs.py:26-32` | torch==2.14.0 (CUDA), numpy==2.5.2, pandas==3.0.5, pyarrow==25.0.1, nvidia-ml-py>=12.560, psutil>=7.0, plus the flyte layers. **No scipy, sklearn, polars or duckdb.** |

- **Unpinned transitive packages.** These are present only through dependencies: joblib and threadpoolctl (sklearn),
  sympy, networkx, jinja2, filelock and fsspec (torch), and msgpack, pydantic, pyyaml, rich, httpx and obstore (flyte).
  Using them is a label-stability risk, because `envs.py` pins exact versions on purpose (`bench/envs.py:3-7,21-22`).
- **Python 3.13 stdlib has no `compression.zstd`** (that module arrived in 3.14).
- **Precedent for an import test.** `tests/test_bench_private.py:33-34` (`IMAGE_MODULES`) and `:80-94` walk the
  harness AST and allow only stdlib plus the pinned libraries.
- **New libraries.** A new library (for example Pillow, lightgbm or h5py) means a new image pin, which per
  `bench/envs.py:21` should be "a new release partition, never in place".

### 3.2 Harnesses and how labels are measured

| harness | code path | memory | CPU | GPU |
|---|---|---|---|---|
| mem (`bench/measure.py`) | `exec` of the harness in `python -c` (`:145-162`). **The workload is exec'd, not imported, so process pools cannot pickle module functions.** | `os.wait4` ru_maxrss of the child (`:264-269`): the largest process among the child and the descendants it waited for, not the sum. A 20 ms RSS sampler gives t_peak and the guard kill | `(utime+stime)/wall` mean (`:270,284`) | — |
| cpu (`bench_cpu/measure.py`) | `importlib` of `workload.py` (`:37-52`): module-level helpers work, so process pools pickle | ru_maxrss as above (`:203`). **No memory guard** | 1 s cumulative series from the cgroup `cpu.stat`. In pair (shared) mode it comes from the psutil process tree, which keeps exited children (`TreeCpu`, `:74-99`; `:153`). Label = busiest 15 s sliding window (`bench_cpu/grid.py:51-64`) | — |
| gpu (`bench_gpu/measure.py`) | importlib (`:37-60`); CUDA OOM marks the run censored (`:47,197`) | — | mean_cpu_cores is recorded but not labelled | NVML `memory.used` and util every 0.5 s (`:63-80,145`). Peak = sum of per-GPU peaks minus extra contexts (`:113-142`). Runs with device total >= 95% are dropped (`fills_device`, `bench_gpu/dataset.py:96`). `torch_max_allocated_mib` is now kept (`:79-81`) |

- **Thread floor.** Every harness sets `OMP/OPENBLAS/MKL_NUM_THREADS=1` (`bench/measure.py:205-212`). Code that wants
  more must set it in a preamble before the import (`Task.preamble`, `bench/workloads.py:93`), and the k8s twin
  manifest carries the floor (`bench_all/k8s.py:101,302`).
- **Input preparation.** Inputs are written in a separate child before the run (`prepare_inputs`,
  `bench/measure.py:215-224`), in chunks of 4M cells (`:36`). Prep memory and CPU are not attributed to the workload.
  `input_bytes = os.path.getsize`.
- **Where it runs.** The workload runs in a temp dir that is also its cwd (`tempfile.TemporaryDirectory`), so any
  output a family writes lands on the pod's ephemeral disk.
- **No network.** Nothing enforces it, but every input is a local path from `prepare_inputs`. `io_bound` fakes an API
  with `time.sleep` (`bench_cpu/workloads.py:300`). There are no secrets and no egress assumptions in the measure envs.
  A family must not fetch anything: labels would depend on the network.

### 3.3 Inputs: generation and description

- **Specs** (`bench/workloads.py:43-72`).
  - Table: `{"name", "fmt": parquet|csv|jsonl, "rows", "scales", "columns": [{name, kind: f64|f32|i64|i32|cat|str|text, distinct?, len?, words?, vocab?}]}`.
  - Array: `{"name", "fmt": "npy", "shape", "dtype", "scales", "high"?}`.
- **Writers** (`bench/measure.py:42-138`).
  - f64/f32 are standard normal. Ints are uniform in [0, distinct). `cat` is a pyarrow dictionary array. `str` is
    fixed-length random a-z. `text` is Zipf(1.3) word ids. npy uint8 is uniform, npy ints are in [0, high), npy
    floats are normal.
  - **No nulls, skew, timestamps, nested data, compression options or images.**
  - Adding any of these means editing `bench/measure.py`, which is in every corpus cache key (`bench/versioning.py:39,47,49`:
    `_CORPUS`, `_CPU_CORPUS` and `_GPU_CORPUS` all hash `measure` and `workloads`). Editing it changes the mem, cpu and
    gpu corpus cache versions. H-2 avoided this: all its code is in a new module, and it has its own
    `MEASURE_CACHE = flyte.Cache(..., "h2-measure-shm-v1")` (`bench_private/stations.py:56`).
- **`scale_input`** (`bench/workloads.py:63-72`).
  - It scales only rows or the leading dimension, with floors of 64 rows and 16 for npy.
  - `scales=False` pins a table, for example a dimension table.
  - Size factors: mem 0.25-4x over 3 runs; cpu and gpu 0.5-2x over 2 runs; priv disjoint bands (`SIZE_BANDS`).
- **`describe_input`** (`bench/workloads.py:720-743`) is what a model sees.
  - parquet: size, rows and schema. csv: size and header. jsonl: size and first-record keys. npy: shape and dtype.
  - Clipped to 1,600 characters (`bench/prompting.py:27`).
  - The code must never contain row counts as literals (`tests/test_bench.py:103-110`).
- **Prompt budget.** LM prompts are 2,048 tokens (`bench_all/stations.py:88`) or 3,072 (g8/g9/g15), truncated from the
  left (`bench/llm_arms.py:115`). Code plus manifest plus history must fit, or the start of the code is cut.

### 3.4 Pod shapes, concurrency and time budgets

| harness | pod | concurrency | per-run timeout | shard |
|---|---|---|---|---|
| mem pass 1 | 12 CPU / 24Gi / 80Gi disk, spot (`bench/envs.py:82-88`) | 4 workloads per pod, guard (24Gi-3Gi)/4 = **5,376 MiB** (`:74-79`) | 900 s (`bench/stations.py:80`) | 60 runs, max_runtime 3,600 s, retries 3 (`:112`) |
| mem pass 2 | 3 CPU / 24Gi / 60Gi, on demand (`bench/envs.py:90-95`) | 1, guard 24Gi-4Gi = **20,480 MiB** (`:80`) | 900 s | 8 runs, 4 h (`bench/stations.py:119`) |
| cpu single | 9 CPU / 14Gi / 40Gi, spot (`bench_cpu/envs.py:17-23`, `grid.MEASURE_POD_CPU`=9) | 1 | 400 s (`bench_cpu/measure.py:143,208`) | 3 runs, 1,200 s, retries 3 (`bench_cpu/stations.py:86`) |
| **cpu pair (big-1, H-2: the template)** | 15 CPU / 24Gi / 60Gi, spot; H-2 adds `shm="auto"` (`bench_cpu/envs.py:29-35`; `bench_private/stations.py:54`) | 2 slots x 7 pinned cores (`SLOT_CORES`, `bench_cpu/measure.py:105`); pools <= 6 | 400 s | 8 runs (cpu) or 6 runs (H-2), max_runtime 1,200 s (cpu) or 1,800 s (H-2), retries 3-4 (`bench_cpu/stations.py:100`; `bench_private/stations.py:45-46,69`) |
| gpu T4 | 3 CPU / 13Gi / T4:1 / 60Gi, shm auto, on demand (`bench_gpu/envs.py:36-41`) | 1 per GPU | 900 s (`bench_gpu/measure.py:145`) | 3-6 runs, 1,800 s, retries 2 (`bench_gpu/stations.py:99`) |
| gpu ladder | L40s:1 6/44Gi; L4:4 44/160Gi; T4:8 88/320Gi; L40s:4 44/320Gi (`bench_gpu/envs.py:43-71`) | per-GPU or whole | 900 s | `_climb` (`bench_gpu/stations.py:160-196`) |

- **Practical memory ceiling for a cpu-harness family.**
  - The pair pod is 24Gi shared by two workloads plus the harness, and there is no per-process guard.
  - A workload that goes past roughly 10-11 GiB can OOM-kill the pod and take the other slot's runs with it. The shard
    is retried and then recorded as "shard lost".
  - Design peaks at 10 GiB or less. Keep the 2x run below that too.
- **Ceiling for the mem harness.** Pass-2 runs above 20 GiB stay censored and are unusable (`bench/dataset.py:123-125`).
- **Memory grid** (`bench/grid.py:19-22`): 256Mi ... 64Gi, a half-power-of-two ladder. A k8s-2 row whose
  `need_mib = (peak+70)*1.05` exceeds 64Gi is unusable (`bench_all/dataset.py:94-95`). tmpfs Job twins add the staged
  input bytes, so big inputs push twins over the top.
- **CPU grid** (`bench_cpu/grid.py:11`): 0.25 ... 8 cores, top cell 8. The pinned slot caps measurable peaks at 7
  cores, so pools should stay at 6 or less (`tests/test_bench_cpu.py:225-240`, `tests/test_bench_private.py:97-102`).
- **GPU grid** (`bench_gpu/grid.py:29`): 1 ... 176 GiB, over devices T4 15, L4 22, A10G 22, L40S 44, 4xL4 88, 8xT4 120
  and 4xL40S 176 (`:44-52`).
- **GPU ladder that actually schedules.**
  - T4 admits within minutes, and it is on demand only: there is no spot T4 pool, so an interruptible T4 never
    schedules (CLAUDE.md).
  - Single L40S admits slowly. It was the fallback that measured 1,324 big-2 runs.
  - 4xL4 never scheduled in big-2 (all 118 shards timed out). The round-25 review says "4xL4 never scheduled".
  - 8xT4 is bounded by 5 g4dn.metal nodes (229 of 459 shards timed out).
  - 4xL40S scheduled 6 of 497 shards.
  - L4:1 is admitted in about 20 minutes on a good day.
  - Sources: `research_log/2026-10-26-round-21-gpu-big-2-hybrids.md:53-56,62-67`;
    `research_log/2026-12-01-round-25-methodology-review.md:109`;
    `research_log/2026-12-02-round-25-g1-g2-g12.md:78`.
  - **Realistic target: a GPU family whose peaks fit a T4 (<= 15 GiB), with a tail to 44 GiB (L40S).** Multi-GPU peaks
    end up censored. A10G took 19 minutes in the probe.
  - The T4 pod's host RAM is about 13 GiB. In big-2, 48 runs lost their whole shard to a pod OOM
    (`round-21:56`), so keep GPU-family host memory well under 13 GiB.
- **CPU capacity.** About 30 concurrent actions per project. The spot c5.4xlarge pool sat at max node group size for
  most of H-2 (about 1 shard per minute, 509 minutes for 3,500 runs; `research_log/2026-12-03-round-25-h2-private-holdout.md:63`).
  Budget about 0.15 min of wall time per run in pair mode.
- **Time budget.** A cpu or priv family must read `TIME_BUDGET_S` from the environment and loop with
  `while time.monotonic() - t0 < TIME_BUDGET_S:` (`tests/test_bench_private.py:105-108`, `tests/test_bench_cpu.py:211-214`).
  One pass must not overrun the budget badly: the 400 s run timeout, plus 6 runs per shard against 1,800 s.

### 3.5 Code shape required by the rest of the pipeline

- **Task.** A family returns `{"func_name", "imports", "body", "inputs", "knobs", "preamble"?, "helpers"?}`. Module-level
  helpers are needed for process pools (`bench_private/workloads.py:455-456`). A `Family(name, driver, make, packages,
  size_range)` entry goes in FAMILIES (`bench/workloads.py:99-108`).
- **Rendering.** `render_task` and `render_harness` (`bench/workloads.py:687-706`) must produce identical body lines
  (`tests/test_bench.py:93-100`).
- **k8s twin.** `module_code` and `manifest` must parse for every staging (`tests/test_bench_k8s.py:36-56`).
- **CUDA tokens.**
  - A CPU family's code must contain none of `CUDA_TOKENS` (`bench_all/features.py:19`).
  - A GPU family's code must contain one: `rules` asks for a GPU exactly when they appear
    (`tests/test_bench_all.py:139-146`).
  - No code may contain `K8S_TOKENS` (`bench_all/features.py:23`; `tests/test_bench_private.py:90-94`).
- **Pool declarations.** Declare pools in forms `bench_cpu/features.declared_pools` reads
  (`bench_cpu/features.py:29-38`): `n_jobs=`, `max_workers=`, `SET threads = `, `set_num_threads(`, `limits=`,
  `set_cpu_count(`, `NUM_THREADS"] = "`, `MAX_THREADS"] = "`.
- **Names.** Run ids are prefixed by source (`bench_all/dataset.py:60-61`). Task ids carry a per-bench salt (`cpu:`,
  `gpu:`, `private:`), so a new bench needs its own salt and a distinct `source` or prefix.

---

## 4. Quality checks used for k8s-2 and H-2

### 4.1 Generator and code checks

| check | file:line |
|---|---|
| every family's task and harness compile (6-12 seeds) | `tests/test_bench.py:93`, `tests/test_bench_cpu.py:51`, `tests/test_bench_gpu.py:38`, `tests/test_bench_private.py:73` |
| the code an arm reads is the code that runs (body lines in both renders) | `tests/test_bench.py:98-100` |
| no input size as a literal in the code | `tests/test_bench.py:103-110` |
| csv and jsonl descriptions expose no row count | `tests/test_bench.py:113-121` |
| only image modules imported, and no CUDA or K8S tokens in CPU code | `tests/test_bench_private.py:33-34,80-94` |
| pools fit a pinned slot (<= SLOT_CORES-1) | `tests/test_bench_private.py:97-102`; `tests/test_bench_cpu.py:225-240` |
| every family reads `TIME_BUDGET_S` and loops on it; the env var is unset in tests | `tests/test_bench_private.py:105-108`; `tests/test_bench_cpu.py:211-214` |
| profile constants match big | `tests/test_bench_private.py:158-160`; `tests/test_bench_gpu.py:212` |
| real end-to-end run through the harness (2% inputs, 1 s) | `tests/test_bench_private.py:111-119`; `tests/test_bench_cpu.py:182-189`; `tests/test_bench_gpu.py:165-169` (CPU fallback) |
| process tree keeps exited pool workers' CPU | `tests/test_bench_cpu.py:242-252` |
| pinned slots are disjoint | `tests/test_bench_cpu.py:255-260` |
| token ids stay < `high` (vocab) | `tests/test_bench_gpu.py:147-157` |
| GPU-specific guards: outputs on device bounded; grad-on inference detaches | `tests/test_bench_gpu.py:201,217` |
| every family renders a Job for every staging | `tests/test_bench_k8s.py:36-56` |
| generation is deterministic | `tests/test_bench_private.py:65-69` |
| pre-registered sizes (>= 250 tasks, >= 2 runs, size ratio >= 1.35, unique run ids, split) | `tests/test_bench_private.py:48-62` |
| no lazy relative imports (the bundler ships only static imports) | `tests/test_bench.py:296-313`; `tests/test_bench_cpu.py:167` |
| cache versions hash only shipped modules | `tests/test_bench_all.py:228-240` |

### 4.2 Leakage (hidden knobs, family and measurements must not change features or prompts)

- mem: `tests/test_bench.py:147-152` (features) and `:155-162` (prompt). They poison `knobs_json`, `family`,
  `peak_rss_mib`, `required_mib`, `label_mem_idx`, `avg_cores` and `memory_driver`.
- cpu: `tests/test_bench_cpu.py:84-89`.
- gpu: `tests/test_bench_gpu.py:102-107`.
- joint: `tests/test_bench_all.py:101-106`, which also asserts the feature names.
- **Gap.** None of these tests catches the family name baked into `task_code` (`TaskEnvironment(name=...)`) or into the
  Job manifest (§1 note). A new family should use a neutral env name, or the tests should be extended.
- Split hygiene: splits are by task (`tests/test_bench.py:125-129`; `tests/test_bench_cpu.py:76-81`); held-out families
  are only `ood` (`tests/test_bench.py:132-134`; `tests/test_bench_gpu.py:110-112`); history holds only earlier runs
  (`tests/test_bench.py:137-144`).
- Twins: twins pair up and keep their split (`tests/test_bench_k8s.py:100`).

### 4.3 Vocabulary and fingerprint

- `research_log/2026-12-01-round-25-review/probes/e_vocab.py:1-53` is a probe, not a test.
  - A family's core tokens are AST names, attributes, kwargs and short string constants present in >= 20% of its tasks,
    minus a stop list (`:15-27`).
  - It reports the share of core tokens shared with any other family and with training families, the number of
    function names per family, and per-family unique tokens.
  - It covers only mem, cpu and gpu. Extend it to the new module.
- **`check_vocab` does not exist in code.** It is only proposed: >= 95% core-token overlap for compositional holdouts,
  `research_log/2026-12-01-round-25-methodology-review.md:412,422,706`.
- The kNN-novelty gate AUROC (> 0.99 on held-out families) is computed in G-15 (`bench_all/g15.py`; README row
  2026-12-03), with a target of AUROC <= 0.7 (D-5).

### 4.4 Usable and ok filters (failure handling)

- mem `usable` means ok and not censored (`bench/dataset.py:123-125`). GPU rows with `fills_device` are also dropped
  (`bench_gpu/dataset.py:96`).
- Joint rows (`bench_all/dataset.py:66,92-95`): `ok = ok and not censored and not fills_device`. A cpu row with
  `peak_rss_mib == 0` is not ok. A row whose need is above 64Gi is not ok. `by_split` keeps only usable rows (`:113-122`).
- History: only successful earlier runs enter it (`bench/dataset.py:112`, `bench_cpu/dataset.py:101`,
  `bench_gpu/dataset.py:118`). Caveat E8 in the methodology review: Job URIs still carry `run-{k}`.

### 4.5 Failure accounting

- Each station's `_measure_one` catches prep errors as results, not crashes (`bench/stations.py:77-85`,
  `bench_cpu/stations.py:73-80`).
- Measurement raises if more than 10% of shards are lost (`bench/stations.py:152-155`, `bench_cpu/stations.py:122-123`).
- The H-2 driver records lost shards instead of raising (`bench_private/stations.py:63-90`), and `summary()` reports
  counts and the top 12 errors by family (`:101-110`).
- The H-2 log ledger shows how a failure count is reported (`research_log/2026-12-03-round-25-h2-private-holdout.md:61-63,94-96`).
  - 38 of 3,500 failures, all sqlite_query.
  - Pilot 26/28, caused by `/dev/shm` SIGBUS. The fix was `shm="auto"` and a new cache version.
- D-5 target: under 5% unexplained failures, every failure kept with its reason
  (`research_log/2026-12-01-round-25-methodology-review.md:705`).

### 4.6 Pilots

- A pilot is 2 tasks per family (28 runs), not published and not scored (`private_corpus(tasks_per_family=2, publish=False)`,
  `bench_private/stations.py:113-134`). It runs before the full measurement.
- Bench pilots: `cpu_pilot` (`bench_cpu/stations.py:285`), `gpu_pilot` (`bench_gpu/stations.py:382`), and the mem
  `rsb-pilot-*` runs.
- Lessons from pilots:
  - float defaults for task inputs (rsb-pilot-2);
  - one step-count cut (rsb-pilot-3);
  - `shm` sizing (rt-private-pilot-1);
  - the ladder fallback (rsg-big2pilot-1).

### 4.7 Name collisions and sealing

- New families must not reuse an existing family name (`tests/test_bench_private.py:42-45`).
- Joint run ids are disjoint across sources (`tests/test_bench_all.py:65-72`).
- H-2 publishes only `rt-private-*` names (`bench_private/stations.py:96-97`).
- The scorer emits aggregates only (`tests/test_bench_private_score.py:112`).
- Generators are committed before any measurement, and no generator changes afterwards (H-2 log lines 17-21).
- Pre-registration is committed first (`research_log/2026-12-03-round-25-h2-preregistration.md`).

### 4.8 Row format

- Rows come out in the k8s-2 format: Flyte and Job twins, the four stagings, source `cpu`, split, history built the
  k8s-2 way, and no history after a failed first run (`tests/test_bench_private.py:130-155`).
- The pipeline is `bench_private/dataset.py:35-76`: generate, then `bench_cpu.dataset.attach_measurement` and
  `attach_history`, then `bench_all.dataset.unify_row(r, "cpu")`, then `with_k8s`. This is the reusable template.

---

## 5. Notes for a k8s-3 implementer

1. **Start from H-2's addendum template.**
   - Put generators in a new module (`bench_private/workloads.py`'s shape, with its own `_budget`, `_loop`,
     `SIZE_BANDS` and `make_task` salt).
   - Use `measure_cpu_pair_shard.override(..., resources=PAIR_RESOURCES with shm="auto", cache=<own version>)`.
   - Build rows with `unify_row(r, "cpu")` and `with_k8s`.
   - This touches no shared module, so no k8s-2 cache key changes.
2. **Known biases a new family inherits from the cpu harness unless the harness is changed.**
   - ru_maxrss counts the largest process only (A-M7).
   - mmap'd pages count (A-M6).
   - Page cache and written files are not counted (E9).
   - `t_peak_frac` is imputed at 0.5.
   - Data is uniform and stably compressible (A-M4).
3. **Highest-value gaps** (absent mechanisms that the image already supports):
   - writing output (parquet, csv or npy via pyarrow, polars, pandas or numpy);
   - joblib/loky process `n_jobs` and multiprocessing fork copy-on-write;
   - nested-parallelism oversubscription;
   - gzip/lzma/bz2-compressed CSV or JSONL inputs (needs a writer change, or the task can compress in a prep phase);
   - allocator retention and fragmentation with threads;
   - caches and leaks that grow with the budget;
   - DuckDB in training (spill, `COPY TO`);
   - scipy.linalg and spatial;
   - CPU-side torch inference and DataLoader workers;
   - skewed keys and nulls (needs a writer change).
4. **For GPU**, the image lacks scipy and HF. Keep peaks at or below 15 GiB (T4), with an L40S tail at most, and host
   RAM well under 13 GiB.
