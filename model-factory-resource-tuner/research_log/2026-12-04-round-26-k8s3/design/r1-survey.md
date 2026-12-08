# k8s-3 research round 1: external survey of batch-workload resource mechanisms

Date: 2026-12-04. Scope: candidate new task families for the resource-request
benchmark (memory, CPU cores, GPU device/memory) whose resource use comes from a
mechanism the benchmark does not cover yet. Web research only. No repository was
modified.

How to read this:
- **Evidence tags.** `[web]` means a URL fetched or surfaced by search in this
  round. `[docs]` means a well-known library documentation page cited from
  memory and not re-fetched this round, so spot-check it before quoting it in
  the paper. Claims with neither tag are my own engineering knowledge; treat
  them as hypotheses to confirm in a calibration run.
- **Score** = prevalence (1-5) x distinctness from the covered list (1-5),
  max 25. Distinctness asks whether the thing that sets the peak (or the core
  count, or GPU memory) is a new causal variable, not just a new library on an
  old mechanism.
- **Feasibility** assumes offline execution, synthetic data generated in-task,
  30-120 s, and either <=15 CPU / <=24 GiB, or one T4 16 GB / L4 24 GB.
  `NET` = needs network at task time. `WEIGHTS` = needs pretrained weights.
  `IMG` = needs a non-trivial image addition (system package, JVM, compiler,
  large wheel).

---

## 0. What the background literature says (framing for the paper)

- **Over-provisioning and OOMs are the norm, and memory is the hard part.**
  Google's Autopilot (EuroSys'20) reports 23% slack for autoscaled jobs vs 46%
  for manually sized jobs, and a 10x cut in jobs badly hit by OOM kills. It
  focuses on vertical memory scaling because that is under-reported. It
  records peak memory per 5-minute window with decaying history.
  [web] https://research.google/pubs/pub49174/ ;
  https://homepages.dcc.ufmg.br/~cunha/teaching/20221/cloudcomp/readings/10-readings/rzadca20autopilot.pdf
- **Batch tasks often under-request.** Analyses of the Alibaba 2017 trace
  report that about 80% of batch tasks use more memory than requested and about
  60% use more CPU. That figure comes from lecture slides and should be
  verified in the primary paper. Over-provisioning concentrates in long-running
  containers. [web] https://arxiv.org/pdf/1808.02919.pdf ;
  https://cs.gmu.edu/~yuecheng/docs/bigdata18-alibaba.pdf ;
  https://tddg.github.io/ds5110-spring23/assets/docs/lec11-alibaba-dc.pdf
- **History-only recommenders fail on new or short jobs.** This is the gap a
  source-code-aware predictor fills. VPA recommendations derive from past
  usage, so a single-run job gets nothing useful until it has already run
  (VERA, arXiv 2609.19936). GKE says short-lived or spiky jobs get poor
  recommendations, and that after an OOM it adds +20% or 100 MB.
  [web] https://arxiv.org/pdf/2609.19936 ;
  https://docs.cloud.google.com/kubernetes-engine/docs/concepts/verticalpodautoscaler?hl=en ;
  https://oneuptime.com/blog/post/2026-08-25-vpa-short-lived-jobs-cronjobs/view
- **Input-size-driven memory prediction for workflow tasks** is an active
  line: k-Segments and KS+ predict memory over time from input size and report
  38% less wastage. The benchmark's "inputs" axis maps directly onto this.
  Neither paper looks at source code.
  [web] https://arxiv.org/pdf/2311.08185 ; https://arxiv.org/pdf/2408.12290
- **Practitioners say pandas memory cannot be estimated from file size alone.**
  This motivates mechanism-level families.
  [web] https://pythonspeed.com/articles/estimating-pandas-memory ;
  https://pythonspeed.com/articles/estimating-memory-usage
- **Industry schedulers use the same strategy.** Snowflake's Snowpark uses
  historical-usage scheduling and names native code and input size as error
  sources. Nextflow/nf-core's de-facto policy is to retry on exit 137 with
  `memory * task.attempt`. Union shows catching `OOMError` and retrying with
  `.override()`. [web]
  https://www.snowflake.com/en/engineering-blog/deep-dive-into-historical-usage-based-scheduling-with-snowpark ;
  https://nf-co.re/docs/usage/troubleshooting/retries ;
  https://www.union.ai/blog-post/self-healing-agents-and-pipelines-adjust-infra-at-runtime-with-override
- **What runs on these orchestrators.** In the Airflow/Astronomer 2025 report,
  over 30% of 5+-year users run MLOps workloads and 13% run GenAI. Lyft runs
  more than 10k Flyte workflows. Freenome runs bioinformatics (cancer
  detection) on Flyte/K8s. Union lists geospatial (satellite and remote
  sensing) as a tutorial vertical. Spotify migrated financial reporting from
  Luigi to Flyte. nf-core genomics on K8s is a large community.
  [web] https://www.astronomer.io/images/state-of-airflow/The-State-of-Airflow-2025.pdf ;
  https://airflow.apache.org/blog/airflow-survey-2022/ ;
  https://flyte.org/case-study/flytes-kubernetes-native-workflow-engine-propels-freenomes-cancer-detection-research ;
  https://flyte.org/bioinformatics ; https://www.union.ai/docs/v2/flyte/tutorials/ ;
  https://www.union.ai/case-studies ; https://proceedings.scipy.org/articles/DDJJ4932

**Cross-cutting insight for the generator.** Several of the most important
mechanisms are not new workloads. They are environment or allocator effects
that multiply an existing family's footprint: glibc arenas, CoW refcount
touching, BLAS oversubscription against the cgroup quota, the torch caching
allocator, JAX preallocation, and Ray `/dev/shm` placement. They can be
modelled as orthogonal modifier knobs applied to covered families. That would
test whether the predictor reads environment variables and config, not just
algorithmic size. See section 4.

---

## 1. Ranked shortlist

| # | Candidate | Res. | Prev | Dist | Score | Flags |
|---|---|---|---|---|---|---|
| 1 | XGBoost `hist` (DMatrix vs QuantileDMatrix, max_bin, per-thread hist) | MEM/CPU | 5 | 4 | 20 | - |
| 2 | glibc malloc arena fragmentation under threads (MALLOC_ARENA_MAX) | MEM | 4 | 5 | 20 | - |
| 3 | Fork copy-on-access (refcount touching) in worker pools / DataLoader | MEM | 4 | 5 | 20 | - |
| 4 | Single-cell / sparse-matrix densification (scanpy `pp.scale`, `.toarray()`) | MEM | 4 | 5 | 20 | IMG (scanpy) |
| 5 | BLAS/OpenMP oversubscription vs cgroup CPU quota (nested parallelism) | CPU | 5 | 4 | 20 | - |
| 6 | LightGBM Dataset binning + histogram pool (row-/col-wise, num_leaves) | MEM/CPU | 5 | 4 | 20 | - |
| 7 | Categorical dense expansion (get_dummies / patsy formulas / pivot-unstack) | MEM | 5 | 4 | 20 | - |
| 8 | openpyxl Excel read/write (cell-object model; read_only/write_only) | MEM/CPU | 4 | 5 | 20 | - |
| 9 | Record linkage / fuzzy dedup: blocking-key skew -> candidate-pair explosion | MEM/CPU | 4 | 5 | 20 | - |
| 10 | MinHash-LSH near-duplicate detection (LLM data curation) | MEM/CPU | 4 | 5 | 20 | - |
| 11 | Unbounded caches / accumulation leaks (lru_cache(None), memo dicts) | MEM | 4 | 5 | 20 | - |
| 12 | XML/HTML tree parsing (ElementTree/lxml/BS4 full tree vs iterparse+clear) | MEM | 4 | 4 | 16 | - |
| 13 | Geospatial vector joins/overlays (shapely 2 STRtree, geopandas sjoin/overlay/buffer) | MEM/CPU | 4 | 4 | 16 | IMG (GEOS wheels ok) |
| 14 | Genomics k-mer counting / read parsing (distinct-item cardinality from error rate) | MEM | 4 | 4 | 16 | pysam optional |
| 15 | sklearn quadratic-memory estimators (pairwise_distances, DBSCAN, Agglomerative, silhouette) + working_memory | MEM | 4 | 4 | 16 | - |
| 16 | Ray local in a pod (object store sizing, /dev/shm fallback, worker procs) | MEM | 4 | 4 | 16 | IMG (ray) |
| 17 | Partitioned Parquet/dataset writes (open-writer buffers x partition cardinality) | MEM | 4 | 4 | 16 | - |
| 18 | GPU: XGBoost/LightGBM on CUDA (ELLPACK pages, QuantileDMatrix) | GPU | 4 | 4 | 16 | - |
| 19 | GPU: PyTorch caching-allocator fragmentation with variable shapes (expandable_segments) | GPU | 4 | 4 | 16 | - |
| 20 | GPU: JAX/XLA preallocation (75% default) and TF allow_growth | GPU | 3 | 5 | 15 | IMG (jax[cuda]) |
| 21 | GPU: GNN neighbor sampling (fanout^layers, power-law degree) | GPU/MEM | 3 | 5 | 15 | IMG (torch_geometric) |
| 22 | HF tokenizers fast batch + datasets.map (Rayon threads, padding, writer_batch_size, Arrow mmap/page cache) | MEM/CPU | 5 | 3 | 15 | tokenizer trained in-task |
| 23 | Video decode to frame tensors (PyAV/OpenCV; materialize all vs stream; decoder threads) | MEM/CPU | 3 | 5 | 15 | - |
| 24 | PDF text/layout extraction (pdfminer/pdfplumber/pypdf; per-page object trees) | MEM/CPU | 4 | 4 | 16 | synthetic PDFs via reportlab/fpdf2 |
| 25 | ONNX Runtime CPU inference (arena growth with dynamic shapes, intra/inter-op threads) | MEM/CPU | 4 | 4 | 16 | model exported in-task |
| 26 | Regex-heavy log/text parsing incl. catastrophic backtracking | CPU | 4 | 4 | 16 | - |
| 27 | Pandas dtype multipliers (object strings vs string[pyarrow] vs category) | MEM | 5 | 3 | 15 | - |
| 28 | GPU: diffusion UNet/VAE inference vs resolution (attention O((HW/64)^2), slicing/tiling) | GPU | 4 | 4 | 16 | random-init OK; real WEIGHTS optional |
| 29 | Per-series model fitting (many small statsmodels/ETS/ARIMA fits; statsforecast numba) | CPU | 5 | 3 | 15 | - |
| 30 | Bayesian MCMC (PyMC/NumPyro): trace storage chains x draws x deterministic shape | MEM/CPU | 3 | 5 | 15 | IMG (compiler for PyMC; NumPyro uses JAX) |
| 31 | pickle/joblib serialization peaks (protocol<5 copies, compress, mmap_mode load) | MEM | 4 | 4 | 16 | - |
| 32 | hashlib/checksum pipelines (GIL released only for >2047-byte buffers) | CPU | 3 | 5 | 15 | - |
| 33 | Numba JIT (compile-time RSS/CPU, parallel=True threading layer, cache=True) | CPU/MEM | 3 | 4 | 12 | - |
| 34 | Xarray + Dask chunked arrays (chunks x threads in flight, rechunk, to_zarr) | MEM | 3 | 4 | 12 | IMG (xarray, zarr) |
| 35 | PySpark local mode in a pod (JVM heap + off-heap + Python workers + Arrow batch) | MEM/CPU | 4 | 3 | 12 | IMG (JVM, ~300 MB) |
| 36 | Audio decode + resample + spectrogram (dtype promotion, n_fft x frames) | MEM/CPU | 3 | 3 | 9 | partial overlap with FFT filtering |
| 37 | Reference cycles + GC thresholds (gc.disable, __del__, cyclic graphs) | MEM | 3 | 4 | 12 | - |
| 38 | GPU: ViT/patch-count attention scaling and SDPA backend choice on T4 vs L4 | GPU | 3 | 3 | 9 | - |
| 39 | GPU: CLIP-style contrastive training (B x B logits; batch-size-driven loss memory) | GPU | 3 | 3 | 9 | - |
| 40 | Large-image decode (PIL draft/reduce, MAX_IMAGE_PIXELS, tiled TIFF, pyvips streaming) | MEM | 3 | 3 | 9 | overlaps image batch |
| 41 | GPU: vLLM-style offline batch inference (gpu_memory_utilization preallocation) | GPU | 4 | 2 | 8 | WEIGHTS (random-init dir workable), IMG (vllm) |
| 42 | External merge sort with user buffer (heapq.merge of spilled runs) | MEM | 2 | 3 | 6 | - |

(Agentic, RL and other modern candidates are ranked in section 6.1. The
merged recommendation is in section 6.5 and supersedes the list below.)

My suggested first wave from this table alone (top 12, mixed resources): 1, 2, 3, 4, 5, 7, 8, 9, 10,
19, 21, 23. That set adds four new memory mechanisms that are invisible to
input-size scaling (arenas, CoW, leaks, densification), one new CPU mechanism
(oversubscription), and two GPU mechanisms not tied to model size (allocator
fragmentation, fanout explosion).

---

## 2. Candidate details

### 1. XGBoost `hist` training (CPU)
- **Domain and prevalence:** Gradient-boosted trees are the default tabular
  model in industry (credit, churn, ranking, ETA). The XGBoost docs and the
  NVIDIA blog have whole sections on OOM and memory classes.
  [web] https://xgboost.readthedocs.io/en/latest/tutorials/external_memory.html ;
  https://xgboost.readthedocs.io/en/stable/gpu/ ;
  https://discuss.xgboost.ai/t/memory-overflow-in-python-cv/3011
- **Mechanism:**
  - Building a `DMatrix` copies the input into XGBoost's own CSR. A pandas
    float64 frame passes through a float32 conversion first, so the peak is
    roughly input + float32 copy + CSR.
  - `QuantileDMatrix` sketches the quantiles and stores only quantized bin
    indices (uint8 if max_bin <= 256), skipping the full copy.
  - Histogram buffers scale as n_threads x nodes x features x bins x 2 x 8 B.
    With `grow_policy=lossguide` and large `max_leaves`, the cached histograms
    grow with the number of leaves.
  - `xgb.cv` builds per-fold copies.
- **Libraries and feasibility:** `xgboost` wheel. Offline. Synthetic
  `make_classification`-style data with 1e6 x 100 trains in 30-90 s on 8-15
  cores.
- **Knobs:**
  - DMatrix vs QuantileDMatrix (vs ExtMemQuantileDMatrix)
  - input type: pandas float64, numpy float32, scipy CSR with density d
  - `max_bin` 16..1024
  - `max_depth` vs `lossguide` + `max_leaves`
  - `nthread`
  - `xgb.cv` nfold
  - `subsample`
  - feature count vs row count

### 2. glibc malloc arena fragmentation with many threads
- **Domain and prevalence:** Any multithreaded Python service or batch job
  that allocates medium-sized objects per thread (ThreadPoolExecutor ETL,
  boto3 downloads, Arrow/pandas in threads). This is a frequent "memory leak
  that isn't" report.
  [web] https://dev.to/sondar4/your-memory-leak-might-be-standard-python-behavior-484o ;
  https://discuss.python.org/t/memory-leak-when-using-concurrent-futures-threadpoolexecutor-with-glibc-but-possibly-not-with-jemalloc/108311 ;
  https://devcenter.heroku.com/articles/tuning-glibc-memory-behavior ;
  https://developers.redhat.com/blog/2017/03/02/malloc-internals-and-you
- **Mechanism:**
  - glibc creates up to 8 x ncores arenas on 64-bit. Freed chunks stay in each
    thread's arena and are not returned to the OS unless the top of the heap is
    free.
  - RSS therefore approaches threads x per-thread high-water mark, even though
    live data is small.
  - The cgroup counts RSS, so the pod can OOM while tracemalloc shows little.
  - Allocations above `M_MMAP_THRESHOLD` (dynamic, 128 KiB up to 32 MiB) bypass
    arenas. The allocation size distribution is therefore a key variable.
- **Libraries and feasibility:** stdlib threads + bytes/bytearray/numpy
  allocations of 10 KB-10 MB. Fully offline. Seconds to minutes.
  `LD_PRELOAD` jemalloc needs `libjemalloc2` in the image (optional arm).
- **Knobs:**
  - `MALLOC_ARENA_MAX` env (1, 2, unset)
  - thread count
  - allocation size mix (just below vs above mmap threshold)
  - object lifetime interleaving (long-lived small objects pinning arenas)
  - `ctypes` `malloc_trim(0)` calls
  - `MALLOC_TRIM_THRESHOLD_`

### 3. Fork copy-on-access in worker pools and DataLoader workers
- **Domain and prevalence:** PyTorch DataLoader with `num_workers>0` over a
  Python-list dataset. multiprocessing.Pool over a big global dict.
  Gunicorn-style prefork. PyTorch issue #13246 is one of the most-referenced
  memory issues. [web] https://www.github.com/pytorch/pytorch/issues/13246 ;
  https://discuss.pytorch.org/t/num-workers-in-dataloader-will-increase-memory-usage/28522
- **Mechanism:**
  - Reading a Python object writes its refcount, which dirties the page and
    forces a CoW copy in each forked child.
  - A list/dict of N small objects is gradually duplicated per worker. Total
    approaches (1 + workers) x structure size, growing over the epoch.
  - A numpy/arrow buffer has a single header and stays shared.
  - Python 3.14 changed the Linux default start method to `forkserver`
    [docs: https://docs.python.org/3/library/multiprocessing.html]. Under
    spawn/forkserver, children re-import or receive pickled copies instead: a
    different and larger-up-front footprint.
  - `gc.freeze()` before fork avoids GC-induced copying.
- **Distinctness:** Process pools are covered, but there the data shape
  (Python objects vs contiguous buffer) does not change the result. Here it is
  the causal variable. Peak also depends on how much of the structure each
  worker touches.
- **Feasibility:** stdlib + numpy (+ torch DataLoader optionally). Offline,
  30-60 s.
- **Knobs:**
  - container type: list of dicts vs list of tuples vs numpy structured vs
    pyarrow table
  - workers
  - start method
  - fraction of items each worker touches
  - `gc.freeze()`
  - `persistent_workers`

### 4. Sparse-to-dense densification (single-cell and generic sparse ML)
- **Domain and prevalence:** Single-cell RNA-seq (scanpy/anndata) is a staple
  of computational biology pipelines (Freenome-type bio shops, nf-core
  scrnaseq). Generic: `X.toarray()`, `StandardScaler()` on sparse with
  `with_mean=True` (raises an error), `np.asarray(sparse)`, `pd.SparseDtype`
  to dense.
  [docs] https://scanpy.readthedocs.io/en/stable/generated/scanpy.pp.scale.html ;
  [web] https://flyte.org/bioinformatics
- **Mechanism:**
  - A counts matrix of cells x genes at 2-10% density occupies about
    nnz x 12 B in CSR.
  - `sc.pp.scale` (zero-centering) densifies it to cells x genes x 4/8 B. With
    50k cells x 20k genes that is 4-8 GB, a 10-50x jump at one line.
  - HVG subsetting before scaling (`n_top_genes`) shrinks the dense width.
  - PCA with `zero_center=False` or the sparse-aware arpack path avoids the
    densification.
- **Feasibility:** scanpy + anndata add about 150 MB of wheels (numba,
  umap-learn, pynndescent). A lighter variant needs only scipy + sklearn
  (`TruncatedSVD` vs `PCA` on `.toarray()`). Synthetic negative-binomial
  counts.
- **Knobs:**
  - density
  - cells, genes
  - `n_top_genes` subset before vs after scale
  - `zero_center`
  - dtype float32/64
  - `sc.pp.neighbors` n_neighbors
  - sparse-aware vs dense PCA

### 5. BLAS/OpenMP oversubscription against the cgroup CPU quota
- **Domain and prevalence:** Ubiquitous. numpy/scipy/torch/sklearn inside
  joblib/multiprocessing in a pod with `limits.cpu` < node cores.
  [web] https://scikit-learn.org/stable/computing/parallelism.html ;
  https://sysdesign-wiki.pages.dev/concepts/omp-num-threads-container-misconfiguration/ ;
  https://www.clearlinux.org/node/31695.html ;
  https://discuss.pytorch.org/t/performance-collapse-under-high-concurrency-cpu-inference-thread-oversubscription/224189
- **Mechanism:**
  - OpenBLAS/MKL/OpenMP size their pools from the host's core count, not the
    CFS quota. (`os.cpu_count()` returns host cores; Python 3.13 added
    `os.process_cpu_count()`, which honours affinity but not quota.)
  - With P processes x T threads > quota, CFS throttling inflates wall time.
    Requesting more cores makes it faster; it does not reduce usage.
  - Memory also scales: each OpenBLAS thread has per-thread buffers (about
    32-64 MB with some builds), and each process duplicates them.
  - joblib's loky backend caps child BLAS threads, but
    `multiprocessing.Pool` does not.
- **Distinctness:** The covered BLAS, thread-pool and process-pool families
  presumably have well-set thread counts. This family is about the
  interaction, and the right answer depends on env vars the code may or may
  not set.
- **Feasibility:** numpy + threadpoolctl. Offline.
- **Knobs:**
  - `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` set or unset
  - `threadpool_limits` context
  - outer pool type (loky vs multiprocessing vs threads)
  - outer n_jobs
  - matrix size (small matrices: overhead-dominated; big: compute-bound)
  - `torch.set_num_threads`

### 6. LightGBM Dataset construction and histogram pool
- **Domain and prevalence:** Same tabular niche as XGBoost; dominant in
  Kaggle-derived production code.
  [web] https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Dataset.html ;
  https://seanslma.github.io/maki/ML/LightGBM/Memory ;
  https://charleslow.github.io/notebook/book/gradient_boosting.html
- **Mechanism:**
  - Binning keeps raw data until `construct()` unless `free_raw_data=True` and
    the caller drops its reference.
  - Bin mappers come from `bin_construct_sample_cnt` rows.
  - The histogram cache is about 20 B x num_leaves x features x bins, capped by
    `histogram_pool_size`.
  - `force_row_wise` allocates per-thread histogram copies (memory scales with
    threads); `force_col_wise` does not.
  - Categorical features with high cardinality add bins.
  - `two_round` loading from file avoids holding the text.
- **Feasibility:** `lightgbm` wheel (bundles OpenMP). Offline.
- **Knobs:**
  - `max_bin`
  - `num_leaves`
  - `histogram_pool_size`
  - `force_row_wise` / `force_col_wise`
  - `num_threads`
  - `free_raw_data` + `del X`
  - categorical cardinality
  - `bin_construct_sample_cnt`

### 7. Categorical dense expansion (one-hot / design matrices / wide pivots)
- **Domain and prevalence:** Econometrics, A/B and causal analysis
  (statsmodels/patsy/formulaic formulas `y ~ C(store) * C(week)`), feature
  engineering (`pd.get_dummies`), reporting pivots (`pivot_table`,
  `unstack`). Very common in analytics DAGs.
- **Mechanism:**
  - Peak is rows x (sum of levels, or product of levels for interactions) x
    8 B. It is set by cardinality, not row count.
  - `unstack`/`pivot` produce a dense (index levels) x (column levels) array
    whose size depends on the product of unique values. A sparse long table
    with 1% fill becomes 100x larger.
  - `get_dummies(sparse=True)` and `OneHotEncoder(sparse_output=True)` avoid
    this.
  - statsmodels OLS then builds X'X (k x k) and the pinv/QR of X (n x k
    copies).
- **Feasibility:** pandas, statsmodels (patsy or formulaic), sklearn.
  Offline, fast.
- **Knobs:**
  - number of categorical columns and their cardinalities (Zipf vs uniform)
  - interaction terms
  - sparse flag
  - dtype (uint8 vs float64 dummies)
  - fill ratio for pivots
  - `drop_first`

### 8. Excel workbook read/write with openpyxl
- **Domain and prevalence:** Enterprise finance and reporting DAGs (Spotify's
  Flyte use is financial reporting [web]
  https://www.union.ai/case-studies). `pd.read_excel` and `df.to_excel`
  default to openpyxl.
- **Mechanism:**
  - openpyxl materializes a Cell object per cell. The openpyxl docs warn that
    memory use is about 50x the file size [docs:
    https://openpyxl.readthedocs.io/en/stable/performance.html].
  - `read_only=True` streams rows. `write_only=True` streams writes.
  - Styles, merged cells and shared strings add overhead.
  - CPU is pure-Python, single core.
  - Alternatives: `python-calamine` (Rust) or xlsxwriter
    `constant_memory=True`.
- **Feasibility:** openpyxl, xlsxwriter, (python-calamine). Generate the
  workbook in-task. 1e5-1e6 cells fits 30-120 s.
- **Knobs:**
  - rows x cols
  - `read_only` / `write_only`
  - engine (openpyxl / calamine / xlsxwriter `constant_memory`)
  - shared-string ratio
  - number of sheets
  - styles per cell

### 9. Record linkage / fuzzy deduplication with blocking
- **Domain and prevalence:** Customer master data, healthcare, government
  statistics (Splink is used by UK government departments), product catalog
  matching.
  [web] https://arxiv.org/html/2504.04266v4 ; https://uwaterloo.ca/networks-lab/node/5
- **Mechanism:**
  - Candidate pairs total sum over blocks of b_i^2 / 2. A skewed blocking key
    (e.g. a common surname) dominates.
  - The same row count can therefore produce 10^5 or 10^9 pairs depending on
    the key's Zipf exponent.
  - The pair index (MultiIndex of int64) plus comparison feature vectors set
    memory. String similarity (rapidfuzz, C++, releases the GIL) sets CPU.
  - `rapidfuzz.process.cdist` returns an n x m float32 matrix and is parallel
    with `workers=-1`.
- **Feasibility:** `rapidfuzz`, `recordlinkage` (or plain pandas). Splink
  needs DuckDB, which is covered as an engine but not this mechanism.
  Synthetic names via Faker (pure Python, offline) or random tokens.
- **Knobs:**
  - blocking key choice
  - key Zipf exponent
  - blocks capped (`max_block_size`)
  - `cdist` vs `extract` with `score_cutoff`
  - `workers`
  - dtype (uint8 scores)
  - number of comparison fields

### 10. MinHash-LSH near-duplicate detection
- **Domain and prevalence:** LLM pre-training and fine-tuning data curation
  (NeMo Curator, datatrove, text-dedup), web-crawl cleaning. Now a very common
  batch job. NeMo Curator has a dedicated memory-management page.
  [web] https://docs.nvidia.com/nemo/curator/latest/reference/infra/memory-management.md
- **Mechanism:**
  - Signatures take docs x num_perm x 8 B (uint64), or 4 B with a uint32 hash.
  - The LSH index is a dict per band of Python bytes, list[key]: Python object
    overhead per doc per band.
  - The number of buckets depends on the duplicate rate. CPU goes to shingling
    and hashing (numpy-vectorized permutations in datasketch).
  - Union-find for clustering grows with the number of duplicate pairs.
- **Feasibility:** `datasketch` (pure Python + numpy). Synthetic docs with an
  injected near-dup fraction. Offline.
- **Knobs:**
  - num_perm
  - bands x rows
  - shingle size (char vs word n-grams)
  - duplicate fraction
  - docs
  - in-memory vs Redis-free storage
  - batch insert (`MinHashLSH.insertion_session`)

### 11. Unbounded caches and accumulation leaks
- **Domain and prevalence:** Generic but very common in "why does my
  long-running task OOM at 80%" reports: `@lru_cache(maxsize=None)` on a
  function with high-cardinality args, module-level memo dicts, appending
  results/DataFrames to a list then `pd.concat` at the end, closures and
  exceptions holding frames.
  [web] https://discuss.python.org/t/after-load-test-should-memory-return-to-baseline-or-stabilize-higher-how-to-tell-normal-behavior-from-a-leak/103796 ;
  https://medium.com/brexeng/debugging-and-preventing-memory-errors-in-python-e00be55e7cf2
- **Mechanism:**
  - Peak is proportional to the number of iterations x unique keys, not to the
    input size per step.
  - The end-of-run `pd.concat` of k frames needs sum(parts) + output
    (about 2x).
  - Time-integrated memory rises linearly. This is good for testing whether
    the predictor reasons about loop trip counts.
- **Feasibility:** stdlib. Offline.
- **Knobs:**
  - `maxsize`
  - key cardinality (repeat rate)
  - iterations
  - accumulate-then-concat vs streaming write
  - `cache_clear()` cadence
  - size of the cached value

### 12. XML/HTML tree parsing
- **Domain and prevalence:** Enterprise feeds, PubMed/MEDLINE XML, Wikipedia
  dumps, SEC filings, scraped HTML archives.
- **Mechanism:**
  - A full DOM (`ElementTree.parse`, `lxml.etree.parse`, BeautifulSoup)
    costs about 5-20x the file size. BeautifulSoup with `html.parser` is the
    worst: Python objects per tag and per NavigableString.
  - `iterparse` with `elem.clear()` and deleting previous siblings gives a
    constant footprint. Without `clear()`, iterparse still builds the whole
    tree (a classic bug).
  - CPU: lxml is C; BS4 is Python.
  [docs] https://lxml.de/parsing.html#iterparse-and-iterwalk
- **Feasibility:** stdlib + lxml + bs4. Generate XML in-task.
- **Knobs:**
  - parser (ET / lxml / bs4 `html.parser` vs `lxml`)
  - iterparse with or without clear
  - element count vs text size per element
  - attribute count
  - namespace use

### 13. Geospatial vector joins and overlays
- **Domain and prevalence:** Geospatial is a Union tutorial vertical [web]
  https://www.union.ai/docs/v2/flyte/tutorials/. Logistics, insurance and
  climate. Reported sjoin OOMs: 3M polygons x 1M points on 32 GB.
  [web] https://discourse.julialang.org/t/spatial-join-with-dataframes/93241 ;
  https://spatialworkflow.pages.dev/memory-errors-geopandas-large-files/ ;
  https://coolum001.github.io/sjoins.html ; https://geopandas.org/docs/reference/api/geopandas.sjoin.html
- **Mechanism:**
  - Build the STRtree (GEOS), then bulk-query pairs. The output size depends on
    the predicate and the overlap density (intersects vs within, or a buffered
    "dwithin").
  - Geometry memory scales with vertex count. `buffer(resolution=16)`
    multiplies vertices.
  - `overlay` produces fragments of the input and is CPU-heavy in GEOS.
    Shapely 2 vectorized ops release the GIL.
  - The `to_crs` reprojection copies coordinates.
- **Feasibility:** shapely>=2, geopandas, pyproj. Wheels bundle GEOS/PROJ;
  the PROJ grid network is not needed for basic EPSG transforms. Synthetic
  random points and polygons. Offline.
- **Knobs:**
  - n points, n polygons
  - vertices per polygon
  - predicate
  - buffer distance and resolution (controls pair count)
  - `sjoin` vs `overlay` vs `dissolve`
  - chunked join
  - CRS transform on or off

### 14. Genomics: k-mer counting and read parsing
- **Domain and prevalence:** nf-core genomics on K8s, Freenome on Flyte. OOM
  retry policies are standard practice there.
  [web] https://nf-co.re/docs/usage/troubleshooting/retries ;
  https://nextflow.io/blog/2023/a-nextflow-docker-murder-mystery-the-mysterious-case-of-the-oom-killer.html ;
  https://flyte.org/case-study/flytes-kubernetes-native-workflow-engine-propels-freenomes-cancer-detection-research
- **Mechanism:**
  - A Python `Counter`/dict of k-mer strings costs about 100+ B per distinct
    k-mer.
  - The number of distinct k-mers is driven by the sequencing error rate and k,
    not by the read count. Each error creates up to k novel k-mers.
  - Same input size with a different error rate gives a 10x memory difference.
  - A 2-bit-encoded numpy uint64 + `np.unique` path is about 16 B per k-mer.
  - BioPython `SeqIO.parse` makes a SeqRecord object per read; streaming keeps
    it bounded, `list(SeqIO.parse(...))` does not.
  - pysam BAM iteration is C-backed; pileup memory depends on depth.
- **Feasibility:** Biopython (pure Python wheel) or plain Python. pysam wheels
  exist for Linux and can write BAM in-task. Offline.
- **Knobs:**
  - k
  - error rate
  - read count and length
  - genome size (diversity)
  - Counter vs numpy encoding
  - canonical k-mers
  - streaming vs list
  - min-count filtering pass

### 15. sklearn quadratic-memory estimators
- **Domain and prevalence:** Clustering and segmentation jobs (customer
  segmentation, embedding clustering), silhouette-based k selection.
- **Mechanism:**
  - `pairwise_distances`, `silhouette_score`, and `AgglomerativeClustering`
    (without connectivity) allocate an n x n float64 array: 8 n^2 B, so 50k
    rows means 20 GB.
  - `DBSCAN` with a large eps stores neighborhoods (list of arrays): memory
    depends on density, not n.
  - `sklearn.set_config(working_memory=...)` chunks `pairwise_distances_chunked`.
  - `silhouette_score(sample_size=...)` caps the cost.
  - HDBSCAN (sklearn>=1.3) builds a mutual-reachability graph.
  [docs] https://scikit-learn.org/stable/modules/generated/sklearn.set_config.html
- **Distinctness:** "sklearn fit and ensembles" is covered, but n^2 and
  density-dependent neighborhood memory is new.
- **Knobs:**
  - n
  - estimator
  - eps / min_samples
  - `working_memory`
  - `sample_size`
  - `connectivity` (kNN graph)
  - `n_jobs`
  - float32 input

### 16. Ray in local mode inside a pod
- **Domain and prevalence:** Ray on K8s (KubeRay) and Ray Data batch
  inference. The Ray docs have an "avoid OOMs" guide, and Anyscale's Ray Data
  2.56 post addresses object store overestimation.
  [web] https://docs.ray.io/en/latest/data/how-to-avoid-ooms.html ;
  https://docs.ray.io/en/latest/ray-core/objects/object-spilling.html ;
  https://anyscale.com/blog/ray-data-256-updates ;
  https://discuss.ray.io/t/raylets-crazy-use-of-anon-rss-led-to-the-worker-pod-being-killed-by-the-system-oom/22484
- **Mechanism:**
  - The object store defaults to about 30% of the RAM Ray sees. It may read
    node RAM, not the cgroup limit, in some versions.
  - It lives in `/dev/shm`. A Docker/K8s default of 64 MiB shm makes Ray fall
    back to `/tmp`, which is disk-backed: slower, but not charged as shm.
  - shmem pages count toward the cgroup memory limit.
  - Each Ray worker process carries about 100-200 MB of baseline imports.
  - Spilling starts at 80% of the store.
- **Feasibility:** `ray` wheel (about 60 MB). Offline local mode works.
  Startup takes 5-10 s.
- **Knobs:**
  - `num_cpus`
  - `object_store_memory`
  - sizes of `ray.put` objects
  - Ray Data `batch_size`
  - `map_batches` concurrency
  - shm mounted or not (environment)
  - zero-copy numpy vs pickled Python objects

### 17. Partitioned Parquet / dataset writes
- **Domain and prevalence:** Every lakehouse ETL writes hive-partitioned
  Parquet (date/region/customer).
  [docs] https://arrow.apache.org/docs/python/generated/pyarrow.dataset.write_dataset.html
- **Mechanism:**
  - `write_dataset` / `pq.write_to_dataset` / `df.to_parquet(partition_cols=)`
    keep one open writer per partition. Each buffers up to a row group (plus
    dictionary pages) in memory.
  - Peak is about min(partitions, `max_open_files`) x row-group buffer.
  - High-cardinality partition columns multiply memory.
  - Dictionary encoding of high-cardinality strings falls back after a page
    size limit.
  - Compression codec (zstd level) sets CPU.
- **Distinctness:** Scans with pushdown are covered; the write side is not.
- **Knobs:**
  - partition cardinality
  - `max_open_files`
  - `max_rows_per_group`
  - `min_rows_per_group`
  - `use_dictionary`
  - compression and level
  - sorting by partition key first (makes writers sequential)

### 18. GPU gradient boosting (XGBoost `device="cuda"`)
- **Domain and prevalence:** RAPIDS / NVIDIA push it heavily. Same model class
  as #1. [web] https://xgboost.readthedocs.io/en/stable/gpu/ ;
  https://developer.nvidia.com/blog/train-with-terabyte-scale-datasets-on-a-single-nvidia-grace-hopper-superchip-using-xgboost-3-0
- **Mechanism:**
  - GPU memory holds the ELLPACK-compressed matrix (rows x row-stride x
    ceil(log2(max_bin)) bits) plus histograms per node plus gradient pairs.
  - DMatrix from host numpy builds the quantile sketch on device, with a
    transient peak above the final ELLPACK size.
  - `QuantileDMatrix` from a CuPy/torch array avoids host copies.
  - `sampling_method="gradient_based"` + `subsample` reduce memory.
  - Fits a T4 at about 10M x 100.
- **Knobs:**
  - max_bin
  - max_depth
  - QuantileDMatrix vs DMatrix
  - input on host vs device
  - subsample + sampling_method
  - external memory
  - rows x features

### 19. PyTorch CUDA caching-allocator fragmentation with variable shapes
- **Domain and prevalence:** Variable-length NLP batches, dynamic-resolution
  vision, ragged inference. "Reserved >> allocated" and "OOM with X GB free"
  reports are endemic.
  [docs] https://pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf
- **Mechanism:**
  - The caching allocator keeps freed blocks per stream and rounds sizes up.
  - Shapes that grow over time (e.g. sequence lengths increasing, or random
    shapes) leave unusable fragments. `memory_reserved` creeps up to about
    1.5-2x the peak allocated.
  - `expandable_segments:True`, `max_split_size_mb`,
    `garbage_collection_threshold`, `torch.cuda.empty_cache()`, sorting or
    bucketing by length, and padding to multiples all change it.
  - Observed GPU memory (nvidia-smi / DCGM) shows reserved, not allocated.
- **Distinctness:** The covered GPU families likely use fixed shapes.
- **Feasibility:** torch only, random-init model. Offline. Runs on a T4.
- **Knobs:**
  - shape distribution (fixed / sorted / random / increasing)
  - `PYTORCH_CUDA_ALLOC_CONF`
  - pad-to-multiple
  - bucketing
  - `empty_cache` cadence
  - `torch.no_grad` vs train

### 20. JAX/XLA (and TF) GPU memory preallocation
- **Domain and prevalence:** JAX is common in research and Bayesian (NumPyro)
  workloads, and TF in legacy production.
  [docs] https://docs.jax.dev/en/latest/gpu_memory_allocation.html
- **Mechanism:**
  - JAX preallocates 75% of GPU memory at the first device op, regardless of
    the workload.
  - `XLA_PYTHON_CLIENT_PREALLOCATE=false` allocates on demand.
    `XLA_PYTHON_CLIENT_MEM_FRACTION` sets the fraction.
    `XLA_PYTHON_CLIENT_ALLOCATOR=platform` frees eagerly.
  - TF defaults to grabbing all memory unless `set_memory_growth`.
  - Observed GPU memory is set by config, not by the computation: an important
    trap for a predictor trained on torch families.
- **Feasibility:** `jax[cuda12]` wheel is large (about 500 MB-1 GB with CUDA
  libs; `IMG`). T4 is supported. Offline.
- **Knobs:**
  - preallocate flag
  - mem fraction
  - allocator
  - actual working-set size
  - `jit` vs eager

### 21. GNN mini-batch neighbor sampling
- **Domain and prevalence:** Fraud and recsys graphs (Kumo/PyG in
  production). [web]
  https://pytorch-geometric.readthedocs.io/en/latest/tutorial/neighbor_loader.html ;
  https://kumo.ai/pyg/concepts/neighbor-sampling/
- **Mechanism:**
  - The sampled subgraph per batch is about batch x prod(fanouts), bounded by
    the graph size. With fanout [15,10] and 1024 seeds, about 150k nodes.
  - Hub nodes in power-law graphs saturate fanout; `-1` (all neighbors) on
    hubs explodes.
  - Node feature gather is subgraph_nodes x feat_dim on GPU. Activations scale
    per layer.
  - Full-batch GCN instead scales as N x hidden x layers.
  - CPU side: sampling threads and `num_workers`.
- **Feasibility:** `torch_geometric` (pure Python since 2.3; `pyg-lib`
  optional for fast sampling). Synthetic graphs (Barabasi-Albert via
  numpy/`torch_geometric.utils`). Offline. Fits a T4.
- **Knobs:**
  - fanouts list and depth
  - batch size
  - degree distribution (BA m, or Erdős-Rényi vs power-law)
  - feat_dim
  - `disjoint`
  - full-batch vs NeighborLoader
  - `num_workers`

### 22. HF tokenizers + datasets.map preprocessing
- **Domain and prevalence:** Pre-processing step of every HF fine-tune.
  Forum threads report map() OOMs.
  [web] https://discuss.huggingface.co/t/map-on-open-web-text-consumes-all-ram-memory/15679 ;
  https://discuss.huggingface.co/t/multiprocessing-map-taking-too-much-memory-footprint/27238 ;
  https://redirect.github.com/huggingface/tokenizers/issues/1495
- **Mechanism:**
  - Rust Rayon pool sized to host cores (`RAYON_NUM_THREADS`,
    `TOKENIZERS_PARALLELISM`). This is a CPU-quota mismatch like #5.
  - `padding="max_length"` vs dynamic padding changes the token tensor size.
  - `batched=True, batch_size`, `writer_batch_size` and `num_proc` (process
    copies, each with its own tokenizer) set the footprint.
  - Arrow mmap file pages are charged to the cgroup as page cache. They are
    reclaimable but show in `memory.usage`, which matters for what you count
    as "peak".
- **Feasibility:** Train a BPE tokenizer in-task on synthetic text with the
  `tokenizers` trainer (seconds), avoiding any download. `datasets` works
  offline from in-memory dicts.
- **Knobs:**
  - padding strategy
  - max_length
  - batch_size and writer_batch_size
  - num_proc
  - TOKENIZERS_PARALLELISM
  - keep_in_memory
  - return_tensors vs lists

### 23. Video decode to frame tensors
- **Domain and prevalence:** Video ML preprocessing (LeRobot, action
  recognition, content moderation). torchvision `read_video` loads the whole
  video and is now deprecated. decord memory growth has been reported.
  [web] https://www.github.com/v-iashin/video_features/issues/90 ;
  https://github.com/dmlc/decord/issues/208 ;
  https://docs.pytorch.org/vision/0.23/_modules/torchvision/io/video.html
- **Mechanism:**
  - Frames materialized x H x W x 3 B (uint8) or x 4 (float32).
  - Materializing a whole 1080p 60 s clip is about 11 GB at uint8.
  - Decoder threads (`stream.thread_type="AUTO"`, `thread_count`) each hold
    reference frames.
  - Seeking granularity (keyframe interval/GOP) sets wasted decode CPU when
    sampling sparse frames.
  - Resize-on-decode (`reformat(width,height)`) cuts the footprint.
- **Feasibility:** PyAV wheels bundle FFmpeg. Encode a synthetic clip in-task
  with the native `mpeg4` encoder; check libx264 availability in the wheel.
  OpenCV headless is an alternative. Offline, 30-90 s.
- **Knobs:**
  - resolution
  - duration and fps
  - stream vs materialize
  - frame stride with seek vs decode-all
  - GOP size
  - decoder thread count
  - output dtype
  - resize-on-decode

### 24. PDF text and layout extraction
- **Domain and prevalence:** RAG ingestion (huge in 2024-26), document AI,
  finance and legal. Most memory guidance is from blogs, not maintainers.
  [web] https://github.com/jsvine/pdfplumber/discussions/1007 ;
  https://jsoma.github.io/natural-pdf/cookbook/batch-processing ;
  https://markaicode.com/architecture/pymupdf-high-traffic-scalability-architecture/
- **Mechanism:**
  - pdfminer/pdfplumber build LTChar objects per glyph with layout analysis.
    That is pure Python, so CPU and memory scale with characters per page.
  - pdfplumber caches pages unless `page.close()` / `flush_cache()` is
    called. Memory grows with pages processed.
  - pypdf is lighter. PyMuPDF (C) is fastest but AGPL, which matters for the
    image license.
  - Process pools multiply per-worker parser state.
- **Feasibility:** generate PDFs in-task with `reportlab` or `fpdf2` (pure
  Python). Parse with pdfminer.six / pdfplumber / pypdf. Offline.
- **Knobs:**
  - pages
  - chars per page
  - tables per page
  - parser
  - LAParams on or off
  - page close/flush
  - workers

### 25. ONNX Runtime CPU inference
- **Domain and prevalence:** Common for production batch scoring and
  document pipelines (Unstructured uses ORT; one PR measured arena effects).
  [web] https://onnxruntime.ai/docs/performance/tune-performance/memory.html ;
  https://github.com/microsoft/onnxruntime/issues/11627 ;
  https://github-users.yhajoa.workers.dev/Unstructured-IO/unstructured-inference/pull/484
- **Mechanism:**
  - The CPU BFC arena is enabled by default, grows by regions, and never
    shrinks.
  - Dynamic input shapes (variable batch or sequence) keep allocating new
    regions; one issue reports 200 MB growing to 6 GB.
  - `enable_mem_pattern` preplans for a fixed shape.
  - `intra_op_num_threads` defaults to physical cores of the host (a
    quota-mismatch again). `inter_op` matters for parallel execution mode.
  - Graph optimization level adds a startup CPU spike.
- **Feasibility:** export a random-init torch MLP/CNN/transformer to ONNX
  in-task (`torch.onnx.export`), or build via `onnx.helper`. Offline.
- **Knobs:**
  - `enable_cpu_mem_arena`
  - `enable_mem_pattern`
  - shape variability
  - intra/inter threads
  - execution mode
  - optimization level
  - batch size
  - int8 quantized model (`onnxruntime.quantization.quantize_dynamic`, done
    in-task)

### 26. Regex-heavy parsing and catastrophic backtracking
- **Domain and prevalence:** Log processing, PII scrubbing, scraping
  cleanup. Cloudflare's 2019 global outage came from one backtracking regex.
  [web] https://blog.cloudflare.com/details-of-the-cloudflare-outage-on-july-2-2019 ;
  https://www.infoq.com/news/2019/07/waf-causes-outage/
- **Mechanism:**
  - CPython `re` is a backtracking engine and holds the GIL during a match.
  - Nested quantifiers (`(a+)+`, `.*=.*`) are exponential or polynomial in the
    input line length, and only on non-matching or adversarial lines.
  - CPU time therefore depends on the content distribution, not the byte count.
  - Threads do not help (GIL); processes do.
  - `google-re2` / `regex` with timeouts give linear time.
  - Many patterns: `re` compile cache size of 512 (thrash beyond that).
- **Feasibility:** stdlib + optional `google-re2` wheel. Offline.
- **Knobs:**
  - pattern class (linear / quadratic / exponential)
  - fraction of pathological lines and their length
  - engine
  - pre-compiled vs inline
  - number of distinct patterns vs cache
  - threads vs processes

### 27. Pandas dtype multipliers
- **Domain and prevalence:** Every pandas pipeline. Pandas 3.0 switches the
  default string dtype to Arrow, so the same code has a different footprint
  across versions.
  [web] https://pythonspeed.com/articles/pandas-string-dtype-memory ;
  https://pandas.pydata.org/pdeps/0010-required-pyarrow-dependency.html ;
  https://arrow.apache.org/blog/2019/02/05/python-string-memory-0.12
- **Mechanism:**
  - object strings cost about 50-75 B + len per value. `string[pyarrow]` is
    about len + 4-8 B. `category` is codes + unique values.
  - In one benchmark of 1M strings: 75 MB (object) vs 22 MB (Arrow).
  - `read_csv(dtype=..., dtype_backend="pyarrow")`, `engine="pyarrow"`.
  - int64 vs downcast, and nullable masks.
- **Distinctness:** medium. Groupby/join are covered, but there the dtype was
  presumably fixed.
- **Knobs:**
  - string dtype
  - category conversion
  - string length and cardinality
  - pandas version (2.x vs 3.x) if both images are available
  - `dtype_backend`

### 28. Diffusion UNet / VAE inference vs resolution (GPU)
- **Domain and prevalence:** Batch image generation and augmentation.
  [web] https://huggingface.co/docs/diffusers/optimization/memory
- **Mechanism:**
  - UNet self-attention at the highest latent resolution has (H/8 x W/8)^2
    tokens per head. With the math SDPA backend, the attention matrix
    dominates. With mem-efficient SDPA it is linear.
  - VAE decode at full resolution is the peak for large images.
    `enable_vae_tiling` / `enable_vae_slicing` / `enable_attention_slicing`
    and CPU offload change the peak.
  - fp16 halves weights.
- **Feasibility:** weights are about 2-5 GB (`WEIGHTS`). However,
  `UNet2DConditionModel(**config)` / `AutoencoderKL(**config)` with random
  weights reproduces memory and FLOPs exactly. Bake a config JSON (KB-sized)
  and skip the text encoder by feeding random embeddings. T4: SD1.5-size
  512-768 px fits in fp16.
- **Knobs:**
  - resolution
  - batch
  - steps (time only)
  - dtype
  - attention backend / slicing
  - VAE tiling
  - CPU offload
  - CFG (doubles batch)

### 29. Per-series model fitting (many small models)
- **Domain and prevalence:** Demand forecasting per SKU or store is one of the
  most common scheduled ML batch jobs (Wolt and Lyft-type forecasting on
  Flyte [web] https://www.union.ai/case-studies).
- **Mechanism:**
  - CPU time is about series x per-fit cost, plus per-fit Python overhead
    (statsmodels model objects, about 1 ms-1 s each).
  - Parallelism by series across processes means memory is workers x (one
    model + results). Results objects retain data copies unless reduced.
  - statsforecast uses numba: the first-call JIT compile is 10-60 s, a fixed
    cost.
  - Prophet uses CmdStan (a binary in the wheel), with subprocess per fit in
    some versions.
- **Feasibility:** statsmodels (ETS/ARIMA), statsforecast (numba). Synthetic
  seasonal series. Offline.
- **Knobs:**
  - series count
  - series length
  - model order and seasonality
  - n_jobs
  - keep full results vs params only
  - numba cache (`NUMBA_CACHE_DIR`)

### 30. Bayesian MCMC (PyMC / NumPyro)
- **Domain and prevalence:** Marketing mix modelling (pymc-marketing,
  Google Meridian on TFP/JAX), hierarchical A/B analysis. These run as
  scheduled batch jobs.
- **Mechanism:**
  - Trace storage is chains x draws x sum of parameter sizes.
  - A `pm.Deterministic` over n observations stores n values per draw, so
    4 x 1000 x 1e5 x 8 B = 3.2 GB. This is the classic surprise.
  - Chains run as processes in PyMC (`cores=`) or vectorized in NumPyro
    (`chain_method="vectorized"` vs `"parallel"`).
  - PyTensor compiles C (needs gcc in the image, otherwise slow Python mode).
    JAX compiles via XLA.
- **Feasibility:** NumPyro + JAX CPU (no compiler needed) is easier offline.
  PyMC needs `IMG` (g++).
- **Knobs:**
  - draws, chains
  - number of Deterministics over n
  - n observations
  - chain method
  - `idata_kwargs` / `var_names` to store
  - `log_likelihood=True` (another n x draws)

### 31. Serialization peaks: pickle / joblib / cloudpickle
- **Domain and prevalence:** Every model artifact save, Flyte/Union
  `FlytePickle`-style outputs, joblib caching, multiprocessing argument
  passing. [web] https://joblib.readthedocs.io/en/latest/user_guide/persistence.html ;
  https://peps.python.org/pep-0574/ ;
  https://gist.github.com/jakirkham/76e137319bb41968b3cf1d8292be6d2d
- **Mechanism:**
  - `pickle.dumps(obj)` builds the full bytes in memory (plus the object):
    about 2x.
  - Protocol <5 copies numpy buffers into the stream. Protocol 5 with
    `buffer_callback` avoids that.
  - `joblib.dump(compress=3)` holds compression buffers.
  - `joblib.load(mmap_mode='r')` maps arrays instead of reading them.
  - Unpickling a DataFrame of object columns re-creates every Python object.
  - Sending large args to a Pool pickles them per task.
- **Knobs:**
  - protocol
  - dumps vs dump-to-file
  - compress level
  - mmap_mode
  - object vs numeric payload
  - Pool argument passing vs initializer/shared

### 32. Checksumming and hashing pipelines (GIL-release threshold)
- **Domain and prevalence:** Data validation, content-addressed storage,
  dedup by exact hash, Flyte/Union cache keys over files.
  [docs] https://docs.python.org/3/library/hashlib.html ("the GIL is released
  for data larger than 2047 bytes")
- **Mechanism:**
  - `hashlib` releases the GIL only for updates over 2047 bytes.
  - A thread pool hashing 1 MB chunks scales across cores. Hashing millions of
    small records (or `hash()` / `xxhash` on short strings) does not.
  - Effective CPU cores used is therefore a function of the chunk size in the
    code.
  - `blake2b` vs `sha256` (SHA-NI) changes the per-byte cost.
- **Knobs:**
  - chunk size
  - threads vs processes
  - algorithm
  - mmap'd file vs read

### 33. Numba JIT
- **Domain and prevalence:** Scientific Python, statsforecast, umap-learn,
  pynndescent, librosa (parts).
  [docs] https://numba.readthedocs.io/en/stable/user/threading-layer.html
- **Mechanism:**
  - LLVM compilation costs 100-400 MB RSS and seconds of single-core CPU per
    function signature.
  - `cache=True` persists compiled code to disk (needs a writable
    `__pycache__` / `NUMBA_CACHE_DIR`).
  - `parallel=True` uses TBB/OpenMP/workqueue with `NUMBA_NUM_THREADS`
    defaulting to host cores.
  - Multiple dtypes trigger multiple specializations.
- **Knobs:**
  - number of jitted functions and signatures
  - `cache`
  - `parallel`
  - `NUMBA_NUM_THREADS`
  - threading layer
  - `fastmath`

### 34. Xarray + Dask chunked array pipelines
- **Domain and prevalence:** Climate, weather and earth observation (Pangeo).
  [web] https://github.com/pydata/xarray/issues/2501 ;
  https://ncar.github.io/dask-tutorial/notebooks/06-dask-chunking.html ;
  https://discourse.pangeo.io/t/memory-requirements-tor-converting-a-netcdf-multifile-dataset-to-zarr/2431
- **Mechanism:**
  - Peak is about chunk_bytes x tasks in flight (threads x fan-in), plus
    rechunk intermediates.
  - Rechunking from time-contiguous to space-contiguous chunks needs
    all-to-all, so whole slabs are held.
  - `to_netcdf` vs `to_zarr`: the issue thread reports that zarr writes stream
    better.
  - Reductions over the chunked axis are cheap; across chunks, they are tree
    reductions.
  - Dask's default threaded scheduler uses host cores.
- **Feasibility:** xarray, dask, zarr, numpy (`IMG` adds about 50 MB).
  Synthetic arrays. Offline.
- **Knobs:**
  - chunk shape relative to the reduction axis
  - `num_workers`
  - rechunk on or off
  - `persist`
  - output format
  - `dask.config` `array.chunk-size`

### 35. PySpark local mode in a pod
- **Domain and prevalence:** Spark-on-K8s is mainstream. Python UDF and Arrow
  memory sit outside the JVM heap and cause the classic OOMKilled-with-heap-fine
  failure.
  [web] https://holdenk.github.io/spark-flowchart/details/pyudfoom ;
  https://awslabs.github.io/data-on-eks/docs/bestpractices/analytics/spark-oom-kills ;
  https://infoq.com/articles/spark-oom-kubernetes-misconfigurations ;
  https://doc.dataiku.com/dss/11/troubleshooting/errors/WARN_SPARK_K8S_KILLED_EXECUTORS.html
- **Mechanism:**
  - Container memory is roughly the JVM `-Xmx` (driver.memory, fixed by
    config, not data) + metaspace/off-heap + Python worker processes (one per
    core) x Arrow batch (`arrow.maxRecordsPerBatch`) for pandas UDFs.
  - `local[*]` uses JVM `availableProcessors`, which is container-aware.
  - Requested memory is dominated by a config constant: a good
    "read-the-config" test.
- **Feasibility:** needs a JRE in the image (`IMG`, about 200-300 MB) and
  pyspark (about 300 MB). Startup takes 10-20 s.
- **Knobs:**
  - `spark.driver.memory`
  - `local[n]`
  - pandas UDF vs native
  - maxRecordsPerBatch
  - shuffle partitions
  - `memoryOverhead` (ignored locally; a trap)

### 36. Audio decode, resample and spectrograms
- **Domain and prevalence:** Speech/ASR data prep, bioacoustics.
  [web] https://librosa.org/doc/main/generated/librosa.resample.html ;
  https://pypi.org/project/soxr/0.5.0 ;
  https://docs.pytorch.org/audio/2.8.0/tutorials/audio_resampling_tutorial.html
- **Mechanism:**
  - Decoding to float32 or float64: librosa returns float32, but some paths
    promote to float64.
  - `scipy.signal.resample` (FFT) on a whole signal allocates complex128 of
    length N. `resample_poly` / soxr stream.
  - STFT is (n_fft/2+1) x frames x complex64.
  - `librosa.stream` for block processing.
- **Distinctness:** medium (FFT filtering is covered). Keep as a lower-priority
  variant.
- **Knobs:**
  - duration and sample rate
  - resampler (fft / poly / soxr_hq / kaiser_best)
  - n_fft and hop
  - dtype
  - stream vs whole

### 37. Reference cycles and GC thresholds
- **Domain and prevalence:** Graph-like Python object models (ASTs, parsers,
  ORM sessions), and code that calls `gc.disable()` for speed (common in
  perf-tuned ETL).
  [docs] https://docs.python.org/3/library/gc.html
- **Mechanism:**
  - Cyclic garbage is freed only by the cyclic collector. With large gen2
    thresholds, or `gc.disable()`, it accumulates to iterations x cycle size.
  - Python 3.12/3.13 GC changes and the 3.14 incremental GC change the timing.
  - Peak depends on allocation count between collections.
- **Knobs:**
  - cycles per iteration
  - `gc.disable` / `set_threshold`
  - `weakref` usage
  - explicit `gc.collect` cadence

### 38. ViT patch-count scaling and SDPA backend (GPU)
- **Mechanism:**
  - Tokens are (img/patch)^2. Attention memory is O(tokens^2) under the math
    backend.
  - Flash attention requires sm80+, so on a T4 (sm75) torch falls back to the
    mem-efficient or math kernel. On an L4 (sm89), flash is available.
  - The same code has a different GPU memory per device type: a nice GPU-type
    interaction.
- **Knobs:**
  - img size
  - patch size
  - batch
  - `torch.backends.cuda.sdp_kernel` selection
  - dtype
  - gradient checkpointing

### 39. CLIP-style contrastive training (GPU)
- **Mechanism:**
  - The B x B logits matrix plus the need for large B (negatives) gives
    quadratic loss memory.
  - Gradient-cache / chunked loss techniques decouple batch from memory.
  - Two towers.
- **Knobs:**
  - batch
  - embed dim
  - chunked loss
  - towers frozen or not
  - fp16

### 40. Large-image decode (draft / reduce / tiling)
- [web] https://pillow.readthedocs.io/en/latest/handbook/tutorial.html ;
  https://github.com/Screenly/Anthias/pull/3235 (24 MP JPEG thumbnail peak
  about 144 MiB with draft)
- **Mechanism:**
  - `Image.draft()` / `thumbnail()` ask libjpeg for a 1/2, 1/4 or 1/8 DCT
    decode. Peak memory drops by 4-64x.
  - Non-JPEG formats (PNG/TIFF) cannot do this.
  - `Image.MAX_IMAGE_PIXELS` guards against decompression bombs.
  - pyvips streams.
- **Distinctness:** overlaps the covered image batch family. Add only as knobs
  to it (format x draft).

### 41. vLLM offline batch inference
- [web] https://docs.vllm.ai/en/v0.10.0/configuration/optimization.html
- **Mechanism:**
  - GPU memory is set by `gpu_memory_utilization` (default 0.9) at startup,
    independent of the workload. The KV cache fills the rest.
  - `max_model_len` / `max_num_seqs` affect throughput and preemption, not
    peak.
  - CUDA graphs capture adds a few hundred MB; `enforce_eager` skips it.
- **Distinctness:** low on mechanism (generation is covered), but it is
  another config-dominated GPU-memory case like #20.
- **Feasibility:** `vllm` image is large (`IMG`). A random-init small model
  saved to a local dir works without downloads.

### 42. External merge sort with a user-set buffer
- **Mechanism:**
  - Memory is set by the run buffer size in code (sort chunks of R rows, spill
    to disk, then `heapq.merge`).
  - CPU is pure-Python merge.
  - Disk I/O. Pods have ephemeral-storage limits, which is a new resource
    dimension that could be logged.
- **Distinctness:** DuckDB spilling covers the engine-managed version.

---

## 3. Feasibility and offline flags summary

- **Needs pretrained weights (avoid, or random-init from a baked config):**
  diffusion (#28), vLLM (#41), any Whisper/CLIP-real variant. Key point for
  the generator: for resource prediction, random-init models built from a
  config reproduce parameter memory, activation memory and FLOPs exactly, so
  weights are not needed. Only text/tokenizer assets matter, and the
  tokenizer can be trained in-task (#22).
- **Needs network:** none of the 42, if data is synthesized in-task. Watch
  for: pyproj grid downloads (disable network grids; basic EPSG works
  offline), HF `datasets`/`transformers` hub lookups (set `HF_HUB_OFFLINE=1`),
  nltk/spacy data packages (avoid).
- **Image additions:**
  - JRE for PySpark (#35)
  - g++ for PyMC (#30); NumPyro avoids it
  - jax[cuda] (#20)
  - ray (#16)
  - torch_geometric (#21)
  - scanpy stack (#4)
  - xarray/zarr (#34)
  - geopandas/shapely/pyproj (#13)
  - PyAV (#23)
  - lightgbm/xgboost (#1, #6, #18)
  - rapidfuzz/recordlinkage/datasketch (#9, #10)
  - openpyxl/xlsxwriter/calamine (#8)
  - pdfminer/pdfplumber/pypdf + reportlab/fpdf2 (#24)
  - onnx/onnxruntime (#25)
  - statsmodels/statsforecast (#7, #29)
  - google-re2 (#26)
  - optional libjemalloc2 (#2)

  All are manylinux wheels except the JRE and g++.
- **GPU fit:** #18, #19, #21, #28, #38 and #39 all fit a T4 16 GB at sizes
  that run in 30-120 s. #20 needs care: preallocation takes 75% of the device,
  which is fine single-tenant. #38 is deliberately device-dependent (T4 vs
  L4) because of the SDPA backends.

## 4. Modifier knobs for covered families (cheap way to add mechanism diversity)

Rather than a new family each, these can be crossed with existing generators.
They test whether the predictor reads env and config:

| Modifier | Applies to | Effect |
|---|---|---|
| `MALLOC_ARENA_MAX` x threads (#2) | thread pools, pyarrow CSV, image batch | RSS inflation without live-data change |
| fork vs spawn/forkserver; list-of-objects vs ndarray (#3) | process pools, dataloader-bound training | per-worker CoW growth |
| `OMP/OPENBLAS/MKL_NUM_THREADS` unset vs set, threadpoolctl (#5) | numpy BLAS, sklearn, torch CPU | CPU throttling, per-thread buffers |
| `PYTORCH_CUDA_ALLOC_CONF` + shape variability (#19) | all torch GPU families | reserved vs allocated gap |
| `XLA_PYTHON_CLIENT_PREALLOCATE` / TF memory growth (#20) | a JAX port of tabular MLP | GPU memory set by config |
| gradient checkpointing / AMP / `torch.compile` | CNN train, small GPT, LM fine-tune | Activation memory down by about the layer count, plus about 30-50% more compute (checkpointing). Compile changes peak: TorchBench reports Inductor raising GPU memory 31-51% while cutting CPU memory (dated, 2023) [web] https://arxiv.org/pdf/2304.14226 |
| dtype backend pyarrow vs object (#27) | pandas groupby/join, chunked CSV | 2-4x string memory |
| `lru_cache(maxsize)` / accumulate-then-concat (#11) | pure-Python grouping, JSONL records | memory proportional to iterations |

## 5. Open questions for round 2
1. Which "peak" does the benchmark score? cgroup `memory.peak` includes page
   cache (Arrow mmap, Parquet reads) and shmem (Ray, DataLoader shared
   tensors). tracemalloc and RSS do not. Families #16, #22 and #17 behave
   differently under each definition. Decide before implementing.
2. Should CPU "cores" be scored as a quota need (throttling-free wall time) or
   as mean usage? #5, #26 and #32 are designed to separate these.
3. For GPU families, score reserved (nvidia-smi/DCGM) or allocated? #19 and
   #20 make the gap large on purpose.
4. Check the Alibaba "80% of batch tasks exceed memory request" figure against
   the primary paper (arXiv 1808.02919), and confirm the openpyxl "50x file
   size" note and the hashlib 2047-byte threshold against current docs before
   citing them in the paper.

---

## 6. Scope addition: agentic workflows, RL, and other modern categories

Package notes use the base set as reference: numpy, pandas, pyarrow, polars,
duckdb, scikit-learn, scipy, psutil, torch. Anything beyond that is listed as
"+pkg". The emulation principle for everything here is that no network or
real model endpoint is needed. Replace the LLM with a **deterministic stub**:
an in-process `async def complete(messages) -> str` or a stdlib
`asyncio.start_server` localhost HTTP endpoint. It returns scripted tool calls
and text of controlled length, simulates latency with `asyncio.sleep`
(I/O-like) or a calibrated CPU burn (local-inference-like), and is seeded so
runs are reproducible. Where real compute matters, use a **random-init tiny
transformer** in torch (from a config, no weights).

### 6.1 Ranked additions

| # | Candidate | Res. | Prev | Dist | Score | +pkg / flags |
|---|---|---|---|---|---|---|
| A1 | Agent loop with growing context (history re-serialization, per-turn full-state checkpoints) | MEM/CPU | 5 | 5 | 25 | none (stub LLM) |
| A2 | Fan-out sub-agents on asyncio (task creation vs semaphore placement, per-agent state) | MEM | 5 | 5 | 25 | none; optional httpx/aiohttp |
| A3 | Tool-call code execution in subprocess sandboxes (interpreter + import cost x concurrency) | MEM/CPU | 5 | 5 | 25 | none |
| R7 | GRPO-style LLM RL on one GPU (G generations x KV cache, reference copy, vocab logits) | GPU | 5 | 4 | 20 | random-init model; transformers optional |
| R3 | Replay buffers (capacity x obs x dtype; next_obs dup; frame-stack dedup; lazy page commit; PER sum-tree) | MEM | 4 | 5 | 20 | none |
| A4 | In-memory vector store for agent memory/RAG (numpy brute force vs hnswlib vs FAISS HNSW/IVF-PQ) | MEM/CPU | 5 | 4 | 20 | +hnswlib, +faiss-cpu (optional) |
| R2 | Subprocess vector envs (per-env interpreter + imports, shared-memory obs buffers) | MEM/CPU | 4 | 5 | 20 | optional +gymnasium |
| M5 | Optimization solvers (scipy.optimize.milp/HiGHS B&B by instance hardness; OR-Tools CP-SAT workers) | MEM/CPU | 4 | 5 | 20 | scipy only; +ortools optional |
| A5 | Large JSON tool outputs parsed and accumulated in history (raw + parsed + truncated copies) | MEM | 5 | 3 | 15 | none; optional orjson/pydantic |
| R6 | MCTS / self-play tree growth (simulations x tree reuse x node representation) | MEM/CPU | 3 | 5 | 15 | none |
| R4 | PPO on CPU: rollout-vs-learner phase alternation (env step single-thread vs torch intra-op) | CPU/MEM | 4 | 4 | 16 | none |
| R5 | Off-policy (DQN/SAC) with the replay buffer on GPU vs host (device placement sets GPU memory) | GPU/MEM | 4 | 4 | 16 | none |
| A6 | Local small-model inference inside an agent (re-prefill vs KV/prefix reuse -> O(N^2) compute) | CPU/GPU | 4 | 4 | 16 | none (random-init torch) |
| A7 | Evaluation harness (items x samples, exec-based scoring in subprocesses, transcript retention, batch-size auto-halving) | MEM/CPU | 5 | 3 | 15 | none |
| M2 | RAG index build (chunk overlap expansion, IVF k-means training, PQ codebooks, add batching) | MEM/CPU | 5 | 3 | 15 | +faiss-cpu optional |
| M3 | Monte Carlo risk simulation (paths x steps materialized vs chunked/streamed summaries) | MEM/CPU | 4 | 3 | 12 | none |
| M4 | Discrete-event simulation (SimPy-style: live entities, event heap, per-event logging) | MEM/CPU | 3 | 4 | 12 | +simpy (pure Python) or stdlib heapq |
| M8 | Sequence alignment DP (score-only O(m) vs traceback O(nm); enumerating co-optimal alignments) | MEM/CPU | 3 | 4 | 12 | none; +biopython optional |
| R1 | Vectorized numpy physics envs vs per-env Python step loop | CPU | 4 | 3 | 12 | none |
| A8 | Synthetic-data generation pipeline (generate -> filter -> dedup -> write; buffering vs streaming) | MEM | 4 | 3 | 12 | none |
| R9 | Self-play league / policy snapshot pool (snapshots x model size; policy_map_capacity) | MEM/GPU | 3 | 3 | 9 | none |
| R8 | Evolution strategies / population-based search (population x params; parallel fitness evals) | MEM/CPU | 2 | 3 | 6 | none |

(#30 Bayesian MCMC from section 1 also belongs to the "modern" scope. NumPyro
on JAX CPU is the offline-friendly path.)

### 6.2 Agentic workflows

**Prevalence evidence (shared across A1-A8).**
- LangGraph's own docs and blog say checkpoint storage grows O(N^2) when
  message history lives in state. A 200-turn coding agent produced 5.3 GB of
  serialized checkpoints (129 MB with delta channels). LangChain support links
  large state to pod memory growth.
  [web] https://www.langchain.com/blog/delta-channels-evolving-agent-runtime ;
  https://docs.langchain.com/oss/langgraph/checkpointers ;
  https://support.langchain.com/articles/6253531756-understanding-checkpointers-databases-api-memory-and-ttl ;
  https://forum.langchain.com/t/how-to-handle-growing-checkpoint-blob/4448/1
- Agent evaluation at scale: SWE-bench harness guidance caps `max_workers`
  below min(0.75 x cpu_count, 24) and says to reduce it under memory pressure.
  It needs 16 GB+ RAM and 8+ cores. CoreWeave runs each instance in a 2 CPU /
  4 Gi sandbox.
  [web] https://www.swebench.com/SWE-bench/reference/harness/ ;
  https://github.com/SWE-rebench/SWE-bench-fork ;
  https://docs.coreweave.com/products/sandboxes/client/guides/swebench
- Flyte 2 ships agent patterns (ReAct, plan-and-execute, LangGraph/PydanticAI
  integrations) as first-class: the `flyte-sdk-agent` skill in this
  environment. Airflow reports 13% GenAI usage among long-time users.
  [web] https://www.astronomer.io/images/state-of-airflow/The-State-of-Airflow-2025.pdf
- asyncio fan-out memory: a semaphore acquired inside the task still leaves
  one task object (and its captured state) per job. Gating creation
  (worker pool / windowed generator) bounds it.
  [web] https://discuss.python.org/t/help-with-asyncio-program-freezing-during-requests/8542 ;
  https://rednafi.com/python/limit-concurrency-with-semaphore/ ;
  https://github.com/encode/httpx/discussions/3338

#### A1. Agent loop with growing context
- **Mechanism.** Per turn the orchestrator appends messages and tool results
  to a list of dicts, then:
  - re-serializes the whole history to JSON for the request, which is O(N)
    per turn and O(N^2) CPU over the run;
  - re-tokenizes or estimates tokens for the whole context;
  - optionally deep-copies or checkpoints the full state (LangGraph-style),
    giving O(N^2) total bytes written, and memory if checkpoints are kept in an
    in-memory saver (`MemorySaver` is the default in many examples).

  The peak is set by turns x average message size x copies held (live
  history, serialized request string, checkpoint list). The input row count
  barely matters.
- **Emulation.** Stub LLM returns a tool call for k turns, then a final
  answer. Tool outputs are synthetic text/JSON of size S. Pure stdlib.
- **Knobs:**
  - turns
  - tool output size S and its distribution
  - truncation/summarization window (keep last K or summarize every K)
  - checkpoint policy (none / full snapshot per step / delta)
  - in-memory vs on-disk checkpoint store
  - `copy.deepcopy` vs immutable append
  - JSON vs orjson
  - whether token counting re-encodes everything each turn

#### A2. Fan-out sub-agents on asyncio (or threads)
- **Mechanism.** Plan-and-execute spawns N sub-agents. Each holds its own
  history (A1) and an HTTP client/connection pool.
  - `asyncio.gather(*[agent(i) for i in range(N)])` with a semaphore inside
    the coroutine creates N task frames and N histories at once. Memory is
    proportional to N, not to the concurrency cap.
  - A bounded worker pool or queue makes it proportional to the cap.
  - Per-task `httpx.AsyncClient()` (vs one shared client) adds a connection
    pool and SSL context each (on the order of hundreds of KB to MB). Stdlib
    stubs avoid SSL but keep the object structure.
  - With threads instead of asyncio, glibc arenas (#2) come into play.
  - CPU is mostly single-core event-loop time spent on JSON encode/decode, so
    requesting many cores is wasted. This is a good CPU-request trap.
- **Emulation.** In-process stub or `asyncio.start_server` on 127.0.0.1 with
  latency L.
- **Knobs:**
  - N sub-agents
  - concurrency cap and where it is enforced (creation vs inside the task)
  - per-agent turns
  - shared vs per-task client
  - asyncio vs ThreadPoolExecutor
  - stub latency
  - nested fan-out depth (sub-agents spawning sub-agents)

#### A3. Tool-call code execution in subprocess sandboxes
- **Mechanism.** Each "run_python" tool call starts `subprocess.run([sys.executable, "-c", code])`
  (or a pooled kernel).
  - A bare interpreter costs about 10-15 MB RSS.
  - `import numpy` adds about 20-30 MB, pandas about 60-100 MB, torch about
    300-500 MB. Startup CPU is about 20-50 ms bare and 0.3-2 s with heavy
    imports.
  - With C concurrent sandboxes, peak is C x (interpreter + imports + the
    snippet's working set).
  - The pod's cgroup counts all children. A per-child `resource.setrlimit`
    caps the snippet but not the total.
  - Leaked or zombie children on timeout keep memory.
  - A persistent kernel per agent (`jupyter_client`, or a long-lived worker
    reading code over a pipe) trades startup CPU for retained state.
- **Emulation.** Fully offline. The "code" is synthetic snippets: pandas
  groupby on generated data, a numeric loop, or a deliberate memory hog.
- **Knobs:**
  - concurrency C
  - imports per snippet
  - fresh process vs persistent worker
  - snippet working-set size
  - timeout and kill policy
  - `RLIMIT_AS` per child
  - fork-from-warm-parent (CoW, ties into #3) vs spawn

#### A4. In-memory vector store for agent memory / RAG retrieval
- **Prevalence.** Every RAG agent. FAISS, hnswlib and plain numpy are the
  usual embedded options.
  [web] https://github.com/numb3r3/hnswlib/blob/master/ALGO_PARAMS.md ;
  https://www.github.com/facebookresearch/faiss/wiki/Faiss-indexes ;
  https://terencezl.github.io/blog/2022/09/28/kids-use-hnswlib
- **Mechanism:**
  - Brute-force numpy keeps N x d x 4 B, plus a Q x N float32 score matrix per
    query batch. That temporary dominates for large query batches.
    `argpartition` makes copies.
  - hnswlib adds about M x 8-10 B per element of graph on top of the vectors.
    `ef_construction` sets build CPU, not memory. `resize_index` reallocates
    (a transient 2x). Build is multithreaded (`num_threads`).
  - FAISS HNSWFlat costs 4d + M x 2 x 4 B per vector. IVF-PQ compresses to
    m bytes per vector but training needs a sample copy.
  - Normalizing embeddings (`x / norm`) creates another N x d copy unless done
    in place.
  - kNN search on GPU is covered. CPU ANN graph construction, and the
    query-batch temporary, are not.
- **Knobs:**
  - N, d
  - dtype (float32/float16/int8)
  - index type
  - M, ef_construction, ef
  - query batch Q
  - incremental add with resizes vs one-shot
  - in-place normalization
  - threads

#### A5. Large JSON tool outputs
- **Mechanism.**
  - A `json.loads` of an S-byte payload yields Python objects of about 5-10x S.
  - Agents typically keep the raw string, the parsed dict, a pretty-printed or
    truncated string for the prompt, and sometimes a pydantic model:
    4+ representations.
  - Accumulated over turns (A1) this grows linearly with turns.
  - pydantic v2 validation is Rust-backed but model instances are heavier than
    dicts.
  - Distinct from the covered JSONL-records family because records were
    streamed there. Here, nested single documents are retained.
  - [web] https://github.com/pandas-dev/pandas/issues/17048 (280 MB JSON ->
    2.6 GB)
- **Knobs:**
  - payload size and nesting depth
  - number of retained representations
  - truncation before vs after parse
  - json / orjson / ijson streaming
  - pydantic vs dict
  - retained turns

#### A6. Local small-model inference inside the agent loop
- **Mechanism.**
  - Without KV/prefix cache reuse, each turn re-prefills the entire context:
    total compute is about sum over t of (context_t)^2 for attention plus
    linear terms, so CPU time is quadratic in turns.
  - With `past_key_values` reuse, KV memory is
    2 x layers x heads x head_dim x context x bytes, growing linearly.
  - On CPU, torch intra-op threads default to physical cores (#5).
  - LLM generation is covered for GPU, but the multi-turn re-prefill pattern
    and CPU placement are not.
- **Emulation.** Random-init tiny decoder (2-6 layers, d=256-512, vocab
  8-32k) in pure torch. No weights.
- **Knobs:**
  - turns and tokens per turn
  - cache reuse on or off
  - model width and depth
  - vocab size (logits memory)
  - threads
  - dynamic int8 quantization (`torch.ao.quantization.quantize_dynamic`)
  - number of agents sharing one model (batching vs serial)

#### A7. Evaluation harness runs
- **Prevalence.** lm-evaluation-harness, SWE-bench, HumanEval-style exec
  scoring and LLM-as-judge are routine batch jobs. `--batch_size auto` probes
  by halving on OOM, so observed peak depends on the probe procedure.
  [web] https://github.com/EleutherAI/lm-evaluation-harness ;
  https://gist.github.com/daniellepintz/c48c9e61a9a4798552b6ac22bc3a1959 ;
  https://www.swebench.com/SWE-bench/reference/harness/
- **Mechanism:**
  - items x samples (pass@k) transcripts kept in memory until the final report
  - exec-based scoring spawns subprocesses with timeouts (A3)
  - regex extraction (#26)
  - per-item result objects
  - auto-batch probing produces a transient peak at a deliberately
    too-large batch
- **Knobs:**
  - items, samples per item
  - exec concurrency
  - transcript retention (all vs streaming to JSONL)
  - judge-call fan-out (A2)
  - auto vs fixed batch

#### A8. Synthetic-data generation pipelines
- **Mechanism.** Generate (stub LLM or templating), then filter (regex/quality
  heuristics), dedup (exact hash #32 or MinHash #10), then write. Peak depends
  on whether the pipeline buffers all generations before dedup (memory grows
  with the sample count) or streams with a bounded dedup index (memory grows
  with unique items only). The covered families never mixed generation-side
  fan-out with dedup state.
- **Knobs:**
  - samples
  - duplicate rate
  - buffer vs stream
  - dedup method
  - output format (JSONL vs Parquet row groups, #17)

### 6.3 Reinforcement learning

**Prevalence evidence.**
- Gymnasium vector APIs (AsyncVectorEnv uses processes + pipes; shared-memory
  obs by default): [web] https://gymnasium.farama.org/api/vector/async_vector_env/
- RLlib env-runner scaling. One forum report has each remote env actor at
  about 600 MB for a trivial env. Memory "resources" are bookkeeping only.
  [web] https://docs.ray.io/en/latest/rllib/scaling-guide.html ;
  https://discuss.ray.io/t/remote-env-taking-too-much-memory-at-start/10060 ;
  https://discuss.ray.io/t/handling-lots-of-policies-and-large-obs-spaces/23567
- Replay-buffer memory (SB3 `optimize_memory_usage` about halves it;
  compressed buffers report 95% less; about 20 GB for 1M Atari experiences in
  a memory-efficient buffer): [web]
  https://pypi.org/project/sb3-extra-buffers/ ;
  https://nnabla-rl.readthedocs.io/en/stable/_modules/nnabla_rl/replay_buffers/memory_efficient_atari_buffer.html ;
  https://lightrun.com/answers/dlr-rm-stable-baselines3-bug-optimize_memory_usage-not-compatible-with-handle_timeout_termination ;
  https://www.Github.com/vwxyzjn/cleanrl/issues/460
- GRPO / LLM RL (TRL colocated vLLM, `vllm_gpu_memory_utilization`, sleep
  mode; completions = prompts x num_generations): [web]
  https://huggingface.co/blog/vllm-colocate ;
  https://huggingface.co/docs/trl/main/en/vllm_integration ;
  https://swift.readthedocs.io/en/v4.1/Instruction/GRPO/GetStarted/GRPO.html.
  This repo's CLAUDE.md already records the 151k-vocab full-logits OOM on a
  16 GB GPU, which is the same mechanism.
- MCTS tree size equals the simulation budget per search; papers note the
  implicit "enough memory" assumption.
  [web] https://arxiv.org/pdf/2602.23318 ;
  https://kiwix.lema.org/stackoverflow.com_en_all_2023-11/questions/57247006/why-would-alpha-zero-not-run-out-of-memory

#### R1. Vectorized numpy physics envs vs per-env Python loop
- **Mechanism.**
  - CartPole/Pendulum/point-mass dynamics written batched over num_envs in
    numpy: CPU time per step is about constant + num_envs x tiny. It stays
    single-core unless BLAS-heavy.
  - The same env as num_envs Python objects stepped in a loop
    (SyncVectorEnv-style): CPU time is proportional to num_envs x Python
    overhead (about 10-50 us per step).
  - Memory is small. This is a CPU-time and CPU-cores family, testing whether
    the predictor knows that more cores do not help.
- **Knobs:**
  - num_envs
  - batched vs looped
  - obs dim
  - steps
  - physics substeps
  - numba-jitted step (#33)

#### R2. Subprocess vector envs
- **Mechanism.**
  - num_envs worker processes, each an interpreter plus whatever the env module
    imports. If the env module imports torch, that is about 300+ MB per worker
    under spawn/forkserver, but shared under fork (CoW, #3).
  - Shared-memory obs buffers cost num_envs x obs bytes x 2 (shm + copy in
    parent unless `copy=False`). shm counts toward the cgroup.
  - CPU: up to num_envs busy cores during rollout.
- **Knobs:**
  - num_envs
  - start method
  - env-module import set
  - `shared_memory`
  - obs shape (vector vs 84x84x4 image)
  - `copy`
  - env step cost

#### R3. Replay buffers
- **Mechanism.**
  - Capacity x (obs + next_obs) x dtype bytes, plus actions, rewards and dones.
  - Atari-scale: 1M x 84x84x4 uint8 x 2 is about 56 GB naive.
    `optimize_memory_usage` drops next_obs (about half). Storing single frames
    and reconstructing stacks gives about 1/8.
  - Storing obs as float32 instead of uint8 is 4x.
  - **Lazy page commit:** `np.zeros`/`np.empty` of the full capacity reserves
    virtual memory only. RSS grows with the fill level, so a short run never
    touches most of the buffer while `np.ones`/`np.full` commits everything up
    front. Peak therefore depends on min(steps, capacity), not on capacity.
    This is an excellent trap for code-reading predictors.
  - Prioritized replay adds a sum-tree of 2 x capacity float64 plus a min-tree.
  - Python-list-of-tuples buffers carry per-object overhead (about 5-10x).
- **Knobs:**
  - capacity
  - steps run
  - obs shape and dtype
  - next_obs stored or derived
  - frame-stack strategy
  - allocation function (zeros vs ones vs list)
  - PER on or off
  - buffer device (see R5)

#### R4. PPO on CPU: rollout and learner phases
- **Mechanism.**
  - Phase 1 rollout: num_envs x n_steps env steps (single-threaded Python or
    R2 subprocesses) plus small batched policy forwards.
  - Phase 2 learn: n_epochs x minibatches of torch forward/backward using
    intra-op threads.
  - The rollout buffer is num_envs x n_steps x (obs + logp + value + adv).
  - Memory is a sawtooth and CPU parallelism differs by phase. Mean CPU
    usage and the best request diverge, which tests the cores definition (Q2
    in section 5).
- **Knobs:**
  - num_envs, n_steps, n_epochs, minibatch size
  - network width
  - `torch.set_num_threads`
  - env step cost
  - subprocess vs in-process envs

#### R5. Off-policy RL with buffer placement on GPU vs host
- **Mechanism.**
  - With the buffer on GPU (common in CleanRL-style / JAX code for speed),
    GPU memory is about buffer bytes + a small network. With the buffer on
    host, GPU memory is small but host RSS is large and pinned-memory staging
    is used.
  - The same algorithm and capacity can therefore have 10 GB on either side.
    This is a new GPU-vs-host split.
- **Knobs:**
  - buffer device
  - capacity
  - obs shape
  - batch size
  - `pin_memory`
  - network (MLP vs Nature-CNN)

#### R6. MCTS / self-play tree growth
- **Mechanism.**
  - Nodes are about simulations per move x (moves if the tree is reused
    across moves, else 1).
  - A Python node object with a dict of children costs about 0.5-1 KB. With
    `__slots__` and child arrays it is about 100-200 B. Preallocated numpy node
    pools are fixed-size.
  - Parallel self-play games (processes) multiply this.
  - Neural evaluation batching (virtual loss) adds a batch of states.
  - CPU is pure-Python tree traversal, single-core per game.
- **Emulation.** Tic-tac-toe/Connect-4/random game with branching factor b.
  A random-init tiny value/policy net, or a rollout policy, for the leaf
  value.
- **Knobs:**
  - simulations per move
  - branching factor
  - tree reuse
  - node representation
  - games in parallel
  - eval batch size
  - transposition table (dict keyed by state, so growth is unbounded)

#### R7. GRPO-style LLM RL on one GPU
- **Mechanism.** Per step:
  - prompts x G completions generated with KV cache, giving
    2 x L x H x d_h x (prompt + completion) x B bytes;
  - logprobs for the policy (with grad) and for the reference model (no grad)
    over B x completion tokens. Full logits are B x T x V x 2-4 bytes and
    dominate with large vocab unless `logits_to_keep` / chunked log-softmax
    is used;
  - Adam states 2 x params fp32 for full fine-tune;
  - a reference model copy (1x params), avoided with LoRA (reference = base
    with adapter disabled) or with beta=0 (no KL);
  - gradient checkpointing trades compute for activation memory.

  Generation and learning are distinct phases (as in R4), so the peak can come
  from either.
- **Emulation.** Random-init decoder of 50-300M parameters with 32k vocab fits
  a T4/L4. The reward is a synthetic verifiable function (string match /
  arithmetic) and needs no weights.
- **Knobs:**
  - G (num_generations)
  - prompts per step
  - max completion length
  - vocab size
  - full FT vs LoRA
  - beta (reference on or off)
  - `logits_to_keep` / chunked loss
  - gradient checkpointing
  - dtype (fp16+GradScaler on T4, bf16 on L4, per CLAUDE.md)
  - generation via `generate` vs a hand KV loop

#### R8. Evolution strategies / population search
- **Mechanism.**
  - Population x params perturbation matrix, or seed-regenerated noise:
    O(params) memory instead of O(pop x params). That is a code-level knob
    with a pop-x difference.
  - Fitness evals run in parallel processes.
- **Knobs:**
  - population size
  - params
  - materialized vs regenerated noise
  - workers

#### R9. Self-play league / policy snapshot pool
- **Mechanism.** Opponent snapshots kept in memory, snapshots x model size
  (RLlib `policy_map_capacity`). On GPU, snapshots on device vs CPU offload
  decides the GPU footprint.
- **Knobs:**
  - snapshot count
  - model size
  - device placement
  - sampling distribution over snapshots

### 6.4 Other modern categories

#### M2. RAG index build (chunk -> embed -> index)
- **Prevalence.** Ray Data / OpenShift AI / AWS RAG ingestion reference
  architectures. Streaming execution bounds memory to the in-flight window.
  [web] https://docs.ray.io/en/latest/_collections/ray-overview/examples/e2e-rag/notebooks/02_Scalable_RAG_Data_Ingestion_with_Ray_Data.html ;
  https://developers.redhat.com/articles/2026/07/28/build-distributed-rag-pipeline-ray-data-openshift-ai ;
  https://aws.amazon.com/blogs/big-data/build-a-rag-data-ingestion-pipeline-for-large-scale-ml-workloads ;
  https://docs.nvidia.com/reference-architectures/enterprise-rag-ingestion-scaling-guide/summary.md
- **Mechanism.** Encoder inference itself is covered. What is new:
  - chunk overlap multiplies tokens by about 1/(1 - overlap/chunk);
  - materialize-all-chunks-then-embed vs streaming;
  - IVF training is k-means on a sample: nlist x d centroids, plus a sample
    copy, with CPU proportional to iterations x sample x nlist;
  - PQ codebook training;
  - add-batch size;
  - the final index bytes (flat 4d vs PQ m bytes per vector).
- **Knobs:**
  - chunk size and overlap
  - streaming vs materialized
  - nlist, m, nbits
  - training sample size
  - add batch
  - index type
  - embedding dim (stub embedder: random projection of hashed tokens, so no
    weights)

#### M3. Monte Carlo risk simulation
- **Mechanism.**
  - A fully vectorized paths x steps float64 array (1e6 x 252 is about 2 GB)
    vs chunked paths with running summaries (constant memory).
  - Intermediate temporaries in expressions (`np.exp(np.cumsum(...))`) double
    or triple the footprint unless `out=` is used.
  - CPU: single-thread numpy for elementwise work, multi-thread only for BLAS
    or numexpr.
- **Knobs:**
  - paths, steps
  - chunk size
  - dtype
  - store paths vs summaries
  - `out=` in-place
  - antithetic/QMC (`scipy.stats.qmc`)
  - processes for parallelism

#### M4. Discrete-event simulation
- **Mechanism.**
  - Memory is set by concurrently live entities (queue lengths under load:
    near-critical utilization makes queues and memory blow up nonlinearly,
    since queue length grows like rho/(1-rho)).
  - Plus the event heap, plus per-event logging if every event is appended to
    a list.
  - CPU is single-threaded Python. Utilization rho is a beautiful knob: same
    code, same horizon, wildly different memory.
- **Knobs:**
  - arrival and service rates (rho)
  - horizon
  - logging granularity
  - replications run serially vs in processes
  - simpy vs heapq implementation

#### M5. Optimization solvers
- **Prevalence.** Scheduling, routing and allocation batch jobs.
  [web] https://groups.google.com/g/or-tools-discuss/c/6lisu25KHwc ;
  https://groups.google.com/g/or-tools-discuss/c/d-3P1dq-RBY ;
  https://d-krupke.github.io/cpsat-primer/05_parameters.html
- **Mechanism:**
  - `scipy.optimize.milp` (HiGHS, in the base set) has a branch-and-bound tree
    whose memory and time depend on instance hardness (for example,
    correlated knapsack or tight set-cover instances), not on instance size
    alone.
  - `time_limit` caps CPU.
  - OR-Tools CP-SAT defaults `num_workers=0`, meaning all cores (host cores in
    a pod, #5). Memory scales with workers x model size ("multithreaded runs
    use a lot more memory").
  - LP size (nnz) sets the base memory.
- **Knobs:**
  - instance size
  - hardness/correlation parameter
  - presolve
  - time limit
  - mip_rel_gap
  - CP-SAT num_workers (+ortools)

#### M8. Sequence alignment dynamic programming
- **Mechanism.**
  - A score-only Smith-Waterman/Needleman-Wunsch keeps O(min(n,m)) memory.
  - Full traceback keeps an O(n x m) matrix (int8 to int32), so 30 kb x 30 kb
    is about 0.9-3.6 GB.
  - Biopython `PairwiseAligner.align` returns an iterator; calling `len()` or
    listing co-optimal alignments can explode with repetitive sequences.
  - CPU is O(nm), C-backed in Biopython, or numpy anti-diagonal vectorization
    if hand-written.
- **Knobs:**
  - sequence lengths
  - score-only vs traceback
  - repeat content
  - number of alignments enumerated
  - banded alignment width
  - batch of pairs across processes

### 6.5 Revised first wave (merging sections 1 and 6)

Top 15 by score x resource-mix balance:
1. A1 agent loop context growth
2. A2 asyncio fan-out
3. A3 subprocess sandboxes
4. R7 GRPO on one GPU
5. R3 replay buffers (lazy commit)
6. #2 glibc arenas
7. #3 fork CoW
8. #1 XGBoost hist
9. #5 BLAS oversubscription
10. #4 sparse densification
11. A4 vector store
12. R2 subprocess vector envs
13. M5 MILP hardness
14. #19 CUDA allocator fragmentation
15. #9 record-linkage block skew

Next tier, for breadth: R6, M4, #21, #8, #10, #11.

All 15 run offline with a stub LLM or random-init models. Only A4 (hnswlib /
faiss-cpu, optional, with a numpy baseline that needs none) and #1 (xgboost)
need packages beyond the base set.
