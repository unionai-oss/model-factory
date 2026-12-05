"""Data / ML / systems families (CPU).

The design (r4 §3) lists sixteen: ``xgboost_hist``, ``malloc_arenas`` (pilot-gated), ``fork_cow``,
``blas_oversub``, ``onehot_expand``, ``record_linkage``, ``minhash_dedup``, ``xml_parse``,
``excel_io``, ``partitioned_write``, ``seq_align``, ``kmer_count``, ``hash_pipeline``,
``perseries_fit``, ``montecarlo_risk``, ``kdtree_pairs``; reserves ``lightgbm_train``,
``des_simulation``, ``memo_cache``. ``xgboost_hist`` is the reference implementation.

``xgboost_hist`` (quantile_sketch): gradient-boosted trees with the ``hist`` method on a Parquet
table. Memory is the DataFrame, its ``to_numpy`` copy (float32 or float64; the frame released
or not), and the training matrix: a ``DMatrix`` holds the values, a ``QuantileDMatrix`` (and the
scikit-learn API, which builds one) only the quantized bins, one byte a cell up to 256 bins and
two above; plus per-node gradient histograms (features x bins, more nodes with depth and
``lossguide``) per thread. CPU: OpenMP threads, declared as ``n_jobs=k`` (scikit-learn API) or an
``OMP_NUM_THREADS`` preamble (native API), both forms ``declared_pools`` reads; xgboost would
otherwise inherit the harness's floor of 1. ``max_bin`` goes to both the quantized matrix and the
booster (xgboost 3.4 raises on a mismatch). The Parquet file's codec varies, so on-disk size is
not in-memory size (A-M4); some features carry nulls (xgboost's missing values).

``malloc_arenas`` (arena_retention): a thread pool encodes a Parquet column's strings into
1-48 KiB buffers (glibc ``malloc``, not pymalloc: above 512 B), checksums them (``zlib.crc32``
releases the GIL above 5 KiB), keeps every k-th buffer until the pass ends and frees the rest;
the main thread then builds a sample of the same size. glibc gives each pool thread its own arena,
the kept buffers pin each arena's high-water mark, and the main thread's arena cannot reuse those
holes: about twice the live data. ``mallopt(M_ARENA_MAX, 1)`` (one shared arena) brings it back
to about the live data (measured on glibc: 1.73 -> 0.98 GiB); ``malloc_trim(0)`` per task or
between the phases, the usual advice, returns pages afterwards but does not lower the peak. The
allocator calls go through ``ctypes`` and are skipped where there is no ``libc.so.6`` (macOS:
the knobs then do nothing, so the laptop smoke test runs but does not show the effect). The work
list is the column: the live set is rows x buffer size / waves.

``fork_cow`` (cow_touch, process tree): a Parquet table becomes a module-level Python structure
(list of dicts, list of tuples, dict of lists, or a numpy record array), then a process pool scans
spans of it. Under ``fork`` a scan writes each object's refcount, so every page a worker touches is
copied into it: the tree grows to about (1 + workers x touched fraction) x the structure, while a
record array's buffer stays shared. ``gc.freeze()`` before the pool keeps the child's collector off
the inherited objects. Under ``spawn`` / ``forkserver`` each worker loads its own copy in the
pool's initializer: (1 + workers) x the structure whatever the touch. The pool lives for one pass.
The cap is lower than the module's (``_COW_CAP_GIB``: a 2x tree reached the 10 GiB guard in
rt3-pilot-1) and a pass-time model bounds the scans and the spawned loads.

``blas_oversub`` (nested_threads, process tree): a process (or thread) pool of P workers over row
blocks of an ``npy`` matrix (each worker copies its block out of a memory map), each block a
BLAS/LAPACK call (Gram matrix, projection + tanh, least squares, scikit-learn PCA) with T
OpenBLAS threads set in a preamble. Busiest cores are P x T (kept <= 6, so never censored at the
7-core slot); memory is P interpreters (with scikit-learn's import for PCA), P blocks and the op's
temporaries, plus the mapped file's page cache.

``onehot_expand`` (densification): categorical columns with Zipf-skewed levels expanded to an
indicator matrix: ``pd.get_dummies`` dense (uint8 / float32 / float64) or sparse,
``OneHotEncoder`` dense or sparse, or a wide ``pivot_table`` / ``unstack`` of a skewed key by one
or two categorical columns. Memory is rows x levels present (cardinality and skew are in the data,
not in the footer) x itemsize for dense paths, rows x columns for sparse ones, keys x
column-level product for pivots.

``record_linkage`` (pair_explosion): blocking on a Zipf-skewed key (surname, zip, surname+first
name, zip area), blocks capped (truncated or skipped above the cap), every candidate pair scored
in numpy (character agreement on fixed-width names, first-name and birth-date agreement) and the
top matches re-scored with ``difflib``. Memory is the sum over blocks of min(b, cap)^2 / 2 pairs
x the bytes a scored pair costs: all pairs at once, all pairs indexed and scored in chunks, or
block by block on a thread pool (threads x the largest blocks). Draws keep >= 4M pairs (rt3-pilot-1
saw 161-226 MiB, a 1.43x spread, at the old sizes), and the 2x peak and pass are checked at 2x:
pairs grow up to quadratically with the rows.

``minhash_dedup`` (signature_index): word k-shingles of a text column (Parquet or gzip JSONL;
pyarrow split + dictionary encode, shingles hashed in numpy), MinHash signatures in batches on a
thread pool (batch shingles x permutations of uint64 temporaries), and an LSH index of bands x
rows: one dict per band of Python bytes keys and doc lists (docs x bands Python entries) or a
sorted array per band; candidate links go to scipy's connected components. The row count comes
from a 2x pass time drawn below the limit (rt3-pilot-1 ran one pass at 4x the budget: the
signatures cost ~shingles x permutations, whatever the threads).

``xml_parse`` (tree_materialization): an XML export (child elements or attributes) read with
ElementTree or lxml: a full parse (lxml with an XPath selection), ``iterparse`` with ``clear()``
(constant memory), ``iterparse`` without it (the classic bug: the whole tree), or
``pd.read_xml``; records kept as dicts and turned into a DataFrame, or aggregated on the fly.

``excel_io`` (cell_objects): an xlsx sheet read with openpyxl (normal mode: a Cell object per
cell, ~50x the file), ``read_only=True`` (streamed rows) or ``pd.read_excel``; a report of one
or more sheets written back with a normal workbook (all cells resident until saved),
``write_only=True`` or ``DataFrame.to_excel``. The xlsx file is a small fraction of the memory.
The report overwrites one path in the working directory each pass (no disk growth).

``lightgbm_train`` (histogram_pool; reserve, registered inactive): LightGBM on a Parquet table:
the frame and its ``to_numpy`` copy, the binned Dataset (one or two bytes a cell by ``max_bin``),
the histogram cache (leaves x features x bins, capped by ``histogram_pool_size``) and per-thread
histograms when row-wise; threads as ``n_jobs=k`` or an ``OMP_NUM_THREADS`` preamble.
"""

from __future__ import annotations

from functools import lru_cache
from random import Random

import numpy as np

from .kit import POOLS, Family, array, budget, col, gib, indent, log_uniform, loop, resample, table

#: Generators resample knobs until the estimated peak at 1x is under this (2x stays under the
#: 10 GiB guard, with room for the estimate's error).
_CAP_GIB = 4.5
#: Pass-time models (``*_seconds``) are laptop calibrations (round 26, M-series) times the
#: cluster's slowdown (rt3-pilot-1: passes 1.5-3x longer); one 2x pass stays under 40% of the
#: shortest budget (30 s), so a pass that starts just before the budget ends stays inside the
#: pilot gate's 1.5x overrun.
_CLUSTER = 2.5
_PASS_S = 12.0


# ── shared: the Zipf columns ``inputs`` writes (``min(zipf(a), hi) - 1``) ──


@lru_cache(maxsize=256)
def _zipf_p(a: float, hi: int) -> np.ndarray:
    """Level probabilities of a Zipf column with exponent `a` clipped to `hi` levels."""
    big = 10_000
    k = np.arange(1, big + 1, dtype=float)
    zeta = float((k**-a).sum() + big ** (1 - a) / (a - 1) - 0.5 * big**-a)
    p = np.arange(1, hi, dtype=float) ** -a / zeta
    out = np.append(p, max(0.0, 1.0 - p.sum()))
    out.setflags(write=False)
    return out


def _present(n: float, a: float, hi: int) -> float:
    """Expected number of distinct levels in `n` draws."""
    return float((1.0 - np.exp(-n * _zipf_p(a, hi))).sum())


def _draw_until(rng: Random, draw, ok, tries: int = 400) -> dict:
    """Knobs from `draw` until `ok` (the last draw if none passes)."""
    k = draw(rng)
    for _ in range(tries):
        if ok(k):
            return k
        k = draw(rng)
    return k


# ── xgboost_hist (reference) ────────────────────────────────────────────


def _xgboost_hist_estimate(k: dict) -> float:
    cells = k["rows"] * k["n_feat"]
    frame = cells * 4 * (0 if k["release"] else 1)
    x = cells * (4 if k["dtype"] == "float32" else 8)
    matrix = cells * 4.5 if k["mode"] == "dmatrix" else cells * (1 if k["max_bin"] <= 256 else 2)
    hist = k["threads"] * (2 ** min(k["depth"], 10)) * k["n_feat"] * k["max_bin"] * 16
    return gib(max(frame + x, x + matrix) + hist) + 0.3


def _xgboost_hist(rng: Random) -> dict:
    k = rng.choice(POOLS)
    rows = int(log_uniform(rng, 1e5, 1.5e6))
    n_feat = rng.choice([8, 16, 32, 48])
    dtype = rng.choice(["float32", "float64"])
    mode = rng.choice(["sklearn", "dmatrix", "quantile", "quantile"])
    depth = rng.choice([4, 6, 8, 10])
    max_bin = rng.choice([64, 256, 1024])
    rounds = rng.choice([10, 20, 40])
    policy = rng.choice(["depthwise", "depthwise", "lossguide"])
    release = rng.random() < 0.5
    codec = rng.choice(["snappy", "zstd", "none"])
    null_frac = rng.choice([0.0, 0.0, 0.05, 0.3])
    cols = [col(f"f{i}", "f32", **({"null_frac": null_frac} if null_frac and i % 2 else {})) for i in range(n_feat)]
    cols.append(col("label", "f32"))
    body = [budget(rng), "df = pd.read_parquet(train_path)",
            f'X = df.drop(columns="label").to_numpy(dtype=np.{dtype})', 'y = df["label"].to_numpy()']
    if release:
        body.append("del df")
    if mode == "sklearn":
        body.append(f'model = xgb.XGBRegressor(tree_method="hist", max_depth={depth}, max_bin={max_bin}, '
                    f'n_estimators={rounds}, grow_policy="{policy}", n_jobs={k})')
        work = ["model.fit(X, y)"]
        preamble = ""
    else:
        body.append("dtrain = xgb.DMatrix(X, label=y)" if mode == "dmatrix"
                    else f"dtrain = xgb.QuantileDMatrix(X, label=y, max_bin={max_bin})")
        body.append(f'params = {{"tree_method": "hist", "max_depth": {depth}, "max_bin": {max_bin}, '
                    f'"grow_policy": "{policy}", "objective": "reg:squarederror"}}')
        work = [f"booster = xgb.train(params, dtrain, num_boost_round={rounds})"]
        preamble = f'import os\nos.environ["OMP_NUM_THREADS"] = "{k}"'
    body += loop(work) + ['return {"passes": passes}']
    knobs = {"threads": k, "rows": rows, "n_feat": n_feat, "dtype": dtype, "mode": mode, "depth": depth,
             "max_bin": max_bin, "rounds": rounds, "policy": policy, "release": release, "codec": codec,
             "null_frac": null_frac}
    return {"imports": "import os\nimport time\nimport numpy as np\nimport pandas as pd\nimport xgboost as xgb",
            "preamble": preamble, "body": "\n".join(body),
            "inputs": [table("train", "parquet", rows, cols, codec=codec)], "knobs": knobs}


# ── malloc_arenas ───────────────────────────────────────────────────────


def _malloc_arenas_estimate(k: dict) -> float:
    traffic = k["rows"] * k["obj_kib"] * 1024
    live = traffic / k["waves"]
    held = live if k["arena_max"] == 1 else 2 * live  # malloc_trim does not lower the peak (measured)
    payload = k["rows"] * (k["plen"] + 90)  # the column as Python str + list slots
    return gib(held + payload + traffic / k["keep_every"]) + 0.15


def _malloc_arenas_seconds(k: dict) -> float:
    """One 2x pass on the cluster: the per-row encode loop (GIL-bound) plus the bytes encoded and
    checksummed (the pool's blocks and the every-`waves` sample)."""
    rows = 2 * k["rows"]
    traffic = rows * k["obj_kib"] * 1024 * (1 + 1 / k["waves"])
    return _CLUSTER * (rows * 0.5e-6 + traffic * 0.35e-9 + 0.1)


def _malloc_arenas_draw(rng: Random) -> dict:
    plen = rng.choice([32, 64, 128])
    obj_kib = rng.choice([1, 4, 16, 48])
    traffic = log_uniform(rng, 0.4, 3.0) * 2**30
    return {"threads": rng.choice(POOLS), "arena_max": rng.choice([None, None, 1]),
            "trim": rng.choice(["none", "none", "task", "phase"]), "plen": plen, "obj_kib": obj_kib,
            "rep": max(1, obj_kib * 1024 // plen), "waves": rng.choice([2, 4, 8]),
            "keep_every": rng.choice([16, 64, 256]), "rows": int(traffic / (obj_kib * 1024)),
            "codec": rng.choice(["snappy", "zstd", "none"])}


def _malloc_arenas(rng: Random) -> dict:
    k = resample(rng, _malloc_arenas_draw,
                 lambda x: _malloc_arenas_estimate(x) if _malloc_arenas_seconds(x) <= _PASS_S else 99.0, _CAP_GIB)
    threads, rep, waves, keep = k["threads"], k["rep"], k["waves"], k["keep_every"]
    chunks = threads * waves
    body = [budget(rng), "try:", '    libc = ctypes.CDLL("libc.so.6")', "except OSError:  # not glibc",
            "    libc = None"]
    if k["arena_max"]:
        body += ["if libc is not None:", f"    libc.mallopt(-8, {k['arena_max']})  # M_ARENA_MAX"]
    body += ['payload = pq.read_table(events_path, columns=["payload"]).column("payload").to_pylist()',
             "n = len(payload)",
             f"bounds = [(i * n // {chunks}, (i + 1) * n // {chunks}) for i in range({chunks})]",
             "", "", "def encode(bound):", "    lo, hi = bound",
             f"    block = [payload[i].encode() * {rep} for i in range(lo, hi)]", "    crc = 0",
             "    for b in block:", "        crc = zlib.crc32(b, crc)", f"    keep = block[::{keep}]",
             "    del block"]
    if k["trim"] == "task":
        body += ["    if libc is not None:", "        libc.malloc_trim(0)"]
    body += ["    return crc, keep", "", ""]
    work = ["parts = list(pool.map(encode, bounds))", "kept = [b for _, part in parts for b in part]"]
    if k["trim"] == "phase":
        work += ["if libc is not None:", "    libc.malloc_trim(0)"]
    work += [f"sample = [payload[i].encode() * {rep} for i in range(0, n, {waves})]", "check = 0",
             "for b in sample:", "    check = zlib.crc32(b, check)", "n_kept = len(kept)",
             "del parts, kept, sample"]
    body += [f"with ThreadPoolExecutor(max_workers={threads}) as pool:", *indent(loop(work)),
             'return {"passes": passes, "kept": n_kept}']
    cols = [col("event_id", "i64", distinct=1 << 40), col("payload", "str", len=k["plen"]),
            col("ts", "i64", distinct=1 << 40), col("kind", "cat", distinct=12)]
    return {"imports": ("import ctypes\nimport os\nimport time\nimport zlib\n"
                        "from concurrent.futures import ThreadPoolExecutor\nimport pyarrow.parquet as pq"),
            "body": "\n".join(body), "inputs": [table("events", "parquet", k["rows"], cols, codec=k["codec"])],
            "knobs": k}


# ── fork_cow ────────────────────────────────────────────────────────────

#: Bytes a row costs in each container (7 columns, the name's length added), measured.
_COW_ROW = {"dicts": 560, "tuples": 300, "columns": 250, "numpy": 40}
_COW_COLS = ["order_id", "customer", "amount", "qty", "name", "ts", "region"]

_COW_LOAD = {
    "dicts": '    RECORDS = df.to_dict("records")',
    "tuples": "    RECORDS = list(df.itertuples(index=False, name=None))",
    "columns": "    RECORDS = {c: df[c].tolist() for c in df.columns}",
    "numpy": ('    RECORDS = np.rec.fromarrays([df["order_id"].to_numpy(), df["amount"].to_numpy(), '
              'df["qty"].to_numpy(), df["name"].to_numpy().astype("S")], names="order_id,amount,qty,name")'),
}
_COW_SCAN = {
    "dicts": ["    for r in RECORDS[lo:hi]:", '        total += r["amount"] * r["qty"] + len(r["name"])',
              '        if r["qty"] % 10 == 0:', '            hits.append((r["order_id"], r["amount"]))'],
    "tuples": ["    for r in RECORDS[lo:hi]:", "        total += r[2] * r[3] + len(r[4])", "        if r[3] % 10 == 0:",
               "            hits.append((r[0], r[2]))"],
    "columns": ['    ids, amount, qty, name = RECORDS["order_id"], RECORDS["amount"], RECORDS["qty"], RECORDS["name"]',
                "    for i in range(lo, hi):", "        total += amount[i] * qty[i] + len(name[i])",
                "        if qty[i] % 10 == 0:", "            hits.append((ids[i], amount[i]))"],
    "numpy": ["    r = RECORDS[lo:hi]", "    total = float((r.amount * r.qty).sum() + np.char.str_len(r.name).sum())",
              "    hits = np.flatnonzero(r.qty % 10 == 0)"],
}


#: Bytes a row costs a process that loads its own copy under spawn / forkserver (the structure,
#: the Arrow pool's retained pages and the frame's leftovers), measured at 2x on Linux.
_COW_SPAWN_ROW = {"dicts": 700, "tuples": 570, "columns": 480, "numpy": 140}
#: Python seconds a row costs to scan (a worker) and to build (a spawned loader), laptop.
_COW_SCAN_S = {"dicts": 0.3e-6, "tuples": 0.25e-6, "columns": 0.4e-6, "numpy": 0.02e-6}
_COW_BUILD_S = {"dicts": 1.0e-6, "tuples": 0.5e-6, "columns": 0.3e-6, "numpy": 0.15e-6}
#: fork_cow's cap: its 2x tree reached the 10 GiB guard in rt3-pilot-1 (10,249 MiB) at a 4.5 GiB
#: cap; this keeps the 2x tree near 7 GiB.
_COW_CAP_GIB = 3.2


def _fork_cow_touched(k: dict) -> float:
    """Fraction of the structure one worker touches (its tasks' spans are adjacent)."""
    tasks = k["workers"] * k["per_worker"]
    step = (1 - k["touch"]) / (tasks - 1)
    return min(1.0, k["touch"] + (k["per_worker"] - 1) * step)


def _fork_cow_estimate(k: dict) -> float:
    s = k["rows"] * (_COW_ROW[k["container"]] + k["name_len"])
    frame = k["rows"] * (60 + k["name_len"])
    if k["method"] == "fork":
        copies = 0.0 if k["container"] == "numpy" else k["workers"] * _fork_cow_touched(k) * s
        return gib(s + frame + copies) + 0.15 + k["workers"] * 0.01
    per = k["rows"] * (_COW_SPAWN_ROW[k["container"]] + k["name_len"])  # a fresh interpreter importing pandas
    return gib(s + frame + k["workers"] * per) + 0.15 + k["workers"] * 0.1


def _fork_cow_seconds(k: dict) -> float:
    """One pass at 2x, cluster seconds: the pool's start (spawned workers import pandas and build
    their own copy), the scans (a worker's tasks run back to back) and fork's page copies."""
    rows, c, w = 2 * k["rows"], k["container"], k["workers"]
    scan = k["per_worker"] * k["touch"] * rows * _COW_SCAN_S[c]
    if k["method"] == "fork":
        s = rows * (_COW_ROW[c] + k["name_len"])
        cow = 0.0 if c == "numpy" else _fork_cow_touched(k) * s / 0.7e9
        start = 0.05 * w
    else:
        cow = 0.0
        start = 1.0 + rows * (0.2e-6 + _COW_BUILD_S[c]) * 1.3  # interpreter + pandas, read + build
    return _CLUSTER * (start + scan + cow + 0.2)


def _fork_cow_draw(rng: Random) -> dict:
    method = rng.choice(["fork", "fork", "fork", "forkserver", "spawn"])
    return {"workers": rng.choice(POOLS[1:]), "method": method,
            "container": rng.choice(["dicts", "dicts", "tuples", "columns", "numpy"]),
            "freeze": method == "fork" and rng.random() < 0.4, "touch": rng.choice([0.25, 0.5, 1.0]),
            "per_worker": rng.choice([4, 8, 16]), "rows": int(log_uniform(rng, 2e5, 2.5e6)),
            "name_len": rng.choice([8, 16, 32]), "codec": rng.choice(["snappy", "zstd"])}


def _fork_cow_ok(k: dict) -> bool:
    """Under the cap, and one 2x pass within ``_PASS_S`` on the cluster."""
    return _fork_cow_estimate(k) <= _COW_CAP_GIB and _fork_cow_seconds(k) <= _PASS_S


def _fork_cow(rng: Random) -> dict:
    k = _draw_until(rng, _fork_cow_draw, _fork_cow_ok)
    c, w, tasks = k["container"], k["workers"], k["workers"] * k["per_worker"]
    helpers = ["RECORDS = None", "", "", "def load(path):", "    global RECORDS", "    df = pd.read_parquet(path)",
               _COW_LOAD[c], "    return len(df)", "", "", "def scan(span):", "    lo, hi = span"]
    if c != "numpy":
        helpers += ["    total = 0.0", "    hits = []"]
    helpers += _COW_SCAN[c] + ["    return total, len(hits)"]
    body = [budget(rng), "n = load(orders_path)"]
    if k["freeze"]:
        body.append("gc.freeze()  # keep the collector off the inherited objects")
    body += [f"span = int(n * {k['touch']})",
             f"spans = [(t * (n - span) // {tasks - 1}, t * (n - span) // {tasks - 1} + span) for t in range({tasks})]",
             f'ctx = mp.get_context("{k["method"]}")']
    if k["method"] == "fork":
        pool = f"with ProcessPoolExecutor(max_workers={w}, mp_context=ctx) as pool:"
    else:
        pool = (f"with ProcessPoolExecutor(max_workers={w}, mp_context=ctx, initializer=load, "
                "initargs=(orders_path,)) as pool:")
    body += loop([pool, f"    totals = list(pool.map(scan, spans, chunksize={k['per_worker']}))",
                  "n_hits = sum(h for _, h in totals)", "del totals"])
    body.append('return {"passes": passes, "hits": n_hits}')
    cols = [col("order_id", "i64", distinct=1 << 40), col("customer", "cat", dist="zipf", a=1.2, distinct=5000),
            col("amount", "f64"), col("qty", "i32", distinct=1000), col("name", "str", len=k["name_len"]),
            col("ts", "i64", distinct=1 << 40), col("region", "cat", distinct=20)]
    imports = ("import gc\nimport multiprocessing as mp\nimport os\nimport time\n"
               "from concurrent.futures import ProcessPoolExecutor\nimport numpy as np\nimport pandas as pd")
    return {"imports": imports, "helpers": "\n".join(helpers), "body": "\n".join(body),
            "inputs": [table("orders", "parquet", k["rows"], cols, codec=k["codec"])], "knobs": k}


# ── blas_oversub ────────────────────────────────────────────────────────

_BLAS_OPS = {
    "gram": ["    G = B.T @ B", "    return float(np.trace(G))"],
    "project": ["    W = np.random.default_rng(0).standard_normal((B.shape[1], B.shape[1])).astype(B.dtype)",
                "    Y = np.tanh(B @ W)", "    return float(Y.sum())"],
    "lstsq": ["    coef = np.linalg.lstsq(B[:, 1:], B[:, 0], rcond=None)[0]", "    return float(coef.sum())"],
    "pca": ["    pca = PCA(n_components=8).fit(B)", "    return float(pca.explained_variance_ratio_.sum())"],
}
#: Flops per row / d^2, roughly (lstsq: an SVD-based solver; pca: covariance + eigh).
_BLAS_COST = {"gram": 1.0, "project": 1.0, "lstsq": 4.0, "pca": 1.5}


def _blas_oversub_estimate(k: dict) -> float:
    isz = 4 if k["dtype"] == "float32" else 8
    blk = k["rows"] * k["d"] * isz / k["blocks"]
    temp = {"gram": 0.2, "project": 2.0, "lstsq": 2.5, "pca": 2.2}[k["op"]] * blk
    work = k["procs"] * (blk + temp)  # each worker reads its block from the memory-mapped file
    if k["outer"] == "process":
        base = 0.12 if k["op"] == "pca" else 0.035
        return gib(work + blk) + 0.12 + k["procs"] * base
    return gib(work + blk) + (0.2 if k["op"] == "pca" else 0.1)


def _blas_oversub_draw(rng: Random) -> dict:
    procs = rng.choice(POOLS)
    blas = rng.choice([t for t in (1, 1, 2, 3, 6) if procs * t <= 6])
    op = rng.choice(sorted(_BLAS_OPS))
    d = rng.choice([128, 256, 512])
    blocks = rng.choice([12, 24, 48])
    flops = log_uniform(rng, 1e10, 6e10)
    rows = max(blocks * d * 2, int(flops / (_BLAS_COST[op] * d * d)))
    return {"procs": procs, "blas_threads": blas, "env": blas > 1 or rng.random() < 0.5,
            "outer": rng.choice(["process", "process", "thread"]), "op": op, "d": d,
            "dtype": rng.choice(["float64", "float64", "float32"]), "blocks": blocks, "rows": rows}


def _blas_oversub(rng: Random) -> dict:
    k = resample(rng, _blas_oversub_draw, _blas_oversub_estimate, _CAP_GIB)
    t, p = k["blas_threads"], k["procs"]
    preamble = ""
    if k["env"]:
        preamble = (f'import os\nos.environ["OPENBLAS_NUM_THREADS"] = "{t}"\n'
                    f'os.environ["OMP_NUM_THREADS"] = "{t}"')
    helpers = ["def fit_block(args):", "    path, lo, hi = args", '    B = np.array(np.load(path, mmap_mode="r")[lo:hi])',
               *_BLAS_OPS[k["op"]]]
    pool = "ProcessPoolExecutor" if k["outer"] == "process" else "ThreadPoolExecutor"
    body = [budget(rng), 'n = np.load(features_path, mmap_mode="r").shape[0]',
            f"blocks = [(features_path, i * n // {k['blocks']}, (i + 1) * n // {k['blocks']}) "
            f"for i in range({k['blocks']})]",
            f"with {pool}(max_workers={p}) as pool:",
            *indent(loop(["scores = list(pool.map(fit_block, blocks))", "best = max(scores)", "del scores"])),
            'return {"passes": passes, "best": best}']
    imports = f"import os\nimport time\nfrom concurrent.futures import {pool}\nimport numpy as np"
    if k["op"] == "pca":
        imports += "\nfrom sklearn.decomposition import PCA"
    return {"imports": imports, "preamble": preamble, "helpers": "\n".join(helpers), "body": "\n".join(body),
            "inputs": [array("features", [k["rows"], k["d"]], k["dtype"])], "knobs": k}


# ── onehot_expand ───────────────────────────────────────────────────────

_ITEMSIZE = {"uint8": 1, "float32": 4, "float64": 8}


def _onehot_levels(k: dict) -> float:
    """Indicator columns: ``get_dummies`` makes one per level of the Parquet dictionary (the
    categorical's categories, observed or not); ``OneHotEncoder`` one per level present."""
    if k["method"].startswith("dummies"):
        lv = float(sum(k["card"]))
    else:
        lv = sum(_present(k["rows"], a, hi) for a, hi in zip(k["a"], k["card"]))
    return max(1.0, lv - (len(k["card"]) if k["drop_first"] else 0))


def _onehot_expand_estimate(k: dict) -> float:
    n, m = k["rows"], len(k["card"])
    frame = n * (m * 2 + 40)
    meth = k["method"]
    if meth in ("pivot", "unstack"):
        keys = _present(n, k["key_a"], k["key_card"])
        cols = float(np.prod([_present(n, a, hi) for a, hi in zip(k["a"][: k["pivot_cols"]],
                                                                  k["card"][: k["pivot_cols"]])]))
        cols = min(cols, n)
        return gib(frame + 3 * keys * cols * 8 + n * 64) + 0.2
    lv = _onehot_levels(k)
    isz = _ITEMSIZE[k["dtype"]]
    if meth == "dummies":
        work = n * lv * (isz + 4) * 1.3
    elif meth == "ohe":
        work = n * lv * isz + n * m * 8
    elif meth == "dummies_sparse":
        work = n * m * 60 + lv * 2000
    else:  # ohe_sparse
        work = n * m * (8 + 24)
    return gib(frame + work) + 0.25


def _onehot_expand_draw(rng: Random) -> dict:
    m = rng.choice([2, 3, 4, 6])
    meth = rng.choice(["dummies", "dummies", "dummies_sparse", "ohe", "ohe_sparse", "pivot", "unstack"])
    return {"method": meth, "card": [rng.choice([12, 60, 300, 1500, 8000]) for _ in range(m)],
            "a": [rng.choice([1.05, 1.2, 1.5, 2.0]) for _ in range(m)],
            "dtype": rng.choice(["uint8", "uint8", "float32", "float64"]), "drop_first": rng.random() < 0.3,
            "consumer": rng.choice(["xty", "colmean"]), "rows": int(log_uniform(rng, 5e4, 1.2e6)),
            "key_card": rng.choice([2000, 20000, 200000]), "key_a": rng.choice([1.05, 1.3, 1.8]),
            "pivot_cols": rng.choice([1, 1, 2]), "codec": rng.choice(["snappy", "zstd", "none"])}


def _onehot_ok(k: dict) -> bool:
    if _onehot_expand_estimate(k) > _CAP_GIB:
        return False
    if k["method"] == "dummies_sparse" and _onehot_levels(k) > 4000:  # a Python loop per level column
        return False
    return True


def _onehot_expand(rng: Random) -> dict:
    k = _draw_until(rng, _onehot_expand_draw, _onehot_ok)
    m, meth, dt = len(k["card"]), k["method"], k["dtype"]
    cats = [f"c{i}" for i in range(m)]
    body = [budget(rng), "df = pd.read_parquet(sales_path)", f"cats = {cats!r}",
            'y = df["y"].to_numpy(dtype=np.float32)']
    drop = ", drop_first=True" if k["drop_first"] else ""
    consume = "w = X.T @ y" if k["consumer"] == "xty" else "w = np.asarray(X.mean(axis=0)).ravel()"
    if meth == "dummies":
        work = [f"D = pd.get_dummies(df[cats], dtype=np.{dt}{drop})", "X = D.to_numpy(dtype=np.float32)", consume,
                "width = X.shape[1]", "del D, X"]
    elif meth == "dummies_sparse":
        work = [f"D = pd.get_dummies(df[cats], sparse=True, dtype=np.{dt}{drop})",
                "X = sparse.csr_matrix(D.sparse.to_coo())", consume, "width = X.shape[1]", "del D, X"]
    elif meth in ("ohe", "ohe_sparse"):
        dense = meth == "ohe"
        body.append(f'enc = OneHotEncoder(sparse_output={not dense}, dtype=np.{dt}, handle_unknown="ignore"'
                    + (', drop="first"' if k["drop_first"] else "") + ")")
        work = ["X = enc.fit_transform(df[cats])", consume, "width = X.shape[1]", "del X"]
    else:
        pc = cats[: k["pivot_cols"]]
        cols_arg = repr(pc[0]) if len(pc) == 1 else repr(pc)
        if meth == "pivot":
            work = [f'wide = df.pivot_table(index="key", columns={cols_arg}, values="amount", aggfunc="sum", '
                    "fill_value=0.0)"]
        else:
            work = [f'wide = df.groupby(["key", *{pc!r}], observed=True)["amount"].sum().unstack({pc!r}, '
                    "fill_value=0.0)"]
        work += ["X = wide.to_numpy()", "w = X.sum(axis=0)", "width = X.shape[1]", "del wide, X"]
    body += loop(work) + ['return {"passes": passes, "width": width}']
    cols = [col(c, "cat", dist="zipf", a=a, distinct=hi) for c, a, hi in zip(cats, k["a"], k["card"])]
    cols += [col("key", "i64", dist="zipf", a=k["key_a"], distinct=k["key_card"]), col("amount", "f64"),
             col("x0", "f64"), col("x1", "f64", null_frac=0.1), col("y", "f64")]
    imports = "import os\nimport time\nimport numpy as np\nimport pandas as pd"
    if meth == "dummies_sparse":
        imports += "\nfrom scipy import sparse"
    if meth.startswith("ohe"):
        imports += "\nfrom sklearn.preprocessing import OneHotEncoder"
    return {"imports": imports, "body": "\n".join(body),
            "inputs": [table("sales", "parquet", k["rows"], cols, codec=k["codec"])], "knobs": k}


# ── record_linkage ──────────────────────────────────────────────────────

#: Bytes a candidate pair costs: its index arrays, and on top while scored (+ the name length), measured.
_PAIR_SCORE_B = 16
_PAIR_INDEX_B = 32


def _block_probs(k: dict) -> np.ndarray:
    key = k["key"]
    if key == "last":
        return _zipf_p(k["last_a"], k["last_card"])
    if key == "zip":
        return _zipf_p(k["zip_a"], k["zip_card"])
    if key == "zip_area":
        p = _zipf_p(k["zip_a"], k["zip_card"])
        return np.add.reduceat(p, np.arange(0, len(p), 10))
    p, q = _zipf_p(k["last_a"], k["last_card"]), _zipf_p(1.6, 800)
    top = np.outer(p[:300], q[:300]).ravel()
    tail2 = (p**2).sum() * (q**2).sum() - (top**2).sum()  # the rest as one sum of squares
    return np.append(top, np.sqrt(max(tail2, 0.0)))


def _block_pairs(k: dict, factor: float = 1.0) -> tuple[float, float]:
    """(total candidate pairs, pairs of the `threads` largest blocks) at size `factor`: blocks grow
    with the rows, so pairs grow up to quadratically until the cap."""
    b = k["rows"] * factor * _block_probs(k)
    cap = k["cap"]
    kept = np.where(b > cap, cap if k["cap_mode"] == "truncate" else 0.0, b)
    pairs = kept**2 / 2
    top = np.sort(pairs)[::-1][: k["threads"]].sum()
    return float(pairs.sum()), float(top)


def _record_linkage_estimate(k: dict, factor: float = 1.0) -> float:
    total, top = _block_pairs(k, factor)
    per_pair = _PAIR_SCORE_B + k["name_len"]
    frame = k["rows"] * factor * (120 + k["name_len"])
    if k["mode"] == "all":
        work = total * (_PAIR_INDEX_B + per_pair)
    elif k["mode"] == "chunked":
        work = total * _PAIR_INDEX_B + k["chunk"] * per_pair
    else:
        work = top * (_PAIR_INDEX_B + per_pair)
    return gib(frame + work) + 0.2


def _record_linkage_seconds(k: dict) -> float:
    """One pass at 2x, cluster seconds: ~40 ns a candidate pair (index arrays, character
    agreement, the score; laptop, measured), threads overlapping in numpy, plus the read."""
    total, _ = _block_pairs(k, 2.0)
    pairs = total * 40e-9 / (k["threads"] ** 0.5 if k["mode"] == "blocks" else 1.0)
    read = 2 * k["rows"] * (3e-6 if k["fmt"] == "csv.gz" else 0.8e-6)
    return _CLUSTER * (pairs + read + k["review"] * 30e-6 + 0.2)


def _record_linkage_draw(rng: Random) -> dict:
    mode = rng.choice(["all", "chunked", "blocks", "blocks"])
    return {"key": rng.choice(["last", "last", "zip", "zip_area", "last_first"]),
            "last_a": rng.choice([1.1, 1.3, 1.6]), "last_card": rng.choice([3000, 30000]),
            "zip_a": rng.choice([1.05, 1.2, 1.4]), "zip_card": 40000,
            "cap": rng.choice([1500, 4000, 10000, 20000]), "cap_mode": rng.choice(["truncate", "truncate", "skip"]),
            "mode": mode, "threads": rng.choice(POOLS) if mode == "blocks" else 1,
            "chunk": rng.choice([1 << 20, 1 << 22, 1 << 24]), "name_len": rng.choice([8, 12, 20]),
            "rows": int(log_uniform(rng, 1e5, 2e6)), "fmt": rng.choice(["parquet", "parquet", "csv.gz"]),
            "review": rng.choice([200, 1000, 3000]), "threshold": rng.choice([0.4, 0.5])}


def _record_linkage_ok(k: dict) -> bool:
    """Enough candidate pairs that memory leaves the floor (~0.3 GiB and up at 1x); the 2x run's
    peak (pairs grow faster than the rows) under the cap; one 2x pass within ``_PASS_S``."""
    total, top = _block_pairs(k)
    work = top if k["mode"] == "blocks" else total
    return (4e6 <= work and total <= 6e7 and _record_linkage_estimate(k) <= _CAP_GIB
            and _record_linkage_estimate(k, 2.0) <= 7.0 and _record_linkage_seconds(k) <= _PASS_S)


def _record_linkage(rng: Random) -> dict:
    k = _draw_until(rng, _record_linkage_draw, _record_linkage_ok)
    L, cap = k["name_len"], k["cap"]
    if k["fmt"] == "parquet":
        read = ["df = pd.read_parquet(people_path)"]
    else:
        read = ['df = pd.read_csv(people_path, dtype={"last": "category", "first": "category", "name": str})']
    keyline = {
        "last": 'key = df["last"].cat.codes.to_numpy().astype(np.int64)',
        "zip": 'key = df["zip"].to_numpy().astype(np.int64)',
        "zip_area": 'key = df["zip"].to_numpy().astype(np.int64) // 10',
        "last_first": ('key = df["last"].cat.codes.to_numpy().astype(np.int64) * 100_000 '
                       '+ df["first"].cat.codes.to_numpy()'),
    }[k["key"]]
    body = [budget(rng), *read, keyline,
            f'names = df["name"].to_numpy().astype("S{L}")',
            "chars = names.view(np.uint8).reshape(len(names), -1)",
            'first = df["first"].cat.codes.to_numpy()', 'dob = df["dob"].to_numpy()',
            'order = np.argsort(key, kind="stable")', "sk = key[order]",
            "starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])", "ends = np.r_[starts[1:], len(sk)]"]
    if k["cap_mode"] == "truncate":
        body.append(f"blocks = [order[s:e][:{cap}] for s, e in zip(starts, ends) if e - s > 1]")
    else:
        body.append(f"blocks = [order[s:e] for s, e in zip(starts, ends) if 1 < e - s <= {cap}]")
    body += ["", "", "def pairs(idx):", "    i, j = np.triu_indices(len(idx), 1)", "    return idx[i], idx[j]",
             "", "", "def compare(a, b):", "    sim = (chars[a] == chars[b]).mean(axis=1)",
             "    score = 0.6 * sim + 0.25 * (first[a] == first[b]) + 0.15 * (dob[a] == dob[b])",
             f"    hit = score > {k['threshold']}", "    return a[hit], b[hit], score[hit]", "", ""]
    if k["mode"] == "blocks":
        body += ["def link(idx):", "    return compare(*pairs(idx))", "", ""]
    if k["mode"] == "all":
        work = ["a, b = (np.concatenate(x) for x in zip(*[pairs(idx) for idx in blocks]))",
                "ma, mb, ms = compare(a, b)", "n_pairs = len(a)", "del a, b"]
    elif k["mode"] == "chunked":
        work = ["a, b = (np.concatenate(x) for x in zip(*[pairs(idx) for idx in blocks]))",
                f"found = [compare(a[lo:lo + {k['chunk']}], b[lo:lo + {k['chunk']}]) "
                f"for lo in range(0, len(a), {k['chunk']})]",
                "ma, mb, ms = (np.concatenate(x) for x in zip(*found))", "n_pairs = len(a)", "del a, b, found"]
    else:
        work = ["found = list(pool.map(link, blocks))", "ma, mb, ms = (np.concatenate(x) for x in zip(*found))",
                "n_pairs = sum(len(idx) * (len(idx) - 1) // 2 for idx in blocks)", "del found"]
    work += [f"top = np.argsort(ms)[::-1][:{k['review']}]",
             "ratios = [difflib.SequenceMatcher(None, names[x], names[y]).ratio() for x, y in zip(ma[top], mb[top])]",
             "n_matches = len(ma)", "del ma, mb, ms, ratios"]
    if k["mode"] == "blocks":
        body += [f"with ThreadPoolExecutor(max_workers={k['threads']}) as pool:", *indent(loop(work))]
    else:
        body += loop(work)
    body.append('return {"passes": passes, "pairs": n_pairs, "matches": n_matches}')
    cols = [col("person_id", "i64", distinct=1 << 40),
            col("last", "cat", dist="zipf", a=k["last_a"], distinct=k["last_card"]),
            col("first", "cat", dist="zipf", a=1.6, distinct=800),
            col("zip", "i32", dist="zipf", a=k["zip_a"], distinct=k["zip_card"]),
            col("name", "str", len=L), col("dob", "i32", distinct=25000), col("amount", "f64", null_frac=0.05)]
    imports = "import difflib\nimport os\nimport time\nimport numpy as np\nimport pandas as pd"
    if k["mode"] == "blocks":
        imports = "import difflib\nimport os\nimport time\nfrom concurrent.futures import ThreadPoolExecutor\n" \
                  "import numpy as np\nimport pandas as pd"
    return {"imports": imports, "body": "\n".join(body),
            "inputs": [table("people", k["fmt"], k["rows"], cols)], "knobs": k}


# ── minhash_dedup ───────────────────────────────────────────────────────


def _minhash_dedup_estimate(k: dict) -> float:
    n, w = k["rows"], k["words"]
    tokens = n * w
    text = tokens * 6.5
    parse = tokens * (8 + 8 + 4 + 8) + text  # split lists, ids, shingle hashes + mask
    isz = 4 if k["sig_dtype"] == "uint32" else 8
    sig = n * k["perms"] * isz
    batch = k["threads"] * k["batch"] * w * k["perms"] * 8 * 2
    if k["index"] == "dicts":
        index = n * k["bands"] * (200 + isz * k["perms"] // k["bands"])
    else:
        index = n * k["bands"] * 8 + n * 64
    return gib(text + max(parse, sig + max(batch, index))) + 0.25


def _minhash_dedup_seconds(k: dict) -> float:
    """One pass at 2x, cluster seconds. The signatures dominate: ~4.5 ns per shingle x permutation
    on a laptop whatever the threads (the uint64 modulo and ``reduceat`` are memory-bound: k8s-3
    round 26 measured 3.7-5.6 ns at 1-4 threads), then the LSH index (a Python dict entry per doc and
    band, or an argsort per band) and the parse."""
    rows = 2 * k["rows"]
    tokens = rows * k["words"]
    sig = tokens * k["perms"] * (5.2e-9 if k["batch"] >= 4096 else 4.5e-9)  # big batches: GB-sized temporaries
    index = rows * k["bands"] * (0.8e-6 if k["index"] == "dicts" else 0.15e-6)
    parse = tokens * (40e-9 if k["fmt"] == "parquet" else 80e-9)
    return _CLUSTER * (sig + index + parse + 0.3)


def _minhash_dedup_draw(rng: Random) -> dict:
    perms = rng.choice([64, 128, 256])
    bands = rng.choice([b for b in (8, 16, 32, 64) if b <= perms // 2])
    words = rng.choice([40, 120, 400])
    k = {"perms": perms, "bands": bands, "shingle": rng.choice([1, 2, 3, 5]), "words": words,
         "vocab": rng.choice([5000, 50000]), "rows": 1000, "batch": rng.choice([256, 1024, 4096]),
         "threads": rng.choice(POOLS), "sig_dtype": rng.choice(["uint64", "uint32"]),
         "index": rng.choice(["dicts", "dicts", "sorted"]), "fmt": rng.choice(["parquet", "parquet", "jsonl.gz"])}
    # the row count from a 2x pass time drawn log-uniform up to ~90% of the limit (a uniform token
    # count filtered by time keeps only the smallest draws at 256 permutations)
    per_row = (_minhash_dedup_seconds(k) - _CLUSTER * 0.3) / 1000
    k["rows"] = max(2000, int((log_uniform(rng, 2.0, 0.9 * _PASS_S) - _CLUSTER * 0.3) / per_row))
    return k


def _minhash_dedup_ok(k: dict) -> bool:
    entries = k["rows"] * k["bands"] if k["index"] == "dicts" else 0
    return (_minhash_dedup_estimate(k) <= _CAP_GIB and entries <= 6e6
            and _minhash_dedup_seconds(k) <= _PASS_S)


def _minhash_dedup(rng: Random) -> dict:
    k = _draw_until(rng, _minhash_dedup_draw, _minhash_dedup_ok)
    P, nb, K, batch = k["perms"], k["bands"], k["shingle"], k["batch"]
    R = P // nb
    if k["fmt"] == "parquet":
        read = 'docs = pq.read_table(docs_path, columns=["text"]).column("text").combine_chunks()'
    else:
        read = 'docs = pajson.read_json(docs_path).column("text").combine_chunks()'
    body = [budget(rng), read, "n = len(docs)", "PRIME = np.uint64((1 << 61) - 1)",
            "rng = np.random.default_rng(1)",
            f"A = rng.integers(1, 1 << 32, {P}, dtype=np.uint64)", f"B = rng.integers(0, 1 << 32, {P}, dtype=np.uint64)",
            *([f"mix = rng.integers(1, 1 << 32, {R}, dtype=np.uint64)"] if k["index"] == "sorted" else []),
            "", "", "def shingles():", '    words = pc.split_pattern(docs, " ")',
            "    lens = pc.list_value_length(words).to_numpy().astype(np.int64)",
            "    ids = pc.dictionary_encode(pc.list_flatten(words)).indices.to_numpy().astype(np.uint64)",
            "    del words", f"    h = ids[:len(ids) - {K - 1}].copy()"]
    if K > 1:
        body += [f"    for j in range(1, {K}):", f"        h = h * np.uint64(1_000_003) + ids[j:len(ids) - {K - 1} + j]",
                 "    keep = np.ones(len(h), dtype=bool)", "    ends = np.cumsum(lens)",
                 f"    for j in range(1, {K}):", "        keep[(ends - j)[ends - j < len(h)]] = False",
                 "    h = h[keep]"]
    body += ["    h &= np.uint64(0xFFFFFFFF)", f"    counts = lens - {K - 1}", "    return h, np.cumsum(counts) - counts",
             "", ""]
    dt = k["sig_dtype"]
    body += ["def sign(lo):", f"    hi = min(lo + {batch}, n)", "    s1 = starts[hi] if hi < n else len(h)",
             "    hv = (h[starts[lo]:s1, None] * A + B) % PRIME",
             f"    sig[lo:hi] = np.minimum.reduceat(hv, starts[lo:hi] - starts[lo], axis=0)"
             + (" & np.uint64(0xFFFFFFFF)" if dt == "uint32" else ""), "", ""]
    work = ["h, starts = shingles()", f"sig = np.empty((n, {P}), dtype=np.{dt})",
            f"list(pool.map(sign, range(0, n, {batch})))", "del h"]
    if k["index"] == "dicts":
        work += ["tables, src, dst = [], [], []", f"for band in range({nb}):", "    buckets = {}",
                 f"    for doc, key in enumerate(map(bytes, sig[:, band * {R}:(band + 1) * {R}])):",
                 "        buckets.setdefault(key, []).append(doc)", "    tables.append(buckets)",
                 "for buckets in tables:", "    for members in buckets.values():", "        if len(members) > 1:",
                 "            src.extend(members[:1] * (len(members) - 1))", "            dst.extend(members[1:])",
                 "src, dst = np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)", "del tables"]
    else:
        work += ["src, dst = [], []", f"for band in range({nb}):",
                 f"    bh = (sig[:, band * {R}:(band + 1) * {R}].astype(np.uint64) * mix).sum(axis=1)",
                 '    order = np.argsort(bh, kind="stable")', "    same = bh[order[1:]] == bh[order[:-1]]",
                 "    src.append(order[:-1][same])", "    dst.append(order[1:][same])",
                 "src, dst = np.concatenate(src), np.concatenate(dst)"]
    work += ["graph = sparse.coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))",
             "n_clusters, labels = csgraph.connected_components(graph, directed=False)",
             "del sig, src, dst, graph, labels"]
    body += [f"with ThreadPoolExecutor(max_workers={k['threads']}) as pool:", *indent(loop(work)),
             'return {"passes": passes, "clusters": int(n_clusters)}']
    cols = [col("doc_id", "i64", distinct=1 << 40), col("source", "cat", distinct=8),
            col("text", "text", words=k["words"], vocab=k["vocab"])]
    imports = ("import os\nimport time\nfrom concurrent.futures import ThreadPoolExecutor\nimport numpy as np\n"
               "import pyarrow.compute as pc\n"
               + ("import pyarrow.parquet as pq\n" if k["fmt"] == "parquet" else "import pyarrow.json as pajson\n")
               + "from scipy import sparse\nfrom scipy.sparse import csgraph")
    return {"imports": imports, "body": "\n".join(body),
            "inputs": [table("docs", k["fmt"], k["rows"], cols)], "knobs": k}


# ── xml_parse ───────────────────────────────────────────────────────────

_XML_FIELDS = ["order_id", "customer", "sku", "qty", "price", "status"]


def _xml_record_bytes(k: dict) -> float:
    vals = {"order_id": 16, "customer": 13, "sku": 10, "qty": 3, "price": 19, "status": 10, "note": k["note_words"] * 5}
    fields = _XML_FIELDS + (["note"] if k["note_words"] else [])
    if k["layout"] == "attributes":
        return 12 + sum(len(f) + 4 + vals[f] for f in fields)
    return 18 + sum(2 * len(f) + 5 + vals[f] for f in fields)


#: Resident bytes per file byte (a full tree) and per record (rows kept), measured.
_XML_TREE = {"et_full": 5.0, "et_iter_noclear": 5.5, "lxml_full": 12.0, "pandas_etree": 12.0, "pandas_lxml": 18.0,
             "et_iter_clear": 0.0, "lxml_iter_clear": 0.0}


def _xml_parse_estimate(k: dict) -> float:
    size = k["rows"] * _xml_record_bytes(k)
    tree = _XML_TREE[k["mode"]] * size
    if k["layout"] == "attributes" and k["mode"].startswith("et"):
        tree *= 0.6
    rows = 0.0
    if k["collect"] == "frame":
        nf = len(_XML_FIELDS) + (1 if k["note_words"] else 0)
        rows = k["rows"] * (250 + nf * 60 + k["note_words"] * 5)
    if k["mode"] == "et_iter_clear":
        tree = k["rows"] * 90  # cleared elements stay children of the root
    return gib(tree + rows) + 0.15


#: Laptop microseconds per record parsed (the whole pass at 2x), measured: pandas.read_xml is the
#: slowest by far (lxml + an XSLT-free flattening + frame building).
_XML_ROW_US = {"pandas_lxml": 9.0, "pandas_etree": 6.0, "lxml_full": 3.2, "lxml_iter_clear": 3.2, "et_full": 4.0,
               "et_iter_clear": 2.9, "et_iter_noclear": 5.0}


def _xml_parse_seconds(k: dict) -> float:
    """One 2x pass on the cluster: per record (plus building rows for a frame) and per MB read."""
    rows = 2 * k["rows"]
    per = _XML_ROW_US[k["mode"]] + (1.0 if k["collect"] == "frame" and not k["mode"].startswith("pandas") else 0.0)
    mb = rows * _xml_record_bytes(k) / 2**20
    return _CLUSTER * (rows * per * 1e-6 + mb * 0.004 + 0.1)


def _xml_parse_draw(rng: Random) -> dict:
    mode = rng.choice(["et_full", "et_full", "lxml_full", "et_iter_clear", "et_iter_noclear", "lxml_iter_clear",
                       "pandas_etree", "pandas_lxml"])
    k = {"mode": mode, "layout": rng.choice(["elements", "elements", "attributes"]),
         "collect": "frame" if mode.startswith("pandas") else rng.choice(["frame", "agg"]),
         "note_words": rng.choice([0, 0, 8, 40]), "null_frac": rng.choice([0.0, 0.1]),
         "smart_strings": rng.random() < 0.5}  # lxml_full: string results keep a link to their element
    mb = log_uniform(rng, 15, 120) * 2**20
    k["rows"] = int(mb / _xml_record_bytes(k))
    return k


def _xml_extract(k: dict, el: str, ind: str) -> list[str]:
    """Lines that turn element `el` into a dict `rec` (or add it to `totals`)."""
    if k["layout"] == "attributes":
        rec = f"rec = dict({el}.attrib)"
    else:
        rec = f"rec = {{c.tag: c.text for c in {el}}}"
    if k["collect"] == "frame":
        return [ind + rec, ind + "rows.append(rec)"]
    return [ind + rec, ind + 'totals[rec.get("customer")] = totals.get(rec.get("customer"), 0.0) '
                             '+ float(rec.get("price") or 0)']


def _xml_parse(rng: Random) -> dict:
    k = resample(rng, _xml_parse_draw,
                 lambda x: _xml_parse_estimate(x) if _xml_parse_seconds(x) <= _PASS_S else 99.0, _CAP_GIB)
    mode, attrs = k["mode"], k["layout"] == "attributes"
    pred = "@price > 0" if attrs else "price > 0"
    body = [budget(rng)]
    if mode.startswith("pandas"):
        work = [f'df = pd.read_xml(orders_path, xpath="./order", parser="{mode.split("_")[1]}")',
                'total = pd.to_numeric(df["price"]).sum()', "n_rows = len(df)", "del df"]
    else:
        work = ["rows = []" if k["collect"] == "frame" else "totals = {}"]
        if mode == "et_full":
            work += ["root = ET.parse(orders_path).getroot()", "for el in root:", *_xml_extract(k, "el", "    ")]
        elif mode == "lxml_full":
            text = "/orders/order/@price" if attrs else "/orders/order/price/text()"
            plain = ", smart_strings=False" if not k["smart_strings"] else ""
            work += ["tree = etree.parse(orders_path)", f'prices = tree.xpath("{text}"{plain})',
                     f'for el in tree.xpath("/orders/order[{pred}]"):', *_xml_extract(k, "el", "    ")]
        elif mode in ("et_iter_clear", "et_iter_noclear"):
            work += ['for event, el in ET.iterparse(orders_path, events=("end",)):', '    if el.tag == "order":',
                     *_xml_extract(k, "el", "        ")]
            if mode == "et_iter_clear":
                work.append("        el.clear()")
        else:
            work += ['for event, el in etree.iterparse(orders_path, events=("end",), tag="order"):',
                     *_xml_extract(k, "el", "    "), "    el.clear(keep_tail=True)",
                     "    while el.getprevious() is not None:", "        del el.getparent()[0]"]
        if k["collect"] == "frame":
            work += ["df = pd.DataFrame(rows)", 'total = pd.to_numeric(df["price"]).sum()', "n_rows = len(df)",
                     "del rows, df"]
        else:
            work += ["total = sum(totals.values())", "n_rows = len(totals)", "del totals"]
        if mode in ("et_full",):
            work.append("del root")
        elif mode == "lxml_full":
            work.append("del tree, prices")
    body += loop(work) + ['return {"passes": passes, "rows": n_rows, "total": float(total)}']
    nf = k["null_frac"]
    cols = [col("order_id", "i64", distinct=1 << 40), col("customer", "cat", dist="zipf", a=1.3, distinct=2000),
            col("sku", "str", len=10), col("qty", "i32", distinct=200, **({"null_frac": nf} if nf else {})),
            col("price", "f64"), col("status", "cat", distinct=6)]
    if k["note_words"]:
        cols.append(col("note", "text", words=k["note_words"], vocab=8000, **({"null_frac": nf} if nf else {})))
    imports = "import os\nimport time\nimport pandas as pd"
    if mode.startswith("et"):
        imports += "\nimport xml.etree.ElementTree as ET"
    if mode.startswith("lxml"):
        imports += "\nfrom lxml import etree"
    return {"imports": imports, "body": "\n".join(body),
            "inputs": [table("orders", "xml", k["rows"], cols, root="orders", element="order", layout=k["layout"])],
            "knobs": k}


# ── excel_io ────────────────────────────────────────────────────────────

#: Resident bytes per cell, measured: openpyxl normal-mode workbooks (read or written), the rows
#: read_only / read_excel materialize, a written frame.
_XL_READ = {"normal": 470, "read_only": 90, "pandas": 160}
_XL_WRITE = {"normal": 380, "write_only": 0, "pandas": 420}


def _excel_io_estimate(k: dict) -> float:
    cells_in = k["rows"] * k["ncols"]
    cells_out = k["rows"] * 4 * k["sheets"]
    rd = cells_in * _XL_READ[k["read"]] if k["read"] != "read_only" else k["rows"] * 4 * 80
    wr = cells_out * _XL_WRITE[k["write"]] + k["rows"] * 4 * 30
    return gib(rd + wr) + 0.15


def _excel_io_draw(rng: Random) -> dict:
    read = rng.choice(["normal", "normal", "read_only", "pandas"])
    write = "pandas" if read == "pandas" else rng.choice(["normal", "write_only", "write_only"])
    ncols = rng.choice([6, 10, 16])
    sheets = rng.choice([1, 1, 2, 4])
    cells = log_uniform(rng, 1e5, 6e5)
    return {"read": read, "write": write, "ncols": ncols, "sheets": sheets, "rows": int(cells / ncols),
            "release": rng.random() < 0.4}


def _excel_io_seconds(k: dict) -> float:
    """One 2x pass on the cluster: laptop microseconds per cell read and per cell written, measured."""
    rows = 2 * k["rows"]
    rd = {"normal": 3.6, "read_only": 3.0, "pandas": 3.5}[k["read"]]
    wr = 5.1 if k["write"] == "pandas" else 3.8
    return _CLUSTER * (rows * (k["ncols"] * rd + 4 * k["sheets"] * wr) * 1e-6 + 0.1)


def _excel_io_ok(k: dict) -> bool:
    cells = k["rows"] * (k["ncols"] + 4 * k["sheets"])
    return cells <= 7e5 and _excel_io_estimate(k) <= _CAP_GIB and _excel_io_seconds(k) <= _PASS_S


def _excel_io(rng: Random) -> dict:
    k = _draw_until(rng, _excel_io_draw, _excel_io_ok)
    extra = [f"v{i}" for i in range(k["ncols"] - 6)]
    body = [budget(rng)]
    if k["read"] == "pandas":
        work = ['df = pd.read_excel(ledger_path, sheet_name="ledger")',
                'df["total"] = df["amount"] * df["qty"]',
                'out = df[["account", "region", "amount", "total"]]',
                'with pd.ExcelWriter("report.xlsx") as xw:',
                f"    for s in range({k['sheets']}):",
                '        out.assign(total=out["total"] * (1 + s / 10)).to_excel(xw, sheet_name=f"s{s}", index=False)',
                "n_rows = len(df)", "del df, out"]
    else:
        ro = ", read_only=True" if k["read"] == "read_only" else ""
        work = [f"wb = openpyxl.load_workbook(ledger_path{ro})", 'ws = wb["ledger"]',
                "rows = ws.iter_rows(min_row=2, values_only=True)", "out = []",
                "for row in rows:",
                "    account, region, amount, qty = row[1], row[5], row[3] or 0.0, row[4] or 0",
                "    out.append((account, region, amount, amount * qty))"]
        if k["read"] == "read_only":
            work.append("wb.close()")
        if k["release"] or k["read"] == "read_only":
            work.append("del wb, ws")
        if k["write"] == "normal":
            work += ["report = openpyxl.Workbook()", "report.remove(report.active)"]
        else:
            work.append("report = openpyxl.Workbook(write_only=True)")
        work += [f"for s in range({k['sheets']}):", '    sheet = report.create_sheet(f"s{s}")',
                 '    sheet.append(["account", "region", "amount", "total"])', "    for r in out:",
                 "        sheet.append((r[0], r[1], r[2], r[3] * (1 + s / 10)))",
                 'report.save("report.xlsx")', "n_rows = len(out)", "del report, out"]
        if not (k["release"] or k["read"] == "read_only"):
            work.append("del wb, ws")
    body += loop(work) + ['return {"passes": passes, "rows": n_rows}']
    cols = [col("date", "i64", distinct=3650), col("account", "cat", dist="zipf", a=1.3, distinct=300),
            col("memo", "str", len=16), col("amount", "f64"), col("qty", "i32", distinct=50, null_frac=0.02),
            col("region", "cat", distinct=8)] + [col(c, "f64") for c in extra]
    imports = "import os\nimport time\n" + ("import pandas as pd" if k["read"] == "pandas" else "import openpyxl")
    knobs = dict(k)
    return {"imports": imports, "body": "\n".join(body),
            "inputs": [table("ledger", "xlsx", k["rows"], cols, sheet="ledger")], "knobs": knobs}


# ── lightgbm_train (reserve) ────────────────────────────────────────────


def _lightgbm_train_estimate(k: dict) -> float:
    cells = k["rows"] * k["n_feat"]
    x = cells * (4 if k["dtype"] == "float32" else 8)
    frame = cells * 4 * 2  # the Arrow table and the frame while reading (allocator keeps the pages)
    bins = cells * (1 if k["max_bin"] <= 255 else 2)
    hist_full = k["leaves"] * k["n_feat"] * k["max_bin"] * 20
    hist = hist_full if k["pool_mb"] < 0 else min(hist_full, k["pool_mb"] * 2**20)
    if k["layout"] == "row":
        hist += k["threads"] * k["n_feat"] * k["max_bin"] * 20
    return gib(frame + x + bins + hist) + 0.35


def _lightgbm_train_draw(rng: Random) -> dict:
    return {"threads": rng.choice(POOLS), "rows": int(log_uniform(rng, 1e5, 1.5e6)),
            "n_feat": rng.choice([8, 16, 32, 64]), "dtype": rng.choice(["float32", "float64"]),
            "max_bin": rng.choice([63, 255, 1023]), "leaves": rng.choice([31, 127, 511]),
            "pool_mb": rng.choice([-1, -1, 32, 256]), "layout": rng.choice(["col", "row", "auto"]),
            "rounds": rng.choice([20, 40]), "api": rng.choice(["sklearn", "native"]), "release": rng.random() < 0.5,
            "n_cat": rng.choice([0, 0, 2]), "codec": rng.choice(["snappy", "zstd", "none"]),
            "null_frac": rng.choice([0.0, 0.0, 0.1])}


def _lightgbm_train(rng: Random) -> dict:
    k = resample(rng, _lightgbm_train_draw, _lightgbm_train_estimate, _CAP_GIB)
    t = k["threads"]
    params = {"objective": "regression", "num_leaves": k["leaves"], "max_bin": k["max_bin"],
              "histogram_pool_size": k["pool_mb"], "verbose": -1}
    if k["layout"] != "auto":
        params[f"force_{k['layout']}_wise"] = True
    cats = list(range(k["n_feat"] - k["n_cat"], k["n_feat"]))
    body = [budget(rng), "df = pd.read_parquet(train_path)",
            f'X = df.drop(columns="label").to_numpy(dtype=np.{k["dtype"]})', 'y = df["label"].to_numpy()']
    if k["release"]:
        body.append("del df")
    cat_arg = f", categorical_feature={cats}" if cats else ""
    if k["api"] == "sklearn":
        kw = ", ".join(f"{a}={v!r}" for a, v in params.items() if a != "objective")
        body.append(f"model = lgb.LGBMRegressor(n_estimators={k['rounds']}, {kw}, n_jobs={t})")
        work = [f"model.fit(X, y{cat_arg})"]
        preamble = ""
    else:
        body += [f"params = {params!r}",
                 f'dtrain = lgb.Dataset(X, label=y, params={{"max_bin": {k["max_bin"]}}}{cat_arg})']
        work = [f"booster = lgb.train(params, dtrain, num_boost_round={k['rounds']})"]
        preamble = f'import os\nos.environ["OMP_NUM_THREADS"] = "{t}"'
    body += loop(work) + ['return {"passes": passes}']
    nf = k["null_frac"]
    cols = [col(f"f{i}", "f32", **({"null_frac": nf} if nf and i % 3 == 0 else {}))
            for i in range(k["n_feat"] - k["n_cat"])]
    cols += [col(f"k{i}", "i32", dist="zipf", a=1.3, distinct=rng_card) for i, rng_card in
             enumerate([200, 1000][: k["n_cat"]])]
    cols.append(col("label", "f32"))
    return {"imports": "import os\nimport time\nimport numpy as np\nimport pandas as pd\nimport lightgbm as lgb",
            "preamble": preamble, "body": "\n".join(body),
            "inputs": [table("train", "parquet", k["rows"], cols, codec=k["codec"])], "knobs": k}


FAMILIES: tuple[Family, ...] = (
    Family("xgboost_hist", "quantile_sketch", _xgboost_hist, ("xgboost", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="data", process_tree=False, novelty="new_library", estimate=_xgboost_hist_estimate),
    Family("malloc_arenas", "arena_retention", _malloc_arenas, ("pyarrow",), size_range=(0.5, 2.0),
           category="data", process_tree=False, novelty="familiar", estimate=_malloc_arenas_estimate),
    Family("fork_cow", "cow_touch", _fork_cow, ("numpy", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="data", process_tree=True, novelty="familiar", estimate=_fork_cow_estimate),
    Family("blas_oversub", "nested_threads", _blas_oversub, ("numpy", "sklearn"), size_range=(0.5, 2.0),
           category="data", process_tree=True, novelty="familiar", estimate=_blas_oversub_estimate,
           cores=lambda k: k["procs"] * k["blas_threads"]),
    Family("onehot_expand", "densification", _onehot_expand, ("numpy", "pandas", "pyarrow", "scipy", "sklearn"),
           size_range=(0.5, 2.0), category="data", process_tree=False, novelty="familiar",
           estimate=_onehot_expand_estimate, cores=lambda k: 1),
    Family("record_linkage", "pair_explosion", _record_linkage, ("numpy", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="data", process_tree=False, novelty="familiar", estimate=_record_linkage_estimate),
    Family("minhash_dedup", "signature_index", _minhash_dedup, ("numpy", "pyarrow", "scipy"), size_range=(0.5, 2.0),
           category="data", process_tree=False, novelty="familiar", estimate=_minhash_dedup_estimate),
    Family("xml_parse", "tree_materialization", _xml_parse, ("pandas", "lxml"), size_range=(0.5, 2.0),
           category="data", process_tree=False, novelty="new_library", estimate=_xml_parse_estimate,
           cores=lambda k: 1),
    Family("excel_io", "cell_objects", _excel_io, ("openpyxl", "pandas"), size_range=(0.5, 2.0), category="data",
           process_tree=False, novelty="new_library", estimate=_excel_io_estimate, cores=lambda k: 1),
    Family("lightgbm_train", "histogram_pool", _lightgbm_train, ("lightgbm", "pandas", "pyarrow"),
           size_range=(0.5, 2.0), category="data", process_tree=False, novelty="new_library", reserve=True,
           estimate=_lightgbm_train_estimate),
)
