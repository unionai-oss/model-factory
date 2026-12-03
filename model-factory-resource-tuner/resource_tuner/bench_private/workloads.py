"""H-2's private families: familiar libraries, new mechanisms.

Each family is RightSizeCPU's shape (``bench_cpu.workloads``: code + inputs + hidden knobs,
rendered by ``bench.workloads.render_task`` / ``render_harness``, looping until
``TIME_BUDGET_S`` so the busiest 15 s window is a sustained one) in the ``big`` profile that
RightSizeCPU big-1 measured with: pools of at most 6 (a measurement slot is 7 pinned cores),
time budgets of 30-60 s, and each task's runs 0.5x-2x its base input (one run below 0.85x,
one above 1.15x: ``SIZE_BANDS``).

What is new is the mechanism that decides memory or CPU. No existing family (RightSizeMem's
12, RightSizeCPU's 11, RightSizeGPU's) has it, though every library and most identifiers are
ones the training code uses:

``arrow_scan``       pyarrow.dataset filter / projection **pushdown**: resident memory is
                     selectivity x projected columns, not the file, unless the code reads the
                     whole table and filters in pandas; ``to_pandas`` with or without
                     ``types_mapper=pd.ArrowDtype``; decode threads by ``pa.set_cpu_count``.
``polars_join``      a lazy join's **build side** under the streaming engine: the right-hand
                     table is hashed whole, so ``orders.join(customers)`` and
                     ``customers.join(orders)`` hold different tables; optional
                     aggregate-before-join; threads by ``POLARS_MAX_THREADS``.
``sqlite_query``     stdlib ``sqlite3``: an in-memory database holds every row (and its
                     index) in the process, a file database only ``PRAGMA cache_size``; rows
                     loaded batched or via ``list(reader)``; ``fetchall`` of a filter; reader
                     threads that run in parallel on a file database (sqlite releases the GIL
                     while it steps) and serialize on a shared-cache memory one.
``sparse_cooccur``   ``scipy.sparse`` co-occurrence ``A.T @ A``: the product's **fill-in**
                     grows with the square of the interactions per user until it saturates at
                     items^2, so memory is quadratic in input rows over a range, then flat;
                     computed whole or in column blocks on a thread pool.
``shm_reduce``       ``multiprocessing.shared_memory``: workers attach to one copy, receive
                     pickled slices, or memory-map the file; whether the loaded copy is
                     released after filling the segment; processes capped by the chunks.
``stream_compress``  backpressure: ``Executor.map`` submits a whole file's chunks at once (the
                     file is resident), a bounded window of futures keeps ``window x chunk``,
                     ``f.read()`` holds the file and its slices; zlib/bz2 release the GIL, so
                     cores = min(threads, window) for the pooled modes.
``fft_filter``       FFT filtering: numpy's FFT upcasts to complex128 and pads (power of two vs
                     ``next_fast_len`` vs circular), scipy's keeps float32 and runs
                     ``workers=k`` threads, overlap-add / row chunks bound the working set,
                     and ``scipy.fft.set_workers`` reaches inside ``fftconvolve``.

Pure logic: no flyte.
"""

from __future__ import annotations

import hashlib
from random import Random

from ..bench.workloads import Family, Task, _floats, _log_uniform, _norm_ppf, _strs, array, col, table

#: RightSizeCPU's ``big`` profile (``bench_cpu.workloads.PROFILES["big"]``): two workloads per
#: 16-core node, each pinned to 7 cores, so pools stop at 6; 30-60 s budgets.
_POOLS = (1, 2, 2, 3, 4, 4, 6, 6)
_BUDGETS = (30, 45, 60)
#: A task's runs span 4x of input (RightSizeCPU's ``_SIZES``).
_SIZES = (0.5, 2.0)
PROFILE = "big"


def _budget(rng: Random) -> str:
    return f'TIME_BUDGET_S = float(os.environ.get("TIME_BUDGET_S", "{rng.choice(_BUDGETS)}"))'


def _loop(lines: list[str]) -> list[str]:
    """`lines` repeated until the time budget is spent (``bench_cpu.workloads._loop``)."""
    return ["t0 = time.monotonic()", "passes = 0", "while time.monotonic() - t0 < TIME_BUDGET_S:",
            *[f"    {line}" for line in lines], "    passes += 1"]


def _indent(lines: list[str], n: int = 4) -> list[str]:
    return [" " * n + ln for ln in lines]


# ── 1. pyarrow.dataset: filter and projection pushdown ──────────────────


def _arrow_scan(rng: Random) -> dict:
    k = rng.choice(_POOLS)
    use_threads = rng.random() < 0.75
    rows = int(_log_uniform(rng, 5e5, 4e6))
    n_float = rng.choice([6, 12, 24])
    n_str = rng.choice([0, 1, 2])
    users = rng.choice([1_000, 100_000])
    cols = [col("user_id", "i64", distinct=users), col("kind", "cat", distinct=12)]
    cols += _floats("v", n_float) + _strs("s", n_str, 24)
    sel = rng.choice([0.01, 0.1, 0.5, 0.9])
    thr = round(_norm_ppf(1 - sel), 4)
    proj = rng.choice(["narrow", "wide", "all"])
    keep = {"narrow": ["user_id", "v1"], "wide": ["user_id", "kind", "v1", "v2", "v3"] + (["s0"] if n_str else []),
            "all": None}[proj]
    mode = rng.choice(["pushdown", "pushdown", "batches", "read_all", "read_columns"])
    arrow_dtypes = rng.random() < 0.3
    batch = rng.choice([16_384, 131_072, 1_048_576])
    to_pandas = "to_pandas(types_mapper=pd.ArrowDtype)" if arrow_dtypes else "to_pandas()"
    body = [_budget(rng), f"pa.set_cpu_count({k})", f"columns = {keep!r}", f'flt = pc.field("v0") > {thr}']
    if mode in ("pushdown", "batches"):
        body.append('dataset = ds.dataset(events_path, format="parquet")')
    if mode == "pushdown":
        work = [f"t = dataset.to_table(columns=columns, filter=flt, use_threads={use_threads})",
                f"df = t.{to_pandas}", 'out = df.groupby("user_id")["v1"].sum()']
    elif mode == "batches":
        work = ["total, seen = 0.0, 0",
                f"for batch in dataset.to_batches(columns=columns, filter=flt, batch_size={batch:_}, "
                f"use_threads={use_threads}):",
                '    total += pc.sum(batch.column("v1")).as_py() or 0.0', "    seen += batch.num_rows"]
    elif mode == "read_all":
        work = [f"df = pq.read_table(events_path, use_threads={use_threads}).{to_pandas}",
                f'df = df[df["v0"] > {thr}]', "if columns:", "    df = df[columns]",
                'out = df.groupby("user_id")["v1"].sum()']
    else:
        need = (keep or []) + ["v0"] if keep else None
        work = [f"df = pq.read_table(events_path, columns={need!r}, use_threads={use_threads}).{to_pandas}",
                f'df = df[df["v0"] > {thr}]', 'out = df.groupby("user_id")["v1"].sum()']
    body += _loop(work) + ['return {"passes": passes}']
    imports = ("import os\nimport time\nimport pandas as pd\nimport pyarrow as pa\nimport pyarrow.compute as pc\n"
               "import pyarrow.dataset as ds\nimport pyarrow.parquet as pq")
    return {"func_name": "filter_events", "imports": imports, "body": "\n".join(body),
            "inputs": [table("events", "parquet", rows, cols)],
            "knobs": {"threads": k, "use_threads": use_threads, "mode": mode, "selectivity": sel, "projection": proj,
                      "arrow_dtypes": arrow_dtypes, "batch": batch if mode == "batches" else None}}


# ── 2. polars: the streaming join's build side ──────────────────────────


def _polars_join(rng: Random) -> dict:
    k = rng.choice(_POOLS)
    rows = int(_log_uniform(rng, 1e6, 6e6))
    customers = rng.choice([10_000, 200_000, 1_000_000])
    n_attr = rng.choice([2, 8, 16])
    n_extra = rng.choice([2, 6])
    build = rng.choice(["dim_right", "fact_right"])
    engine = rng.choice(["streaming", "streaming", "in_memory"])
    how = rng.choice(["inner", "left", "semi"])
    pre_agg = rng.random() < 0.3
    order_cols = [col("order_id", "i64", distinct=1 << 40), col("customer_id", "i64", distinct=customers),
                  col("amount", "f64")] + _floats("x", n_extra)
    cust_cols = [col("customer_id", "i64", distinct=customers), col("segment", "cat", distinct=16)]
    cust_cols += _floats("attr", n_attr)
    body = [_budget(rng), "orders = pl.scan_parquet(orders_path)", "customers = pl.scan_parquet(customers_path)"]
    if pre_agg:
        body.append('orders = orders.group_by("customer_id").agg(pl.col("amount").sum(), pl.len().alias("n_orders"))')
    left, right = ("orders", "customers") if build == "dim_right" else ("customers", "orders")
    body.append(f'joined = {left}.join({right}, on="customer_id", how="{how}")')
    if how == "semi" and left == "orders":
        q = 'joined.select(pl.col("amount").sum().alias("total"), pl.len())'
    elif how == "semi":
        q = 'joined.group_by("segment").agg(pl.len())'
    else:
        q = 'joined.group_by("segment").agg(pl.col("amount").sum(), pl.len())'
    collect = 'collect(engine="streaming")' if engine == "streaming" else "collect()"
    body += _loop([f"out = {q}.{collect}"]) + ['return {"passes": passes, "rows": out.height}']
    return {"func_name": "revenue_by_segment", "imports": "import os\nimport time\nimport polars as pl",
            "preamble": f'import os\nos.environ["POLARS_MAX_THREADS"] = "{k}"', "body": "\n".join(body),
            "inputs": [table("orders", "parquet", rows, order_cols),
                       table("customers", "parquet", customers, cust_cols, scales=False)],
            "knobs": {"threads": k, "build": build, "engine": engine, "how": how, "pre_agg": pre_agg,
                      "customers": customers, "n_attr": n_attr}}


# ── 3. sqlite3: where the database lives ────────────────────────────────


def _sqlite_query(rng: Random) -> dict:
    k = rng.choice(_POOLS[1:])
    rows = int(_log_uniform(rng, 3e5, 3e6))
    users = rng.choice([1_000, 100_000, 1_000_000])
    n_str = rng.choice([1, 2])
    store = rng.choice(["memory", "memory", "file"])
    cache_kib = rng.choice([2_000, 64_000, 512_000])
    load = rng.choice(["batched", "list"])
    index = rng.random() < 0.5
    query = rng.choice(["group", "topn", "fetch_filter", "join_count"])
    readers = rng.choice([1, 1, k])
    sel = rng.choice([0.01, 0.1, 0.5])
    cols = [col("user_id", "i64", distinct=users), col("kind", "cat", distinct=20), col("amount", "f64")]
    cols += _strs("note", n_str, 32)
    names = [c["name"] for c in cols]
    types = {"user_id": "INTEGER", "kind": "TEXT", "amount": "REAL"}
    ddl = ", ".join(f"{n} {types.get(n, 'TEXT')}" for n in names)
    marks = ", ".join("?" for _ in names)
    if store == "file":
        db = "events.db"
    elif readers > 1:  # other connections only see a memory database through a shared cache
        db = "file:events_mem?mode=memory&cache=shared"
    else:
        db = ":memory:"
    sql = {
        "group": "SELECT user_id, sum(amount), count(*) FROM events GROUP BY user_id",
        "topn": "SELECT * FROM events ORDER BY amount DESC LIMIT 100",
        "fetch_filter": f"SELECT * FROM events WHERE amount > {round(_norm_ppf(1 - sel), 4)}",
        "join_count": ("SELECT e.kind, count(*) FROM events e JOIN (SELECT user_id FROM events GROUP BY user_id "
                       "HAVING count(*) > 2) h USING (user_id) GROUP BY e.kind"),
    }[query]
    pragmas = ['con.execute("PRAGMA journal_mode = OFF")']
    if store == "file":
        pragmas.append(f'con.execute("PRAGMA cache_size = -{cache_kib}")')
    body = [_budget(rng), f'DB = "{db}"', f'SQL = "{sql}"', "con = sqlite3.connect(DB, uri=True, check_same_thread=False)",
            *pragmas, f'con.execute("CREATE TABLE events ({ddl})")',
            "with open(events_path, newline=\"\") as f:", "    reader = csv.reader(f)", "    next(reader)"]
    insert = f'"INSERT INTO events VALUES ({marks})"'
    if load == "list":
        body.append(f"    con.executemany({insert}, list(reader))")
    else:
        body += ["    while True:", "        batch = list(itertools.islice(reader, 50_000))", "        if not batch:",
                 "            break", f"        con.executemany({insert}, batch)"]
    body.append("con.commit()")
    if index:
        body.append('con.execute("CREATE INDEX idx_user ON events (user_id)")')
    if readers == 1:
        body += _loop(["out = con.execute(SQL).fetchall()"])
    else:
        body += ["def run_query(_):", "    c = sqlite3.connect(DB, uri=True)"]
        if store == "file":
            body.append(f'    c.execute("PRAGMA cache_size = -{cache_kib}")')
        body += ["    out = c.execute(SQL).fetchall()", "    c.close()", "    return len(out)",
                 f"with ThreadPoolExecutor(max_workers={readers}) as pool:"]
        body += _indent(_loop([f"counts = list(pool.map(run_query, range({readers})))"]))
    body.append('return {"passes": passes}')
    imports = ("import csv\nimport itertools\nimport os\nimport sqlite3\nimport time\n"
               "from concurrent.futures import ThreadPoolExecutor")
    return {"func_name": "ledger_queries", "imports": imports, "body": "\n".join(body),
            "inputs": [table("events", "csv", rows, cols)],
            "knobs": {"store": store, "cache_kib": cache_kib if store == "file" else None, "load": load,
                      "index": index, "query": query, "readers": readers, "threads": k,
                      "selectivity": sel if query == "fetch_filter" else None}}


# ── 4. scipy.sparse: the co-occurrence product's fill-in ────────────────


def _sparse_cooccur(rng: Random) -> dict:
    k = rng.choice(_POOLS)
    n = int(_log_uniform(rng, 5e5, 4e6))
    users = rng.choice([20_000, 200_000, 2_000_000])
    items = rng.choice([2_000, 5_000, 12_000])
    dtype = rng.choice(["float32", "float64", "int32"])
    binary = rng.random() < 0.3
    mode = rng.choice(["gram", "gram", "blocks", "blocks_serial"])
    width = rng.choice([250, 1_000, 4_000])
    body = [_budget(rng), "pairs = np.load(pairs_path)", f"users = pairs[:, 0] % {users:_}",
            f"items = pairs[:, 1] % {items:_}",
            f"A = sp.csr_matrix((np.ones(len(pairs), dtype=np.{dtype}), (users, items)), "
            f"shape=({users:_}, {items:_}))", "del pairs, users, items"]
    if binary:
        body.append("A.data[:] = 1")
    if mode == "gram":
        work = ["C = A.T @ A", "top = C.max(axis=1)"]
    else:
        body += ["At = A.T.tocsr()", "def block_nnz(j):", f"    return (At @ A[:, j : j + {width}]).nnz"]
        if mode == "blocks":
            body.append(f"with ThreadPoolExecutor(max_workers={k}) as pool:")
            body += _indent(_loop([f"nnz = sum(pool.map(block_nnz, range(0, {items:_}, {width})))"]))
            work = None
        else:
            work = [f"nnz = sum(block_nnz(j) for j in range(0, {items:_}, {width}))"]
    if work is not None:
        body += _loop(work)
    body.append('return {"passes": passes}')
    imports = "import os\nimport time\nfrom concurrent.futures import ThreadPoolExecutor\nimport numpy as np\nimport scipy.sparse as sp"
    spec = {**array("pairs", [n, 2], "int32"), "high": 2**30}
    return {"func_name": "item_cooccurrence", "imports": imports, "body": "\n".join(body), "inputs": [spec],
            "knobs": {"threads": k if mode == "blocks" else 1, "mode": mode, "users": users, "items": items,
                      "dtype": dtype, "binary": binary, "width": width if mode != "gram" else None}}


# ── 5. multiprocessing.shared_memory map-reduce ─────────────────────────

_SHM_WORK = {
    "moments": "    return np.stack([X.mean(axis=0), X.std(axis=0)])",
    "sort_median": "    return np.median(X, axis=0)",
    "cov": "    return np.cov(X, rowvar=False)",
}


def _shm_reduce(rng: Random) -> dict:
    k = rng.choice(_POOLS[1:])
    d = rng.choice([8, 32, 64])
    n = int(_log_uniform(rng, 1.5e8, 8e8) / (8 * d))
    n_chunks = rng.choice([2, 4, 8, 32])
    mode = rng.choice(["shm", "shm", "pickle", "mmap"])
    release = rng.random() < 0.5
    work = rng.choice(sorted(_SHM_WORK))
    helpers = ["def summarize(X):", _SHM_WORK[work], "", "",
               "def block_stats(args):", "    name, shape, lo, hi = args",
               "    shm = shared_memory.SharedMemory(name=name, track=False)",
               "    X = np.ndarray(shape, dtype=np.float64, buffer=shm.buf)", "    out = summarize(X[lo:hi])",
               "    del X", "    shm.close()", "    return out", "", "",
               "def file_stats(args):", "    path, lo, hi = args", '    X = np.load(path, mmap_mode="r")',
               "    return summarize(np.asarray(X[lo:hi]))"]
    body = [_budget(rng)]
    if mode == "mmap":
        body += ['n = np.load(readings_path, mmap_mode="r").shape[0]']
    else:
        body += ["X = np.load(readings_path)", "n = X.shape[0]"]
    body.append(f"bounds = [(i * n // {n_chunks}, (i + 1) * n // {n_chunks}) for i in range({n_chunks})]")
    if mode == "shm":
        body += ["shm = shared_memory.SharedMemory(create=True, size=X.nbytes)",
                 "S = np.ndarray(X.shape, dtype=X.dtype, buffer=shm.buf)", "S[:] = X", "shape = X.shape"]
        if release:
            body.append("del X")
        body += ["try:", f"    with ProcessPoolExecutor(max_workers={k}) as pool:"]
        body += _indent(_loop(["parts = list(pool.map(block_stats, [(shm.name, shape, lo, hi) for lo, hi in bounds]))"]), 8)
        body += ["finally:", "    del S", "    shm.close()", "    shm.unlink()"]
    elif mode == "pickle":
        body.append(f"with ProcessPoolExecutor(max_workers={k}) as pool:")
        body += _indent(_loop(["parts = list(pool.map(summarize, [X[lo:hi] for lo, hi in bounds]))"]))
    else:
        body.append(f"with ProcessPoolExecutor(max_workers={k}) as pool:")
        body += _indent(_loop(["parts = list(pool.map(file_stats, [(readings_path, lo, hi) for lo, hi in bounds]))"]))
    body.append('return {"passes": passes}')
    imports = ("import os\nimport time\nfrom concurrent.futures import ProcessPoolExecutor\n"
               "from multiprocessing import shared_memory\nimport numpy as np")
    return {"func_name": "column_profile", "imports": imports, "body": "\n".join(body),
            "inputs": [array("readings", [n, d], "float64")], "helpers": "\n".join(helpers),
            "knobs": {"processes": k, "chunks": n_chunks, "mode": mode, "release": release if mode == "shm" else None,
                      "work": work, "d": d}}


# ── 6. compression with and without backpressure ────────────────────────

_CODECS = {"zlib1": "zlib.compress(block, 1)", "zlib6": "zlib.compress(block, 6)", "zlib9": "zlib.compress(block, 9)",
           "bz2": "bz2.compress(block, 9)"}


def _stream_compress(rng: Random) -> dict:
    k = rng.choice(_POOLS[1:])
    rows = int(_log_uniform(rng, 1e6, 6e6))
    msg = rng.choice([32, 64, 128])
    codec = rng.choice(["zlib1", "zlib6", "zlib6", "zlib9", "bz2"])
    mode = rng.choice(["map_all", "window", "window", "readall", "serial"])
    chunk = rng.choice([1 << 20, 4 << 20, 16 << 20])
    window = rng.choice([1, 2, 4, 16])
    cols = [col("ts", "i64", distinct=1 << 40), col("host", "cat", distinct=200), col("level", "cat", distinct=5),
            col("msg", "str", len=msg), col("latency", "f64")]
    body = [_budget(rng), f"CHUNK = {chunk:_}", "def pack(block):", f"    return len({_CODECS[codec]})"]
    if mode == "serial":
        comp = "zlib.compressobj(" + codec[4:] + ")" if codec.startswith("zlib") else "bz2.BZ2Compressor(9)"
        work = ['with open(logs_path, "rb") as f:', f"    comp = {comp}", "    total = 0",
                '    for block in iter(lambda: f.read(CHUNK), b""):', "        total += len(comp.compress(block))",
                "    total += len(comp.flush())"]
        body += _loop(work)
    else:
        if mode == "map_all":
            work = ['with open(logs_path, "rb") as f:',
                    '    sizes = list(pool.map(pack, iter(lambda: f.read(CHUNK), b"")))']
        elif mode == "window":
            work = ['with open(logs_path, "rb") as f:', "    pending, sizes = deque(), []",
                    '    for block in iter(lambda: f.read(CHUNK), b""):', "        pending.append(pool.submit(pack, block))",
                    f"        if len(pending) >= {window}:", "            sizes.append(pending.popleft().result())",
                    "    sizes += [p.result() for p in pending]"]
        else:
            work = ['with open(logs_path, "rb") as f:', "    data = f.read()",
                    "blocks = [data[i : i + CHUNK] for i in range(0, len(data), CHUNK)]",
                    "sizes = list(pool.map(pack, blocks))", "del data, blocks"]
        body.append(f"with ThreadPoolExecutor(max_workers={k}) as pool:")
        body += _indent(_loop(work))
    body.append('return {"passes": passes}')
    imports = ("import bz2\nimport os\nimport time\nimport zlib\nfrom collections import deque\n"
               "from concurrent.futures import ThreadPoolExecutor")
    return {"func_name": "archive_logs", "imports": imports, "body": "\n".join(body),
            "inputs": [table("logs", "csv", rows, cols)],
            "knobs": {"threads": k if mode != "serial" else 1, "codec": codec, "mode": mode, "chunk": chunk,
                      "window": window if mode == "window" else None, "msg": msg}}


# ── 7. FFT filtering ────────────────────────────────────────────────────


def _fft_filter(rng: Random) -> dict:
    k = rng.choice(_POOLS)
    length = rng.choice([2_048, 16_384, 131_072])
    taps = min(rng.choice([31, 255, 4_095]), length // 2 - 1)
    dtype = rng.choice(["float32", "float64"])
    itemsize = 4 if dtype == "float32" else 8
    n = max(16, int(_log_uniform(rng, 3e7, 2e8) / (itemsize * length)))
    mode = rng.choice(["numpy", "scipy", "chunked", "oaconvolve", "fftconvolve"])
    pad = rng.choice(["pow2", "fast", "circular"])
    rows_per_chunk = rng.choice([8, 64, 512])
    nfft = {"pow2": "NFFT = 1 << (L + TAPS - 2).bit_length()",
            "fast": "NFFT = scipy.fft.next_fast_len(L + TAPS - 1, real=True)",
            "circular": "NFFT = L"}[pad]
    body = [_budget(rng), "X = np.load(signals_path)", "L = X.shape[1]", f"TAPS = {taps}",
            "h = np.hanning(TAPS).astype(X.dtype)"]
    if mode in ("numpy", "scipy", "chunked"):
        body.append(nfft)
        fft = "np.fft" if mode != "scipy" else "scipy.fft"
        wk = f", workers={k}" if mode == "scipy" else ""
        body.append(f"H = {fft}.rfft(h, n=NFFT)")
        filt = [f"F = {fft}.rfft(B, n=NFFT, axis=1{wk})", "F *= H", f"Y = {fft}.irfft(F, n=NFFT, axis=1{wk})[:, :L]"]
        if mode == "chunked":
            work = [f"for i in range(0, len(X), {rows_per_chunk}):", f"    B = X[i : i + {rows_per_chunk}]",
                    *_indent(filt)]
        else:
            work = ["B = X", *filt]
        work.append("energy = float(np.abs(Y[:, :8]).sum())")
        body += _loop(work)
    elif mode == "oaconvolve":
        body += _loop(['Y = scipy.signal.oaconvolve(X, h[None, :], mode="same", axes=1)'])
    else:
        body.append(f"with scipy.fft.set_workers({k}):")
        body += _indent(_loop(['Y = scipy.signal.fftconvolve(X, h[None, :], mode="same", axes=1)']))
    body.append('return {"passes": passes}')
    imports = "import os\nimport time\nimport numpy as np\nimport scipy.fft\nimport scipy.signal"
    return {"func_name": "denoise_signals", "imports": imports, "body": "\n".join(body),
            "inputs": [array("signals", [n, length], dtype)],
            "knobs": {"threads": k if mode in ("scipy", "fftconvolve") else 1, "mode": mode, "pad": pad if mode in
                      ("numpy", "scipy", "chunked") else None, "dtype": dtype, "length": length, "taps": taps,
                      "rows_per_chunk": rows_per_chunk if mode == "chunked" else None}}


#: ``memory_driver`` carries what decides each family's request, for slicing only (never a feature).
FAMILIES: dict[str, Family] = {
    f.name: f
    for f in (
        Family("arrow_scan", "pushdown", _arrow_scan, ("pyarrow", "pandas"), size_range=_SIZES),
        Family("polars_join", "build_side", _polars_join, ("polars",), size_range=_SIZES),
        Family("sqlite_query", "db_storage", _sqlite_query, (), size_range=_SIZES),
        Family("sparse_cooccur", "fill_in", _sparse_cooccur, ("numpy", "scipy"), size_range=_SIZES),
        Family("shm_reduce", "shared_memory", _shm_reduce, ("numpy",), size_range=_SIZES),
        Family("stream_compress", "backpressure", _stream_compress, (), size_range=_SIZES),
        Family("fft_filter", "fft_padding", _fft_filter, ("numpy", "scipy"), size_range=_SIZES),
    )
}

#: Tasks per family and runs per task (pre-registered: >= 250 tasks, >= 2 runs, ~3,000 runs).
TASKS_PER_FAMILY = 250
RUNS_PER_TASK = 2


#: A task's runs are drawn from disjoint size bands (log-uniform within each), so every run of a
#: task has a different input scale: two runs differ by at least 1.15 / 0.85 = 1.35x. (RightSizeCPU
#: drew both from 0.5-2x, which can put two runs at the same size.)
SIZE_BANDS = ((0.5, 0.85), (1.15, 2.0))


def size_factors(rng: Random, n_runs: int) -> list[float]:
    """One factor per run, cycling through ``SIZE_BANDS``, in a shuffled order (history can be
    the bigger or the smaller run)."""
    out = [_log_uniform(rng, *SIZE_BANDS[k % len(SIZE_BANDS)]) for k in range(n_runs)]
    rng.shuffle(out)
    return out


def make_task(family: str, seed: int, n_runs: int = RUNS_PER_TASK) -> Task:
    """``bench_cpu.workloads.make_task`` for a private family (the ``big`` profile)."""
    fam = FAMILIES[family]
    rng = Random(seed)
    spec = fam.make(rng)
    factors = size_factors(rng, n_runs)
    digest = hashlib.sha1(f"private:{family}:{seed}".encode()).hexdigest()[:10]
    imports = spec["imports"]
    if spec.get("helpers"):  # module level: a process pool pickles its function by name
        imports = imports + "\n\n\n" + spec["helpers"]
    return Task(task_id=f"{family}-{digest}", family=family, memory_driver=fam.memory_driver,
                func_name=spec["func_name"], imports=imports, body=spec["body"], inputs=spec["inputs"],
                knobs=spec["knobs"], size_factors=factors, packages=fam.packages, preamble=spec.get("preamble", ""))


__all__ = ["FAMILIES", "PROFILE", "RUNS_PER_TASK", "TASKS_PER_FAMILY", "make_task"]
