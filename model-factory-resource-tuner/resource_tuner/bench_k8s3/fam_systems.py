"""Systems / scientific families (CPU, category ``data``): r4 §3 items 21-27.

Seven families, each a real program whose peak (memory) or busiest-window cores is decided by a
code choice crossed with a property of the input:

``partitioned_write`` (writer_buffers): read a Parquet table and write it hive-partitioned with
``pyarrow.dataset.write_dataset`` (from the table or a streaming scanner), pandas
``to_parquet(partition_cols=...)`` or polars (eager ``write_parquet(partition_by=...)`` or a lazy
``sink_parquet(pl.PartitionBy(...))``). Memory: the source table (and pandas' Arrow copy), plus
one queued row group per open writer: ``min_rows_per_group`` rows wait in memory per open file,
so the buffered bytes are ~ sum over partitions of min(rows in it, group), capped by
``max_open_files``; a Zipf-skewed key (the writer's ``dist="zipf"``) concentrates rows so the tail
partitions stay buffered. CPU: Arrow / polars thread pools (``set_cpu_count(k)`` /
``POLARS_MAX_THREADS``) and the codec. The output goes to the working directory (never next to the
inputs: a tmpfs staging) and is deleted at the start of each pass (r3 M11: no disk fill); the
bytes written are returned.

``seq_align`` (dp_matrix): global alignment (linear gaps) of sequences read from the input's
``seq`` column, as numpy row-at-a-time DP (the in-row gap recurrence as a running max:
``np.maximum.accumulate``), batched over row pairs or over one alignment of the two halves of the
input concatenated (cells quadratic in the input), or as pure-Python per-pair DP. Memory: the
score-only DP keeps two rows (O(m)), traceback keeps an n x m uint8 direction matrix, ``full``
an int32 score matrix, ``banded`` an n x (2w+1) band; pure Python keeps lists of ints and, if
asked, every pair's matrix until the pass ends. CPU: one core.

``kmer_count`` (distinct_cardinality): reads sampled from a seeded reference genome at the input's
``start`` positions, with sequencing errors where the input's ``qual`` string says so (the error
rate is a property of the data the code thresholds); k-mers counted in a
``collections.Counter`` / dict of strings (~100+ B per distinct k-mer), or 2-bit packed into
uint64 and counted with ``np.unique`` (8 B per k-mer occurrence, x3 for the sort), whole or
hash-partitioned in several sweeps. Distinct count = genome + reads x errors x k, so k and the
error rate set memory, not the read count alone.

``hash_pipeline`` (gil_release): content hashing of a binary file in fixed-size chunks (hashlib
sha256 / blake2b / md5 / sha1, or ``zlib.crc32``), serial, k threads over byte ranges, a thread
pool mapped over every chunk, or k processes. ``hashlib`` releases the GIL only for updates of
more than 2047 bytes (``zlib.crc32`` above 5 KiB), so the chunk size in the code decides whether
k threads use k cores or one. Memory: streamed ``os.pread`` chunks (k x chunk), the whole file read
into memory, or ``mmap`` (file-backed pages); an optional dedup index (digest -> offset) per chunk;
``ThreadPoolExecutor.map`` submits every chunk up front (all chunks resident at once).

``perseries_fit`` (many_models): one small model per series of a long-format Parquet table
(``series`` x ``y`` x exogenous columns): AR(p)+exogenous least squares (numpy ``lstsq``),
scikit-learn ``Ridge``, or an ARMA(p, 1) conditional-sum-of-squares fit with ``scipy.optimize``,
dispatched with ``joblib.Parallel(n_jobs=k, backend=loky|threading, batch_size=...)``. Memory: loky
starts k worker interpreters (numpy/scipy/sklearn imported in each: the process tree), the groups
materialized or streamed, and parameters-only or full results (fitted values and residuals) kept
until the pass ends. CPU: k with loky, ~1 with threads (small fits hold the GIL). The series count
is fixed by the data; the size factor lengthens every series.

``montecarlo_risk`` (path_materialization): correlated asset paths (Cholesky of a seeded
covariance) x steps, valued against a book of portfolios read from the input (rows = portfolios,
one weight column per asset), VaR per portfolio. Paths materialized at once (paths x steps x
assets, several temporaries), in chunks into a paths x portfolios P&L matrix, or streamed (only
per-portfolio tail counts survive a chunk); float32 vs float64; chunks on k threads (numpy releases
the GIL in the generator, BLAS and ufuncs). Memory: the materialized cube or k chunks, plus the
P&L matrix (which scales with the book).

``kdtree_pairs`` (radius_pairs): scipy ``cKDTree`` over points around cluster centers (cluster ids
from the input, Zipf-skewed: a few dense clusters), all pairs within a radius: ``query_pairs`` as a
Python set of tuples or an ndarray, ``query_ball_point`` as lists or counts (``workers=k``), or a
``sparse_distance_matrix``. Pairs grow with the square of the points per cluster at a fixed
radius, so memory is quadratic in the input and decided by the output type; ``workers=k`` sets the
cores of the ball queries (``query_pairs`` is serial).

Every pass reads its inputs, reaches its peak by bounds in the code or the input's length, and
drops what it built. Estimates (``*_estimate``) are rough peak GiB at 1x; the quadratic families
(``seq_align``'s concat layout, ``kdtree_pairs``) are resampled against their 2x peak (4x the 1x
term), not the linear 2x the generic guard test assumes.
"""

from __future__ import annotations

import math
from random import Random

from .kit import POOLS, Family, array, budget, col, gib, log_uniform, loop, resample, table

#: Knob draws are resampled until the 1x estimate fits this (x2 at the 2x band: < 10 GiB guard).
CAP_GIB = 4.2

#: Pass-time models (``*_seconds``) are laptop calibrations (round 26, a 7-core Linux container)
#: times the cluster slowdown (k8s-3 pilot: cluster cores 1.5-3x slower). One 2x pass must stay
#: within 40% of the shortest time budget (30 s), else the draw is resampled.
_CLUSTER = 2.5
_PASS_S = 12.0


def _zipf_shares(a: float | None, hi: int) -> list[float]:
    """Shares of each id the writer draws (``min(zipf(a), hi) - 1``; uniform when `a` is None)."""
    if a is None:
        return [1.0 / hi] * hi
    head = [j ** -a for j in range(1, hi)]
    # zeta(a) ~ partial sum + integral tail (Euler-Maclaurin, first term)
    n = max(hi, 10_000)
    zeta = sum(j ** -a for j in range(1, n)) + n ** (1 - a) / (a - 1) + 0.5 * n ** -a
    shares = [h / zeta for h in head]
    shares.append(max(0.0, 1.0 - sum(shares)))
    return shares


# ── partitioned_write ───────────────────────────────────────────────────

_PW_ENGINES = ("dataset_table", "dataset_scan", "pandas", "polars_eager", "polars_lazy")


def _partitioned_write_estimate(k: dict) -> float:
    row_b = 8 * k["n_val"] + 8 + 4 + 13 + 4  # values, qty, store, sku, channel
    table_b = k["rows"] * row_b
    shares = _zipf_shares(k["zipf_a"], k["card"])
    group = k["min_rows_per_group"] or 0
    open_files = min(k["card"], k["max_open_files"] or k["card"])
    per = sorted((min(s * k["rows"], group) for s in shares), reverse=True)
    buffered = sum(per[:open_files]) * row_b if group else 0.0
    src = {"dataset_table": 1.0, "dataset_scan": 0.05, "pandas": 2.5, "polars_eager": 2.2, "polars_lazy": 0.3}
    return gib(src[k["engine"]] * table_b + 1.3 * buffered) + 0.25


#: Laptop seconds per byte compressed, one thread.
_PW_CODEC_S = {"gzip": 1 / 30e6, "zstd": 1 / 150e6, "snappy": 1 / 300e6, "none": 1 / 800e6}


def _partitioned_write_seconds(k: dict) -> float:
    """One 2x pass on the cluster: per-row conversion (pandas / polars frames), reading and
    compressing the table (extra writer threads add little: a few partitions take most rows),
    a cost per partition (pandas splits the frame per group), and reopening files when the
    partitions outnumber ``max_open_files``."""
    rows = 2 * k["rows"]
    data = rows * (8 * k["n_val"] + 29)
    pandas = k["engine"] == "pandas"
    per_row = {"pandas": 0.6e-6, "polars_eager": 0.1e-6}.get(k["engine"], 0.05e-6)
    if k["max_open_files"] and k["card"] > k["max_open_files"]:
        per_row += 2.0e-6
    par = 1 + 0.2 * (k["threads"] - 1)
    return _CLUSTER * (rows * per_row + data * (1e-9 + _PW_CODEC_S[k["codec"]] / par)
                       + k["card"] * (3.5e-3 if pandas else 5e-4) + 0.1)


def _partitioned_write_draw(rng: Random) -> dict:
    engine = rng.choice(_PW_ENGINES)
    # card stays under pyarrow's default max_partitions (1024): more partitions fail the write
    return {"engine": engine, "threads": rng.choice(POOLS), "rows": int(log_uniform(rng, 3e5, 4e6)),
            "card": int(log_uniform(rng, 8, 1000)), "zipf_a": rng.choice([None, None, 1.2, 1.5, 2.5]),
            "n_val": rng.choice([4, 8, 16]),
            "max_open_files": rng.choice([None, None, 256]) if engine.startswith(("dataset", "pandas")) else None,
            "min_rows_per_group": (rng.choice([0, 0, 1 << 14, 1 << 17, 1 << 20])
                                   if engine.startswith(("dataset", "pandas")) else
                                   rng.choice([0, 1 << 16, 1 << 20])),
            "codec": rng.choice(["snappy", "zstd", "gzip", "none"]), "in_codec": rng.choice(["snappy", "zstd"])}


def _partitioned_write(rng: Random) -> dict:
    k = resample(rng, _partitioned_write_draw,
                 lambda x: _partitioned_write_estimate(x) if _partitioned_write_seconds(x) <= _PASS_S else 99.0, CAP_GIB)
    eng, threads, group = k["engine"], k["threads"], k["min_rows_per_group"]
    codec = k["codec"]
    pa_codec = f'"{codec}"'
    body = [budget(rng), 'OUT = "out"']
    preamble = ""
    if eng.startswith("polars"):
        preamble = f'import os\nos.environ["POLARS_MAX_THREADS"] = "{threads}"'
        pl_codec = "uncompressed" if codec == "none" else codec
        rg = f", row_group_size={group}" if group else ""
        if eng == "polars_eager":
            work = ["df = pl.read_parquet(src_path)",
                    f'df.write_parquet(OUT, partition_by="store", compression="{pl_codec}"{rg}, mkdir=True)',
                    "n_rows = df.height", "del df"]
        else:
            work = [f'pl.scan_parquet(src_path).sink_parquet(pl.PartitionBy(OUT, key="store"), '
                    f'compression="{pl_codec}"{rg}, mkdir=True)', "n_rows = 0"]
        imports = "import os\nimport shutil\nimport time\nimport polars as pl"
    else:
        body += [f"pa.set_cpu_count({threads})", f"pa.set_io_thread_count({threads})"]
        opts = []
        if k["max_open_files"]:
            opts.append(f"max_open_files={k['max_open_files']}")
        if group:
            opts += [f"min_rows_per_group={group}", f"max_rows_per_group={max(group, 1 << 20)}"]
        extra = "".join(f", {o}" for o in opts)
        if eng == "pandas":
            work = ["df = pd.read_parquet(src_path)",
                    f'df.to_parquet(OUT, partition_cols=["store"], compression={pa_codec}{extra})',
                    "n_rows = len(df)", "del df"]
            imports = "import os\nimport shutil\nimport time\nimport pandas as pd\nimport pyarrow as pa"
        else:
            body.append(f"fmt_opts = ds.ParquetFileFormat().make_write_options(compression={pa_codec})")
            src = ("pq.read_table(src_path)" if eng == "dataset_table" else
                   f'ds.dataset(src_path, format="parquet").scanner(batch_size={rng.choice([1 << 15, 1 << 17])})')
            work = [f"data = {src}",
                    'ds.write_dataset(data, OUT, format="parquet", partitioning=["store"], partitioning_flavor="hive", '
                    f'file_options=fmt_opts, existing_data_behavior="overwrite_or_ignore"{extra})',
                    "n_rows = data.num_rows if hasattr(data, \"num_rows\") else 0", "del data"]
            imports = ("import os\nimport shutil\nimport time\nimport pyarrow as pa\nimport pyarrow.dataset as ds\n"
                       "import pyarrow.parquet as pq")
    work = ["shutil.rmtree(OUT, ignore_errors=True)", *work]
    body += loop(work)
    body += ["n_files, n_bytes = 0, 0", "for root, _dirs, files in os.walk(OUT):", "    for name in files:",
             "        n_files += 1", "        n_bytes += os.path.getsize(os.path.join(root, name))",
             'return {"passes": passes, "files": n_files, "bytes_written": n_bytes}']
    key = col("store", "i32", distinct=k["card"], **({"dist": "zipf", "a": k["zipf_a"]} if k["zipf_a"] else {}))
    cols = [key, col("sku", "str", len=13), col("channel", "cat", distinct=6), col("qty", "i64", distinct=500)]
    cols += [col(f"m{i}", "f64") for i in range(k["n_val"])]
    inputs = [table("src", "parquet", k["rows"], cols, codec=k["in_codec"])]
    return {"imports": imports, "preamble": preamble, "body": "\n".join(body), "inputs": inputs, "knobs": k}


# ── seq_align ───────────────────────────────────────────────────────────

_SA_HELPERS = '''MATCH, MISMATCH, GAP = {scores}
NEG = -(1 << 28)


def dp_rows(A, B, keep, band=None):
    """Global alignment of A[p] vs B[p] for every p (uint8 codes, equal lengths per side).
    keep: "score" (two rows), "traceback" (uint8 directions), "full" (int32 scores).
    band: half-width w (directions kept as an n x (2w+1) window) or None."""
    P, n = A.shape
    m = B.shape[1]
    width = m + 1 if band is None else 2 * band + 1
    off = np.arange(width, dtype=np.int32)
    prev = np.full((P, width), NEG, dtype=np.int32)
    if band is None:
        prev[:] = -GAP * off
    else:
        prev[:, band:] = -GAP * off[: width - band]
    store = None
    if keep == "traceback":
        store = np.zeros((P, n, width - (band is None)), dtype=np.uint8)
    elif keep == "full":
        store = np.empty((P, n + 1, width), dtype=np.int32)
        store[:, 0] = prev
    for i in range(1, n + 1):
        if band is None:
            sub = np.where(A[:, i - 1 : i] == B, np.int32(MATCH), np.int32(MISMATCH))
            diag = prev[:, :-1] + sub
            up = prev[:, 1:] - GAP
            d = np.maximum(diag, up)
            lead = np.full((P, 1), -GAP * i, dtype=np.int32)
            run = np.concatenate([lead, d], axis=1) + GAP * off
            cur = np.maximum.accumulate(run, axis=1) - GAP * off
            if keep == "traceback":
                store[:, i - 1] = np.where(cur[:, 1:] > d, 2, up > diag)
        else:
            cols = off + (i - band)  # the columns j of row i's window
            ok = (cols >= 1) & (cols <= m)
            bj = B[:, np.clip(cols - 1, 0, m - 1)]
            sub = np.where(A[:, i - 1 : i] == bj, np.int32(MATCH), np.int32(MISMATCH))
            diag = prev + sub
            up = np.concatenate([prev[:, 1:], np.full((P, 1), NEG, dtype=np.int32)], axis=1) - GAP
            d = np.where(ok, np.maximum(diag, up), NEG)
            d = np.where(cols == 0, np.int32(-GAP * i), d)
            cur = np.maximum.accumulate(d + GAP * off, axis=1) - GAP * off
            cur = np.where(ok | (cols == 0), cur, NEG)
            if keep == "traceback":
                store[:, i - 1] = np.where(cur > d, 2, up > diag)
        if keep == "full":
            store[:, i] = cur
        prev = cur
    last = prev[:, -1] if band is None else prev[:, band + m - n]
    return last, store


def walk(trace, n, m, band=None):
    """Alignment lengths from a direction matrix (all pairs at once)."""
    P = trace.shape[0]
    rows = np.arange(P)
    i = np.full(P, n)
    j = np.full(P, m)
    steps = np.zeros(P, dtype=np.int64)
    while True:
        live = (i > 0) & (j > 0)
        if not live.any():
            break
        k = j - 1 if band is None else j - i + band
        k = np.clip(k, 0, trace.shape[2] - 1)
        d = np.where(live, trace[rows, np.maximum(i - 1, 0), k], 3)
        i = i - ((d == 0) | (d == 1))
        j = j - ((d == 0) | (d == 2))
        steps += live
    return steps + i + j


def align_py(a, b, keep):
    """Pure-Python DP for one pair: (score, alignment length, kept matrix or None)."""
    n, m = len(a), len(b)
    prev = [-GAP * j for j in range(m + 1)]
    rows = []
    for i in range(1, n + 1):
        ai = a[i - 1]
        cur = [-GAP * i]
        dirs = []
        for j in range(1, m + 1):
            dg = prev[j - 1] + (MATCH if ai == b[j - 1] else MISMATCH)
            u = prev[j] - GAP
            lf = cur[j - 1] - GAP
            if dg >= u and dg >= lf:
                cur.append(dg)
                dirs.append(0)
            elif u >= lf:
                cur.append(u)
                dirs.append(1)
            else:
                cur.append(lf)
                dirs.append(2)
        rows.append(cur if keep == "full" else dirs)
        prev = cur
    if keep == "score":
        return prev[m], n + m, None
    steps, i, j = 0, n, m
    while i > 0 and j > 0:
        if keep == "full":
            here = rows[i - 1][j]
            up_row = rows[i - 2] if i > 1 else [-GAP * x for x in range(m + 1)]
            if here == up_row[j - 1] + (MATCH if a[i - 1] == b[j - 1] else MISMATCH):
                i, j = i - 1, j - 1
            elif here == up_row[j] - GAP:
                i -= 1
            else:
                j -= 1
        else:
            d = rows[i - 1][j - 1]
            i, j = i - (d != 2), j - (d != 1)
        steps += 1
    return prev[m], steps + i + j, rows'''


def _seq_align_cells(k: dict) -> float:
    if k["layout"] == "concat":
        half = k["rows"] * k["seq_len"] / 2
        return half * half
    return k["rows"] / 2 * k["seq_len"] ** 2


def _seq_align_estimate(k: dict, factor: float = 1.0) -> float:
    """Rough peak at size `factor` (concat cells grow with its square)."""
    L, rows = k["seq_len"], k["rows"] * factor
    if k["layout"] == "concat":
        n = rows * L / 2
        width = n if k["band"] is None else 2 * k["band"] + 1
        per = {"score": 0, "traceback": 1, "full": 4}[k["keep"]]
        return gib(n * width * per + 60 * width + 20 * rows * L) + 0.15
    P = rows / 2
    if k["impl"] == "python":
        cell = {"score": 0.0, "traceback": 8.4, "full": 36.0}[k["keep"]]
        kept = P if k["retain"] else 1
        return gib(kept * L * L * cell + 120 * rows * L) + 0.12
    width = L + 1 if k["band"] is None else 2 * k["band"] + 1
    per = {"score": 0, "traceback": 1, "full": 4}[k["keep"]]
    return gib(P * L * width * per + 60 * P * width + 20 * rows * L) + 0.15


def _seq_align_draw(rng: Random) -> dict:
    impl = rng.choice(["numpy", "numpy", "numpy", "python"])
    layout = "pairs" if impl == "python" else rng.choice(["pairs", "concat"])
    # concat: one alignment of the input's two halves, cells = (rows x L / 2)^2, so short rows keep
    # the 0.5x run above the 64-row floor and a 2x pass (4x cells) inside the budget
    L = rng.choice([64, 128, 256]) if impl == "python" else rng.choice([64, 128] if layout == "concat" else [128, 256, 512])
    keep = rng.choice(["score", "traceback", "traceback", "full"])
    band = rng.choice([None, None, 32, 128]) if impl == "numpy" and keep != "full" else None
    if impl == "python":
        cells = log_uniform(rng, 3e6, 2e7)
    elif layout == "concat" and band is None:
        cells = log_uniform(rng, 1.5e7, 1.6e8)
    elif layout == "concat":  # rows of the band are cheap but each is a numpy round trip: bound n
        cells = log_uniform(rng, 4e3, 2.5e4) * (2 * band + 1)
    elif band is None:
        cells = log_uniform(rng, 5e7, 9e8)
    else:  # a band window costs a gather per row: ~3x the full row's time per cell
        cells = log_uniform(rng, 2e7, 3e8)
    if layout == "concat":
        rows = int(2 * math.sqrt(cells) / L) if band is None else int(2 * cells / (2 * band + 1) / L)
    else:
        rows = int(2 * cells / (L * L))
    return {"impl": impl, "layout": layout, "keep": keep, "band": band, "seq_len": L, "rows": max(rows, rng.randint(129, 160)),
            "scores": rng.choice([(2, -1, 2), (1, -1, 1), (5, -4, 8), (1, -3, 5), (2, -3, 3), (3, -2, 4)]),
            "retain": impl == "python" and keep != "score" and rng.random() < 0.6,
            "fmt": rng.choice(["parquet", "csv", "jsonl"])}


def _seq_align(rng: Random) -> dict:
    k = resample(rng, _seq_align_draw, lambda kk: _seq_align_estimate(kk, 2.0) / 2.0, CAP_GIB)
    reader = {"parquet": "pd.read_parquet(seqs_path, columns=[\"seq\"])", "csv": "pd.read_csv(seqs_path, usecols=[\"seq\"])",
              "jsonl": "pd.read_json(seqs_path, lines=True)"}[k["fmt"]]
    body = [budget(rng)]
    if k["impl"] == "python":
        work = [f"df = {reader}", 'seqs = df["seq"].tolist()', "del df",
                "kept, total = [], 0",
                "for a, b in zip(seqs[0::2], seqs[1::2]):",
                f'    score, length, mat = align_py(a, b, "{k["keep"]}")',
                "    total += score + length"]
        if k["retain"]:
            work.append("    kept.append(mat)")
        work += ["n_kept = len(kept)", "del kept, seqs"]
    else:
        band = k["band"]
        work = [f"df = {reader}",
                'codes = np.frombuffer("".join(df["seq"].tolist()).encode(), dtype=np.uint8) % 4', "del df"]
        if k["layout"] == "concat":
            work += ["half = len(codes) // 2", "A, B = codes[None, :half], codes[None, half : 2 * half]"]
        else:
            work += ["codes = codes.reshape(-1, SEQ_LEN)", "P = len(codes) // 2",
                     "A, B = codes[0 : 2 * P : 2], codes[1 : 2 * P : 2]"]
        work.append(f'score, store = dp_rows(A, B, "{k["keep"]}", band={band})')
        if k["keep"] == "traceback":
            work.append(f"total = int(walk(store, A.shape[1], B.shape[1], band={band}).sum())")
        else:
            work.append("total = int(score.sum())")
        work.append("del store, codes, A, B")
        body.append(f"SEQ_LEN = {k['seq_len']}")
    body += loop(work) + ['return {"passes": passes, "total": int(total)}']
    cols = [col("id", "i64", distinct=1 << 40), col("seq", "str", len=k["seq_len"])]
    helpers = _SA_HELPERS.replace("{scores}", ", ".join(str(x) for x in k["scores"]))
    return {"imports": "import os\nimport time\nimport numpy as np\nimport pandas as pd", "helpers": helpers,
            "body": "\n".join(body), "inputs": [table("seqs", k["fmt"], k["rows"], cols)], "knobs": k}


# ── kmer_count ──────────────────────────────────────────────────────────

_KC_HELPERS = '''LUT = np.frombuffer(b"ACGT", dtype=np.uint8)


def read_codes(starts, quals, genome, read_len, err_a, err_c):
    """Reads (n x read_len 2-bit codes) at `starts`; a base is miscalled where the quality string
    has a low letter after a low letter (the data's error rate)."""
    q = np.frombuffer("".join(quals).encode(), dtype=np.uint8).reshape(len(quals), read_len)
    idx = (starts % (len(genome) - read_len))[:, None] + np.arange(read_len)
    reads = genome[idx]
    miss = np.zeros(q.shape, dtype=bool)
    miss[:, 1:] = (q[:, 1:] < 97 + err_a) & (q[:, :-1] < 97 + err_c)
    shift = (q % 3 + 1).astype(np.uint8)
    reads = np.where(miss, (reads + shift) % 4, reads).astype(np.uint8)
    return reads


def packed(reads, k):
    """Every k-mer of every read as a 2-bit packed uint64."""
    n_win = reads.shape[1] - k + 1
    val = np.zeros((reads.shape[0], n_win), dtype=np.uint64)
    for j in range(k):
        val <<= np.uint64(2)
        val |= reads[:, j : j + n_win].astype(np.uint64)
    return val


def canonical(val, k):
    rc = np.zeros_like(val)
    x = val.copy()
    for _ in range(k):
        rc <<= np.uint64(2)
        rc |= np.uint64(3) - (x & np.uint64(3))
        x >>= np.uint64(2)
    return np.minimum(val, rc)'''


def _kmer_distinct(k: dict, factor: float = 1.0) -> float:
    occ = k["rows"] * factor * (k["read_len"] - k["k"] + 1)
    err = (k["err_a"] / 26) * (k["err_c"] / 26)
    novel = occ * (1 - (1 - err) ** k["k"])
    return min(4.0 ** k["k"], k["genome"] + novel)


def _kmer_count_estimate(k: dict) -> float:
    occ = k["rows"] * (k["read_len"] - k["k"] + 1)
    reads = k["rows"] * k["read_len"] * 30  # quals as str objects + code arrays
    distinct = _kmer_distinct(k)
    if k["mode"] in ("counter", "dict"):
        per = 98 + k["k"] + (49 + k["k"] if k["min_count"] > 1 else 0)
        return gib(distinct * per + reads + k["rows"] * (60 + k["read_len"])) + 0.15
    parts = k["parts"] if k["mode"] == "numpy_parts" else 1
    return gib(occ * 8 * (3.2 + (1.2 if k["canonical"] else 0)) / parts + reads + distinct * 16) + 0.15


def _kmer_count_seconds(k: dict) -> float:
    """One 2x pass on the cluster (laptop seconds, measured): reading the reads (CSV parsing is the
    slow part), then per k-mer occurrence a Python dict update, or the numpy packing loop (k
    shifts, twice when canonical; numpy_parts re-packs every read once per part) and the sort."""
    rows = 2 * k["rows"]
    occ = rows * (k["read_len"] - k["k"] + 1)
    per_row = (1.5e-6 + 10e-9 * k["read_len"]) if k["fmt"] == "csv.gz" else (0.3e-6 + 5e-9 * k["read_len"])
    if k["mode"] in ("counter", "dict"):
        count = occ * 4e-7
    else:
        parts = k["parts"] if k["mode"] == "numpy_parts" else 1
        pack = k["k"] * (2 if k["canonical"] else 1) * 0.8e-9 + (3e-9 if parts > 1 else 0.0)
        count = occ * (parts * pack + 2.2e-8)
    return _CLUSTER * (rows * per_row + count + 0.1)


def _kmer_count_draw(rng: Random) -> dict:
    mode = rng.choice(["counter", "dict", "numpy", "numpy_parts"])
    python = mode in ("counter", "dict")
    read_len = rng.choice([100, 150, 250])
    kk = rng.choice([15, 21, 31]) if not python else rng.choice([11, 21, 31])
    occ = (log_uniform(rng, 2e6, 1.5e7) if python else log_uniform(rng, 1e7, 6e7) if mode == "numpy"
           else log_uniform(rng, 5e6, 3e7))
    a, c = rng.choice([(1, 1), (1, 4), (1, 10), (2, 13), (1, 26), (2, 26), (3, 26)])
    k = {"mode": mode, "read_len": read_len, "k": kk, "rows": int(occ / (read_len - kk + 1)),
         "genome": rng.choice([200_000, 1_000_000, 5_000_000]), "err_a": a, "err_c": c,
         "canonical": (not python) and rng.random() < 0.5, "parts": rng.choice([4, 8]) if mode == "numpy_parts" else 1,
         "min_count": rng.choice([1, 2]) if python else 1, "fmt": rng.choice(["parquet", "csv.gz"])}
    t = _kmer_count_seconds(k)
    if t > 0.9 * _PASS_S:  # too slow: shrink the reads to a log-uniform share of the limit
        k["rows"] = max(1000, int(k["rows"] * log_uniform(rng, 0.3, 0.9) * _PASS_S / t))
    return k


def _kmer_count(rng: Random) -> dict:
    k = resample(rng, _kmer_count_draw,
                 lambda x: _kmer_count_estimate(x) if _kmer_count_seconds(x) <= _PASS_S else 99.0, CAP_GIB)
    reader = ('pd.read_parquet(reads_path)' if k["fmt"] == "parquet" else 'pd.read_csv(reads_path)')
    body = [budget(rng), f"genome = np.random.default_rng(17).integers(0, 4, {k['genome']}, dtype=np.uint8)"]
    work = [f"df = {reader}",
            f'reads = read_codes(df["start"].to_numpy(), df["qual"].tolist(), genome, {k["read_len"]}, '
            f'{k["err_a"]}, {k["err_c"]})', "del df"]
    kk = k["k"]
    if k["mode"] in ("counter", "dict"):
        work += ["text = LUT[reads].tobytes().decode()", f"n_reads, L = reads.shape", "del reads",
                 "counts = Counter()" if k["mode"] == "counter" else "counts = {}",
                 "for r in range(n_reads):", "    s = text[r * L : (r + 1) * L]"]
        if k["mode"] == "counter":
            work.append(f"    counts.update(s[i : i + {kk}] for i in range(L - {kk} + 1))")
        else:
            work += [f"    for i in range(L - {kk} + 1):", f"        km = s[i : i + {kk}]",
                     "        counts[km] = counts.get(km, 0) + 1"]
        if k["min_count"] > 1:
            work.append(f"solid = {{km: c for km, c in counts.items() if c >= {k['min_count']}}}")
        else:
            work.append("solid = counts")
        work += ["hist = np.bincount(np.minimum(np.fromiter(solid.values(), dtype=np.int64), 255))",
                 "distinct = len(solid)", "del counts, solid, text"]
    elif k["mode"] == "numpy":
        work += [f"val = packed(reads, {kk})"]
        if k["canonical"]:
            work.append(f"val = canonical(val, {kk})")
        work += ["keys, cnt = np.unique(val.ravel(), return_counts=True)",
                 "hist = np.bincount(np.minimum(cnt, 255))", "distinct = len(keys)", "del val, keys, cnt, reads"]
    else:
        parts = k["parts"]
        work += ["distinct, hist = 0, np.zeros(256, dtype=np.int64)", f"for part in range({parts}):",
                 "    picked = []", f"    for lo in range(0, len(reads), {1 << 14}):",
                 f"        val = packed(reads[lo : lo + {1 << 14}], {kk})"]
        if k["canonical"]:
            work.append(f"        val = canonical(val, {kk})")
        work += [f"        picked.append(val[val % np.uint64({parts}) == np.uint64(part)])",
                 "    keys, cnt = np.unique(np.concatenate(picked), return_counts=True)",
                 "    hist[: 256] += np.bincount(np.minimum(cnt, 255), minlength=256)",
                 "    distinct += len(keys)", "    del picked, keys, cnt", "del reads"]
    body += loop(work) + ['return {"passes": passes, "distinct": int(distinct)}']
    imports = "import os\nimport time\nimport numpy as np\nimport pandas as pd"
    if k["mode"] == "counter":
        imports = "import os\nimport time\nfrom collections import Counter\nimport numpy as np\nimport pandas as pd"
    cols = [col("read_id", "i64", distinct=1 << 40), col("start", "i64", distinct=1 << 30),
            col("qual", "str", len=k["read_len"])]
    return {"imports": imports, "helpers": _KC_HELPERS, "body": "\n".join(body),
            "inputs": [table("reads", k["fmt"], k["rows"], cols)], "knobs": k}


# ── hash_pipeline ───────────────────────────────────────────────────────

_HP_HELPERS = '''def digest(chunk):
    return {algo}


def hash_range(path, lo, hi, chunk, index):
    """Hash [lo, hi) of the file in `chunk`-byte reads; (combined digest, per-chunk index or None)."""
    seen = {{}} if index else None
    acc = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        off = lo
        while off < hi:
            buf = os.pread(fd, min(chunk, hi - off), off)
            d = digest(buf)
            if seen is not None:
                seen.setdefault(d, off)
            acc ^= hash(d)
            off += len(buf)
    finally:
        os.close(fd)
    return acc, seen


def hash_view(view, lo, hi, chunk, index):
    seen = {{}} if index else None
    acc = 0
    for off in range(lo, hi, chunk):
        d = digest(view[off : min(off + chunk, hi)])
        if seen is not None:
            seen.setdefault(d, off)
        acc ^= hash(d)
    return acc, seen'''

_ALGOS = {"sha256": "hashlib.sha256(chunk).digest()", "blake2b": "hashlib.blake2b(chunk, digest_size=32).digest()",
          "md5": "hashlib.md5(chunk).digest()", "sha1": "hashlib.sha1(chunk).digest()",
          "crc32": "zlib.crc32(chunk).to_bytes(4, \"little\")"}


def _hash_pipeline_estimate(k: dict) -> float:
    size = k["rows"] * k["width"]
    chunks = size / k["chunk"]
    mem = 0.03
    if k["read"] == "whole":
        mem += size
    elif k["read"] == "mmap":
        mem += size if k["mode"] != "processes" else size / k["workers"]
    else:
        mem += k["workers"] * k["chunk"]
    if k["mode"] == "pool_map":
        mem += 0.3 * size + chunks * 250  # chunks queued ahead of the pool, every future kept
    if k["index"]:
        mem += chunks * 150
    if k["mode"] == "processes":
        mem += k["workers"] * 25e6
    return gib(mem) + 0.03


def _hash_pipeline_draw(rng: Random) -> dict:
    mode = rng.choice(["serial", "threads", "threads", "pool_map", "processes"])
    workers = 1 if mode == "serial" else rng.choice([p for p in POOLS if p > 1])
    chunk = rng.choice([256, 512, 1024, 2047, 2048, 4096, 8192, 1 << 16, 1 << 20])
    if mode == "pool_map":
        chunk = max(chunk, rng.choice([4096, 1 << 16, 1 << 20]))
    read = rng.choice(["stream", "stream", "whole", "mmap"]) if mode != "pool_map" else "chunks"
    width = rng.choice([4096, 1 << 16])
    size = log_uniform(rng, 2.5e8, 1.4e9)
    algo = rng.choice(["sha256", "sha256", "blake2b", "md5", "sha1", "crc32"])
    return {"mode": mode, "workers": workers, "chunk": chunk, "read": read, "algo": algo, "width": width,
            "rows": int(size / width), "index": rng.random() < 0.35}


def _hash_pipeline(rng: Random) -> dict:
    k = resample(rng, _hash_pipeline_draw, _hash_pipeline_estimate, CAP_GIB)
    mode, w, chunk, index = k["mode"], k["workers"], k["chunk"], k["index"]
    body = [budget(rng), f"CHUNK = {chunk}", "size = os.path.getsize(blob_path)"]
    if mode == "pool_map":
        work = ["with open(blob_path, \"rb\") as f:",
                "    pieces = iter(lambda: f.read(CHUNK), b\"\")",
                f"    with ThreadPoolExecutor(max_workers={w}) as pool:",
                "        digests = list(pool.map(digest, pieces))"]
        if index:
            work += ["seen = {}", "for i, d in enumerate(digests):", "    seen.setdefault(d, i * CHUNK)",
                     "n_unique = len(seen)", "del seen"]
        work += ["acc = len(digests)", "del digests"]
    else:
        spans = (["bounds = [size * i // WORKERS for i in range(WORKERS + 1)]",
                  "spans = list(zip(bounds[:-1], bounds[1:]))"])
        body += [f"WORKERS = {w}"]
        if k["read"] == "stream":
            call = f"hash_range(blob_path, lo, hi, CHUNK, {index})"
            setup, teardown = [], []
            fn = "hash_range"
            args = f"[blob_path] * WORKERS, [s[0] for s in spans], [s[1] for s in spans], [CHUNK] * WORKERS, [{index}] * WORKERS"
        elif k["read"] == "whole":
            setup = ["with open(blob_path, \"rb\") as f:", "    data = f.read()", "view = memoryview(data)"]
            teardown = ["view.release()", "del view, data"]
            call = f"hash_view(view, lo, hi, CHUNK, {index})"
            fn = None
        else:
            setup = ["f = open(blob_path, \"rb\")", "mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)",
                     "view = memoryview(mm)"]
            teardown = ["view.release()", "mm.close()", "f.close()"]
            call = f"hash_view(view, lo, hi, CHUNK, {index})"
            fn = None
        if mode == "processes":
            work = [*spans, f"with ProcessPoolExecutor(max_workers={w}) as pool:"]
            if k["read"] == "stream":
                work.append(f"    parts = list(pool.map(hash_range, {args}))")
            else:  # each worker opens / maps the file itself and reads its own span
                work.append(f'    parts = list(pool.map(span_job, [blob_path] * WORKERS, spans, [CHUNK] * WORKERS, '
                            f'[{index}] * WORKERS, ["{k["read"]}"] * WORKERS))')
        elif mode == "threads":
            work = [*spans, *setup, f"with ThreadPoolExecutor(max_workers={w}) as pool:",
                    f"    parts = list(pool.map(lambda s: {call.replace('lo, hi', 's[0], s[1]')}, spans))", *teardown]
        else:
            work = [*setup, f"parts = [{call.replace('lo, hi', '0, size')}]", *teardown]
        work += ["acc = 0", "for h, seen in parts:", "    acc ^= h", "del parts"]
    body += loop(work) + ['return {"passes": passes, "acc": int(acc) & 0xFFFF}']
    helpers = _HP_HELPERS.format(algo=_ALGOS[k["algo"]])
    if mode == "processes" and k["read"] != "stream":
        helpers += '''


def span_job(path, span, chunk, index, how):
    lo, hi = span
    if how == "whole":
        with open(path, "rb") as f:
            f.seek(lo)
            data = f.read(hi - lo)
        return hash_view(memoryview(data), 0, hi - lo, chunk, index)
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        view = memoryview(mm)
        try:
            return hash_view(view, lo, hi, chunk, index)
        finally:
            view.release()
            mm.close()'''
    imports = ["import hashlib" if k["algo"] != "crc32" else "import zlib", "import os", "import time"]
    if k["read"] == "mmap":
        imports.insert(1, "import mmap")
    if mode in ("threads", "pool_map"):
        imports.append("from concurrent.futures import ThreadPoolExecutor")
    elif mode == "processes":
        imports.append("from concurrent.futures import ProcessPoolExecutor")
    return {"imports": "\n".join(sorted(imports, key=lambda s: s.startswith("from"))), "helpers": helpers,
            "body": "\n".join(body), "inputs": [array("blob", [k["rows"], k["width"]], "uint8")], "knobs": k}


# ── perseries_fit ───────────────────────────────────────────────────────

_PF_HELPERS = '''def design(y, x, p):
    """[1, y lags 1..p, exogenous] rows for t >= p."""
    n = len(y)
    cols = [np.ones(n - p)] + [y[p - i : n - i] for i in range(1, p + 1)] + [x[p:, j] for j in range(x.shape[1])]
    return np.column_stack(cols), y[p:]


def fit_one(sid, y, x, p, kind, full):
    if len(y) <= p + x.shape[1] + 2:
        return sid, None
    X, t = design(y, x, p)
    if kind == "lstsq":
        beta = np.linalg.lstsq(X, t, rcond=None)[0]
        fitted = X @ beta
    elif kind == "ridge":
        model = Ridge(alpha=1.0).fit(X, t)
        beta = np.concatenate([[model.intercept_], model.coef_])
        fitted = model.predict(X)
    else:
        def css(theta):
            ar, ma = theta[:p], theta[p]
            e = lfilter(np.r_[1.0, -ar], [1.0, np.clip(ma, -0.95, 0.95)], y - y.mean())
            return float(e @ e)
        res = minimize(css, np.zeros(p + 1), method="L-BFGS-B")
        beta = res.x
        fitted = y - lfilter(np.r_[1.0, -beta[:p]], [1.0, np.clip(beta[p], -0.95, 0.95)], y - y.mean()) - y.mean()
    if full:
        return sid, {"params": beta, "fitted": fitted, "resid": (t if kind != "arma" else y) - fitted, "design": X}
    return sid, beta'''


def _perseries_estimate(k: dict) -> float:
    """Measured: the parent holds ~150 + 30 x exog bytes a row (frame, per-group frames and
    arrays) plus ~20 KB a series; each loky worker ~0.3 GiB plus its share of in-flight batches."""
    rows = k["rows"]
    parent = rows * (150 + 30 * k["n_exog"]) * (1.0 if k["prepare"] == "list" else 0.7) + k["n_series"] * 2e4
    full = rows * 8 * (4 + k["p"] + k["n_exog"]) if k["full"] else k["n_series"] * 400
    loky = k["backend"] == "loky" and k["jobs"] > 1
    workers = k["jobs"] * 0.3 * 2**30 + 0.15 * parent if loky else 0.0
    return gib(parent + full + workers) + 0.15


def _perseries_seconds(k: dict) -> float:
    """One 2x pass on the cluster (laptop seconds, measured): reading and grouping the panel per
    row, plus one fit per series (ARMA's L-BFGS dominates), spread over loky workers; threads
    stay near one core (the fits hold the GIL between small BLAS calls)."""
    rows = 2 * k["rows"]
    per = {"lstsq": 0.15e-3, "ridge": 0.6e-3, "arma": 7e-3 + 2e-6 * 2 * k["mean_len"]}[k["kind"]]
    loky = k["backend"] == "loky" and k["jobs"] > 1
    par = max(1.0, 0.6 * k["jobs"]) if loky else 1.0
    return _CLUSTER * (rows * 0.17e-6 * (1 + k["n_exog"] / 12) + k["n_series"] * per / par + (1.0 if loky else 0.0) + 0.1)


def _perseries_draw(rng: Random) -> dict:
    kind = rng.choice(["lstsq", "ridge", "arma"])
    jobs = rng.choice(POOLS)
    backend = rng.choice(["loky", "loky", "threading"]) if jobs > 1 else "loky"
    n_series = int({"lstsq": log_uniform(rng, 2e3, 1.5e4), "ridge": log_uniform(rng, 1e3, 6e3),
                    "arma": log_uniform(rng, 2e2, 1.2e3)}[kind])
    mean_len = rng.choice([60, 200, 600, 1500])
    return {"kind": kind, "jobs": jobs, "backend": backend, "n_series": n_series, "mean_len": mean_len,
            "rows": int(n_series * mean_len), "p": rng.choice([2, 4, 8]), "n_exog": rng.choice([2, 6, 12]),
            "batch_size": rng.choice(["auto", "auto", 1, 64]), "prepare": rng.choice(["list", "generator"]),
            "full": rng.random() < 0.5}


def _perseries_fit(rng: Random) -> dict:
    k = resample(rng, _perseries_draw,
                 lambda x: _perseries_estimate(x) if _perseries_seconds(x) <= _PASS_S else 99.0, CAP_GIB)
    xcols = [f"x{i}" for i in range(k["n_exog"])]
    bs = k["batch_size"] if isinstance(k["batch_size"], int) else '"auto"'
    gen = (f'(sid, g["y"].to_numpy(), g[XCOLS].to_numpy(dtype=np.float64)) '
           f'for sid, g in df.groupby("series", sort=False)')
    body = [budget(rng), f"XCOLS = {xcols!r}"]
    work = ["df = pd.read_parquet(panel_path)"]
    if k["prepare"] == "list":
        work += [f"groups = [{gen}]", "src = groups"]
    else:
        work += [f"src = ({gen})"]
    work += [f'runner = Parallel(n_jobs={k["jobs"]}, backend="{k["backend"]}", batch_size={bs})',
             f'out = runner(delayed(fit_one)(sid, y, x, {k["p"]}, "{k["kind"]}", {k["full"]}) for sid, y, x in src)',
             "n_fit = sum(r is not None for _, r in out)", "del out, df, src"]
    if k["prepare"] == "list":
        work.append("del groups")
    body += loop(work) + ['return {"passes": passes, "fitted": int(n_fit)}']
    imports = ["import os", "import time", "import numpy as np", "import pandas as pd",
               "from joblib import Parallel, delayed"]
    if k["kind"] == "ridge":
        imports.append("from sklearn.linear_model import Ridge")
    if k["kind"] == "arma":
        imports += ["from scipy.optimize import minimize", "from scipy.signal import lfilter"]
    cols = [col("series", "i32", distinct=k["n_series"]), col("y", "f64")] + [col(x, "f32") for x in xcols]
    return {"imports": "\n".join(imports), "helpers": _PF_HELPERS, "body": "\n".join(body),
            "inputs": [table("panel", "parquet", k["rows"], cols, codec=rng.choice(["snappy", "zstd"]))], "knobs": k}


# ── montecarlo_risk ─────────────────────────────────────────────────────

_MC_HELPERS = '''def simulate(rng, n_paths, chol, steps, dtype):
    """Correlated log-return paths: (n_paths, steps, assets) cumulative, as prices."""
    z = rng.standard_normal((n_paths * steps, chol.shape[0]), dtype=dtype)
    incr = (z @ chol.T).reshape(n_paths, steps, -1)
    del z
    incr *= dtype(0.01)
    incr += dtype(0.0002)
    np.cumsum(incr, axis=1, out=incr)
    np.exp(incr, out=incr)
    return incr


def pnl_chunk(seed, n_paths, chol, steps, dtype, weights):
    paths = simulate(np.random.default_rng(seed), n_paths, chol, steps, dtype)
    terminal = paths[:, -1, :] - 1
    floor = paths.min(axis=1)
    del paths
    return terminal @ weights.T - (floor < 0.9).astype(dtype) @ np.abs(weights.T) * dtype(0.1)'''


def _montecarlo_estimate(k: dict) -> float:
    b = 4 if k["dtype"] == "float32" else 8
    R, N, T, P = k["rows"], k["assets"], k["steps"], k["paths"]
    chunk = P if k["mode"] == "materialize" else k["chunk"]
    live = chunk if k["mode"] == "materialize" else min(k["threads"], math.ceil(P / chunk)) * chunk
    cube = live * T * N * b * 2.2
    # the P&L matrix and np.quantile's copies, plus each live chunk's product temporaries
    pnl = (P * R * b * 2.7 if k["mode"] != "stream" else R * 8 * 8) + live * R * b * 3
    return gib(cube + pnl + R * N * 12) + 0.12


def _montecarlo_draw(rng: Random) -> dict:
    mode = rng.choice(["materialize", "chunked", "chunked", "stream"])
    threads = 1 if mode == "materialize" else rng.choice(POOLS)
    return {"mode": mode, "threads": threads, "dtype": rng.choice(["float32", "float64"]),
            "assets": rng.choice([8, 16, 32, 64]), "steps": rng.choice([64, 128, 252]),
            "paths": rng.choice([4096, 8192, 16384, 32768]), "chunk": rng.choice([512, 2048]),
            "rows": int(log_uniform(rng, 2e3, 6e4))}


def _montecarlo_seconds(k: dict) -> float:
    """One 2x pass on the cluster (laptop seconds, measured): ~18 ns a simulated cell (normals,
    correlation, cumsum/exp) spread over the threads, and per P&L entry (paths x rows) the GEMMs
    plus a single-threaded ``np.quantile`` (~20 ns) or the threaded level counts (~6.5 ns)."""
    cells = k["paths"] * k["steps"] * k["assets"]
    pnl = k["paths"] * 2 * k["rows"]
    lanes = min(k["threads"], math.ceil(k["paths"] / k["chunk"])) if k["mode"] != "materialize" else 1
    eff = 1 + 0.8 * (lanes - 1)
    if k["mode"] == "materialize":
        t = (cells + pnl) * 18e-9
    elif k["mode"] == "chunked":
        t = cells * 18e-9 / eff + pnl * 20e-9
    else:
        t = (cells * 18e-9 + pnl * 6.5e-9) / eff
    return _CLUSTER * (t + 0.1)


def _montecarlo_work_ok(k: dict) -> bool:
    """One 2x pass within ``_PASS_S`` on the cluster."""
    return _montecarlo_seconds(k) <= _PASS_S


def _montecarlo_risk(rng: Random) -> dict:
    def draw(r: Random) -> dict:
        kk = _montecarlo_draw(r)
        while not _montecarlo_work_ok(kk):
            kk = _montecarlo_draw(r)
        return kk

    k = resample(rng, draw, _montecarlo_estimate, 3.6)
    dt = f"np.{k['dtype']}"
    n = k["assets"]
    body = [budget(rng), f"rng0 = np.random.default_rng(23)",
            f"a = rng0.standard_normal(({n}, {n}))", f"cov = a @ a.T / {n} + np.eye({n})",
            "chol = np.linalg.cholesky(cov).astype(DT)", f"PATHS, STEPS = {k['paths']}, {k['steps']}"]
    body.insert(1, f"DT = {dt}")
    weight_cols = [f"w{i}" for i in range(n)]
    work = [f'book = pd.read_parquet(book_path).to_numpy(dtype={dt})']
    if k["mode"] == "materialize":
        work += ["pnl = pnl_chunk(7, PATHS, chol, STEPS, DT, book)",
                 "var = np.quantile(pnl, 0.01, axis=0)", "worst = float(var.min())", "del pnl, var"]
    else:
        c = k["chunk"]
        work += [f"starts = list(range(0, PATHS, {c}))"]
        if k["mode"] == "chunked":
            work += ["pnl = np.empty((PATHS, len(book)), dtype=DT)",
                     "def run_chunk(lo):",
                     f"    pnl[lo : lo + {c}] = pnl_chunk(lo, min({c}, PATHS - lo), chol, STEPS, DT, book)"]
            tail = ["var = np.quantile(pnl, 0.01, axis=0)", "worst = float(var.min())", "del pnl, var"]
        else:
            work += ["levels = np.array([-0.5, -0.2, -0.1, -0.05], dtype=DT)",
                     "exceed = np.zeros((len(book), len(levels)), dtype=np.int64)", "lock = threading.Lock()",
                     "def run_chunk(lo):",
                     f"    part = pnl_chunk(lo, min({c}, PATHS - lo), chol, STEPS, DT, book)",
                     "    hits = (part[:, :, None] < levels).sum(axis=0)", "    with lock:",
                     "        exceed[:] += hits"]
            tail = ["worst = float(exceed[:, 0].max())", "del exceed"]
        if k["threads"] > 1:
            work += [f"with ThreadPoolExecutor(max_workers={k['threads']}) as pool:",
                     "    list(pool.map(run_chunk, starts))"]
        else:
            work += ["for lo in starts:", "    run_chunk(lo)"]
        work += tail
    work.append("del book")
    body += loop(work) + ['return {"passes": passes, "worst": worst}']
    imports = ["import os", "import time", "import numpy as np", "import pandas as pd"]
    if k["mode"] == "stream":
        imports.insert(1, "import threading")
    if k["threads"] > 1:
        imports.append("from concurrent.futures import ThreadPoolExecutor")
    cols = [col(w, "f32") for w in weight_cols]
    return {"imports": "\n".join(imports), "helpers": _MC_HELPERS, "body": "\n".join(body),
            "inputs": [table("book", "parquet", k["rows"], cols, codec=rng.choice(["snappy", "zstd"]))], "knobs": k}


# ── kdtree_pairs ────────────────────────────────────────────────────────


def _within(d: int, r: float, sigma: float) -> float:
    """P(|X - Y| < r) for X, Y ~ N(c, sigma^2 I_d) (the difference has variance 2 sigma^2)."""
    x = r / (math.sqrt(2) * sigma)
    if d == 2:
        return 1 - math.exp(-x * x / 2)
    return math.erf(x / math.sqrt(2)) - math.sqrt(2 / math.pi) * x * math.exp(-x * x / 2)


def _kd_pairs(k: dict, factor: float = 1.0) -> float:
    s2 = sum(p * p for p in _zipf_shares(k["zipf_a"], k["clusters"]))
    n = k["rows"] * factor
    return n * n / 2 * s2 * _within(k["dim"], k["radius"], k["sigma"])


def _kdtree_estimate(k: dict, factor: float = 1.0) -> float:
    pairs = _kd_pairs(k, factor)
    n = k["rows"] * factor
    # bytes per (undirected) pair, measured: a set of tuples ~300, ndarray ~40 (+ the growth copy),
    # neighbour lists both directions, a COO matrix both directions (~70 per entry)
    per = {"pairs_set": 300, "pairs_ndarray": 48, "ball_lists": 2 * 40, "ball_counts": 0, "sparse": 2 * 70}[k["mode"]]
    return gib(pairs * per + n * (k["dim"] * 8 * 5 + 120)) + 0.15


def _kdtree_draw(rng: Random) -> dict:
    mode = rng.choice(["pairs_set", "pairs_ndarray", "ball_lists", "ball_counts", "sparse"])
    k = {"mode": mode, "workers": rng.choice(POOLS) if mode.startswith("ball") else 1, "dim": rng.choice([2, 3]),
         "clusters": rng.choice([50, 400, 3000]), "zipf_a": rng.choice([None, 1.3, 1.8, 2.5]),
         "sigma": rng.choice([1.0, 3.0]), "rows": int(log_uniform(rng, 1e5, 2e6)), "leafsize": rng.choice([8, 16, 64]),
         "fmt": rng.choice(["parquet", "csv"])}
    target = log_uniform(rng, 3e5, 4e7 if mode in ("pairs_ndarray", "ball_counts") else 1.5e7)
    # radius set so the expected pairs at 1x hit `target` (bisection on the cluster model)
    lo, hi = 1e-4, 6 * k["sigma"]
    for _ in range(60):
        k["radius"] = (lo + hi) / 2
        lo, hi = (k["radius"], hi) if _kd_pairs(k) < target else (lo, k["radius"])
    k["radius"] = round(k["radius"], 4)
    return k


#: Laptop microseconds per (undirected) pair found: a set of tuples, an array, a COO matrix, counts,
#: neighbour lists (Python ints, both directions).
_KD_PAIR_US = {"pairs_set": 0.32, "pairs_ndarray": 0.03, "sparse": 0.04, "ball_counts": 0.05, "ball_lists": 0.25}


def _kdtree_seconds(k: dict) -> float:
    """One 2x pass on the cluster (laptop seconds, measured): per point the read (CSV is slow), the
    tree build and, for ball queries, a query; per pair the output (ball queries over threads)."""
    n = 2 * k["rows"]
    ball = k["mode"].startswith("ball")
    w = k["workers"] if ball else 1
    point = (1.5 if k["fmt"] == "csv" else 0.3) + 0.4 + (0.5 / w if ball else 0.0)
    pair = _KD_PAIR_US[k["mode"]] / (w ** 0.7 if ball else 1.0)
    return _CLUSTER * ((n * point + _kd_pairs(k, 2.0) * pair) * 1e-6 + 0.1)


def _kdtree_ok(k: dict) -> float:
    """Rough peak at 1x for `resample`, with the 2x run's quadratic growth folded in; a draw whose
    2x pass would exceed ``_PASS_S`` on the cluster is out."""
    if _kd_pairs(k, 2.0) >= 1.2e8 or _kdtree_seconds(k) > _PASS_S:
        return 99.0
    return _kdtree_estimate(k, 2.0) / 2.0


#: kdtree_pairs' quadratic 2x is the riskiest peak in the module: a tighter cap.
KD_CAP_GIB = 3.5


def _kdtree_pairs(rng: Random) -> dict:
    k = resample(rng, _kdtree_draw, _kdtree_ok, KD_CAP_GIB)
    d = k["dim"]
    xyz = ["x", "y", "z"][:d]
    reader = f"pd.read_parquet(points_path)" if k["fmt"] == "parquet" else "pd.read_csv(points_path)"
    body = [budget(rng), f"centers = np.random.default_rng(5).uniform(0, 1000, ({k['clusters']}, {d}))",
            f"RADIUS = {k['radius']}"]
    work = [f"df = {reader}",
            f'pts = centers[df["cluster"].to_numpy()] + {k["sigma"]} * df[{xyz!r}].to_numpy()', "del df",
            f"tree = cKDTree(pts, leafsize={k['leafsize']})"]
    mode = k["mode"]
    if mode == "pairs_set":
        work += ["pairs = tree.query_pairs(RADIUS)", "n_pairs = len(pairs)", "del pairs"]
    elif mode == "pairs_ndarray":
        work += ['pairs = tree.query_pairs(RADIUS, output_type="ndarray")', "n_pairs = len(pairs)", "del pairs"]
    elif mode.startswith("ball"):
        lengths = ", return_length=True" if mode == "ball_counts" else ""
        work += [f"blocks = [pts[i : i + {1 << 15}] for i in range(0, len(pts), {1 << 15})]",
                 f"with ThreadPoolExecutor(max_workers={k['workers']}) as pool:",
                 f"    found = list(pool.map(lambda b: tree.query_ball_point(b, RADIUS{lengths}), blocks))"]
        if mode == "ball_counts":
            work += ["n_pairs = int(sum(int(c.sum()) for c in found)) - len(pts)"]
        else:  # every neighbour list kept until the pass ends
            work += ["hood = [h for block in found for h in block]", "n_pairs = sum(len(h) for h in hood) - len(pts)",
                     "del hood"]
        work.append("del found, blocks")
    else:
        work += ['dist = tree.sparse_distance_matrix(tree, RADIUS, output_type="coo_matrix")',
                 "n_pairs = dist.nnz", "del dist"]
    work.append("del tree, pts")
    body += loop(work) + ['return {"passes": passes, "pairs": int(n_pairs)}']
    cl = col("cluster", "i32", distinct=k["clusters"], **({"dist": "zipf", "a": k["zipf_a"]} if k["zipf_a"] else {}))
    cols = [cl] + [col(c, "f64") for c in xyz]
    extra = {} if k["fmt"] == "csv" else {"codec": "snappy"}
    imports = "import os\nimport time\nfrom concurrent.futures import ThreadPoolExecutor\nimport numpy as np\nimport pandas as pd"
    if not mode.startswith("ball"):
        imports = imports.replace("from concurrent.futures import ThreadPoolExecutor\n", "")
    return {"imports": imports + "\nfrom scipy.spatial import cKDTree",
            "body": "\n".join(body), "inputs": [table("points", k["fmt"], k["rows"], cols, **extra)], "knobs": k}


FAMILIES: tuple[Family, ...] = (
    Family("partitioned_write", "writer_buffers", _partitioned_write, ("pyarrow", "pandas", "polars"),
           size_range=(0.5, 2.0), category="data", process_tree=False, novelty="familiar",
           estimate=_partitioned_write_estimate),
    Family("seq_align", "dp_matrix", _seq_align, ("numpy", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="data", process_tree=False, novelty="familiar", estimate=_seq_align_estimate, cores=lambda k: 1),
    Family("kmer_count", "distinct_cardinality", _kmer_count, ("numpy", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="data", process_tree=False, novelty="familiar", estimate=_kmer_count_estimate, cores=lambda k: 1),
    Family("hash_pipeline", "gil_release", _hash_pipeline, (), size_range=(0.5, 2.0), category="data",
           process_tree=False, novelty="familiar", estimate=_hash_pipeline_estimate),
    Family("perseries_fit", "many_models", _perseries_fit, ("numpy", "pandas", "pyarrow", "joblib", "sklearn", "scipy"),
           size_range=(0.5, 2.0), category="data", process_tree=True, novelty="new_library",
           estimate=_perseries_estimate),
    Family("montecarlo_risk", "path_materialization", _montecarlo_risk, ("numpy", "pandas", "pyarrow"),
           size_range=(0.5, 2.0), category="data", process_tree=False, novelty="familiar",
           estimate=_montecarlo_estimate),
    Family("kdtree_pairs", "radius_pairs", _kdtree_pairs, ("numpy", "pandas", "pyarrow", "scipy"),
           size_range=(0.5, 2.0), category="data", process_tree=False, novelty="new_library",
           estimate=_kdtree_estimate),
)
