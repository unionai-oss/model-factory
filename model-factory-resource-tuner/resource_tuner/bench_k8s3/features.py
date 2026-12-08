"""Tree features, selectable by name: ``v1`` is k8s-2's (``bench_all.features``, unchanged), ``v3``
the addendum's (r4 §5, committed before measurement).

v3 = v1 + what the new inputs and families show a scheduler:

- inputs: bytes per new format (``csv.gz``, ``jsonl.gz``, ``xml``, ``xlsx``), the uncompressed
  size where the format's metadata gives it (Parquet footer, gzip, the xlsx zip directory) and
  its ratio to bytes on disk, the Parquet codec, nullable columns (a Parquet footer's null counts),
  nested JSONL fields and their sub-keys, the rows a format exposes (Parquet, and an xlsx sheet's
  dimension), the column kinds of every format whose schema is visible;
- code: an extended token list (``CODE_TOKENS_V3``: asyncio, subprocess, the new libraries'
  calls, retention patterns) and one flag per imported module of ``IMPORT_MODULES``.

Never read: Zipf skew (``dist`` / ``a``: a property of the data, not of any metadata), knobs,
family, fold, category, novelty, the label kind, anything measured on the run itself. The
uncompressed size comes from ``uncompressed_bytes_json`` (the prep child's reading of the file's
own metadata); a row without it (k8s-2's) gets ``has_uncompressed = 0`` and its on-disk size, so
v3 refit on k8s-2 rows is well defined.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable

from ..bench_all import features as v1

#: Tokens beyond v1's (``bench_cpu.features.CODE_TOKENS`` and the rest, which v1 keeps).
CODE_TOKENS_V3 = (
    "asyncio.gather", "asyncio.Semaphore", "create_task", "asyncio.run", "subprocess.run", "subprocess.Popen",
    "start_new_session", "multiprocessing", "get_context(\"fork\")", "get_context(\"spawn\")", "shared_memory",
    "mmap", "faiss", "IndexFlat", "IndexIVF", "xgboost", "QuantileDMatrix", "DMatrix", "max_bin", "lightgbm",
    "openpyxl", "read_only=True", "write_only=True", "lxml", "iterparse", "etree.parse", "gzip.open",
    "hashlib", "mallopt", "malloc_trim", "joblib", "Parallel(", "gc.collect", "gc.disable", "lru_cache",
    "json.dumps", "deepcopy", "torch.no_grad", "inference_mode", "autocast", "GradScaler", "sdpa_kernel",
    "checkpoint(", "pickle", "np.memmap", "pa.ipc", "partition_cols", "to_parquet", "iter_batches",
    "explode", "get_dummies", "pivot", "itertools.combinations", "heapq", "deque(", "bisect", "rng.choice",
    "np.random.default_rng", "scipy.spatial", "KDTree", "cKDTree", "query_pairs", "np.unique", "Counter(",
)
#: Imported modules flagged (``import x`` / ``from x import ...``, top-level name).
IMPORT_MODULES = (
    "asyncio", "concurrent", "multiprocessing", "subprocess", "threading", "json", "gzip", "zlib", "hashlib",
    "pickle", "mmap", "ctypes", "gc", "itertools", "heapq", "collections", "functools", "numpy", "pandas", "pyarrow",
    "polars", "duckdb", "sklearn", "scipy", "torch", "xgboost", "lightgbm", "faiss", "openpyxl", "lxml", "joblib",
    "xml",
)
NEW_FORMATS = ("csv.gz", "jsonl.gz", "xml", "xlsx")
CODECS = ("snappy", "zstd", "gzip", "none")
_IMPORT = re.compile(r"^\s*(?:from\s+([\w]+)[\w.]*\s+import|import\s+([\w]+))", re.MULTILINE)
_KINDS = ("f64", "f32", "i64", "i32", "cat", "str", "text")


def _log2(x: float) -> float:
    return math.log2(x) if x and x > 0 else 0.0


def input_features_v3(inputs: list[dict], sizes: dict[str, int], uncompressed: dict[str, int] | None) -> dict[str, float]:
    f: dict[str, float] = {}
    total = sum(sizes.values()) or 1
    for fmt in NEW_FORMATS:
        b = sum(sizes.get(s["name"], 0) for s in inputs if s["fmt"] == fmt)
        f[f"v3_log_bytes_{fmt}"] = _log2(b)
    f["v3_has_uncompressed"] = float(bool(uncompressed))
    unc = sum((uncompressed or {}).get(s["name"], sizes.get(s["name"], 0)) for s in inputs) or total
    f["v3_log_uncompressed"] = _log2(unc)
    f["v3_log_uncompressed_ratio"] = math.log2(unc / total) if unc and total else 0.0
    for c in CODECS:  # the Parquet footer's codec (k8s-2 Parquet is pyarrow's default, snappy)
        f[f"v3_codec_{c}"] = float(sum(s["fmt"] == "parquet" and (s.get("codec") or "snappy") == c for s in inputs))
    f["v3_row_groups_set"] = float(sum(s["fmt"] == "parquet" and bool(s.get("row_group_rows")) for s in inputs))
    # nulls are in a Parquet footer only
    f["v3_ncol_nullable"] = float(sum(bool(c.get("null_frac")) for s in inputs if s["fmt"] == "parquet"
                                      for c in s["columns"]))
    nested = [s["nest"] for s in inputs if s["fmt"] in ("jsonl", "jsonl.gz") and s.get("nest")]
    f["v3_n_nested"] = float(len(nested))
    f["v3_nested_keys"] = float(sum(len(n["columns"]) for n in nested))
    rows = sum(float(s["rows"]) for s in inputs if s["fmt"] in ("parquet", "xlsx"))
    f["v3_log_rows_visible"] = _log2(rows)
    kinds = dict.fromkeys(_KINDS, 0.0)
    for s in inputs:  # kinds where the schema is visible: Parquet (v1 counts these too) only
        if s["fmt"] == "parquet":
            for c in s["columns"]:
                kinds[c["kind"]] += 1
    names = sum(len(s["columns"]) for s in inputs if s["fmt"] != "npy" and s["fmt"] != "parquet")
    f["v3_ncols_named"] = float(names)
    f["v3_frac_text_cols"] = (kinds["text"] + kinds["str"]) / max(1.0, sum(kinds.values()))
    return f


def code_features_v3(code: str) -> dict[str, float]:
    f = {f"v3_tok_{t}": float(t in code) for t in CODE_TOKENS_V3}
    mods = {a or b for a, b in _IMPORT.findall(code)}
    f.update({f"v3_imp_{m}": float(m in mods) for m in IMPORT_MODULES})
    f["v3_n_imports"] = float(len(mods))
    f["v3_n_defs"] = float(code.count("\ndef ") + code.count("\nasync def ") + code.count("\nclass "))
    return f


def row_features_v3(row: dict) -> dict[str, float]:
    inputs = json.loads(row["inputs_json"])
    sizes = json.loads(row["input_bytes_json"])
    unc = json.loads(row["uncompressed_bytes_json"]) if row.get("uncompressed_bytes_json") else None
    return {**v1.row_features(row), **input_features_v3(inputs, sizes, unc), **code_features_v3(row["task_code"])}


FEATURE_SETS: dict[str, Callable[[dict], dict[str, float]]] = {"v1": v1.row_features, "v3": row_features_v3}


def row_features(row: dict, version: str = "v3") -> dict[str, float]:
    return FEATURE_SETS[version](row)


_NAMES: dict[str, list[str]] = {}


def feature_names(version: str = "v3") -> list[str]:
    if version not in _NAMES:
        demo = [{"name": "x", "fmt": "npy", "shape": [2, 2], "dtype": "float64"}]
        _NAMES[version] = sorted(row_features({"inputs_json": json.dumps(demo), "input_bytes_json": json.dumps({"x": 10}),
                                               "task_code": "", "history_json": "[]"}, version))
    return _NAMES[version]


__all__ = ["CODE_TOKENS_V3", "FEATURE_SETS", "IMPORT_MODULES", "feature_names", "row_features", "row_features_v3"]
