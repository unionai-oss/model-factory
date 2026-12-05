"""Inputs for the addendum: writers for the new specs, the prep child, and what a scheduler sees.

``bench.measure.write_input`` and ``bench.workloads.describe_input`` are in every k8s-2 corpus
cache key, and neither knows a new format (the writer raises; the description falls through to
"jsonl, first record keys" for anything unknown). This module owns both for the addendum and
delegates to the k8s-2 writer for every spec it already knew, so a k8s-2 task re-measured here
(the campaign offset) gets byte-identical inputs.

Spec dicts stay k8s-2's (``bench.workloads``' ``table`` / ``array``), and ``scale_input`` still
scales only ``rows`` / ``shape[0]``. What is new is a closed set of extra keys and formats:

- formats: ``parquet``, ``csv``, ``jsonl``, ``npy`` (k8s-2) and ``csv.gz``, ``jsonl.gz``,
  ``xml``, ``xlsx``. The file is ``<name>.<fmt>`` (what ``bench_all.k8s`` stages);
- table keys: ``codec`` (snappy | zstd | gzip | none), ``dictionary`` (bool), ``row_group_rows``
  (parquet); ``nest`` = ``{"field", "len", "columns"}`` (jsonl: a list of ``len`` sub-records on
  average per record); ``root`` / ``element`` / ``layout`` (elements | attributes) for xml;
  ``sheet`` for xlsx;
- column keys, on the existing kinds only (no new ``kind``: ``bench.features.input_features``
  counts kinds with a fixed dict and raises on a new one): ``dist="zipf"`` + ``a`` (> 1) on
  i64 / i32 / cat, so a few keys hold most rows; ``null_frac`` on any kind.

Zipf skew is a property of the data, not of the metadata: no description and no feature reads
``dist`` or ``a``. Null counts *are* in a Parquet footer, so the Parquet description shows them.

``describe_input`` is the scheduler's view: a Parquet footer (rows, schema, codec, row groups,
per-column uncompressed bytes and null counts), a CSV's header line, a JSONL's first record keys
(nested fields with their sub-keys), an xml root and first element, an xlsx sheet's dimension
(which exposes its row count, like a footer; pinned by a test). ``uncompressed_bytes`` is what a
scheduler could compute without reading the data: the Parquet footer's sizes, a zip directory's
sizes for xlsx; gzip is counted by the prep child (an ISIZE trailer is only mod 2^32).
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np

from ..bench import measure as k8s2_measure
from ..bench.workloads import _KIND_NAMES, _fmt_bytes

LEGACY_FORMATS = ("parquet", "csv", "jsonl", "npy")
FORMATS = (*LEGACY_FORMATS, "csv.gz", "jsonl.gz", "xml", "xlsx")
KINDS = tuple(_KIND_NAMES)
CODECS = ("snappy", "zstd", "gzip", "none")
_TABLE_KEYS = ("codec", "dictionary", "row_group_rows", "nest", "root", "element", "layout", "sheet")
_COLUMN_KEYS = ("dist", "a", "null_frac")


def is_legacy(spec: dict) -> bool:
    """A spec k8s-2's writer already wrote (it then writes it here too, byte for byte)."""
    if spec["fmt"] not in LEGACY_FORMATS or any(k in spec for k in _TABLE_KEYS):
        return False
    return not any(k in c for c in spec.get("columns", []) for k in _COLUMN_KEYS)


def validate(spec: dict) -> None:
    """The closed set: a format, kinds and keys the writers, descriptions and features know."""
    fmt = spec["fmt"]
    if fmt not in FORMATS:
        raise ValueError(f"unknown input format {fmt!r}")
    if fmt == "npy":
        return
    if spec.get("codec", "snappy") not in CODECS:
        raise ValueError(f"unknown parquet codec {spec['codec']!r}")
    cols = list(spec["columns"]) + list((spec.get("nest") or {}).get("columns", []))
    for c in cols:
        if c["kind"] not in KINDS:
            raise ValueError(f"unknown column kind {c['kind']!r}: express skew / nulls as extra keys")
        if c.get("dist") not in (None, "zipf"):
            raise ValueError(f"unknown dist {c['dist']!r}")
        if c.get("dist") == "zipf" and (c["kind"] not in ("i64", "i32", "cat") or float(c.get("a", 0)) <= 1):
            raise ValueError("zipf needs an i64/i32/cat column and a > 1")


# ── data ────────────────────────────────────────────────────────────────


def _with_nulls(arr, mask: np.ndarray):
    import pyarrow as pa
    import pyarrow.compute as pc

    m = pa.array(mask)
    if pa.types.is_dictionary(arr.type):
        return pa.DictionaryArray.from_arrays(pc.if_else(m, pa.scalar(None, arr.indices.type), arr.indices),
                                              arr.dictionary)
    return pc.if_else(m, pa.scalar(None, arr.type), arr)


def _column(rng: np.random.Generator, c: dict, n: int):
    import pyarrow as pa

    if c.get("dist") == "zipf":
        hi = int(c.get("distinct") or (16 if c["kind"] == "cat" else 1_000_000))
        ids = np.minimum(rng.zipf(float(c["a"]), n), hi) - 1
        if c["kind"] == "cat":
            labels = pa.array([f"{c['name']}_{i:04d}" for i in range(hi)])
            arr = pa.DictionaryArray.from_arrays(pa.array(ids.astype(np.int32)), labels)
        else:
            arr = pa.array(ids.astype(np.int64 if c["kind"] == "i64" else np.int32))
    else:
        arr = k8s2_measure._column(rng, c, n)
    nf = float(c.get("null_frac") or 0.0)
    return _with_nulls(arr, rng.random(n) < nf) if nf > 0 else arr


def _step(spec: dict) -> int:
    cols = spec["columns"]
    text = any(c["kind"] == "text" for c in cols)
    step = max(1_000, k8s2_measure._CHUNK_CELLS // max(1, len(cols)) // (20 if text else 1))
    return int(spec.get("row_group_rows") or step)


def _chunks(spec: dict, seed: int):
    """(table chunk, nested sub-records or None), O(chunk) memory."""
    import pyarrow as pa

    rng = np.random.default_rng(seed)
    nest = spec.get("nest")
    sub_rng = np.random.default_rng(seed + 7919)
    step, done = _step(spec), 0
    while done < spec["rows"]:
        n = min(step, spec["rows"] - done)
        t = pa.table({c["name"]: _column(rng, c, n) for c in spec["columns"]})
        subs = None
        if nest:
            lens = sub_rng.integers(1, 2 * int(nest["len"]), n)
            st = pa.table({c["name"]: _column(sub_rng, c, int(lens.sum())) for c in nest["columns"]}).to_pylist()
            ends = np.cumsum(lens)
            subs = [st[e - k : e] for e, k in zip(ends.tolist(), lens.tolist())]
        yield t, subs
        done += n


def _plain(t):
    """Dictionary columns as strings (text formats)."""
    import pyarrow as pa

    return pa.table({n: (c.cast(pa.string()) if pa.types.is_dictionary(c.type) else c)
                     for n, c in zip(t.column_names, t.columns)})


def _records(spec: dict, seed: int):
    for t, subs in _chunks(spec, seed):
        rows = _plain(t).to_pylist()
        if subs is not None:
            field = spec["nest"]["field"]
            for r, s in zip(rows, subs):
                r[field] = s
        yield rows


def write_input(spec: dict, directory: Path, seed: int) -> Path:
    """Write one input file; returns its path. Memory stays O(chunk) (xlsx: openpyxl write-only)."""
    if is_legacy(spec):
        return k8s2_measure.write_input(spec, directory, seed)
    validate(spec)
    fmt = spec["fmt"]
    path = directory / f"{spec['name']}.{fmt}"
    if fmt == "parquet":
        import pyarrow.parquet as pq

        codec = spec.get("codec", "snappy")
        writer = None
        for t, _ in _chunks(spec, seed):
            if writer is None:
                writer = pq.ParquetWriter(path, t.schema, compression=None if codec == "none" else codec,
                                          use_dictionary=bool(spec.get("dictionary", True)))
            writer.write_table(t, row_group_size=_step(spec))
        writer.close()
    elif fmt in ("csv", "csv.gz"):
        import pyarrow as pa
        import pyarrow.csv as pacsv

        sink = pa.CompressedOutputStream(str(path), "gzip") if fmt.endswith(".gz") else pa.OSFile(str(path), "wb")
        writer = None
        for t, _ in _chunks(spec, seed):
            t = _plain(t)
            if writer is None:
                writer = pacsv.CSVWriter(sink, t.schema)
            writer.write_table(t)
        writer.close()
        sink.close()
    elif fmt in ("jsonl", "jsonl.gz"):
        opener = (lambda: gzip.open(path, "wt", compresslevel=6)) if fmt.endswith(".gz") else (lambda: open(path, "w"))
        with opener() as f:
            for rows in _records(spec, seed):
                for r in rows:
                    f.write(json.dumps(r))
                    f.write("\n")
    elif fmt == "xml":
        from xml.sax.saxutils import escape, quoteattr

        root, elem = spec.get("root", "records"), spec.get("element", "record")
        attrs = spec.get("layout", "elements") == "attributes"
        with open(path, "w") as f:
            f.write(f'<?xml version="1.0" encoding="utf-8"?>\n<{root}>\n')
            for rows in _records(spec, seed):
                for r in rows:
                    if attrs:
                        f.write(f"<{elem} " + " ".join(f"{k}={quoteattr(str(v))}" for k, v in r.items() if v is not None)
                                + "/>\n")
                    else:
                        f.write(f"<{elem}>" + "".join(f"<{k}>{escape(str(v))}</{k}>" for k, v in r.items()
                                                      if v is not None) + f"</{elem}>\n")
            f.write(f"</{root}>\n")
    elif fmt == "xlsx":
        import openpyxl

        wb = openpyxl.Workbook(write_only=True)
        ws = wb.create_sheet(spec.get("sheet", "Sheet1"))
        ws.append([c["name"] for c in spec["columns"]])
        for rows in _records(spec, seed):
            for r in rows:
                ws.append(list(r.values()))
        wb.save(path)
    else:
        raise ValueError(f"{fmt} with addendum keys is not supported")
    return path


def _gunzip_size(path: Path) -> int:
    n, d = 0, zlib.decompressobj(16 + zlib.MAX_WBITS)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            n += len(d.decompress(chunk))
            while d.unused_data:  # concatenated members
                rest = d.unused_data
                d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                n += len(d.decompress(rest))
    return n


def input_meta(spec: dict, path: Path) -> dict:
    """What the file's own metadata says (computed once, by the prep child): bytes on disk,
    uncompressed bytes, and for Parquet the footer's codec, row groups and per-column sizes."""
    size = os.path.getsize(path)
    out: dict = {"bytes": size, "uncompressed": size}
    fmt = spec["fmt"]
    if fmt == "parquet":
        import pyarrow.parquet as pq

        md = pq.ParquetFile(path).metadata
        cols: dict[str, dict] = {}
        codec = "UNCOMPRESSED"
        for i in range(md.num_row_groups):
            rg = md.row_group(i)
            for j in range(rg.num_columns):
                cc = rg.column(j)
                codec = cc.compression
                d = cols.setdefault(cc.path_in_schema, {"uncompressed": 0, "nulls": 0})
                d["uncompressed"] += int(cc.total_uncompressed_size)
                st = cc.statistics
                if st is not None and st.has_null_count:
                    d["nulls"] += int(st.null_count)
        out.update(uncompressed=sum(d["uncompressed"] for d in cols.values()) or size, row_groups=md.num_row_groups,
                   codec=str(codec).lower(), columns=cols)
    elif fmt.endswith(".gz"):
        out["uncompressed"] = _gunzip_size(path)
    elif fmt == "xlsx":
        with zipfile.ZipFile(path) as z:
            out["uncompressed"] = sum(i.file_size for i in z.infolist())
    return out


def uncompressed_bytes(inputs: list[dict], sizes: dict[str, int], metas: dict[str, dict] | None) -> dict[str, int]:
    """Per input: uncompressed bytes where the metadata says, else bytes on disk."""
    metas = metas or {}
    return {s["name"]: int((metas.get(s["name"]) or {}).get("uncompressed") or sizes.get(s["name"], 0))
            for s in inputs}


# ── the prep child (``bench.measure.prepare_inputs``, with this module's writer) ──

_PREP = r"""
import json, sys
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[2])
from resource_tuner.bench_k8s3.inputs import input_meta, write_input
spec = json.loads(sys.argv[1])
paths, meta = [], {}
for i, s in enumerate(spec["inputs"]):
    p = write_input(s, Path(spec["dir"]), spec["seed"] + i)
    paths.append(str(p))
    meta[s["name"]] = input_meta(s, p)
print(json.dumps({"paths": paths, "meta": meta}))
"""


def prepare_inputs(inputs: list[dict], directory: Path, seed: int) -> tuple[list[str], dict[str, int], dict[str, dict]]:
    """Write inputs in a child process (its memory is not attributed to the workload); returns
    (paths, {name: bytes on disk}, {name: input_meta}). Seeds as k8s-2's: ``seed + i``."""
    spec = json.dumps({"inputs": inputs, "dir": str(directory), "seed": seed})
    out = subprocess.run([sys.executable, "-c", _PREP, spec, json.dumps(sys.path)], capture_output=True, text=True,
                         check=True, env=k8s2_measure._base_env(1))
    res = json.loads(out.stdout.strip().splitlines()[-1])
    return res["paths"], {s["name"]: os.path.getsize(p) for s, p in zip(inputs, res["paths"])}, res["meta"]


# ── what a scheduler sees ───────────────────────────────────────────────


def _xl_col(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def describe_input(spec: dict, size_bytes: int | None, meta: dict | None = None) -> str:
    """One input as a scheduler sees it: the format's own metadata only."""
    size = _fmt_bytes(size_bytes) if size_bytes else "unknown size"
    name, fmt = spec["name"], spec["fmt"]
    if fmt == "npy":
        return f"{name}: npy, {size}, shape={tuple(spec['shape'])}, dtype={spec['dtype']}"
    names = [c["name"] for c in spec["columns"]]
    if fmt == "parquet":
        meta = meta or {}
        cols = meta.get("columns") or {}

        def one(c: dict) -> str:
            m = cols.get(c["name"]) or {}
            extra = [_fmt_bytes(m["uncompressed"])] if m.get("uncompressed") else []
            if m.get("nulls"):
                extra.append(f"{m['nulls']:,} nulls")
            return f"{c['name']}: {_KIND_NAMES[c['kind']]}" + (f" ({', '.join(extra)})" if extra else "")

        head = f"{name}: parquet, {size}"
        if meta:
            head += (f" ({meta.get('codec', 'snappy')}, {meta.get('row_groups', 1)} row groups, "
                     f"{_fmt_bytes(meta.get('uncompressed') or size_bytes or 0)} uncompressed)")
        return f"{head}, {spec['rows']:,} rows, schema=[{', '.join(one(c) for c in spec['columns'])}]"
    if fmt in ("csv", "csv.gz"):
        return f"{name}: {'csv (gzip)' if fmt.endswith('.gz') else 'csv'}, {size}, header: {','.join(names)}"
    if fmt in ("jsonl", "jsonl.gz"):
        keys = list(names)
        nest = spec.get("nest")
        if nest:
            keys.append(f"{nest['field']}: [{{{', '.join(c['name'] for c in nest['columns'])}}}, ...]")
        kind = "jsonl (gzip)" if fmt.endswith(".gz") else "jsonl"
        return f"{name}: {kind}, {size}, first record keys: [{', '.join(keys)}]"
    if fmt == "xml":
        how = "attributes" if spec.get("layout") == "attributes" else "child elements"
        return (f"{name}: xml, {size}, root <{spec.get('root', 'records')}>, first element "
                f"<{spec.get('element', 'record')}> with {how} [{', '.join(names)}]")
    if fmt == "xlsx":
        dims = f"A1:{_xl_col(len(names) - 1)}{spec['rows'] + 1}"
        return f"{name}: xlsx, {size}, sheet '{spec.get('sheet', 'Sheet1')}' dimension {dims}, header: {','.join(names)}"
    raise ValueError(f"unknown input format {fmt!r}")


def describe_inputs(inputs: list[dict], sizes: dict[str, int] | None, metas: dict[str, dict] | None = None) -> str:
    sizes, metas = sizes or {}, metas or {}
    return "\n".join(describe_input(s, sizes.get(s["name"]), metas.get(s["name"])) for s in inputs)


__all__ = ["CODECS", "FORMATS", "KINDS", "describe_input", "describe_inputs", "input_meta", "is_legacy",
           "prepare_inputs", "uncompressed_bytes", "validate", "write_input"]
