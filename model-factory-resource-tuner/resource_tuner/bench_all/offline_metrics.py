"""Round 25, O-4 / O-5 / O-6 / O-7 / O-21 / O-22: one in-cluster pass per training that
turns a release's evaluated pods into a compact per-pod bundle, so every metric,
interval and reweighting can be computed on the laptop.

For each evaluated pod it computes, once, the cost of **every** request
(``scoring.reward_tensor``, [17, 16, 18]) under the current cost model (GPU
``MAX_ATTEMPTS`` = 6, F-3) and under the paper's HEAD model (4), the cheapest
request (round 24's oracle, ties to the smaller request), and the cheapest cost
under the paper's penalty settings (``analyze.SETTINGS``). Every variant's request
is then a lookup: its regret ratio, the ratio with one axis replaced by the
cheapest request's cell (the per-axis decomposition), the ratio under each
penalty setting, first-attempt and exhaust flags, over-provisioning, a GPU for a
CPU task, and the cause of a ratio above 10.

It also builds the ``code-lookup`` baseline (O-7: the nearest-in-size training run
with identical task code, scaled by input size; rules-sized where no training
task has that code), and scores the decoded variants' calibration (O-21: NLL,
ECE, quantile coverage of the label cell) from the stored ``probs``.

Pure functions first; the flyte task at the bottom only reads artifacts.
"""

from __future__ import annotations

import base64
import contextlib
import gzip
import hashlib
import io
import json
import math

import flyte
import flyte.io
import numpy as np

from ..bench.common import read_rows
from ..bench_gpu import scoring as gpu_scoring
from . import dataset, grid, k8s, scoring
from .envs import allbench_env

#: The paper's penalty settings (``paper/scripts/analyze.py:SETTINGS``):
#: (OOM penalty per retry, delay penalty per hour late), in oracle costs.
SETTINGS = {"base": (1.0, 1.0), "oom0": (0.0, 1.0), "oom5": (5.0, 1.0), "oom20": (20.0, 1.0), "delay3": (1.0, 3.0)}
SENS = ("oom0", "oom5", "oom20", "delay3")
#: The leaderboard's read-outs (``tables.LEAD_ALL``): they get the decomposition and the penalty settings.
LEAD_ALL = ("static", "rules", "rules-sized", "zeroshot-27b", "zeroshot-27b-json", "gbt-dist", "jev-pointer",
            "jev-pointer-argmax", "rl-pointer", "rl-pointer-argmax", "pool-jev-pointer", "pool-jev-pointer-argmax",
            "pool-rl-pointer", "pool-rl-pointer-argmax", "gate-rl-pointer")
CODE_LOOKUP = ("code-lookup", "code-lookup-cheap", "code-lookup-hist")
#: Memory margins tried on validation. The first run (rt-omet-k2s*) tried up to 1.5 and chose
#: 1.5, the grid's edge; the grid now extends past it.
LOOKUP_MARGINS = (1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0)
HEAD_GPU_ATTEMPTS = 4  # the paper's HEAD cost model, before F-3
#: Causes of a pod's ratio above 10 (O-4).
CAUSES = ("none", "gpu_on_cpu_task", "missing_gpu", "oom_cascade", "throttle", "over_ask")
F16_MAX = 60000.0


@contextlib.contextmanager
def gpu_attempts_cap(n: int):
    old = gpu_scoring.MAX_ATTEMPTS
    gpu_scoring.MAX_ATTEMPTS = n
    try:
        yield
    finally:
        gpu_scoring.MAX_ATTEMPTS = old


def candidates(row: dict) -> list[tuple[int, int, int]]:
    return scoring.candidate_actions(row)


def cost_tensor(row: dict) -> np.ndarray:
    """Absolute cost (penalties at the defaults) of every request [17, 16, 18], under the
    module's current GPU MAX_ATTEMPTS. ``reward_tensor`` divides by ``min_cost``; we pin the
    cached cheapest action to the label request (one ``cost`` call) and multiply back, which
    avoids the 272-call search ``min_cost`` would run."""
    saved = row.pop("_cheapest", None)
    lab = scoring.oracle_action(row)
    row["_cheapest"] = lab
    try:
        t = scoring.reward_tensor(row) * max(scoring.cost(row, *lab).cost, 1e-9)
    finally:
        row.pop("_cheapest", None)
        if saved is not None:
            row["_cheapest"] = saved
    return t


def cheapest_of(row: dict, t: np.ndarray) -> tuple[tuple[int, int, int], float]:
    """The cheapest candidate request in ``t`` and its cost; ties go to the smaller request
    (``scoring.cheapest_action``)."""
    best = None
    for act in candidates(row):
        v = float(t[act])
        if best is None or v < best[0] - 1e-12 or (abs(v - best[0]) <= 1e-12 and act < best[1]):
            best = (v, act)
    return best[1], best[0]


def attempts_vectors(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per request axis: attempts, first-attempt-ok and exhausted, indexed by the axis that
    decides them (memory cell for a CPU task, GPU cell for a GPU task)."""
    if row["source"] == "gpu":
        tries = [scoring.gpu_attempts(row, g) for g in range(grid.N_GPU)]
    else:
        tries = [scoring.mem_attempts(row, m) for m in range(grid.N_MEM)]
    att = np.array([len(t) for t in tries], dtype=float)
    first = np.array([len(t) == 1 and bool(t[-1][1]) for t in tries])
    failed = np.array([not t[-1][1] for t in tries])
    return att, first, failed


def slow_vector(row: dict) -> np.ndarray:
    if row["source"] == "gpu":
        return np.ones(grid.N_CPU)
    return np.array([scoring.stretch(row, c) for c in grid.CPU_GRID])


def setting_tensor(row: dict, t: np.ndarray, att: np.ndarray, slow: np.ndarray, oom: float, delay: float) -> np.ndarray:
    """``t`` (penalties at 1, 1) re-priced at (oom, delay), as ``analyze._total`` does."""
    base = scoring.oracle_cost(row)
    if row["source"] == "gpu":
        a = att[None, None, :]
        s = 1.0
    else:
        a = att[:, None, None]
        s = slow[None, :, None]
    raw = t - scoring.OOM_PENALTY * base * (a - 1) - scoring.DELAY_PENALTY * base * (s - 1.0)
    return raw + oom * base * (a - 1) + delay * base * (s - 1.0)


def over_provisioned(row: dict, act: tuple[int, int, int], cheap: tuple[int, int, int], first_ok: bool) -> bool:
    """The first attempt succeeded and the request is above the cheapest one on some axis
    (memory or CPU cell, a GPU for a CPU task, or a dearer GPU shape)."""
    if not first_ok:
        return False
    m, c, g = act
    if row["source"] == "gpu":
        d, dc = grid.device_of(g), grid.device_of(cheap[2])
        return d is not None and dc is not None and grid.DEVICES[d].price > grid.DEVICES[dc].price + 1e-12
    return m > cheap[0] or c > cheap[1] or g != grid.NO_GPU


def cause_of(row: dict, act: tuple[int, int, int], ratio: float, attempts: int, slow: float) -> int:
    if ratio <= 10:
        return 0
    g = act[2]
    if row["source"] != "gpu" and g != grid.NO_GPU:
        return 1
    if row["source"] == "gpu" and g == grid.NO_GPU:
        return 2
    if attempts > 1:
        return 3
    if slow > 1.5:
        return 4
    return 5


# ── per pod ──────────────────────────────────────────────────────────────


def pod_costs(row: dict) -> dict:
    """Everything a pod's requests are looked up in, under both cost models."""
    with gpu_attempts_cap(6):
        t = cost_tensor(row)
    cheap, mc = cheapest_of(row, t)
    att, first, failed = attempts_vectors(row)
    out = {"t": t, "cheap": cheap, "min_cost": mc, "att": att, "first": first, "failed": failed,
           "slow": slow_vector(row), "oracle": scoring.oracle_cost(row)}
    if row["source"] == "gpu":
        with gpu_attempts_cap(HEAD_GPU_ATTEMPTS):
            th = cost_tensor(row)
            _a, _f, fh = attempts_vectors(row)
        out["t_head"], out["failed_head"], out["att_head"] = th, fh, _a
        cheap_h, mch = cheapest_of(row, th)
        out["min_cost_head"] = mch
    sens = {}
    for s in SENS:
        oom, delay = SETTINGS[s]
        ts = setting_tensor(row, t, att, out["slow"], oom, delay)
        sens[s] = (ts, cheapest_of(row, ts)[1])
    out["sens"] = sens
    return out


def lookup(row: dict, pc: dict, act: tuple[int, int, int], full: bool) -> dict:
    """One variant's request on one pod."""
    m, c, g = act
    t, mc = pc["t"], max(pc["min_cost"], 1e-12)
    ratio = float(t[act]) / mc
    k = g if row["source"] == "gpu" else m
    att = int(pc["att"][k])
    slow = float(pc["slow"][c])
    first = bool(pc["first"][k])
    out = {"ratio": ratio, "first_ok": first, "failed": bool(pc["failed"][k]),
           "over": over_provisioned(row, act, pc["cheap"], first),
           "gpu_on_cpu": row["source"] != "gpu" and g != grid.NO_GPU,
           "mem_oom_first": row["source"] != "gpu" and not first,
           "cause": cause_of(row, act, ratio, att, slow)}
    if "t_head" in pc:
        out["ratio_head"] = float(pc["t_head"][act]) / max(pc["min_cost_head"], 1e-12)
        out["failed_head"] = bool(pc["failed_head"][k])
    else:
        out["ratio_head"], out["failed_head"] = ratio, out["failed"]
    if full:
        cm, cc, cg = pc["cheap"]
        out["axis"] = [float(t[cm, c, g]) / mc, float(t[m, cc, g]) / mc, float(t[m, c, cg]) / mc]
        out["sens"] = [float(pc["sens"][s][0][act]) / max(pc["sens"][s][1], 1e-12) for s in SENS]
    return out


# ── O-7: the code-lookup baseline ──────────────────────────────────────


def flyte_code(row: dict, by_id: dict) -> str:
    if dataset.platform_of(row) == "flyte":
        return row["task_code"]
    f = by_id.get(row.get("twin_of") or "")
    return f["task_code"] if f else row["task_code"]


def program_key(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()[:16]


def _sizes(row: dict) -> dict:
    return json.loads(row.get("input_bytes_json") or "{}")


def _total(row: dict) -> float:
    return float(sum(_sizes(row).values()) or 1)


def train_index(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """(source, Flyte task code) -> usable training Flyte rows with that code."""
    idx: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if dataset.usable(r) and r["split"] == "train" and dataset.platform_of(r) == "flyte":
            idx.setdefault((r["source"], r["task_code"]), []).append(r)
    return idx


def lookup_request(row: dict, by_id: dict, idx: dict, margin: float, cheap_cpu=None) -> tuple[int, int, int] | None:
    """The request the nearest-in-size training run with this pod's exact code implies,
    scaled to this pod's input size (memory) and read at the platform's accounting; None
    when no training run has the code. ``cheap_cpu(train_row) -> cpu cell`` replaces the
    copied CPU label (``code-lookup-cheap``)."""
    matches = idx.get((row["source"], flyte_code(row, by_id)))
    if not matches:
        return None
    tot = _total(row)
    near = min(matches, key=lambda x: (abs(math.log(tot / _total(x))), x["run_id"]))
    if row["source"] == "gpu":
        return 0, 0, int(near["label_gpu"])
    w = k8s.workload_peak_mib(float(near["need_mib"])) * tot / _total(near)
    fn = k8s.flyte_need_mib(max(w, 0.0))
    plat = dataset.platform_of(row)
    need = fn if plat == "flyte" else k8s.twin_need_mib(fn, _sizes(row), row.get("staging") or "init-disk")
    m = grid.mem_cell(need * margin)
    ref = near if plat == "flyte" else (by_id.get(near["run_id"] + k8s.SUFFIX) or near)
    c = cheap_cpu(ref) if cheap_cpu else int(ref["label_cpu"])
    return m, c, grid.NO_GPU


# ── O-21: calibration from stored distributions ────────────────────────


def _cdf_cell(p: np.ndarray, q: float) -> int:
    return int(np.searchsorted(np.cumsum(p), q - 1e-9))


def calib_records(probs: list, row: dict) -> dict:
    """Per axis, for one pod's distribution [P(mem) x17, P(cpu) x16, P(gpu incl none) x18]:
    (p of the label cell, top-1 confidence, top-1 correct, covered by the central 80/95%
    interval, covered by the upper 80/95% quantile). Axes: mem and cpu on CPU tasks, gpu
    (cell | some GPU) on GPU tasks, and needs-a-GPU (binary) on every pod."""
    pm, pc, pg = (np.asarray(x, dtype=float) for x in probs)
    out = {}
    axes = []
    if row["source"] != "gpu":
        axes += [("mem", pm, int(row["label_mem"])), ("cpu", pc, int(row["label_cpu"]))]
    else:
        rest = pg[1:] / max(pg[1:].sum(), 1e-12)
        axes += [("gpu", rest, int(row["label_gpu"]) - 1)]
    for name, p, y in axes:
        p = p / max(p.sum(), 1e-12)
        rec = {"p": float(p[y]), "conf": float(p.max()), "hit": int(p.argmax()) == y}
        for a in (0.8, 0.95):
            lo, hi = _cdf_cell(p, (1 - a) / 2), _cdf_cell(p, (1 + a) / 2)
            rec[f"c{int(a * 100)}"] = lo <= y <= hi
            rec[f"u{int(a * 100)}"] = y <= _cdf_cell(p, a)
        out[name] = rec
    p_gpu = float(1.0 - pg[0])
    y = row["source"] == "gpu"
    out["needs_gpu"] = {"p": p_gpu if y else 1 - p_gpu, "conf": max(p_gpu, 1 - p_gpu), "hit": (p_gpu >= 0.5) == y,
                        "prob": p_gpu, "y": y}
    return out


def ece(conf: np.ndarray, hit: np.ndarray, bins: int = 15) -> float:
    if not len(conf):
        return float("nan")
    b = np.minimum((conf * bins).astype(int), bins - 1)
    tot = 0.0
    for k in range(bins):
        s = b == k
        if s.any():
            tot += s.mean() * abs(conf[s].mean() - hit[s].mean())
    return float(tot)


def calib_summary(recs: list[dict]) -> dict:
    """recs: calib_records of the pods in one slice -> per axis: n, NLL (p floored at 1e-5,
    the export's rounding), top-1 accuracy, ECE, central and upper coverage."""
    out = {}
    for ax in ("mem", "cpu", "gpu", "needs_gpu"):
        rs = [r[ax] for r in recs if ax in r]
        if not rs:
            continue
        p = np.array([r["p"] for r in rs])
        conf = np.array([r["conf"] for r in rs])
        hit = np.array([r["hit"] for r in rs], dtype=float)
        s = {"n": len(rs), "nll": float(-np.log(np.maximum(p, 1e-5)).mean()), "acc": float(hit.mean()),
             "ece": ece(conf, hit), "p_zero": float((p < 1e-5).mean())}
        if ax == "needs_gpu":
            pr = np.array([r["prob"] for r in rs])
            y = np.array([r["y"] for r in rs], dtype=float)
            s["brier"] = float(((pr - y) ** 2).mean())
            s["ece_prob"] = ece(pr, y)
        else:
            for k in ("c80", "c95", "u80", "u95"):
                s[k] = float(np.mean([r[k] for r in rs]))
        out[ax] = s
    return out


# ── the bundle ──────────────────────────────────────────────────────────


def _f16(x) -> np.ndarray:
    return np.clip(np.nan_to_num(np.asarray(x, dtype=np.float32), nan=np.nan), -F16_MAX, F16_MAX).astype(np.float16)


def build(all_rows: list[dict], arms: list[tuple[list[dict], dict]], cf: dict | None = None,
          max_pods: int | None = None) -> dict:
    """The per-pod bundle (numpy arrays + JSON meta) for one training."""
    by_id = {r["run_id"]: r for r in all_rows}
    pods = sorted((r for r in all_rows if dataset.usable(r) and r["split"] in ("val", "test", "ood")),
                  key=lambda r: r["run_id"])
    if max_pods:
        pods = pods[:max_pods]
    pos = {r["run_id"]: i for i, r in enumerate(pods)}
    picks: dict[str, dict[str, tuple[int, int, int]]] = {}
    probs: dict[str, dict[str, list]] = {}
    metas = {}
    for records, meta in arms:
        metas[meta.get("arm", str(len(metas)))] = {k: v for k, v in meta.items() if k in ("arm", "temperatures",
                                                                                        "gpu_threshold", "knobs")}
        for p in records:
            v, rid = p["variant"], p["run_id"]
            if rid not in pos:
                continue
            d = picks.setdefault(v, {})
            if rid in d:
                continue
            d[rid] = (int(p["mem_idx"]), int(p["cpu_idx"]), int(p["gpu_idx"]))
            if p.get("probs"):
                probs.setdefault(v, {})[rid] = json.loads(p["probs"])
    # the pods' cost tensors
    costs = [pod_costs(r) for r in pods]

    # O-7: code lookup (margin tuned on validation, regret against the cheapest request)
    idx = train_index(all_rows)
    cheap_cache: dict[str, int] = {}

    def cheap_cpu(tr: dict) -> int:
        c = cheap_cache.get(tr["run_id"])
        if c is None:
            with gpu_attempts_cap(6):
                c = cheap_cache[tr["run_id"]] = cheapest_of(tr, cost_tensor(tr))[0][1]
        return c

    sized = picks.get("rules-sized", {})
    lk_meta = {}
    for name, cc in (("code-lookup", None), ("code-lookup-cheap", cheap_cpu)):
        def make(margin, cc=cc):
            out = {}
            for r in pods:
                a = lookup_request(r, by_id, idx, margin, cc)
                out[r["run_id"]] = (a, a is not None)
            return out
        best = None
        for mg in LOOKUP_MARGINS:
            cand = make(mg)
            val = [i for i, r in enumerate(pods) if r["split"] == "val"]
            rs = []
            for i in val:
                a, ok = cand[pods[i]["run_id"]]
                a = a if ok else sized.get(pods[i]["run_id"])
                if a is not None:
                    rs.append(float(costs[i]["t"][a]) / max(costs[i]["min_cost"], 1e-12))
            score = float(np.mean(rs)) if rs else float("inf")
            if best is None or score < best[0]:
                best = (score, mg, cand)
        _s, mg, cand = best
        picks[name] = {rid: (a if ok else sized[rid]) for rid, (a, ok) in cand.items() if ok or rid in sized}
        lk_meta[name] = {"margin": mg, "val_regret": _s - 1,
                         "matched": {sp: float(np.mean([cand[r["run_id"]][1] for r in pods if r["split"] == sp]))
                                     for sp in ("val", "test", "ood")}}
        if name == "code-lookup":
            matched = {rid for rid, (_a, ok) in cand.items() if ok}
    picks["code-lookup-hist"] = {r["run_id"]: (sized[r["run_id"]] if r["n_history"] and r["run_id"] in sized
                                               else picks["code-lookup"].get(r["run_id"]))
                                 for r in pods if r["run_id"] in picks["code-lookup"]}

    variants = sorted(picks)
    full = [v for v in variants if v in LEAD_ALL or v in CODE_LOOKUP]
    V, N = len(variants), len(pods)
    ratio = np.full((V, N), np.nan, dtype=np.float32)
    flags = np.zeros((V, N), dtype=np.uint8)
    cause = np.zeros((V, N), dtype=np.uint8)
    axis = np.full((len(full), N, 3), np.nan, dtype=np.float32)
    sens = np.full((len(full), N, len(SENS)), np.nan, dtype=np.float32)
    head = []  # (variant, pod, ratio_head, failed_head) where the HEAD model differs
    for vi, v in enumerate(variants):
        fi = full.index(v) if v in full else None
        for rid, act in picks[v].items():
            i = pos[rid]
            x = lookup(pods[i], costs[i], act, fi is not None)
            ratio[vi, i] = x["ratio"]
            flags[vi, i] = (x["first_ok"] | x["failed"] << 1 | x["failed_head"] << 2 | x["over"] << 3
                            | x["gpu_on_cpu"] << 4 | x["mem_oom_first"] << 5)
            cause[vi, i] = x["cause"]
            if abs(x["ratio_head"] - x["ratio"]) > 1e-9 or x["failed_head"] != x["failed"]:
                head.append([vi, i, x["ratio_head"], int(x["failed_head"])])
            if fi is not None:
                axis[fi, i] = x["axis"]
                sens[fi, i] = x["sens"]

    # O-21: calibration of every decoded variant, per split and pod type
    calib = {}
    for v, pv in probs.items():
        for sp in ("val", "test", "ood"):
            for plat in ("k8s", "all"):
                recs = [calib_records(pv[r["run_id"]], r) for r in pods
                        if r["split"] == sp and r["run_id"] in pv and (plat == "all" or dataset.platform_of(r) == plat)]
                if recs:
                    calib.setdefault(v, {})[f"{sp}/{plat}"] = calib_summary(recs)

    # consistency: the lookups against scoring.cost / scoring.min_cost on a sample
    rng = np.random.default_rng(0)
    check = []
    for i in rng.choice(N, size=min(60, N), replace=False):
        r = pods[int(i)]
        v = variants[int(rng.integers(V))]
        a = picks[v].get(r["run_id"])
        if a is None:
            continue
        ref = scoring.cost(r, *a).cost / scoring.min_cost(r)
        check.append(abs(ref - float(ratio[variants.index(v), int(i)])) / max(ref, 1e-9))

    code = {r["run_id"]: flyte_code(r, by_id) for r in pods}
    train_codes: dict[str, set] = {}
    for r in all_rows:
        if dataset.usable(r) and r["split"] == "train" and dataset.platform_of(r) == "flyte":
            train_codes.setdefault(r["source"], set()).add(r["task_code"])
    fam_programs: dict[str, dict] = {}
    for r in all_rows:
        if dataset.usable(r) and dataset.platform_of(r) == "flyte":
            f = fam_programs.setdefault(f"{r['source']}:{r['family']}", {"programs": set(), "tasks": set(), "split": set()})
            f["programs"].add(r["task_code"]), f["tasks"].add(r["task_id"]), f["split"].add(r["split"])
    meta = {
        "n_pods": N, "variants": variants, "full": full, "sens": list(SENS), "causes": list(CAUSES),
        "flag_bits": ["first_ok", "failed", "failed_head", "over", "gpu_on_cpu", "mem_oom_first"],
        "pods": {
            "run_id": [r["run_id"] for r in pods],
            "task": [r["task_id"].split("@")[0] for r in pods],
            "split": [r["split"] for r in pods],
            "platform": [dataset.platform_of(r) for r in pods],
            "source": [r["source"] for r in pods],
            "family": [r["family"] for r in pods],
            "staging": [r.get("staging") or "" for r in pods],
            "n_history": [int(r["n_history"]) for r in pods],
            "run_idx": [int(r.get("run_idx") or 0) for r in pods],
            "program": [program_key(code[r["run_id"]]) for r in pods],
            "seen": [code[r["run_id"]] in train_codes.get(r["source"], set()) for r in pods],
            "lookup_matched": [r["run_id"] in matched for r in pods],
        },
        "lookup": lk_meta, "calib": calib, "check_max_rel_err": float(max(check) if check else 0.0),
        "n_check": len(check), "n_head_diff": len(head), "metas": metas,
        "families": {k: {"programs": len(f["programs"]), "tasks": len(f["tasks"]), "split": sorted(f["split"])}
                     for k, f in sorted(fam_programs.items())},
    }
    arrays = {"min_cost": np.array([c["min_cost"] for c in costs], dtype=np.float32),
              "ratio": _f16(ratio), "flags": flags, "cause": cause, "axis": _f16(axis), "sens": _f16(sens),
              "head": np.array(head, dtype=np.float32).reshape(-1, 4)}
    if cf:
        rends = [r for r in cf["rows"] if "#" in r["run_id"]]
        keep = {r["run_id"] for r in rends}
        meta["cf"] = {"rows": rends, "mem": {v: {rid: p[0] for rid, p in pv.items() if rid in keep}
                                             for v, pv in cf["picks"].items()}}
    return {"meta": meta, "arrays": arrays}


def pack(bundle: dict) -> str:
    buf = io.BytesIO()
    np.savez_compressed(buf, **bundle["arrays"])
    payload = {"meta": bundle["meta"], "npz": base64.b64encode(buf.getvalue()).decode()}
    return base64.b64encode(gzip.compress(json.dumps(payload, default=float).encode())).decode()


def unpack(s: str) -> dict:
    payload = json.loads(gzip.decompress(base64.b64decode(s)))
    z = np.load(io.BytesIO(base64.b64decode(payload["npz"])))
    return {"meta": payload["meta"], "arrays": {k: z[k] for k in z.files}}


@allbench_env.task(report=False)
async def offline_metrics(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], cf: flyte.io.File) -> str:
    """``build`` on one release's corpus, arm directories and counterfactual output; the bundle inline."""
    import asyncio
    import os

    import pandas as pd

    rows = await read_rows(corpus)
    arms = []
    for d in arm_dirs:
        local = await d.download()
        with open(os.path.join(local, "meta.json")) as f:
            meta = json.load(f)
        arms.append((pd.read_parquet(os.path.join(local, "predictions.parquet")).to_dict("records"), meta))
    with open(await cf.download()) as f:
        cfj = json.load(f)
    bundle = await asyncio.to_thread(build, rows, arms, cfj)
    return await asyncio.to_thread(pack, bundle)
