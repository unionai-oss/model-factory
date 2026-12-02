"""Round 25, G-1, G-2 and G-12: cost-sensitive fine-tuning and the D5 control.

- **G-1** (``objective="costsens"``): the seed's supervised decision model (``jev-pointer``),
  fine-tuned by cross-entropy to the cheapest request (``policy.train_costsens``) on RL's
  own prompts, step count and learning rates.
- **G-2** (``objective="expcost"``): the same start, prompts and steps, minimizing the exact
  expected cost ratio E_p[min(ratio, cap)] over the full 17 x 16 x 18 request space under the
  per-axis product distribution (``policy.train_expected_cost``), with RL's KL to the
  supervised policy. Variants: ``cap=20`` (RL's cap), ``cap=0`` (uncapped), and
  ``weighting="dollar"`` (rows weighted by the cheapest request's cost, cap 20).
- **G-12** (``objective="sft-jobsm"``): the supervised decision model trained from the base
  model with the k8s-2 recipe on the Job rows only -- all 18,053 training Job rows, a full
  pass and a partial one, sample-matched to the both-pod-types model's 27,936 rows.

The reward tensors and the cheapest requests of RL's 6,000 prompts are computed once, on
CPU (``g_prep``), not in the training loop. Each trained model is read on val/test/unseen
by the stations' own ``_policy_predictions`` (``g_predict``), so its ``predictions.parquet``
has the arms' format, and ``g_eval`` re-decodes everything with ``offline_decode`` (the
paper's decoder, argmax, and the cost decoders, ``joint-emp`` among them) under the
current cost model (GPU attempt cap 6) and again under the paper's (cap 4).

These run in their own environments (``rt-gtrack``, ``rt-gtrack-train``), so launching them
never registers a new version of a factory station. ``paper/scripts/g_track.py`` launches
them and tabulates.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import time

import flyte
import flyte.io
import numpy as np
import pandas as pd

from ..bench.common import read_rows
from ..bench.envs import bench_gpu_image, bench_image
from ..bench.llm_arms import TrainConfig, _amp_dtype, _device, config_dict
from ..bench_gpu import scoring as gpu_scoring
from ..config import cluster_env_vars
from . import dataset, grid, offline_decode as od, policy, scoring, stations
from . import paper  # noqa: F401  (offline_decode imports it inside a function; the bundler ships static imports)

#: The both-pod-types model's training rows (k8s-2: 13,968 workloads as a Flyte task and as a Job).
SAMPLE_MATCHED_ROWS = 27936
#: G-12 trains with the k8s-2 recipe (``factory.K8S_ARM_KNOBS``).
K8S_MAX_LEN = 3072
OBJECTIVES = ("costsens", "expcost", "sft-jobsm")
GPU_CAP_PAPER = 4  # ``bench_gpu.scoring.MAX_ATTEMPTS`` before round 25's F-3


# ── pure helpers ────────────────────────────────────────────────────────


def sample_matched(n_rows: int, n_target: int, seed: int = 0) -> list[list[int]]:
    """Passes over ``n_rows`` rows totalling ``n_target`` row visits: whole passes, then a
    partial pass of distinct rows drawn without replacement (``Random(seed)``)."""
    if n_rows <= 0:
        return []
    full, rest = divmod(n_target, n_rows)
    passes = [list(range(n_rows)) for _ in range(full)]
    if rest:
        passes.append(sorted(random.Random(seed).sample(range(n_rows), rest)))
    return passes


def job_train_rows(rows: list[dict]) -> list[dict]:
    """Every usable training Job (the K8s twins), in ``dataset.balanced``'s order (seed 0)."""
    pool = [r for r in dataset.by_split(rows)["train"] if dataset.platform_of(r) == "k8s"]
    return dataset.balanced(pool, 0)


def rl_pool(rows: list[dict], base_meta: dict, prompts: int = 6000) -> list[dict]:
    """``stations.rl_all_policy``'s prompt pool: training rows the supervised model did not
    see, then rows it did, each ``balanced(..., prompts // 3)`` (``train_rl`` draws from it)."""
    splits = dataset.by_split(rows)
    plats = base_meta.get("train_platforms", "all")
    base_pool = [r for r in splits["train"] if plats == "all" or dataset.platform_of(r) in plats.split(",")]
    seen = {r["run_id"] for r in dataset.balanced(base_pool, int(base_meta.get("per_source", stations.TRAIN_PER_SOURCE)))}
    fresh = [r for r in splits["train"] if r["run_id"] not in seen]
    return dataset.balanced(fresh, prompts // 3) + dataset.balanced(
        [r for r in splits["train"] if r["run_id"] in seen], prompts // 3)


def dollar_weights(min_costs: dict[str, float]) -> dict[str, float]:
    """The dollar-weighted variant's row weights: the cheapest request's cost, mean 1."""
    mean = float(np.mean(list(min_costs.values())))
    return {k: float(v) / max(mean, 1e-12) for k, v in min_costs.items()}


def prep_row(row: dict) -> tuple[np.ndarray, tuple[int, int, int], float]:
    """One prompt's (``reward_tensor``, ``cheapest_action``, ``min_cost``) under the current cost model."""
    r = dict(row)
    return scoring.reward_tensor(r).astype(np.float32), tuple(int(x) for x in scoring.cheapest_action(r)), \
        float(scoring.min_cost(r))


def variant_name(objective: str, cap: float, weighting: str) -> str:
    if objective == "costsens":
        return "g1-costsens"
    if objective == "expcost":
        if weighting == "dollar":
            return f"g2-dollar-cap{cap:g}" if cap else "g2-dollar-uncapped"
        return f"g2-cap{cap:g}" if cap else "g2-uncapped"
    return "g12-jobsm-k8s"  # the -k8s suffix: tuned on Job validation pods (``offline_decode.tune_platform``)


def eval_payload(rows, probs, picks, metas, R6, R4, variants, stored) -> dict:
    """``offline_decode.analyze_seed`` for the given variants (no O-12(b)-(d) extras), under the
    current cost model (cap 6) and, as a second full analysis, the paper's (GPU cap 4)."""
    out = od.analyze_seed(rows, probs, picks, metas, R6, variants=variants, stored=stored, extras=False)
    if R4 is not None:
        p4 = od.analyze_seed(rows, probs, picks, metas, R4, variants=variants, stored=stored, extras=False)
        out["cap4"] = {"combos": p4["combos"], "stored": p4["stored"], "vectors": p4["vectors"]}
    return out


# ── environments ────────────────────────────────────────────────────────

_ENV = {**cluster_env_vars(), "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
#: T4 by default (fp16 + GradScaler, ``llm_arms._amp_dtype``); G-12's trainer is overridden to an L4.
gtrack_train_env = flyte.TaskEnvironment(
    name="rt-gtrack-train",
    image=bench_gpu_image,
    resources=flyte.Resources(cpu=3, memory="13Gi", gpu="T4:1", disk="80Gi", shm="auto"),
    env_vars=_ENV,
)
L4_POD = flyte.Resources(cpu=6, memory="26Gi", gpu="L4:1", disk="80Gi", shm="auto")
gtrack_env = flyte.TaskEnvironment(
    name="rt-gtrack",
    image=bench_image,
    resources=flyte.Resources(cpu=2, memory="8Gi"),
    env_vars=cluster_env_vars(),
    depends_on=[gtrack_train_env],
)


# ── tasks ───────────────────────────────────────────────────────────────


async def _metas(arm_dirs: list[flyte.io.Dir]) -> list[tuple[flyte.io.Dir, dict]]:
    out = []
    for d in arm_dirs:
        with open(await od._arm_file(d, "meta.json")) as f:
            out.append((d, json.load(f)))
    return out


async def _base_arm(arm_dirs: list[flyte.io.Dir], base_arm: str) -> tuple[flyte.io.Dir, dict]:
    for d, meta in await _metas(arm_dirs):
        if meta.get("arm") == base_arm and "config" in meta:
            return d, meta
    raise ValueError(f"no {base_arm!r} among the arm directories")


def _prep_chunk(rows: list[dict]) -> list:
    return [prep_row(r) for r in rows]


@gtrack_env.task(report=False)
async def g_prep(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], base_arm: str = "jev-pointer",
                 prompts: int = 6000) -> flyte.io.File:
    """RL's prompts for this seed (``rl_pool`` + ``policy.rl_prompt_rows``), with each one's
    reward tensor, cheapest request and cheapest cost, as one npz."""
    import asyncio
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    rows = await read_rows(corpus)
    _d, meta = await _base_arm(arm_dirs, base_arm)
    cfg_seed = int(meta["config"]["seed"])
    pool = rl_pool(rows, meta, prompts)
    chosen, _rng = policy.rl_prompt_rows(pool, policy.RLConfig(prompts=prompts, seed=cfg_seed))
    chunks = [chosen[s : s + 250] for s in range(0, len(chosen), 250)]

    def run():
        with ProcessPoolExecutor(os.cpu_count() or 2, mp_context=multiprocessing.get_context("fork")) as ex:
            return [x for part in ex.map(_prep_chunk, chunks) for x in part]

    t0 = time.time()
    res = await asyncio.to_thread(run)
    seen = {x["run_id"] for x in dataset.balanced(dataset.by_split(rows)["train"], int(meta.get("per_source", 5000)))}
    path = os.path.join(tempfile.mkdtemp(prefix="gprep-"), "prep.npz")
    np.savez_compressed(path, run_id=np.array([r["run_id"] for r in chosen]),
                        source=np.array([r["source"] for r in chosen]),
                        R=np.stack([x[0] for x in res]), cheapest=np.array([x[1] for x in res], dtype=np.int16),
                        min_cost=np.array([x[2] for x in res]),
                        info=np.array(json.dumps({"seed": cfg_seed, "pool": len(pool), "prompts": len(chosen),
                                                  "fresh": sum(r["run_id"] not in seen for r in chosen),
                                                  "prep_s": time.time() - t0})))
    return await flyte.io.File.from_local(path)


def _load_trainable(local: str, meta: dict):
    """A trained decision model, LoRA trainable, as ``stations.rl_all_policy`` loads its base."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    cfg = TrainConfig(**{k: v for k, v in meta["config"].items() if k in TrainConfig.__dataclass_fields__})
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModel.from_pretrained(cfg.model_name, dtype=_amp_dtype(), attn_implementation="sdpa").to(_device())
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, os.path.join(local, "model"), is_trainable=True)
    head = policy.head_module(model.config.hidden_size, policy.option_offsets(tok)).to(_device())
    head.load_state_dict(torch.load(os.path.join(local, "model", "decision_head.pt"), map_location=_device()))
    return tok, model, head, cfg


@gtrack_train_env.task(retries=1, report=False, timeout=flyte.Timeout(max_runtime=12 * 3600))
async def g_train(corpus: flyte.io.File, objective: str, arm_dirs: list[flyte.io.Dir] | None = None,
                  prep: flyte.io.File | None = None, cap: float = 20.0, weighting: str = "", seed: int = 1,
                  base_arm: str = "jev-pointer", prompts: int = 6000) -> flyte.io.Dir:
    """One G-track model: ``model/`` (LoRA + head, ``stations._save``'s layout) and ``meta.json``."""
    import torch

    if objective not in OBJECTIVES:
        raise ValueError(f"objective {objective!r} not in {OBJECTIVES}")
    rows = await read_rows(corpus)
    name = variant_name(objective, cap, weighting)
    t0 = time.time()
    if objective == "sft-jobsm":
        train = job_train_rows(rows)
        passes = sample_matched(len(train), SAMPLE_MATCHED_ROWS, seed=0)
        cfg = TrainConfig(model_name="Qwen/Qwen3-1.7B", epochs=1, head="pointer", bench="all", max_len=K8S_MAX_LEN,
                          seed=seed)
        tok, model, head, hist = policy.train_supervised(train, cfg, passes=passes)
        meta = {"arm": name, "config": config_dict(cfg), "n_train": len(train),
                "row_visits": sum(len(p) for p in passes), "passes": [len(p) for p in passes],
                "train_platforms": "k8s", "tune_platforms": "k8s", "loss": hist,
                "by_source": {s: sum(r["source"] == s for r in train) for s in dataset.SOURCES}}
    else:
        d, base_meta = await _base_arm(arm_dirs or [], base_arm)
        local = await d.download()
        tok, model, head, cfg = _load_trainable(local, base_meta)
        pz = np.load(await prep.download())
        ids = [str(x) for x in pz["run_id"]]
        pool = rl_pool(rows, base_meta, prompts)
        rl = policy.RLConfig(prompts=prompts, seed=cfg.seed)
        chosen, _ = policy.rl_prompt_rows(pool, rl)
        if [r["run_id"] for r in chosen] != ids:
            raise ValueError("g_train: the prep's prompts are not this seed's RL prompts")
        if objective == "costsens":
            tg = {rid: (-1, -1, int(c[2])) if src == "gpu" else (int(c[0]), int(c[1]), int(c[2]))
                  for rid, c, src in zip(ids, pz["cheapest"], pz["source"])}
            curve = policy.train_costsens(tok, model, head, pool, cfg, rl, targets=tg)
        else:
            R_all = pz["R"]  # once: each pz["R"] decompresses the whole array (13 GiB OOM, rt-g-g2cap-s1)
            R = {rid: R_all[i] for i, rid in enumerate(ids)}
            w = dollar_weights(dict(zip(ids, pz["min_cost"].tolist()))) if weighting == "dollar" else None
            curve = policy.train_expected_cost(tok, model, head, pool, cfg, rl, R, cap=cap or None, weights=w)
        meta = {"arm": name, "base_arm": base_arm, "config": config_dict(cfg), "rl": rl.__dict__, "curve": curve,
                "objective": objective, "cap": cap, "weighting": weighting, "prompts": len(chosen),
                "tune_platforms": ""}
    meta["train_s"] = time.time() - t0
    meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    out = tempfile.mkdtemp(prefix="gtrain-")
    os.rename(stations._save(tok, model, head), os.path.join(out, "model"))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return await flyte.io.Dir.from_local(out)


@gtrack_train_env.task(retries=1, report=False, timeout=flyte.Timeout(max_runtime=12 * 3600))
async def g_predict(corpus: flyte.io.File, model_dir: flyte.io.Dir) -> flyte.io.Dir:
    """The trained model read on val/test/unseen exactly as the stations read theirs
    (``stations._policy_predictions``: temperatures and no-GPU threshold on val; decoded and
    argmax), written as an arm directory without the model."""
    local = await model_dir.download()
    with open(os.path.join(local, "meta.json")) as f:
        meta = json.load(f)
    tok, model, head, cfg = stations._load_policy(local, meta)
    rows = await read_rows(corpus)
    splits = dataset.by_split(rows)
    eval_rows = [r for s in stations._EVAL for r in splits[s]]
    t0 = time.time()
    table = stations._policy_predictions(tok, model, head, eval_rows, cfg, meta["arm"], meta,
                                         tune_platforms=meta.get("tune_platforms", ""))
    meta["predict_s"] = time.time() - t0
    return await stations._write_arm(table, meta)


@gtrack_env.task(report=False)
async def g_arm(corpus: flyte.io.File, objective: str, arm_dirs: list[flyte.io.Dir] | None = None,
                prep: flyte.io.File | None = None, cap: float = 20.0, weighting: str = "", seed: int = 1,
                l4: bool = False) -> flyte.io.Dir:
    """Train, then read: one G-track arm directory."""
    trainer = g_train.override(resources=L4_POD) if l4 else g_train
    model_dir = await trainer(corpus=corpus, objective=objective, arm_dirs=arm_dirs, prep=prep, cap=cap,
                              weighting=weighting, seed=seed)
    return await g_predict(corpus=corpus, model_dir=model_dir)


@gtrack_env.task(report=False)
async def g_eval(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], variants: list[str],
                 stored: list[str]) -> str:
    """Every variant's per-pod cost ratios under each read-out (``eval_payload``), inline."""
    import asyncio

    rows = [r for r in await read_rows(corpus) if dataset.usable(r) and r["split"] in ("val", "test", "ood")]
    ids = {r["run_id"]: i for i, r in enumerate(rows)}
    n = len(rows)
    probs: dict[str, tuple] = {}
    picks: dict[str, np.ndarray] = {}
    metas: dict[str, dict] = {}
    missing = {}
    for d, meta in await _metas(arm_dirs):
        df = pd.read_parquet(await od._arm_file(d, "predictions.parquet"),
                             columns=["variant", "run_id", "mem_idx", "cpu_idx", "gpu_idx", "probs"])
        for v, g in df.groupby("variant"):
            if v not in variants and v not in stored:
                continue
            arr = np.full((n, 3), -1, dtype=int)
            ii = g["run_id"].map(ids)
            ok = ii.notna().to_numpy()
            arr[ii[ok].astype(int).to_numpy()] = g.loc[ok, ["mem_idx", "cpu_idx", "gpu_idx"]].to_numpy(dtype=int)
            picks[v], metas[v] = arr, meta
            if v in variants:
                P = [np.zeros((n, k)) for k in (grid.N_MEM, grid.N_CPU, grid.N_GPU)]
                seen = np.zeros(n, dtype=bool)
                for i, js in zip(ii[ok].astype(int), g.loc[ok, "probs"]):
                    if js:
                        for a, x in zip(P, json.loads(js)):
                            a[i] = x
                        seen[i] = True
                missing[v] = int((~seen).sum())
                if seen.all():
                    probs[v] = tuple(P)
    workers = os.cpu_count() or 2
    R6 = await asyncio.to_thread(od._ratio_tensors, rows, workers)
    gi = [i for i, r in enumerate(rows) if r["source"] == "gpu"]
    old = gpu_scoring.MAX_ATTEMPTS
    gpu_scoring.MAX_ATTEMPTS = GPU_CAP_PAPER
    try:
        Rg = await asyncio.to_thread(od._ratio_tensors, [rows[i] for i in gi], workers)
    finally:
        gpu_scoring.MAX_ATTEMPTS = old
    R4 = R6.copy()
    R4[gi] = Rg
    out = await asyncio.to_thread(eval_payload, rows, probs, picks, metas, R6, R4, variants, stored)
    out["missing_probs"] = missing
    out["metas"] = {v: {k: m.get(k) for k in ("arm", "temperatures", "gpu_threshold", "n_train", "row_visits",
                                                "train_s", "predict_s", "gpu", "rl_s", "objective", "cap",
                                                "weighting", "curve", "loss", "passes", "by_source")}
                    for v, m in metas.items() if v in variants}
    return od.encode(out)
