"""Round 25 (O-0, O-17): the paper export's ``probs`` and ``overlap`` parts, shaped locally.

``paper_export`` only runs on the cluster, after every arm exists; these pin the
pure functions it calls (``probs_table``, ``probs_summary``, ``variant_threshold``,
``train_overlap``) so a shape error fails here, not after the downloads.
"""

from __future__ import annotations

import json
from random import Random

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench_all import dataset, grid, paper, scoring
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset
from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure


@pytest.fixture(scope="module")
def rows():
    rng = Random(0)
    parts = []
    for ds, fake, n in ((mem_dataset, _mem_measure, 4), (cpu_dataset, _cpu_measure, 4), (gpu_dataset, _gpu_measure, 6)):
        rs = ds.generate_runs(n, seed=1)
        parts.append(ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rs]))
    return dataset.with_k8s(dataset.unify(*parts))


def _dist(rng: np.random.Generator, n: int) -> list[float]:
    p = rng.dirichlet(np.ones(n))
    return [round(float(x), 5) for x in p]


def _records(eval_rows, variant: str, threshold: float, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for r in eval_rows:
        probs = [_dist(rng, grid.N_MEM), _dist(rng, grid.N_CPU), _dist(rng, grid.N_GPU)]
        js = json.dumps(probs)
        m, c, g = paper.decode_probs(js, threshold)
        out.append({"variant": variant, "run_id": r["run_id"], "split": r["split"], "mem_idx": m, "cpu_idx": c,
                    "gpu_idx": g, "probs": js, "raw": ""})
        out.append({"variant": f"{variant}-argmax", "run_id": r["run_id"], "split": r["split"],
                    "mem_idx": int(np.argmax(probs[0])), "cpu_idx": int(np.argmax(probs[1])),
                    "gpu_idx": int(np.argmax(probs[2])), "probs": "", "raw": ""})
    return out


def test_variant_threshold():
    assert paper.variant_threshold("jev-pointer", {"arm": "jev-pointer", "gpu_threshold": 0.8}) == 0.8
    assert paper.variant_threshold("gbt-dist", {"arm": "gbt-dist", "knobs": {"threshold": 0.9}}) == 0.9
    pool = {"arm": "pool", "knobs": {"pool-rl": {"gpu_threshold": 0.3, "w_trees": 0.5}}}
    assert paper.variant_threshold("pool-rl", pool) == 0.3
    gate = {"arm": "gate", "jev-pointer-flyte-adapt-trees": {"gpu_threshold": 0.95}, "signals": {}}
    assert paper.variant_threshold("jev-pointer-flyte-adapt-trees", gate) == 0.95
    assert paper.variant_threshold("gate-knn-q95", gate) is None


def test_probs_table_and_summary(rows):
    usable = [r for r in rows if dataset.usable(r) and r["split"] in ("val", "test", "ood")]
    assert usable and {dataset.platform_of(r) for r in usable} == {"flyte", "k8s"}
    arms = [(_records(usable, "jev-pointer", 0.7, 1), {"arm": "jev-pointer", "gpu_threshold": 0.7}),
            (_records(usable, "pool-x", 0.5, 2), {"arm": "pool", "knobs": {"pool-x": {"gpu_threshold": 0.5}}})]
    # a duplicate report of the same variant is dropped; a run outside the eval rows is ignored
    arms.append((arms[0][0][:2] + [{**arms[0][0][0], "run_id": "nope"}], {"gpu_threshold": 0.1}))
    table = paper.probs_table(usable, arms)
    assert {t["variant"] for t in table} == {"jev-pointer", "pool-x"}  # argmax variants carry no probs
    assert len(table) == 2 * len(usable)
    assert set(table[0]) == set(paper.PROBS_COLS)
    by_id = {r["run_id"]: r for r in usable}
    for t in table[:20]:
        r = by_id[t["run_id"]]
        assert t["cost"] == pytest.approx(scoring.cost(r, t["mem_idx"], t["cpu_idx"], t["gpu_idx"]).cost)
        assert t["min_cost"] == pytest.approx(scoring.min_cost(r)) and t["label_cost"] == pytest.approx(scoring.oracle_cost(r))
    s = paper.probs_summary(table, usable, n_spot=5)
    assert not s["count_mismatch"] and s["no_threshold"] == []
    assert s["decode_match"] == {"jev-pointer": 1.0, "pool-x": 1.0}
    assert len(s["spot"]) == 5 and all(x["stored"] == x["decoded"] for x in s["spot"])
    json.dumps(s)  # inline-serializable


def test_train_overlap(rows):
    n_flyte = sum(1 for r in rows if dataset.usable(r) and r["split"] == "train" and r["platform"] == "flyte")
    o = paper.train_overlap(rows, per_source=2)
    assert set(o["sources"]) == set(dataset.SOURCES)
    for s, v in o["sources"].items():
        assert v["drawn"]["flyte"] <= 2 and v["drawn"]["k8s"] <= 2
        assert 0.0 <= v["k8s_task_in_flyte"] <= 1.0
    full = paper.train_overlap(rows, per_source=0)  # 0: every row; every twin's Flyte run is drawn too
    assert sum(v["drawn"]["flyte"] for v in full["sources"].values()) == n_flyte
    assert all(v["k8s_run_in_flyte"] == 1.0 for v in full["sources"].values() if v["drawn"]["k8s"])
    json.dumps(o)
