"""k8s-3 fold models (``bench_k8s3.fold_models``): call shapes and the published residual config."""

import inspect
import json
import os

import numpy as np
import pandas as pd
import pytest

from resource_tuner.bench.arms import DIST_QUANTILES
from resource_tuner.bench_all import g8_g9, hub, hub_residual
from resource_tuner.bench_all import offline_decode as od
from resource_tuner.bench_k8s3 import fold_models as fm
from resource_tuner.bench_k8s3 import train_stations as ts
from resource_tuner.bench_private import score as h2score


def test_station_call_shapes():
    """The fits call the round-26 helpers positionally; pin those signatures."""
    assert list(inspect.signature(ts.fit_predict_gbt).parameters)[:5] == ["train_rows", "val", "ev", "version", "workers"]
    assert list(inspect.signature(ts.g9_arrays).parameters) == ["train_rows", "val", "ev", "rs_knobs", "version",
                                                                 "workers", "log", "keep"]
    assert fm.TREES.format(fold=2) == "rt3-trees-fold2" and fm.G9.format(fold=0) == "rt3-g9-fold0"


def test_picks_agreement():
    pub = pd.DataFrame({"variant": ["gbt-dist", "gbt-dist", "gbt-dist-argmax"], "run_id": ["a", "b", "a"],
                        "mem_idx": [1, 2, 9], "cpu_idx": [0, 0, 9], "gpu_idx": [0, 1, 9]})
    refit = {"a": {"mem_idx": 1, "cpu_idx": 0, "gpu_idx": 0}, "b": {"mem_idx": 2, "cpu_idx": 0, "gpu_idx": 0}}
    assert fm.picks_agreement(refit, pub, "gbt-dist") == (1, 2)


@pytest.fixture(scope="module")
def g9_fold(tmp_path_factory):
    """A small G-9 fit (linear stand-ins for the trees) in rt3-train-2's array layout, and its residual repo dir."""
    skops_io = pytest.importorskip("skops.io")  # the hub image's; not a project dependency
    from sklearn.linear_model import LinearRegression, LogisticRegression

    rng = np.random.default_rng(2)
    n_tr, n_ev = 150, 40
    F = len(fm.feat3.feature_names(fm.FEATURES))
    # float32 with near-constant columns, as ``train_stations.feature_matrix`` builds v3 features
    X = (rng.normal(size=(n_tr + n_ev, F)) * rng.choice([1e-4, 1.0, 1e3], size=F) + 50.0).astype(np.float32)
    tr, ev = np.arange(n_tr), np.arange(n_tr, n_tr + n_ev)
    levels = np.array(DIST_QUANTILES)
    st = {k: [LinearRegression().fit(X[tr], rng.normal(size=n_tr) + q) for q in levels] for k in ("mem", "cpu", "gpu")}
    st["clf"] = LogisticRegression(max_iter=500).fit(X[tr], rng.integers(0, 2, n_tr))
    Q, pg = g8_g9.predict_residual({**st, "levels": levels}, X[ev])
    t = {"run_id": np.array([f"r{i}" for i in ev]), "rule_l2": rng.normal(size=(n_ev, 3)) + [10.0, 0.0, 2.0],
         "rule_gpu": rng.integers(0, 2, n_ev).astype(float), "rule": np.zeros((n_ev, 3)), "Q0": Q[0], "Q1": Q[1],
         "Q2": Q[2], "p_gpu": pg, "knn": g8_g9.knn(X, tr, ev), "ref": np.array(3.0), "levels": levels}
    tc, tg = od.synthetic_tables()
    tables = {f"tc|{c}": tc for c in h2score.CALIBRATIONS} | {f"tg|{c}": tg for c in h2score.CALIBRATIONS}
    root = tmp_path_factory.mktemp("g9fold")
    skops_io.dump({k: st[k] for k in ("clf", "mem", "cpu", "gpu")}, os.path.join(root, hub_residual.MODEL_FILE))
    np.savez_compressed(os.path.join(root, hub_residual.INDEX_FILE), X_train=X[tr])
    np.savez_compressed(os.path.join(root, hub_residual.TABLES_FILE), **{f"{k[:2]}.{k[3:]}": v for k, v in tables.items()})
    with open(os.path.join(root, hub_residual.CONFIG_FILE), "w") as f:
        json.dump(fm.residual_config(t, {"k": 1}, 0, ["cpu:x"], n_tr), f, default=float)
    return root, t, tables, X[ev], {"state": st, "X_train": X[tr], "X_eval": X[ev]}


def test_fold_residual_repo_reproduces_rt3_requests(g9_fold):
    """What ``fit_fold_g9`` writes loads with the shipped ``rightsize_residual.py`` and reproduces the
    joint-emp requests ``rt3-train-2`` would make from its arrays, under every calibration."""
    root, t, tables, X_ev, _keep = g9_fold
    model = hub_residual.RightSizeResidual.from_pretrained(str(root))
    np.testing.assert_array_equal(model.knn_distance(X_ev), t["knn"])  # exactly: float32 like the run
    P = h2score.g9_probs(t)
    for cal in h2score.CALIBRATIONS:
        want = hub.joint_picks(P, tables, cal)
        np.testing.assert_array_equal(model.request(X_ev, t["rule_l2"], t["rule_gpu"], cal), want)
    assert model.config["fold"] == 0 and model.config["features_version"] == "v3"


def test_g9_check(g9_fold):
    _root, t, _tables, _X, keep = g9_fold
    c = fm.g9_check(t, keep, dict(t))
    assert all(v == 0.0 for k, v in c.items() if k.startswith("max_abs")) and c["n_eval"] == len(t["run_id"])
    with pytest.raises(ValueError):
        fm.g9_check(t, keep, {**t, "run_id": t["run_id"][::-1]})
