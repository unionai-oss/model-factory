"""Publishing RightSize Bench to the Hugging Face Hub (round 24): ``bench_all.hub``.

What a release rests on: the cheapest-request oracle never costs more than the
label and is never beaten by the label; every published pod row scores with
the repo's simulator unchanged; predictions and the leaderboard agree; the
cards carry valid Hub metadata; and the standalone inference file shipped in
each model repo reproduces the training code's scores.
"""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest
import yaml

import numpy as np

from resource_tuner.bench_all import dataset, hub, hub_cards, hub_pointer, hub_residual, prompting, scoring

from test_bench_all import corpus, tiny_model  # noqa: F401 -- the fake-measured corpus and a tiny Qwen3


@pytest.fixture(scope="module")
def twinned(corpus):  # noqa: F811
    return [r for r in dataset.with_k8s(corpus) if dataset.usable(r)]


def test_cheapest_request_is_never_dearer_than_the_label(twinned):
    for r in twinned:
        m, c, g = scoring.cheapest_action(r)
        assert scoring.min_cost(r) <= scoring.cost(r, *scoring.oracle_action(r)).cost + 1e-12
        if r["source"] != "gpu":
            assert g == 0  # a CPU task's cheapest request has no GPU
        assert scoring.score([r], {r["run_id"]: {"mem_idx": m, "cpu_idx": c, "gpu_idx": g}},
                             oracle="cheapest")["regret"] == pytest.approx(0.0, abs=1e-9)


def test_pod_records_score_unchanged(twinned):
    recs = [hub.pod_record(r) for r in twinned]
    assert {r["platform"] for r in recs} == {"job", "flyte"}
    assert {r["split"] for r in recs} <= {"train", "validation", "test", "unseen"}
    for rec, r in zip(recs, twinned):
        assert rec["prompt_user"] == prompting.user_prompt(r)
        assert (rec["label_memory"] is None) == (r["label_mem"] < 0)
    labels = {r["run_id"]: dict(zip(("mem_idx", "cpu_idx", "gpu_idx"), scoring.oracle_action(r))) for r in twinned}
    assert scoring.score(recs, labels)["regret"] == pytest.approx(scoring.score(twinned, labels)["regret"])


def test_predictions_and_leaderboard_agree(twinned):
    picks = {1: {"rules": {r["run_id"]: scoring.oracle_action(r) for r in twinned},
                 "static": {r["run_id"]: (8, 3, 0) for r in twinned}}}
    preds = hub.predictions_table(twinned, picks)
    assert set(preds["approach"]) == {"rules", "static"}
    board = hub.leaderboard_table(preds)
    for (a, s, p), part in preds.groupby(["approach", "split", "platform"]):
        row = board[(board["approach"] == a) & (board["split"] == s) & (board["platform"] == p)].iloc[0]
        assert row["regret"] == pytest.approx(part["regret"].mean())
    assert (preds["regret"] >= -1e-9).all()


def test_split_files_follow_the_hub_layout(tmp_path, twinned):
    df = pd.DataFrame([hub.pod_record(r) for r in twinned])
    files = hub.write_split_files(df, str(tmp_path), "pods")
    for f in files:
        parts = f.split("/")
        assert parts[:2] == ["data", "pods"] and parts[2] in ("job", "flyte")
        assert parts[3].endswith("-00000-of-00001.parquet")


def _front_matter(card: str) -> dict:
    assert card.startswith("---\n")
    return yaml.safe_load(card.split("---\n")[1])


def test_cards_carry_hub_metadata(twinned):
    preds = hub.predictions_table(twinned, {1: {"gbt-dist": {r["run_id"]: scoring.oracle_action(r) for r in twinned}}})
    board = hub.leaderboard_table(preds)
    files = {"pods": ["data/pods/job/train-00000-of-00001.parquet", "data/pods/flyte/test-00000-of-00001.parquet"],
             "features": ["data/features/job/test-00000-of-00001.parquet"],
             "counterfactual": ["data/counterfactual/test-00000-of-00001.parquet"],
             "predictions": ["data/predictions/test-00000-of-00001.parquet"]}
    stats = {"release": "k8s-2", "pods": 2, "runs": 1, "families": 1, "unseen_families": ["duckdb_sql"],
             "by_split": {"job/train": 1}, "counterfactual_pods": 1, "prediction_rows": len(preds), "seeds": [1],
             "files": files}
    meta = _front_matter(hub_cards.dataset_card(stats, board))
    configs = {c["config_name"]: c for c in meta["configs"]}
    assert configs["pods"]["default"] is True
    assert {"jobs", "flyte_tasks", "features", "counterfactual", "predictions", "leaderboard"} <= set(configs)
    assert [d["split"] for d in configs["pods"]["data_files"]] == ["train", "test"]
    assert meta["license"] == "cc-by-4.0"

    cfg = {"release": "k8s-2", "approach": "rl-pointer", "seed": 1, "base_model": "Qwen/Qwen3-1.7B", "max_len": 3072,
           "keys": list(prompting.KEYS), "temperatures": [1.0, 1.0, 1.0], "train_platforms": "all", "n_train": 10,
           "lora": {"r": 16, "alpha": 32}, "rl": {"k_samples": 16}, "verify": {"checked": 2, "agree": 2}}
    metrics = {"rl-pointer": {"test/job": {"regret": 0.1, "n": 5}}}
    meta = _front_matter(hub_cards.pointer_card(cfg, metrics))
    assert meta["base_model"] == "Qwen/Qwen3-1.7B" and meta["library_name"] == "peft"
    assert meta["model-index"][0]["results"][0]["metrics"][0]["value"] == 10.0
    card = hub_cards.pointer_card(cfg, metrics)
    assert "unionai/rightsize-rl-qwen3-1.7b" in card and "{repo_id}" not in card

    tcfg = {"release": "k8s-2", "features": ["f"] * 209, "levels": [0.05, 0.95], "gpu_threshold": 0.3, "refit_matches_published": 1.0}
    assert _front_matter(hub_cards.trees_card(tcfg, {"gbt-dist": {"test/job": {"regret": 0.2, "n": 3}}}))["library_name"] == "sklearn"


def test_published_inference_file_matches_the_training_code(tiny_model, twinned, tmp_path, monkeypatch):  # noqa: F811
    """Save a tiny decision model the way ``stage_pointer`` does, reload it with
    ``rightsize_pointer.py``, and compare its scores with ``policy.logits``."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer

    from resource_tuner.bench.llm_arms import LORA_TARGETS, TrainConfig
    from resource_tuner.bench_all import policy

    import contextlib

    from resource_tuner.bench_all import policy as policy_mod

    # both sides in fp32 on the CPU, so any difference is the code's, not the precision's
    monkeypatch.setattr(policy_mod, "_device", lambda: "cpu")
    monkeypatch.setattr(policy_mod, "_autocast", contextlib.nullcontext)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(tiny_model)
    base = AutoModel.from_pretrained(tiny_model, dtype=torch.float32)
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, init_lora_weights=False,
                                            task_type="FEATURE_EXTRACTION")).eval()
    head = policy.head_module(model.config.hidden_size, policy.option_offsets(tok)).eval()
    d = tmp_path / "repo"
    model.save_pretrained(d)
    save_file({k: v.contiguous() for k, v in head.state_dict().items()}, os.path.join(d, hub_pointer.HEAD_FILE))
    with open(os.path.join(d, hub_pointer.CONFIG_FILE), "w") as f:
        json.dump({"base_model": tiny_model, "max_len": 3072, "head_dim": 256, "keys": list(prompting.KEYS),
                   "options": [list(o) for o in prompting.OPTIONS], "temperatures": [1.0, 1.0, 1.0]}, f)

    rp = hub_pointer.RightSizePointer.from_pretrained(str(d), device="cpu", dtype=torch.float32)
    cfg = TrainConfig(model_name=tiny_model, head="pointer", bench="all", max_len=3072)
    rows = [twinned[0], twinned[-1]]
    want = policy.logits(tok, model, head, rows, cfg, batch_size=1)
    for i, r in enumerate(rows):
        got = rp.logits(prompting.messages(r))
        for a in range(3):
            np.testing.assert_allclose(got[a], want[a][i], rtol=1e-4, atol=1e-4)
        req = rp.request(prompting.messages(r))
        assert set(req) == set(prompting.KEYS)


# ── release k8s-3: round 25's read-outs, the residual trees, k8s-3, the holdout ──


def _random_probs(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return tuple(rng.dirichlet(np.ones(k) * 0.3, size=n) for k in (17, 16, 18))


@pytest.fixture(scope="module")
def synthetic_tables():
    from resource_tuner.bench_all import offline_decode as od

    tc, tg = od.synthetic_tables()
    return {"tc|k8s-2": tc, "tg|k8s-2": tg}


def test_published_joint_emp_readout_matches_offline_decode(synthetic_tables):
    """``rightsize_pointer.decode_joint`` (torch, one pod) picks what ``offline_decode`` picks (numpy, batched)."""
    import torch

    P = _random_probs(40)
    want = hub.joint_picks(P, synthetic_tables, "k8s-2")
    tc, tg = (torch.from_numpy(synthetic_tables[k]) for k in ("tc|k8s-2", "tg|k8s-2"))
    for i in range(len(want)):
        got = hub_pointer.decode_joint([P[a][i].tolist() for a in range(3)], tc, tg)
        assert got == [int(x) for x in want[i]]


def test_published_residual_file_matches_g9(synthetic_tables):
    """``rightsize_residual.py`` reproduces G-9's distribution and joint-emp request
    (``bench_private.score.g9_probs`` over ``g8_g9.knn``) from the shipped state."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from resource_tuner.bench.arms import DIST_QUANTILES
    from resource_tuner.bench_all import g8_g9, gating
    from resource_tuner.bench_private import score as h2score

    rng = np.random.default_rng(1)
    n_tr, n_ev, F = 120, 30, 6
    X = rng.normal(size=(n_tr + n_ev, F))
    X[:, 0] = 1.0  # a constant feature keeps its unit, as in offline_lofo.knn_dist
    tr, ev = np.arange(n_tr), np.arange(n_tr, n_tr + n_ev)
    levels = np.array(DIST_QUANTILES)
    models = {k: [LinearRegression().fit(X[tr], rng.normal(size=n_tr) + q) for q in levels] for k in ("mem", "cpu", "gpu")}
    models["clf"] = LogisticRegression().fit(X[tr], rng.integers(0, 2, n_tr))
    ref = 2.0
    rule_l2 = rng.normal(size=(n_ev, 3)) + np.array([10.0, 0.0, 2.0])
    rule_gpu = rng.integers(0, 2, n_ev).astype(float)
    Q = [np.stack([m.predict(X[ev].astype(np.float32)) for m in models[k]], 1) for k in ("mem", "cpu", "gpu")]
    t = {"knn": g8_g9.knn(X, tr, ev), "ref": ref, "rule_l2": rule_l2, "rule_gpu": rule_gpu, "Q0": Q[0], "Q1": Q[1],
         "Q2": Q[2], "p_gpu": models["clf"].predict_proba(X[ev].astype(np.float32))[:, 1], "levels": levels}
    want_P = h2score.g9_probs(t)
    cfg = {"levels": list(levels), "edges": [list(e) for e in g8_g9.EDGES], "kappa": h2score.G9_KAPPA, "ref": ref,
           "knn_k": gating.KNN_K, "sd_floor": gating.SD_FLOOR}
    model = hub_residual.RightSizeResidual(models, cfg, X[tr], {"k8s-2": (synthetic_tables["tc|k8s-2"],
                                                                          synthetic_tables["tg|k8s-2"])})
    np.testing.assert_allclose(model.knn_distance(X[ev]), t["knn"], rtol=1e-9)
    got_P = model.probabilities(X[ev], rule_l2, rule_gpu)
    for a in range(3):
        np.testing.assert_allclose(got_P[a], want_P[a], rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(model.request(X[ev], rule_l2, rule_gpu), hub.joint_picks(want_P, synthetic_tables, "k8s-2"))


def test_holdout_is_private_and_not_in_the_collection():
    assert hub.repo_private(hub.PRIVATE_REPO, private=False) is True
    assert hub.repo_private(hub.DATASET_REPO, private=False) is False
    jobs = {"dataset": ("dataset", hub.DATASET_REPO, "main", None), "private": ("dataset", hub.PRIVATE_REPO, "main", None),
            "trees": ("model", hub.MODEL_REPOS["gbt-dist"], "main", None),
            "residual": ("model", hub.RESIDUAL_REPO, "main", None),
            "jev@k8s3-fold-0": ("model", hub.MODEL_REPOS["jev-pointer"], "k8s3-fold-0", None),
            "jev": ("model", hub.MODEL_REPOS["jev-pointer"], "main", None)}
    items = hub.collection_items(jobs)
    assert items[0] == f"dataset:{hub.DATASET_REPO}"
    assert not any(hub.PRIVATE_REPO in i for i in items)
    assert len(items) == len(set(items)) == 4
    card = hub_cards.private_card({"counts": {"runs": 3, "measured": 3, "pods": 6}, "families": ["arrow_scan"]})
    assert _front_matter(card)["configs"][0]["data_files"][0]["split"] == "private"
    assert "Keep this repository private" in card


def test_readout_selection_includes_joint_emp(twinned):
    oracle = {r["run_id"]: scoring.oracle_action(r) for r in twinned}
    static = {r["run_id"]: (16, 15, 0) for r in twinned}
    picks = {"jev-pointer": static, "jev-pointer-argmax": static, "jev-pointer|joint-emp": oracle}
    readout, reg = hub.select_readout(twinned, picks, "jev-pointer")
    assert readout == "joint-emp" and set(reg) == {"joint-emp", "decoded", "argmax"}
    tie = {"jev-pointer": oracle, "jev-pointer-argmax": oracle, "jev-pointer|joint-emp": oracle}
    assert hub.select_readout(twinned, tie, "jev-pointer")[0] == "joint-emp"
    assert hub.select_readout(twinned, {"jev-pointer": oracle}, "jev-pointer")[0] == "decoded"


def test_probs_records_reshape_the_distribution():
    df = pd.DataFrame({"variant": ["gbt-dist"], "run_id": ["a"], "split": ["ood"], "platform": ["k8s"],
                       "source": ["cpu"], "family": ["x"], "staging": [""], "mem_idx": [3], "cpu_idx": [2],
                       "gpu_idx": [0], "cost": [1.0], "attempts": [1], "label_cost": [1.0], "min_cost": [0.9],
                       "threshold": [0.3], "probs": [json.dumps([[0.5, 0.5], [1.0], [0.9, 0.1]])]})
    out = hub.probs_records(df, 2)
    row = out.iloc[0]
    assert (row["seed"], row["split"], row["platform"], row["approach"]) == (2, "unseen", "job", "gbt-dist")
    assert list(row["p_memory"]) == [0.5, 0.5] and list(row["p_gpu"]) == [0.9, 0.1]
    assert "probs" not in out.columns and "cheapest_cost" in out.columns


def test_sim2real_tables_have_hub_friendly_columns():
    d = os.path.join(os.path.dirname(__file__), "..", "research_log", "2026-12-02-round-25-c1-probe")
    for config, csv in hub.SIM2REAL.items():
        df = hub.sim2real_table(pd.read_csv(os.path.join(d, csv)))
        assert len(df) > 0 and not any(":" in c for c in df.columns)


def test_k8s3_report_flattens():
    path = os.path.join(os.path.dirname(__file__), "..", "research_log", "2026-12-04-round-26-k8s3", "results",
                        "rt3-train-2.json")
    with open(path) as f:
        rep = json.load(f)["report"]
    board = hub.k8s3_leaderboard(rep)
    assert {"pooled", "fold0", "stratum:cpu"} <= set(board["scope"])
    assert set(board["calibration"]) == {"k8s-2", "rt-k8sval-3"}
    tests = hub.k8s3_tests(rep)
    primary = tests[tests["scope"] == "primary"]
    assert list(primary["test"]) == ["Q-A", "Q-B", "Q-C"] and primary["confirmed"].all()


def test_dataset_card_lists_the_k8s3_release_configs(twinned):
    preds = pd.concat([hub.predictions_table(twinned, {1: {"g9-trees": {r["run_id"]: scoring.oracle_action(r)
                                                                         for r in twinned}}}, cal)
                       for cal in hub.CALIBRATIONS])
    board = hub.leaderboard_table(preds)
    assert set(board["calibration"]) == set(hub.CALIBRATIONS)
    files = {"pods": ["data/pods/job/train-00000-of-00001.parquet"], "features": [], "counterfactual": [],
             "predictions": ["data/predictions/test-00000-of-00001.parquet"],
             "probs": ["data/probs/test-00000-of-00003.parquet", "data/probs/unseen-00001-of-00003.parquet"]}
    k3 = {"pods": 10, "runs": 5, "families": 33, "folds": {"0": ["cpu:a"]}, "prediction_rows": 7,
          "primary": [{"test": "Q-A", "a": "k8s3:g9-trees", "b": "k8s3:rules-sized", "diff": -0.61, "confirmed": True}],
          "configs": [{"config_name": "k8s3_pods",
                       "data_files": hub_cards.split_files(["data/k8s3_pods/job/heldout-00000-of-00001.parquet"],
                                                           "k8s3_pods")}]}
    stats = {"release": "k8s-3", "pods": 2, "runs": 1, "families": 1, "unseen_families": ["duckdb_sql"],
             "by_split": {"job/train": 1}, "counterfactual_pods": 1, "prediction_rows": len(preds), "seeds": [1],
             "calibrations": list(hub.CALIBRATIONS), "probs_rows": 2, "sim2real": True, "k8s3": k3, "files": files,
             "extra_configs": [{"config_name": "sim2real_pods",
                                "data_files": [{"split": "probe", "path": "data/sim2real_pods/probe-*.parquet"}]},
                               *k3["configs"]]}
    card = hub_cards.dataset_card(stats, board)
    configs = {c["config_name"]: c for c in _front_matter(card)["configs"]}
    assert {"probs", "sim2real_pods", "k8s3_pods"} <= set(configs)
    assert [d["split"] for d in configs["probs"]["data_files"]] == ["test", "unseen"]
    assert configs["k8s3_pods"]["data_files"][0]["split"] == "heldout"
    assert "Two cost models" in card and "k8s-3 addendum" in card and "| Q-A |" in card


def test_fold_tree_cards_point_at_their_branch():
    """The k8s-3 fold trees / residual-trees cards load from branch ``k8s3-fold-<k>`` with v3 features;
    ``main``'s cards do not change."""
    from resource_tuner.bench_k8s3 import features as feat3

    cfg = {"release": "k8s-3", "levels": [0.05, 0.95], "features": feat3.feature_names("v3"), "gpu_threshold": 0.3,
           "refit_matches_published": 1.0, "fold": 2, "n_train": 30000, "heldout_families": ["cpu:a"],
           "kappa": 0.3, "knn_k": 10, "ref_quantile": 0.9, "ref": 2.0, "check": {"picks_match|k8s-2": 1.0}}
    for card in (hub_cards.trees_card(cfg, {}), hub_cards.residual_card(cfg, {})):
        assert 'revision="k8s3-fold-2"' in card and "`k8s3-fold-2`" in card and "cpu:a" in card
    assert '"k8s3_features"' in hub_cards.trees_card(cfg, {})
    main = hub_cards.trees_card({**cfg, "fold": None}, {})
    assert "revision=" not in main and '"features"' in main and "k8s3-fold" not in main
    import inspect

    params = inspect.signature(hub.release.func).parameters
    assert {"k8s3_tree_models", "k8s3_g9_models"} <= set(params)


def test_collection_is_found_by_its_current_title():
    from types import SimpleNamespace as NS

    from resource_tuner.bench_all.hub import COLLECTION_TITLE, find_collection

    cols = [NS(title="Other", slug="unionai/other-1"), NS(title="RightSize Bench", slug="unionai/rightsize-bench-2"),
            NS(title="RightSize Bench v1", slug="unionai/rightsize-bench-1")]
    assert COLLECTION_TITLE == "RightSize Bench v1"
    assert find_collection(cols, COLLECTION_TITLE).slug == "unionai/rightsize-bench-1"
    assert find_collection(cols[:2], COLLECTION_TITLE) is None
