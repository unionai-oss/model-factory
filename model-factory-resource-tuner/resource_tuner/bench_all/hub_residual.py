"""Run RightSize Bench's residual trees (G-9) from the Hugging Face Hub.

This file is copied as-is into ``unionai/rightsize-residual-trees`` (``rightsize_residual.py``),
so it depends only on numpy, scikit-learn, skops and huggingface_hub.

    from rightsize_residual import RightSizeResidual

    model = RightSizeResidual.from_pretrained("unionai/rightsize-residual-trees")
    PM, PC, PG = model.probabilities(X, rule_l2, rule_gpu)   # P(cell) per axis
    picks = model.request(X, rule_l2, rule_gpu)               # [n, 3] option indices

The model starts from a rule (rules-sized: the nearest earlier run scaled by input size) and
learns how far the true need sits from it. For each axis, 19 quantile trees predict
log2 need - log2 rule from the scheduler-visible features ``X`` (the dataset's ``features``
config, columns in ``rightsize_config.json["features"]`` order). The residual is shrunk toward
zero on code unlike the training code: ``s = 1 / (1 + kappa * novelty)``, where novelty is the
mean distance to the 10 nearest training rows (features standardized on the training rows)
relative to the 0.9 quantile of the validation rows' distance, minus 1, floored at 0. So on
familiar code the trees decide, and on new code the request falls back to the rule.

``rule_l2`` [n, 3] is log2 of the rule's (memory MiB, cores floored at 0.05, GPU GiB floored
at 0.1) and ``rule_gpu`` [n] whether the rule asks for a GPU: ``resource_tuner.bench_all.g8_g9.rule_log2``
and ``rule_values`` in https://github.com/unionai-oss/model-factory, with the knobs in
``rightsize_config.json["rule_knobs"]``. The request minimizes the expected cost ratio over all
joint requests (the joint-emp tables in ``joint_tables.npz``, one pair per calibration).
"""

from __future__ import annotations

import json
import os

import numpy as np

CONFIG_FILE = "rightsize_config.json"
MODEL_FILE = "model.skops"
INDEX_FILE = "knn_index.npz"
TABLES_FILE = "joint_tables.npz"


def quantiles_to_cell_probs(qs, levels, edges) -> np.ndarray:
    """Predicted quantiles of log2 need -> P(needed cell = j): a piecewise-linear CDF through
    (quantile, level), tails closed 1.5 doublings beyond the outermost quantiles."""
    qs = np.maximum.accumulate(np.asarray(qs, dtype=float))
    x = np.concatenate([[qs[0] - 1.5], qs + np.arange(len(qs)) * 1e-6, [qs[-1] + 1.5]])
    y = np.concatenate([[0.0], levels, [1.0]])
    cdf = np.interp(edges, x, y)
    cdf[-1] = 1.0
    p = np.clip(np.diff(np.concatenate([[0.0], cdf])), 1e-6, None)
    return p / p.sum()


def _normalize(P) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    return P / np.maximum(P.sum(1, keepdims=True), 1e-12)


def expected_ratio(PM, PC, PG, tc, tg) -> np.ndarray:
    PM, PC, PG = _normalize(PM), _normalize(PC), _normalize(PG)
    joint = (PM[:, :, None] * PC[:, None, :]).reshape(len(PM), -1)
    return (PG[:, :1] * (joint @ tc) + PG[:, 1:] @ tg).astype(np.float32)


def decode_joint(PM, PC, PG, tc, tg) -> np.ndarray:
    """The request minimizing the expected cost ratio: [n, 3] (memory, cpu, gpu) option indices."""
    a = np.argmin(expected_ratio(PM, PC, PG, tc, tg), axis=1)
    return np.stack(np.unravel_index(a, (np.shape(PM)[1], np.shape(PC)[1], np.shape(PG)[1])), 1)


class RightSizeResidual:
    def __init__(self, models: dict, config: dict, index: np.ndarray, tables: dict):
        from sklearn.neighbors import NearestNeighbors

        self.models, self.config, self.tables = models, config, tables
        # Fortran order, in the index's dtype, as the benchmark had it (``offline_lofo.knn_dist``
        # column-masks the matrix, which yields a Fortran-ordered copy): float32 mean/std round
        # differently by memory order, enough to move a novelty distance by ~1e-3 and flip requests
        index = np.asfortranarray(index)
        self.mu, sd = index.mean(0), index.std(0)
        self.sd = np.where(sd > config["sd_floor"], sd, 1.0)
        self.nn = NearestNeighbors(n_neighbors=config["knn_k"]).fit((index - self.mu) / self.sd)

    @classmethod
    def from_pretrained(cls, repo_or_path: str, revision: str | None = None) -> RightSizeResidual:
        import skops.io

        path = repo_or_path
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(repo_or_path, revision=revision)
        with open(os.path.join(path, CONFIG_FILE)) as f:
            config = json.load(f)
        mp = os.path.join(path, MODEL_FILE)
        models = skops.io.load(mp, trusted=skops.io.get_untrusted_types(file=mp))
        index = np.load(os.path.join(path, INDEX_FILE))["X_train"]
        t = np.load(os.path.join(path, TABLES_FILE))
        tables = {c: (t[f"tc.{c}"], t[f"tg.{c}"]) for c in config["calibrations"]}
        return cls(models, config, index, tables)

    def knn_distance(self, X) -> np.ndarray:
        # in the index's dtype and order, as the benchmark searched (float32 for k8s-3's v3 features)
        X = np.asfortranarray(np.asarray(X, dtype=self.mu.dtype))
        out = np.empty(len(X))
        for s in range(0, len(X), 8192):
            d, _ = self.nn.kneighbors((X[s:s + 8192] - self.mu) / self.sd)
            out[s:s + 8192] = d.mean(1)
        return out

    def shrinkage(self, X) -> np.ndarray:
        nov = np.maximum(0.0, self.knn_distance(X) / max(self.config["ref"], 1e-9) - 1.0)
        return 1.0 / (1.0 + self.config["kappa"] * nov)

    def probabilities(self, X, rule_l2, rule_gpu) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(PM [n, 17], PC [n, 16], PG [n, 18]; PG[:, 0] is P(no GPU))."""
        X = np.asarray(X, dtype=float)
        Xf = X.astype(np.float32)
        levels = np.asarray(self.config["levels"], dtype=float)
        s = self.shrinkage(X)
        rule_l2 = np.asarray(rule_l2, dtype=float)
        out = []
        for a, k in enumerate(("mem", "cpu", "gpu")):
            Q = np.stack([m.predict(Xf) for m in self.models[k]], 1)
            qa = rule_l2[:, a][:, None] + s[:, None] * Q
            edges = np.asarray(self.config["edges"][a], dtype=float)
            out.append(np.stack([quantiles_to_cell_probs(q, levels, edges) for q in qa]))
        p_gpu = self.models["clf"].predict_proba(Xf)[:, 1]
        p_none = np.clip(s * (1 - p_gpu) + (1 - s) * (1 - np.asarray(rule_gpu, dtype=float)), 0.0, 1.0)
        PG = np.concatenate([p_none[:, None], (1 - p_none)[:, None] * out[2]], 1)
        return out[0], out[1], PG

    def request(self, X, rule_l2, rule_gpu, calibration: str = "k8s-2") -> np.ndarray:
        """The joint-emp request: [n, 3] option indices into ``config["options"]``."""
        return decode_joint(*self.probabilities(X, rule_l2, rule_gpu), *self.tables[calibration])
