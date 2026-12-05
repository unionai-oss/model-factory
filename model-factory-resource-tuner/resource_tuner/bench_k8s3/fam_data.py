"""Data / ML / systems families (CPU).

The design (r4 §3) lists sixteen: ``xgboost_hist``, ``malloc_arenas`` (pilot-gated), ``fork_cow``,
``blas_oversub``, ``onehot_expand``, ``record_linkage``, ``minhash_dedup``, ``xml_parse``,
``excel_io``, ``partitioned_write``, ``seq_align``, ``kmer_count``, ``hash_pipeline``,
``perseries_fit``, ``montecarlo_risk``, ``kdtree_pairs``; reserves ``lightgbm_train``,
``des_simulation``, ``memo_cache``. ``xgboost_hist`` is the reference implementation.

``xgboost_hist`` (quantile_sketch): gradient-boosted trees with the ``hist`` method on a Parquet
table. Memory is the DataFrame, its ``to_numpy`` copy (float32 or float64; the frame released
or not), and the training matrix: a ``DMatrix`` holds the values, a ``QuantileDMatrix`` (and the
scikit-learn API, which builds one) only the quantized bins, one byte a cell up to 256 bins and
two above; plus per-node gradient histograms (features x bins, more nodes with depth and
``lossguide``) per thread. CPU: OpenMP threads, declared as ``n_jobs=k`` (scikit-learn API) or an
``OMP_NUM_THREADS`` preamble (native API), both forms ``declared_pools`` reads; xgboost would
otherwise inherit the harness's floor of 1. ``max_bin`` goes to both the quantized matrix and the
booster (xgboost 3.4 raises on a mismatch). The Parquet file's codec varies, so on-disk size is
not in-memory size (A-M4); some features carry nulls (xgboost's missing values).
"""

from __future__ import annotations

from random import Random

from .kit import POOLS, Family, budget, col, gib, log_uniform, loop, table


def _xgboost_hist_estimate(k: dict) -> float:
    cells = k["rows"] * k["n_feat"]
    frame = cells * 4 * (0 if k["release"] else 1)
    x = cells * (4 if k["dtype"] == "float32" else 8)
    matrix = cells * 4.5 if k["mode"] == "dmatrix" else cells * (1 if k["max_bin"] <= 256 else 2)
    hist = k["threads"] * (2 ** min(k["depth"], 10)) * k["n_feat"] * k["max_bin"] * 16
    return gib(max(frame + x, x + matrix) + hist) + 0.3


def _xgboost_hist(rng: Random) -> dict:
    k = rng.choice(POOLS)
    rows = int(log_uniform(rng, 1e5, 1.5e6))
    n_feat = rng.choice([8, 16, 32, 48])
    dtype = rng.choice(["float32", "float64"])
    mode = rng.choice(["sklearn", "dmatrix", "quantile", "quantile"])
    depth = rng.choice([4, 6, 8, 10])
    max_bin = rng.choice([64, 256, 1024])
    rounds = rng.choice([10, 20, 40])
    policy = rng.choice(["depthwise", "depthwise", "lossguide"])
    release = rng.random() < 0.5
    codec = rng.choice(["snappy", "zstd", "none"])
    null_frac = rng.choice([0.0, 0.0, 0.05, 0.3])
    cols = [col(f"f{i}", "f32", **({"null_frac": null_frac} if null_frac and i % 2 else {})) for i in range(n_feat)]
    cols.append(col("label", "f32"))
    body = [budget(rng), "df = pd.read_parquet(train_path)",
            f'X = df.drop(columns="label").to_numpy(dtype=np.{dtype})', 'y = df["label"].to_numpy()']
    if release:
        body.append("del df")
    if mode == "sklearn":
        body.append(f'model = xgb.XGBRegressor(tree_method="hist", max_depth={depth}, max_bin={max_bin}, '
                    f'n_estimators={rounds}, grow_policy="{policy}", n_jobs={k})')
        work = ["model.fit(X, y)"]
        preamble = ""
    else:
        body.append("dtrain = xgb.DMatrix(X, label=y)" if mode == "dmatrix"
                    else f"dtrain = xgb.QuantileDMatrix(X, label=y, max_bin={max_bin})")
        body.append(f'params = {{"tree_method": "hist", "max_depth": {depth}, "max_bin": {max_bin}, '
                    f'"grow_policy": "{policy}", "objective": "reg:squarederror"}}')
        work = [f"booster = xgb.train(params, dtrain, num_boost_round={rounds})"]
        preamble = f'import os\nos.environ["OMP_NUM_THREADS"] = "{k}"'
    body += loop(work) + ['return {"passes": passes}']
    knobs = {"threads": k, "rows": rows, "n_feat": n_feat, "dtype": dtype, "mode": mode, "depth": depth,
             "max_bin": max_bin, "rounds": rounds, "policy": policy, "release": release, "codec": codec,
             "null_frac": null_frac}
    return {"imports": "import os\nimport time\nimport numpy as np\nimport pandas as pd\nimport xgboost as xgb",
            "preamble": preamble, "body": "\n".join(body),
            "inputs": [table("train", "parquet", rows, cols, codec=codec)], "knobs": knobs}


FAMILIES: tuple[Family, ...] = (
    Family("xgboost_hist", "quantile_sketch", _xgboost_hist, ("xgboost", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="data", process_tree=False, novelty="new_library", estimate=_xgboost_hist_estimate),
)
