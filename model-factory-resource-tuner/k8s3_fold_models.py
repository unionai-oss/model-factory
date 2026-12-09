"""Refit the k8s-3 fold trees and G-9 models and publish their fitted state as artifacts.

    uv run python k8s3_fold_models.py <run name>

Reads ``rt3-train-2``'s output (every fold's corpus, ``gbt-dist`` / ``rules-sized`` arm and
``k8s3_g9`` npz) and launches ``fold_models.fit_fold_models``: six on-demand CPU fits (~1 h each)
that publish ``rt3-trees-fold<k>`` and ``rt3-g9-fold<k>`` only when the refit reproduces what
``rt3-train-2`` stored. ``hub_release.py --release k8s-3`` then stages them to the
``k8s3-fold-<k>`` branches of the trees and residual-trees repos. Log every launch (CLAUDE.md).
"""

from __future__ import annotations

import json
import sys

import flyte
import flyte.io

import hub_release  # noqa: F401  (initializes flyte: the repo config, or FLYTE_API_KEY in CI)
from resource_tuner.bench_k8s3.fold_models import fit_fold_models

TRAIN = "research_log/2026-12-04-round-26-k8s3/results/rt3-train-2.json"


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(TRAIN) as f:
        folds = sorted(json.load(f)["folds"], key=lambda x: x["fold"])
    if [f["fold"] for f in folds] != list(range(len(folds))):
        sys.exit("rt3-train-2's folds are not 0..n-1")
    run = flyte.with_runcontext(name=sys.argv[1], queue="default").run(
        fit_fold_models,
        corpora=[flyte.io.File.from_existing_remote(f["corpus"]) for f in folds],
        trees_arms=[flyte.io.Dir.from_existing_remote(f["arms"]["gbt-dist"]) for f in folds],
        rs_arms=[flyte.io.Dir.from_existing_remote(f["arms"]["rules-sized"]) for f in folds],
        g9s=[flyte.io.File.from_existing_remote(f["g9"]) for f in folds])
    print(run.url)


if __name__ == "__main__":
    main()
