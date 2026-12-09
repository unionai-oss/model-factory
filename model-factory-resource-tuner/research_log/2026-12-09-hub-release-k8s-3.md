# Hugging Face release, k8s-3: everything else, the H-2 holdout private

Runbook: [docs/huggingface-release.md](../docs/huggingface-release.md) (sections B, C, D). After the
k8s-2 core went public ([hub-release-k8s-2](2026-12-08-hub-release-k8s-2.md)), release `k8s-3` adds
round 25's additions, the k8s-3 addendum, and the H-2 private holdout as a **private** Hub dataset.
No new training: every model is an existing run's output.

## Decisions (2026-12-09)

- k8s-3 fold models (decision and RL, folds 0-2) go to branches `k8s3-fold-<k>` of the existing
  `rightsize-decision-qwen3-1.7b` and `rightsize-rl-qwen3-1.7b` repos. The RL card says it is not
  recommended over the decision model.
- The H-2 holdout (`rt-private-*`) goes to `unionai/rightsize-bench-private-holdout`.
  - `hub.repo_private` keeps it private in every mode.
  - `hub.collection_items` keeps it out of the collection.
  - `test_holdout_is_private_and_not_in_the_collection` pins both.
  - Any `unionai` org member can read it.
- Not published, since there is no fitted state to ship (refits would be needed):
  - the k8s-3 tree and G-9 fold models;
  - the G-1/G-2/G-8/G-12/G-15 models.

## Code changes (commit 52ab7b8)

- `bench_all/hub.py`:
  - `stage_decode`: joint-emp tables under both calibrations, and the joint-emp picks for every
    arm with a distribution plus G-9.
  - `stage_residual`: G-9's refit, checked against `rt-g9-trees-2`.
  - `stage_k8s3`: the `k8s3_*` configs.
  - `stage_private`.
  - Fold pointers in `stage_pointer`.
  - The `probs` and `sim2real_*` configs.
  - A `calibration` column on `predictions`.
- `bench_all/hub_residual.py`: the standalone `rightsize_residual.py` that the residual repo ships.
- `bench_all/hub_pointer.py`: a `joint-emp` read-out from `joint_tables.safetensors`.
- `bench_all/hub_cards.py`: the "Two cost models" and "k8s-3 addendum" sections, plus the residual
  and private cards.
- `hub_release.py --release k8s-3`, with `--no-additions`, `--no-k8s3` and `--no-private`. The
  workflow accepts `release: k8s-3`.

## Run ledger

| run | what | outcome |
|---|---|---|
| [rt-hub-uploadtest-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-uploadtest-1) | checks that a local `File`/`Dir` passed to a remote run uploads (the sim2real CSVs and `rt3-train-2.json` are committed files) | succeeded |
| [rt-hub-k8s-3-stage-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-stage-1) | stage only, from the laptop | running. `stage_k8s3` succeeded. `stage_decode` is running. The 6 fold `stage_pointer`, `stage_private` and `stage_trees` are waiting for resources |

## Findings

(pending the stage review)
