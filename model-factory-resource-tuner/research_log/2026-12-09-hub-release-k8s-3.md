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
- Not published: the G-1/G-2/G-8/G-12/G-15 models.
- The k8s-3 tree and G-9 fold models had no saved state, since `rt3-train-2` kept only their read-outs.
  Decision (2026-12-09): refit them deterministically, check each refit against `rt3-train-2`, and
  publish the fitted state as Flyte model artifacts (`rt3-trees-fold<k>`, `rt3-g9-fold<k>`). The Hub
  release reads those artifacts, so every published model has a stored, checked source.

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
| [rt-hub-k8s-3-stage-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-stage-1) | stage only, from the laptop | every stage except `stage_trees` **succeeded**: dataset, decode, k8s3, residual, private, and 18 pointer repos (12 main/seed, 6 fold). Superseded for the pointer repos by stage-2 (Finding 1) |
| [rt-hub-k8s-3-stage-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-stage-2) | stage again with the tie-aware verify (Finding 1): the 18 pointer repos re-run, everything else cache hits | **succeeded**: every stage. Ready to push |
| [rt-hub-k8s-3-pk3-0..17](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-pk3-0) | `hub.peek` on stage-2's 18 pointer folders | every verify prompt is an exact match or a tie: 59 exact + 49 ties of 108. `rl-pointer` seed 3 reads out argmax (6/6); the other 17 read out joint-emp |
| [rt-hub-k8s-3-push-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-push-1) | push stage-2's repos, `--public`, from the laptop (branch code; `main` lacks k8s-3) | **succeeded**: 22 pushes plus the collection, every stage a cache hit. Anonymous check: the dataset and 6 model repos return 200, with tag `k8s-3`; `k8s3-fold-0..2` branches on the decision and RL repos; `rightsize-bench-private-holdout` returns **401** (private); the collection does not list it |
| [rt3-foldfit-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt3-foldfit-1) | `k8s3_fold_models.py`: refit, check and publish the 3 fold trees + 3 fold G-9 models as artifacts | **failed** (Finding 2): fold 1's G-9 refit matched every stored array exactly (max abs 0), but `rightsize_residual.py` reproduced only 88.9% / 89.1% of its requests (kNN off by up to 0.0033). The driver's `gather` then aborted the other five fits |
| [rt3-foldfit-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt3-foldfit-2) | the same, after the float32/memory-order fix; the driver lets every fit finish | **succeeded**: all 6 fits passed and published artifacts `rt3-trees-fold{0,1,2}` and `rt3-g9-fold{0,1,2}` (kind model). Trees refits match 100% of `rt3-train-2`'s requests. G-9 refits: every array max abs 0, the shipped file's kNN max abs 0, joint-emp picks 100% under both calibrations. n_train 43,978 / 43,930 / 43,938; 325 v3 features |
| [rt-hub-k8s-3-stage-3](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-stage-3), [pk4-0..5](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-pk4-0) | stage with the fold models; peek the 6 fold folders | all 6 fold folders correct (files, checks, `revision=` snippets, no H-2 names) |
| [rt-hub-k8s-3-push-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-push-2) | push, `--public`: adds the `k8s3-fold-<k>` branches of the trees and residual-trees repos | **succeeded** after `stage_dataset` (a cache hit) waited ~3 h for an on-demand node ("Insufficient cpu/memory" on all 50 nodes). 28 pushes plus the collection. Anonymous check: `k8s3-fold-0..2` on both repos, `rightsize_config.json` 200 on each; holdout still 401 |
| [GitHub Actions 48552292094](https://github.com/unionai-oss/model-factory/actions/runs/48552292094) (2026-12-10) | release `k8s-3`, `mode: public`, run name `rt-hub-k8s-3-public-1`, from `main` after #36 merged | **failed before launch** (no Flyte run was created): collecting `rsk-k8s-2`'s outputs got 404 on `join_corpora`'s `outputs.pb` in the metadata bucket, though the action is SUCCEEDED and yesterday's push-2 read it. The raw files still resolve via push-2's recorded inputs (Finding 3) |
| [rt-hub-k8s-3-public-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-public-2) ([Actions 48579629115](https://github.com/unionai-oss/model-factory/actions/runs/48579629115), 2026-12-10) | release `k8s-3`, `mode: public`, from `main` after #37, `inputs_from: rt-hub-k8s-3-push-2` (38 arm outputs) | **succeeded** in 3 min 52 s (staging all cache hits). Anonymous check: "RightSize Bench v1" (`unionai/rightsize-bench-v1-6b197cf08cbeee3ffb54729b`) is now **public** with the 7 repos; holdout still **401**; `k8s3-fold-0..2` branches and `k8s-3` tags on trees, residual trees, decision and RL, each fold's `rightsize_config.json` resolves. The duplicate "RightSize Bench" collection is redundant; the user deletes it |
| [peek1-ds](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-peek1-ds), [-res](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-peek1-res), [-priv](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-peek1-priv), [-f0a](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-peek1-f0a), [-f0b](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-peek1-f0b); [peek2-m1..m4, -f1, -f2, -f1b, -f2b](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-peek2-m4) | `hub.peek` on stage-1's folders | review below |
| [rt-hub-k8s-3-diag1-jev](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-diag1-jev), [-flyte](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-3-diag1-flyte) | one-off task: the shipped file's probabilities and joint-emp request vs the arm's, on 12 validation prompts | every disagreement is a tie (Finding 1) |

## Review of stage-1

- Residual repo: `check` has `max_abs_q` 0, `max_abs_p_gpu` 0, `max_abs_knn` 1.6e-10 and
  `picks_match` 1.0 under both calibrations. The refit is exactly `rt-g9-trees-2`.
- Private repo: the runs, measured and pods configs, plus `score.json`. The card opens with "Keep this
  repository private".
- Public folders: none of the seven H-2 family names appears in any public folder. They appear only in
  the private repo. Checked: the dataset card and `release.json`, the residual repo, and all ten
  pointer cards and configs that were peeked.
- Pointer repos: every model's validation picks the `joint-emp` read-out.
  - Fold 0 `jev-pointer`: 9.4% val regret, against 19.7% decoded and 47.7% argmax.
  - Fold 0 `rl-pointer`: 11.5% val regret.
  - The RL card carries the "Not recommended" note.
- Verification of the shipped inference file under joint-emp was low:

  | repo | matching prompts |
  |---|---|
  | main `jev-pointer` | 1/6 |
  | `-flyte` | 0/6 |
  | `-k8s` | 4/6 |
  | fold 0 | 4/6 |
  | fold 1 | 6/6 |
  | fold 2 | 2/6 |

  At k8s-2, the decoded read-out matched 6/6.

## Findings

1. **Joint-emp verify disagreements are ties, not a bug.** diag1 compared 24 prompts on the two worst
   repos (19 disagreements).
   - Each disagreement has exactly the same float32 expected ratio, under the run's probabilities, as
     the run's request (relative gap 0).
   - Per-axis probabilities differ by at most 0.016 (fp32 on CPU vs bf16 on an L4).
   - The other request is nearly always one memory level up. The tables price neighbouring memory levels
     alike, so precision noise flips the argmin.

   A tie rule ("first request within 1e-6") cannot fix this: in the unit test's synthetic tables, the
   benchmark's float32 argmin picks the later of two such requests. So `decode_joint` keeps the
   benchmark's argmin. `stage_pointer` now counts disagreements within `TIE_RTOL` (1e-6) as ties, and
   the card reports them.

2. **The shipped residual file must reproduce float32 novelty in the benchmark's memory order.**
   - k8s-3's v3 feature matrix is float32 (`train_stations.feature_matrix`).
   - `offline_lofo.knn_dist` standardizes a column-masked copy, `X[index][:, cols]`, which is
     **Fortran-ordered**.
   - float32 `mean`/`std` round differently by memory order: about 1e-4 on the standardization,
     enough to move kNN distances by up to 0.0033 and flip 11% of joint-emp requests.
   - At k8s-2 (float64) the same effect is about 1e-16, which is why that check passed.
   - `hub_residual` now builds its index and queries in the index's dtype and in Fortran order.
     `tests/test_fold_models.py` pins exact equality on float32 features.
   - The fit tasks refuse to publish a model whose shipped file does not reproduce the run, which is
     what caught this.

### Finding 3: source runs' output records expire; the collection was duplicated (2026-12-10)

- `hub_release.py` collects its inputs from the outputs of `rsk-k8s-2` and the other source runs. On 2026-12-10
  `rsk-k8s-2/bdrf62hze3eov64062i7c0uwy/0/outputs.pb` (`join_corpora`) was gone from the metadata bucket, so the
  CI release stopped before launching. The previous release run's inputs (`Run.get("rt-hub-k8s-3-push-2").inputs()`)
  still decode to the same `File`/`Dir` paths. Fix: `--inputs-from <run>` (CI input `inputs_from`) reuses them.
- The collection was renamed by hand to "RightSize Bench v1" after the k8s-2 push. `create_collection(exists_ok=True)`
  matches the slug made from the original title, so push-1 created a second, public collection "RightSize Bench"
  (`unionai/rightsize-bench-6b19b8a710cd9a4c7d146f9c`, the 7 public repos). Fix: `COLLECTION_TITLE = "RightSize
  Bench v1"`, and `make_collection` finds the collection by title (creating it only if none exists) and makes it
  public on a public release. The duplicate is left for the user to delete.

