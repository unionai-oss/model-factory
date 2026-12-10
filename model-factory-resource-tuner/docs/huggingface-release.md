# Runbook: publishing RightSize Bench to the Hugging Face Hub

This publishes the benchmark's datasets and models under
[huggingface.co/unionai](https://huggingface.co/unionai), grouped in one
collection. Everything runs on `demo.hosted.unionai.cloud`, because the
corpora, the predictions and the trained adapters live in the cluster's object
store and the laptop cannot read it. The code is in
`resource_tuner/bench_all/hub.py` (tasks and tables), `hub_cards.py` (the
README cards), `hub_pointer.py` (the inference file each model repo ships)
and `hub_release.py` (the driver). Tests: `tests/test_hub.py`.

## Status (2026-12-09)

- **The k8s-2 core is public on the Hub**: the dataset
  [`unionai/rightsize-bench`](https://huggingface.co/datasets/unionai/rightsize-bench)
  and five model repos (trees, decision, RL, and the two ablations; seeds 2
  and 3 on branches `seed-2`/`seed-3`). Staged by `rt-hub-k8s-2-stage-6`,
  pushed by `rt-hub-k8s-2-push-3`, made public on the Hub. See
  `research_log/2026-12-08-hub-release-k8s-2.md`.
- **The k8s-2 core is implemented** end to end (section A below).
- **Release `k8s-3` stages everything else** (2026-12-09): round 25's additions
  (section B), the k8s-3 addendum (section C) and the H-2 holdout as a
  **private** repo (section D). `hub_release.py --release k8s-3`; first staging
  run `rt-hub-k8s-3-stage-1`. Not yet pushed. Log:
  `research_log/2026-12-09-hub-release-k8s-3.md`.
- **Two decisions changed what the release should say.** Round 25 found that
  sampled RL is not a lever: its gain was a decoder artifact (O-12, G-1/G-2).
  It also found that the decision model is best read out by expected cost
  (`joint-emp`). The cards must say both (see "Decisions").

## What gets published

### A. k8s-2 core: implemented (`hub_release.py --release k8s-2`)

| repo | type | contents |
|---|---|---|
| `unionai/rightsize-bench` | dataset | Parquet, one file per split; configs `pods` (default), `jobs`, `flyte_tasks`, `features`, `counterfactual`, `predictions`, `leaderboard`; each approach's tuned settings in `approaches/`; `release.json` |
| `unionai/rightsize-decision-qwen3-1.7b` | model | LoRA adapter (`adapter_model.safetensors`), pointer heads (`decision_head.safetensors`), `rightsize_config.json` (calibration, options, the validation-chosen `readout`, `decoder`), `rightsize_pointer.py`; seed 1 on `main`, seeds 2 and 3 on branches `seed-2`, `seed-3` |
| `unionai/rightsize-rl-qwen3-1.7b` | model | the same layout, for the GRPO-trained model |
| `unionai/rightsize-trees` | model | `model.skops` (the quantile trees and the GPU classifier), `rightsize_config.json` (feature names, quantile levels, threshold) |
| `unionai/rightsize-decision-qwen3-1.7b-job-only`, `-flyte-only` | model | the training-data ablations (skip with `--no-ablations`) |
| collection "RightSize Bench v1" (renamed from "RightSize Bench"; found by title) | collection | the dataset first, then the models |

The splits are `train`, `validation`, `test` and `unseen` (the seven held-out
families). Each push to `main` is tagged with its release (`k8s-2`), and each
branch push is tagged `k8s-2-seed-2` and so on. A later release can then move
`main` while this one stays loadable with `revision="k8s-2"`.

### B. k8s-2 additions from round 25: implemented in release `k8s-3`

The k8s-2 core was pushed (tag `k8s-2`) before these were written, so they
ship in release `k8s-3` (tag `k8s-3` on `main`). How each is staged:

- `stage_decode` builds the joint-emp tables of the validation pods under both
  calibrations and decodes every arm with a distribution (`gbt-dist`, the four
  decision models, `pool-jev-pointer`) by joint-emp, per seed, from the arms'
  own `probs`; G-9's requests come from `rt-g9-trees-2`'s arrays at the frozen
  selection (q 0.9, kappa 0.3). `stage_dataset` adds them to `predictions` and
  costs every request under both calibrations (a `calibration` column).
- `probs` copies `rt-paper-probs-k2s{1,2,3}` (one list column per axis).
- `sim2real_pods`, `_memory`, `_cpu`, `_noise` are the committed probe CSVs
  (`:` in column names becomes `__`); the summary and raw files go under `sim2real/`.
- `stage_residual` refits G-9's final model (deterministic) into
  `unionai/rightsize-residual-trees` with a standalone `rightsize_residual.py`,
  and checks that file against `rt-g9-trees-2` on every evaluated pod.
- `stage_pointer` ships `joint_tables.safetensors` and the read-out validation
  picks among joint-emp, decoded and argmax (ties go to joint-emp).

The original plan, for reference:

| what | where it goes | source | staging needed |
|---|---|---|---|
| **Per-pod decoded probabilities** (O-0): 17 decoded variants × 28,058 val/test/unseen pods per seed; columns per `paper.py` (`variant`, `run_id`, request cells, `cost`, `attempts`, `label_cost`, `min_cost`, `threshold`, `probs`) | dataset config `probs`, split per seed or a `seed` column | artifacts `rt-paper-probs-k2s{1,2,3}` (runs `rt-paper-k2s{1,2,3}-probs`; 476,986 rows, ~32 MB each) | a `stage_probs` task that reads the three artifacts and writes Parquet. It lets anyone re-decode the models (the expected-cost read-outs, the per-axis decoder) without a GPU |
| **Sim-to-real probe** (C-1, `rt-k8sval-3`): 298 rows replayed in 1,293 real pods at five approaches' requests under a ×2 escalation controller; legs a/b/c/g; cgroup peaks; re-measured CPU runs | dataset config `sim2real` (`pods` = c1a, `runs_b`, `runs_c`, `pairs_g`) | already committed: `research_log/2026-12-02-round-25-c1-probe/` (`c1a-pods.csv`, `c1b-runs.csv`, `c1c-runs.csv`, `c1g-pairs.csv`, `c1-summary.json`, raw `rt-k8sval-3-main-2.json.gz`, `rt-k8sval-3-cpu.json.gz`) | small: these are local files, so they can be converted to Parquet locally and uploaded with `upload_folder`. No cluster run is needed |
| **Recalibrated leaderboard** (`scoring.calibration="rt-k8sval-3"`: failure at need/1.06, throttle k = 1.56 / 1.10) | `leaderboard` config gains a `calibration` column (`k8s-2`, `rt-k8sval-3`) | `scoring.py` (default `k8s-2` is byte-identical) | `stage_dataset` scores the leaderboard under both calibrations |
| **Expected-cost read-outs and the residual** in the leaderboard and `predictions`: `gbt-dist\|joint-emp`, `jev-pointer\|joint-emp`, `g9-trees` (6.9% test, 32.2% unseen, the best on test) | `predictions`, `leaderboard`, `approaches/` | O-12 (`offline_decode`), G-9 run `rt-g9-trees-2` (`trees.npz`: per-pod quantiles, kNN distances and rule values for the evaluated rows) | add them to `hub.REPORTED` and to `_picks_of`. G-9's picks come from `trees.npz` plus `score.G9_Q`/kappa |
| **Residual trees model** (G-9: rules-sized × 2^(s(x)·r), r from 19 quantile trees of log2 need − log2 rule, shrunk by kNN novelty) | new model repo `unionai/rightsize-residual-trees` | **no saved model.** `g9_trees` and `k8s3_g9` return predictions only (`Q0..Q2`, `knn`, `ref`); `fit_residual`'s state is discarded | a `stage_residual` task that refits on the same rows (`g8_g9.fit_residual`, deterministic like `stage_trees`) and writes `model.skops`. It also needs the kNN reference matrix (training features, for novelty), the rules-sized knobs, kappa and `ref`, plus a standalone `rightsize_residual.py` (`rule_values` + novelty + residual). Check the refit's picks against `rt-g9-trees-2`'s, as `stage_trees` does |
| **`joint-emp` decoder tables** for the decision models | each decision repo's `rightsize_config.json` | `train_stations.joint_tables` / `offline_decode` (built from validation pods) | `stage_pointer` currently ships `decoder_config()` (the per-axis decoder). Add the `joint-emp` tables and make `hub_pointer.decode` support them, so the shipped inference file can produce the read-out the paper recommends |

Considered and **not planned** (say so in the cards' "related work" line if asked):

- G-1/G-2 post-SFT fine-tunes (`rt-g-g2*`), G-8 mixture-density head
  (`rt-g8-numeric-s1`): negative results, worse than SFT under the
  expected-cost read-out.
- G-12 row-matched Job-only model (`rt-g-g12-s*`): it duplicates the `-job-only` ablation's point.
- G-15 leave-family-out decision models (`rt-g15-train-a2`, `-b2`): five
  models useful only for LOFO studies. If wanted, publish them as one repo,
  `rightsize-decision-qwen3-1.7b-lofo`, with branches `lofo-1`..`lofo-5`; they
  are trained on different data, so they are not revisions of the main model.

### C. k8s-3 addendum (round 26): implemented in release `k8s-3`

Decision (2026-12-09): **fold models as branches** (option 1 below), no new
training. `stage_k8s3` writes the `k8s3_*` dataset configs from `rt3-runs`,
`rt3-measured`, `rt3-corpus`, every fold arm of `rt3-train-2` and its report;
`stage_pointer` stages each fold's decision and RL model (adapter from
`meta.model_dir`, joint-emp tables from the fold's `k8s3_g9` output) to branch
`k8s3-fold-<k>`. **Fold trees and G-9 models** (2026-12-09): `k8s3_cpu_arm` and `k8s3_g9`
kept no fitted state, so `bench_k8s3/fold_models.py` refits them (same code,
rows and v3 features; the fits are deterministic), checks each refit against
`rt3-train-2`'s stored requests and arrays, and publishes the fitted state as
`kind="model"` artifacts `rt3-trees-fold<k>` and `rt3-g9-fold<k>`, but only
when the check passes:

```bash
uv run python k8s3_fold_models.py rt3-foldfit-<n>   # six on-demand CPU fits, ~1 h each
```

`hub_release.py --release k8s-3` reads those artifacts and stages them to
branch `k8s3-fold-<k>` of `rightsize-trees` and `rightsize-residual-trees`
(`--no-fold-trees` skips them).

The original plan, for reference:

k8s-3 adds 33 new families (27 CPU + 6 GPU, agentic/RL/data-systems), 9,795 of
9,900 runs, with a **process-tree memory label** (`ru_maxrss` kept as a
sensitivity) and **v3 features**. It was evaluated as 3 folds over the new
families. Publish it as release `k8s-3`: same repos, new configs, a new tag.

| what | where it goes | source | staging needed |
|---|---|---|---|
| **k8s-3 corpus**: generated runs, measurements, rows in the k8s-2 format with a `fold` column | dataset configs `k8s3_pods`, `k8s3_features` (v3), `k8s3_runs`; tag `k8s-3` | artifacts `rt3-runs`, `rt3-measured`, `rt3-corpus` (published by `rt3-corpus-2`/`-3`; 21 L40S shards lost and accepted) | a `stage_dataset_k8s3` task (or a `release="k8s-3"` branch in `stage_dataset`) for the new label columns, v3 features and folds. Keep the k8s-2 configs unchanged so `revision="k8s-2"` and `main` agree on them |
| **k8s-3 leaderboard** (Q-A/Q-B/Q-C, all 33 held-out families, k8s-2 test and unseen) | `k8s3_leaderboard` config | `rt3-train-2`'s pooled report; committed copy `research_log/2026-12-04-round-26-k8s3/results/rt3-train-2.json` | small: the JSON is local |
| **k8s-3 models**: per fold, the trees (`k8s3_cpu_arm`), G-9 residual (`k8s3_g9`), 1.7B decision model (`k8s3_chunk`×6 → `k8s3_finalize`), RL (`k8s3_rl`), pool and gate | **decision**: see below | `rt3-train-2` outputs. A decision arm dir's `meta.model_dir` points at the adapter, unlike k8s-2 arm dirs, which hold it | `hub_release.py`'s `RUNS` assumes one run per seed with k8s-2 arm tasks. k8s-3 needs its own collector: one run, three folds, task names `k8s3_*`, and `stage_pointer` following `meta.model_dir` (the same gap that blocked the H-2 second look) |

**No k8s-3 model was trained on all 33 families.** Each fold model holds out
a third of them, and that is what the paper evaluates. The options:

1. Publish the fold models as branches `k8s3-fold-1`..`-3` of the existing
   repos, with `main` staying on k8s-2. This is faithful to the paper and needs
   no new training.
2. Train one final model per approach on all k8s-2 + k8s-3 families and put it
   on `main` under tag `k8s-3`. That model is the most useful one, but nothing
   evaluated it. It is a new experiment (cluster time, a research-log entry),
   and its card must say it is unevaluated beyond the folds.

Whichever you choose, each k8s-3 card must state round 26's finding 4: k8s-3
trees **double their regret on k8s-2's unseen families** (60.1 → 122.1). It
also must not claim the residual trees improved with more families (+0.8,
level).

### D. Private only

- **The H-2 private holdout** (`rt-private-runs`, `rt-private-measured`,
  `rt-private-corpus`, `rt-private-score`): seven sealed CPU families. The paper
  says they "will not be released; their scorer returns only aggregates". Their
  pre-registered second look, with the k8s-3 fold models, has not run yet.
  Making them public, or training any model on them, ends the holdout.
  Decision (2026-12-09): stored on the Hub as the **private** dataset
  `unionai/rightsize-bench-private-holdout` (`stage_private`). `hub.repo_private`
  forces it private even in `mode: public`, and `hub.collection_items` keeps it
  out of the collection (`tests/test_hub.py`). Every `unionai` member can read a
  private org repo; restrict it with a resource group if that is too wide.
  **Never flip it public in the Hub UI**, and leave it out of step 4 below.
- Pilots (`rt-private-pilot-*`, `rt3-pilot-*`): not part of any release.

## Conventions

From the Hub's dataset and model card guides:

- Parquet data files named `<split>-00000-of-00001.parquet`, declared under
  `configs:` in the card's YAML. The dataset viewer and `load_dataset` read
  them without a loading script.
- One concept per repo, and related repos grouped in a collection. Seeds and
  folds of one recipe are revisions of one model (branches), not separate
  repos. Models trained on different data (ablations, LOFO) get separate repos.
- Weights in `safetensors`; scikit-learn models in `skops`, never pickle.
- Model cards declare `base_model`, `library_name`, `datasets`, `license`,
  `pipeline_tag` and a `model-index` with the benchmark's regret. The Hub then
  links each model to its base model and to the dataset.
- Repos are created private, reviewed, then made public.

## Decisions to confirm before the first public push

- **Licenses.** The cards say CC-BY-4.0 for the dataset and Apache-2.0 for the
  models (the base model, Qwen3-1.7B, is Apache-2.0). Change `license:` in
  `hub_cards.py` if Union wants something else.
- **Which round-25 additions ship with `k8s-2`** (section B). The recommended
  minimum is `probs`, `sim2real`, the recalibrated leaderboard and
  `rightsize-residual-trees`. G-9 is the approach that beat the rule on new code
  (H-2, k8s-3 Q-A).
- **The RL repo.** Sampled RL is no longer part of the method (paper §results:
  "Sampled RL is therefore not part of the method"). Either publish it so that
  the paper's numbers can be reproduced, with a card that says it is not
  recommended over the decision model read by expected cost, or drop it (and
  update the paper's release section).
- **Read-out in the decision-model cards.** Lead with `joint-emp`
  expected-cost decoding, not argmax.
- **Ablations.** Two extra model repos. Drop them with `--no-ablations`.
- **k8s-3 models:** fold branches or a final all-family model (section C).
- **arXiv.** When the paper has an ID, add it to the cards (see below).

## Prerequisites (once)

1. Be a member of the `unionai` org on huggingface.co with write access.
2. Create a fine-grained access token at
   <https://huggingface.co/settings/tokens>. Under **Org permissions**, for
   the `unionai` entry, tick repository write **and "Write access to all
   collections"**. The collection boxes under *User permissions* only cover
   your personal namespace: with those alone every push succeeds and
   `make_collection` fails with 403 on `/api/collections`. A read token, such
   as the cluster's existing `HUGGINGFACE_TOKEN`, cannot push.
3. Store it as a Flyte secret in the project:

   ```bash
   cd model-factory-resource-tuner
   uv run flyte --config .flyte/config.yaml create secret HF_UNIONAI_WRITE_TOKEN \
       --project resource-tuner-model-factory --domain development
   # paste the token when prompted
   ```

   Only the `rt-hub-push` tasks mount it. Staging never sees it.
4. To run releases from GitHub Actions (below), set up the repo once:
   - The repo secret `DEMO_HOSTED_FLYTE_API_KEY` must hold a live demo.hosted
     API key (CI's deploy jobs use it too). `invalid_client` / "client not
     found" means the key's client no longer exists: create one with
     `uv run flyte create api-key --name model-factory-gh-actions`, check it
     appears in `uv run flyte get api-key`, and set the secret. The CLI wraps
     the printed key across several lines inside a box; join them and copy
     only the value inside the quotes.
   - Create an environment named `huggingface` (Settings → Environments),
     with **required reviewers** and deployments restricted to `main`. Every
     upload waits for that approval.
   - No Hugging Face token goes into GitHub. The upload runs in the cluster
     with the Flyte secret from step 3.

## Running it from GitHub Actions

`.github/workflows/hub-release.yml` runs steps 1, 3 and 4 below from the
Actions tab ("Hugging Face release" → "Run workflow"). Its inputs are
`release`, `mode` (`stage`, `push` or `public`), `name` (the Flyte run name),
`ablations` and `wait`. The workflow is manual only: a release is an
experiment, so it never runs on a push.

- Each run first runs `tests/test_hub.py`, then calls
  `.github/scripts/hub-release.sh`, which calls `hub_release.py`.
- `stage` runs without approval. `push` and `public` run in the `huggingface`
  environment, so a reviewer approves the upload after checking the staged
  repos (step 2).
- By default the job returns once the run is launched (`--no-wait`). The job
  summary links the Flyte run; follow it in the console. Set `wait` to print
  the release summary (repo dirs, commit URLs) in the job summary instead.
  Staging takes about 4 hours, and a GitHub job stops at 6.
- Only one release runs at a time per `release`.
- The research-log entry is still written by hand, from the run link in the
  job summary.

A new release (k8s-3) also needs its key added to the workflow's `release`
choices.

The run outputs `hub_release.py` collects can expire: on 2026-12-10
`rsk-k8s-2`'s `join_corpora` `outputs.pb` was gone, so collecting failed
before launch. Set `inputs_from` (`--inputs-from <run>`) to a previous release
run of the same release, e.g. `rt-hub-k8s-3-push-2`: the new run reuses its
inputs, and the staging tasks cache-hit as before.

## 0. Implement the staging code for sections B and C (done: release `k8s-3`)

Write the staging code for whichever items you confirmed. Each one gets a test
in `tests/test_hub.py`. For the residual and k8s-3 pointer stages, pin the
cross-module call shapes with a local test that calls the station body itself,
not a re-implementation of it. rt3-train-1 failed because its test
re-implemented the station. The local-file items (`sim2real`, the k8s-3
leaderboard) can be uploaded from the laptop with `HfApi().upload_folder`
into the staged dataset folder's layout. Run `hub_cards.py` on them so the
dataset card's `configs:` lists them.

## 1. Stage (dry run)

```bash
cd model-factory-resource-tuner
uv run python -u hub_release.py --release k8s-2 --name rt-hub-k8s-2-stage-<n>
```

Run it unbuffered and never pipe it through `tail`: stage-1 sat invisible for
45 minutes that way. The driver finds the release's three training runs
(`RUNS` in `hub_release.py`: `rsk-k8s-2`, `-s2`, `-s3`), collects their
corpus and arm outputs, and launches `hub.release` with `push_to_hub=False`.
That fans out:

- `stage_dataset`: every usable pod, the 209 tree features, the counterfactual
  renditions, every reported approach's request and cost per seed, the
  leaderboard and the card. About an hour on 8 CPUs.
- `stage_trees`: refits the trees on the same rows (the fit is deterministic)
  and checks the refit against the published requests. The card reports the
  match rate, which should be 100%.
- `stage_pointer`, once per decision model and seed: converts the head to
  safetensors, writes the config and card, then loads the repo with its own
  `rightsize_pointer.py` on CPU. It checks the requests on 6 validation
  prompts, under the read-out validation chose, against the training run's.
  The run used bf16 on an L4, so a near-tie can flip; 5 or 6 of 6 is expected.
- (once written) `stage_probs`, `stage_residual`.

Every hub environment is `interruptible` (spot): the on-demand pools could
not admit stage-2. Spot reclaims and retries are normal; stage-3 took
3 h 41 min, set by the trees refit. The driver prints a JSON summary with each
repo's staged directory.

For k8s-3 (after its collector exists):

```bash
uv run python -u hub_release.py --release k8s-3 --name rt-hub-k8s-3-stage-<n>
```

## 2. Review what was staged

From the run's page in the Union console, open each `stage_*` action's
output and check:

- `README.md` renders, and its numbers look like the paper's. The leaderboard
  is regret against the cheapest request, seed 1, both calibrations.
- `release.json` (dataset): pod counts per split and pod type match the
  paper's split table (36,106 / 5,036 / 10,190 / 12,832 pods; 64,164 in all).
- `rightsize_config.json` (trees): `refit_matches_published` is 1.0.
- The pointer configs carry `readout`, `val_regret` and `decoder`; each card's
  verification line reads 5 or 6 of 6.
- `probs`: 476,986 rows per seed, 17 variants.
- `sim2real`: 1,293 pods; the summary matches `c1-summary.json`.
- Residual trees: the refit's picks match `rt-g9-trees-2`'s; test regret 6.9%,
  unseen 32.2% (seed 1).
- k8s-3: 9,795 runs; no H-2 family name appears anywhere (`grep` the staged
  folders for `arrow_scan`, `polars_join`, `sqlite_query`, `sparse_cooccur`,
  `shm_reduce`, `stream_compress`, `fft_filter`).

`hub.peek` on a staged folder lists its files and prints the cards and configs
(round 24 used `rt-hub-k8s-2-peek-*`).

## 3. Push, private

```bash
uv run python -u hub_release.py --release k8s-2 --push --name rt-hub-k8s-2-push-<n>
```

The staging tasks cache-hit, so this only uploads. `main` is pushed before the
seed branches. The summary has each commit URL and the collection URL.

Check on the Hub, signed in as an org member:

- The dataset viewer shows every config and split.
- `load_dataset("unionai/rightsize-bench", "jobs", split="test")` works, and
  so does each new config (`probs`, `sim2real`, and the `k8s3_*` configs after
  k8s-3).
- Each model card's metadata panel shows the base model and the dataset, and
  the evaluation results come from the `model-index`.
- `rightsize_pointer.py` (and `rightsize_residual.py`) run from the card's
  snippet on one prompt.

Push k8s-3 the same way (`--release k8s-3`) after k8s-2 is checked, so that
`main` moves only once the `k8s-2` tag exists.

## 4. Make it public

```bash
uv run python hub_release.py --release k8s-2 --push --public --name rt-hub-k8s-2-public-<n>
```

`create_repo(..., exist_ok=True)` does not change an existing repo's
visibility. For repos that already exist, flip them in each repo's settings,
or run:

```python
from huggingface_hub import HfApi
api = HfApi()
for repo, kind in [("unionai/rightsize-bench", "dataset"), ("unionai/rightsize-decision-qwen3-1.7b", "model"),
                   ("unionai/rightsize-rl-qwen3-1.7b", "model"), ("unionai/rightsize-trees", "model"),
                   ("unionai/rightsize-residual-trees", "model"),
                   ("unionai/rightsize-decision-qwen3-1.7b-job-only", "model"),
                   ("unionai/rightsize-decision-qwen3-1.7b-flyte-only", "model")]:
    api.update_repo_settings(repo, repo_type=kind, private=False)
```

Then make the collection public from its page. Drop any repo you chose not to
publish from that list. **Never add `unionai/rightsize-bench-private-holdout`
to it**: `--public` leaves that repo private on its own.

For release `k8s-3`, the same command with `--release k8s-3` (CI: `release:
k8s-3`, `mode: public`). `--no-additions`, `--no-k8s3` and `--no-private` drop
sections B, C and D from a run.

Once the repos are public, update the paper's release section ("staged but
not yet public") and its runs table entry for `rt-hub-k8s-2-*`. Also check
`benchmarks/README.md`'s Hugging Face link.

## 5. After the paper is on arXiv

Add `arxiv:<id>` to each card's `tags` and the paper's URL to the citation in
`hub_cards.py`, then add the paper to the collection
(`add_collection_item(slug, "<id>", "paper")`). Re-push. The Hub then links
the dataset and models from the paper's page.

## A new release

Add the release's runs to `RUNS` (or, for a fold-structured release like
k8s-3, its collector), then repeat the steps above. Each release is tagged, so
`main` moves and older releases stay loadable by tag. If a release's schema
changes, say so in the dataset card's changelog. k8s-3 changes the memory
label definition (process tree) and the feature set (v3), so it needs a
changelog entry.

## Rolling back

Every push is a commit, and every release is a tag. The Hub has no revert
call. To roll `main` back, download the previous tag
(`snapshot_download(repo, revision="<tag>")`) and upload that folder to `main`
with `upload_folder(..., delete_patterns="*")`. Delete a bad seed or fold
branch with `HfApi().delete_branch`. Deleting a repo breaks every link to it;
make it private instead.

## Research log

A staging or push run is an experiment like any other. Log it in
`research_log/` with its console URL and what it published, including any
refit (residual trees) or new training (a final k8s-3 model).
