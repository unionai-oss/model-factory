# Hugging Face release, k8s-2: staged, pushed, public

Runbook: [docs/huggingface-release.md](../docs/huggingface-release.md). Round 24's only staging run
(rt-hub-k8s-2-stage-3) predates round 25's `stage_pointer` change (validation-chosen read-out and the
decoder in each pointer config), so the k8s-2 core is staged again before the first push. Nothing has
been pushed to the Hub.

## Run ledger

| run | what | outcome |
|---|---|---|
| (GitHub Actions [48168708990](https://github.com/unionai-oss/model-factory/actions/runs/48168708990)) | first launch from the new `hub-release.yml` workflow, mode `stage` | **hung on a browser login** before creating a run; cancelled. `flyte.init_from_config` ignores `FLYTE_API_KEY` (only the CLI reads it). Fixed: `hub_release.py` uses `flyte.init_from_api_key` when the key is set (PR #31) |
| [rt-hub-k8s-2-stage-4](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-stage-4) | stage from a laptop | **aborted** after 18 s. `release` started, but every child (`stage_trees`, `stage_pointer`) was rejected at enqueue: "no queue specified for action ...: neither action.task.queue nor the run spec names one". demo.hosted now requires a queue (runs on 2026-12-05 did not). Fixed: `hub_release.py --queue`, default `default` (the org's queue for every cluster), set on the run spec so every child inherits it (PR #31). A reused run name returns the existing run, so each launch needs a new name |
| [rt-hub-k8s-2-stage-5](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-stage-5) | the same stage with `--queue default`: dataset, trees, every decision-model repo (4 repos x 3 seeds, ablations included) | all 15 stage actions enqueued; `stage_dataset` and all 12 `stage_pointer` **succeeded**. `stage_trees` (the ~1 h refit) was **reclaimed by spot twice** (22:00-22:33, 22:34-23:35 UTC: "terminated in response to imminent node shutdown", then no c5.4xlarge spot capacity); the `release` driver once. Fixed: `stage_trees` and the driver run on demand (`interruptible=False`). A third reclaim followed (attempt 4 started 00:05 UTC, still on the spot code); **aborted** 2026-12-09 as superseded by stage-6 |
| [rt-hub-k8s-2-stage-6](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-stage-6) | the same stage from main after PR #32 (on-demand `stage_trees`) | **succeeded**, 00:14-08:02 UTC 2026-12-09. `stage_dataset` and the 12 `stage_pointer` were cache hits from stage-5; `stage_trees` ran once on demand, no reclaim (most of the 7.8 h was the wait for an on-demand node plus the ~1 h refit). 14 repos staged |
| [peek6-dataset](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-peek6-dataset), [-trees](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-peek6-trees), [-jev](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-peek6-jev), [-rl](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-peek6-rl) | `hub.peek` on stage-6's dataset, trees and both seed-1 pointer folders | review passed, see below |
| [rt-hub-k8s-2-push-1](https://github.com/unionai-oss/model-factory/actions/runs/48332537282) (Actions only) | `mode: push` | **failed before launch**: `invalid_client` / "client not found" from the IdP. The repo secret `DEMO_HOSTED_FLYTE_API_KEY` (set 2026-09-03) holds a key whose client no longer exists; main's deploy CI failed the same way (run 48194107741) |
| [rt-hub-k8s-2-push-2](https://github.com/unionai-oss/model-factory/actions/runs/48335533854) (Actions only) | the same after the secret was replaced | **failed** the same way: the pasted key was not a live demo key (no new key in `flyte get api-key`). A fresh key passed the CI code path locally; set from it directly (`model-factory-gh-actions`, client 403213561653901622) |
| [rt-hub-k8s-2-push-3](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-push-3) ([Actions](https://github.com/unionai-oss/model-factory/actions/runs/48336438807)) | `mode: push`, private | stages all cache hits; **14/14 `push` succeeded**; `make_collection` **failed** with 403 on `/api/collections` |
| [rt-hub-hfdiag-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-hfdiag-1) | `HfApi().whoami()` in a `rt-hub-push` pod (token metadata only) | the token had `collection.write` only on the *user* scope; the `unionai` org scope had repo write but no collection permissions. Fixed on the token's org permissions |
| (Hub) | repos made public | 2026-12-09: the dataset and all five model repos answer anonymously (HTTP 200), `seed-2`/`seed-3` branches included |

## Review of stage-6

- Dataset `release.json`: 64,164 pods, 32,082 runs, 33 families; per split train 36,106, validation 5,036, test 10,190, unseen 12,832 (paper's split table). 4,756 counterfactual pods, 2,189,644 prediction rows, seeds 1-3. Card license CC-BY-4.0.
- Trees `rightsize_config.json`: `refit_matches_published` = 1.0, `n_train` 36,106.
- Pointer configs carry `readout`, `val_regret` and `decoder`. `jev-pointer` seed 1 reads out `decoded` (val regret 17.1% vs argmax 33.7%); `rl-pointer` seed 1 reads out `argmax` (14.1% vs decoded 19.4%). Both cards: inference file reproduced the training run's request on 6 of 6 validation prompts. Model cards Apache-2.0.
- Not yet checked: the 10 seed-2/3 and ablation pointer folders (their stage tasks succeeded; same code path).

Outcome: the k8s-2 core is public. No public "RightSize Bench" collection was listed under `unionai` at the time of writing.

## Findings

1. Any script that launches runs with `flyte.with_runcontext(...)` on demo.hosted now needs a queue
   (`queue="default"`) or its child actions are aborted at enqueue. Only `hub_release.py` is fixed here.
2. Python entrypoints that call `flyte.init_from_config` do not pick up `FLYTE_API_KEY`; CI must use
   `flyte.init_from_api_key` (or the CLI).
3. A spot-reclaimable ~1 h task on demo.hosted can be reclaimed repeatedly (stage-5's refit, 3 times in 2 h); run long, non-resumable stages with `interruptible=False` and accept the on-demand queue.
4. Run names are capped at 30 characters.
5. A fine-grained HF token's collection permissions are per namespace: user-scope `collection.write` does not
   cover the org. Check a token's real scopes with `HfApi().whoami()` from inside the cluster.
6. A Flyte API key can go dead (its client deleted) without any error until first use; CI's deploy jobs were
   already failing on it.
