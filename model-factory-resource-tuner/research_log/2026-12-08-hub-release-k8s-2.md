# Hugging Face release, k8s-2: staging again

Runbook: [docs/huggingface-release.md](../docs/huggingface-release.md). Round 24's only staging run
(rt-hub-k8s-2-stage-3) predates round 25's `stage_pointer` change (validation-chosen read-out and the
decoder in each pointer config), so the k8s-2 core is staged again before the first push. Nothing has
been pushed to the Hub.

## Run ledger

| run | what | outcome |
|---|---|---|
| (GitHub Actions [48168708990](https://github.com/unionai-oss/model-factory/actions/runs/48168708990)) | first launch from the new `hub-release.yml` workflow, mode `stage` | **hung on a browser login** before creating a run; cancelled. `flyte.init_from_config` ignores `FLYTE_API_KEY` (only the CLI reads it). Fixed: `hub_release.py` uses `flyte.init_from_api_key` when the key is set (PR #31) |
| [rt-hub-k8s-2-stage-4](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-stage-4) | stage from a laptop | **aborted** after 18 s. `release` started, but every child (`stage_trees`, `stage_pointer`) was rejected at enqueue: "no queue specified for action ...: neither action.task.queue nor the run spec names one". demo.hosted now requires a queue (runs on 2026-12-05 did not). Fixed: `hub_release.py --queue`, default `default` (the org's queue for every cluster), set on the run spec so every child inherits it (PR #31). A reused run name returns the existing run, so each launch needs a new name |
| [rt-hub-k8s-2-stage-5](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-hub-k8s-2-stage-5) | the same stage with `--queue default`: dataset, trees, every decision-model repo (4 repos x 3 seeds, ablations included) | all 15 stage actions enqueued; `stage_dataset` and all 12 `stage_pointer` **succeeded**. `stage_trees` (the ~1 h refit) was **reclaimed by spot twice** (22:00-22:33, 22:34-23:35 UTC: "terminated in response to imminent node shutdown", then no c5.4xlarge spot capacity); the `release` driver once. Fixed: `stage_trees` and the driver run on demand (`interruptible=False`). Attempt 3 still running at 00:04 UTC; outcome to be filled in |

## Findings

1. Any script that launches runs with `flyte.with_runcontext(...)` on demo.hosted now needs a queue
   (`queue="default"`) or its child actions are aborted at enqueue. Only `hub_release.py` is fixed here.
2. Python entrypoints that call `flyte.init_from_config` do not pick up `FLYTE_API_KEY`; CI must use
   `flyte.init_from_api_key` (or the CLI).
