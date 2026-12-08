"""Stage (and optionally push) a RightSize Bench release to the Hugging Face Hub.

    # dry run: stage every repo in the cluster, push nothing, print where each one is
    uv run python hub_release.py --release k8s-2 --name rt-hub-k8s-2-stage-1

    # push, private, after reviewing the staged repos (the staging tasks cache-hit)
    uv run python hub_release.py --release k8s-2 --push --name rt-hub-k8s-2-push-1

    # make the repos public once they look right (or flip them in the Hub UI)
    uv run python hub_release.py --release k8s-2 --push --public --name rt-hub-k8s-2-public-1

    # launch and return (CI: .github/workflows/hub-release.yml); follow the run in the console
    uv run python hub_release.py --release k8s-2 --name rt-hub-k8s-2-stage-2 --no-wait

The release's trainings are factory runs (``RUNS``): seed 1's outputs go to each
model repo's ``main``, seeds 2 and 3 to branches. The laptop only resolves those
runs' outputs and launches ``hub.release``; everything is read and written in
the cluster. Runbook: docs/huggingface-release.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import flyte
import flyte.config
from flyte.remote import Action

CONFIG = ".flyte/config.yaml"


def init() -> None:
    """Initialize from the repo's config, authenticating with ``FLYTE_API_KEY`` when it is set (CI).

    The ``flyte`` CLI reads ``FLYTE_API_KEY`` itself, but ``flyte.init_from_config`` does not: with
    no auth type in the config it falls back to the browser login, which hangs on a runner.
    The key carries the endpoint and org; project, domain and image builder come from the config.
    """
    if not os.environ.get("FLYTE_API_KEY"):
        flyte.init_from_config(CONFIG)
        return
    cfg = flyte.config.auto(CONFIG)
    flyte.init_from_api_key(project=cfg.task.project, domain=cfg.task.domain,
                            image_builder=cfg.image.builder or "remote")


init()
sys.path.insert(0, ".")
from resource_tuner.bench_all.hub import release  # noqa: E402

#: release -> {seed: factory run}
RUNS = {"k8s-2": {1: "rsk-k8s-2", 2: "rsk-k8s-2-s2", 3: "rsk-k8s-2-s3"}}
ARM_TASKS = ("fit_all_arm", "rl_all_policy", "pool_all_arms", "gate_all_arms")


def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x


def outputs_of(run: str):
    """The run's corpus and every arm-shaped output (a Dir with meta.json and predictions.parquet)."""
    corpus, dirs = None, []
    for a in Action.listall(for_run_name=run):
        t = str(a.task_name)
        if "SUCCEEDED" not in str(a.phase) or not t.endswith(("join_corpora",) + ARM_TASKS):
            continue
        o = sync(sync(a.details()).outputs())
        v = o[0] if isinstance(o, (list, tuple)) else o
        if t.endswith("join_corpora"):
            corpus = v
        else:
            dirs.append(v)
    return corpus, dirs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default="k8s-2", choices=sorted(RUNS))
    ap.add_argument("--name", required=True, help="the Flyte run name (unique per launch)")
    ap.add_argument("--push", action="store_true", help="upload to the Hub (default: stage only)")
    ap.add_argument("--public", action="store_true", help="create the repos public (default: private)")
    ap.add_argument("--no-ablations", action="store_true", help="skip the Job-only and Flyte-only decision models")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--queue", default="default",
                    help="queue the run's actions go to (demo.hosted rejects child actions without one)")
    ap.add_argument("--no-wait", action="store_true",
                    help="return once the run is launched (staging takes hours; CI jobs stop at 6 h)")
    args = ap.parse_args()
    if args.public and not args.push:
        ap.error("--public needs --push")

    corpus, dirs, seeds = None, [], []
    for seed in map(int, args.seeds.split(",")):
        run = RUNS[args.release][seed]
        c, ds = outputs_of(run)
        corpus = corpus or c
        dirs += ds
        seeds += [seed] * len(ds)
        print(f"seed {seed}: {run}: {len(ds)} arm outputs", flush=True)
    if corpus is None:
        sys.exit("no corpus found among the release's runs")
    r = flyte.with_runcontext(name=args.name, queue=args.queue).run(
        release, corpus=corpus, arm_dirs=dirs, arm_seeds=seeds, release=args.release,
        push_to_hub=args.push, private=not args.public, ablations=not args.no_ablations)
    print(r.url, flush=True)
    mode = "public" if args.public else "push" if args.push else "stage"
    summary(f"### Hub release `{args.release}` ({mode})\n\n"
            f"- run: [{args.name}]({r.url})\n- seeds: {args.seeds}; ablations: {not args.no_ablations}\n"
            "- log this run in `research_log/` (CLAUDE.md)\n")
    if args.no_wait:
        return
    r.wait(quiet=True)
    o = sync(r.outputs())
    out = json.dumps(json.loads(o[0] if isinstance(o, (list, tuple)) else o), indent=2)
    print(out)
    summary(f"\n```json\n{out}\n```\n")


def summary(md: str) -> None:
    """Append to the GitHub Actions job summary, when running in Actions."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(md)


if __name__ == "__main__":
    main()
