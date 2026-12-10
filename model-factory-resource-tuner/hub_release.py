"""Stage (and optionally push) a RightSize Bench release to the Hugging Face Hub.

    # dry run: stage every repo in the cluster, push nothing, print where each one is
    uv run python hub_release.py --release k8s-2 --name rt-hub-k8s-2-stage-1

    # push, private, after reviewing the staged repos (the staging tasks cache-hit)
    uv run python hub_release.py --release k8s-2 --push --name rt-hub-k8s-2-push-1

    # make the repos public once they look right (or flip them in the Hub UI)
    uv run python hub_release.py --release k8s-2 --push --public --name rt-hub-k8s-2-public-1

    # launch and return (CI: .github/workflows/hub-release.yml); follow the run in the console
    uv run python hub_release.py --release k8s-2 --name rt-hub-k8s-2-stage-2 --no-wait

    # everything: the k8s-2 core, round 25's additions, the k8s-3 addendum and the H-2 holdout (private)
    uv run python hub_release.py --release k8s-3 --name rt-hub-k8s-3-stage-1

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
import flyte.io
from flyte.remote import Action, Artifact, Run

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
RUNS = {"k8s-2": {1: "rsk-k8s-2", 2: "rsk-k8s-2-s2", 3: "rsk-k8s-2-s3"},
        "k8s-3": {1: "rsk-k8s-2", 2: "rsk-k8s-2-s2", 3: "rsk-k8s-2-s3"}}
#: What release k8s-3 adds to the k8s-2 core (docs/huggingface-release.md, sections B to D).
EXTRAS = {"k8s-3": {
    "g9_run": "rt-g9-trees-2",
    "probs": {1: "rt-paper-probs-k2s1", 2: "rt-paper-probs-k2s2", 3: "rt-paper-probs-k2s3"},
    "sim2real": "research_log/2026-12-02-round-25-c1-probe",
    "k8s3": ("rt3-runs", "rt3-measured", "rt3-corpus"),
    # rt3-train-2's output (the driver's JSON): every fold's corpus, arm and k8s3_g9 paths, and the report
    "k8s3_train": "research_log/2026-12-04-round-26-k8s3/results/rt3-train-2.json",
    "private": ("rt-private-runs", "rt-private-measured", "rt-private-corpus", "rt-private-score"),
    # the fold trees and G-9 models' fitted state (k8s3_fold_models.py: bench_k8s3.fold_models)
    "k8s3_models": ("rt3-trees-fold{fold}", "rt3-g9-fold{fold}"),
}}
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


def artifact_file(name: str) -> flyte.io.File:
    return flyte.io.File.from_existing_remote(sync(Artifact.get(name)).pb2.spec.value.scalar.blob.uri)


def artifact_dir(name: str) -> flyte.io.Dir:
    return flyte.io.Dir.from_existing_remote(sync(Artifact.get(name)).pb2.spec.value.scalar.blob.uri)


def task_output(run: str, task: str):
    for a in Action.listall(for_run_name=run):
        if str(a.task_name).endswith(task) and "SUCCEEDED" in str(a.phase):
            o = sync(sync(a.details()).outputs())
            return o[0] if isinstance(o, (list, tuple)) else o
    sys.exit(f"no succeeded {task} in {run}")


def extras(release: str, seeds: list[int], k8s3: bool, private: bool, additions: bool,
           fold_models: bool = True) -> dict:
    """``hub.release``'s inputs beyond the k8s-2 core, for releases that have them."""
    x = EXTRAS.get(release)
    if not x:
        return {}
    out: dict = {}
    if additions:
        out["g9"] = task_output(x["g9_run"], "g9_trees")
        out["probs"] = [artifact_file(x["probs"][s]) for s in seeds]
        out["probs_seeds"] = seeds
        out["sim2real"] = flyte.io.Dir.from_local_sync(x["sim2real"])
    if k8s3:
        with open(x["k8s3_train"]) as f:
            train = json.load(f)
        folds = sorted(train["folds"], key=lambda f: f["fold"])
        out["k8s3_files"] = [artifact_file(n) for n in x["k8s3"]] + [flyte.io.File.from_local_sync(x["k8s3_train"])]
        dirs, nums = [], []
        for f in folds:
            for arm, path in sorted(f["arms"].items()):
                dirs.append(flyte.io.Dir.from_existing_remote(path))
                nums.append(int(f["fold"]))
        out.update(k8s3_arm_dirs=dirs, k8s3_arm_folds=nums,
                   k8s3_fold_corpora=[flyte.io.File.from_existing_remote(f["corpus"]) for f in folds],
                   k8s3_fold_tables=[flyte.io.File.from_existing_remote(f["g9"]) for f in folds],
                   k8s3_heldout=json.dumps(train["report"]["heldout_families"]))
        if fold_models:
            trees, g9 = x["k8s3_models"]
            out.update(k8s3_tree_models=[artifact_dir(trees.format(fold=f["fold"])) for f in folds],
                       k8s3_g9_models=[artifact_dir(g9.format(fold=f["fold"])) for f in folds])
    if private:
        out["private_files"] = [artifact_file(n) for n in x["private"]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default="k8s-2", choices=sorted(RUNS))
    ap.add_argument("--name", required=True, help="the Flyte run name (unique per launch)")
    ap.add_argument("--push", action="store_true", help="upload to the Hub (default: stage only)")
    ap.add_argument("--public", action="store_true", help="create the repos public (default: private)")
    ap.add_argument("--no-ablations", action="store_true", help="skip the Job-only and Flyte-only decision models")
    ap.add_argument("--no-additions", action="store_true",
                    help="k8s-3: skip round 25's additions (joint-emp, G-9, probs, sim2real, residual trees)")
    ap.add_argument("--no-k8s3", action="store_true", help="k8s-3: skip the k8s-3 configs and fold models")
    ap.add_argument("--no-private", action="store_true", help="k8s-3: skip the H-2 holdout repo (always private)")
    ap.add_argument("--no-fold-trees", action="store_true",
                    help="k8s-3: skip the fold trees / G-9 models (artifacts rt3-trees-fold<k>, rt3-g9-fold<k>)")
    ap.add_argument("--inputs-from", metavar="RUN",
                    help="reuse a previous hub release run's inputs instead of collecting them from RUNS/EXTRAS "
                         "(the source runs' output records can expire: rsk-k8s-2's join_corpora outputs.pb did); "
                         "--push/--public/--no-ablations still apply, the other selection flags do not")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--queue", default="default",
                    help="queue the run's actions go to (demo.hosted rejects child actions without one)")
    ap.add_argument("--no-wait", action="store_true",
                    help="return once the run is launched (staging takes hours; CI jobs stop at 6 h)")
    args = ap.parse_args()
    if args.public and not args.push:
        ap.error("--public needs --push")

    if args.inputs_from:
        prev = dict(sync(sync(Run.get(args.inputs_from)).inputs()))
        if prev.get("release") != args.release:
            sys.exit(f"{args.inputs_from} is release {prev.get('release')!r}, not {args.release!r}")
        prev.update(push_to_hub=args.push, private=not args.public, ablations=not args.no_ablations)
        print(f"inputs from {args.inputs_from}: {len(prev['arm_dirs'])} arm outputs", flush=True)
        launch(args, release, prev)
        return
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
    more = extras(args.release, sorted(set(seeds)), not args.no_k8s3, not args.no_private, not args.no_additions,
                  not args.no_fold_trees)
    launch(args, release, dict(corpus=corpus, arm_dirs=dirs, arm_seeds=seeds, release=args.release,
                               push_to_hub=args.push, private=not args.public, ablations=not args.no_ablations,
                               **more))


def launch(args, task, inputs: dict) -> None:
    r = flyte.with_runcontext(name=args.name, queue=args.queue).run(task, **inputs)
    print(r.url, flush=True)
    mode = "public" if args.public else "push" if args.push else "stage"
    summary(f"### Hub release `{args.release}` ({mode})\n\n"
            f"- run: [{args.name}]({r.url})\n- seeds: {args.seeds}; ablations: {not args.no_ablations}\n"
            + (f"- inputs from `{args.inputs_from}`\n" if args.inputs_from else "")
            + 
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
