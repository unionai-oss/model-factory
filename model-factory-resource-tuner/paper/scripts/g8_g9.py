"""Round 25, G-8 / G-9: launch the runs, fetch their outputs, tabulate.

    uv run python paper/scripts/g8_g9.py arm <seed>               # rt-g8-numeric-s<seed>: train (L4) + read (T4)
    uv run python paper/scripts/g8_g9.py predict <seed>           # rt-g8-predict-s<seed>: re-read a trained arm (T4)
    uv run python paper/scripts/g8_g9.py trees                    # rt-g9-trees: G-9 trees, LOFO kappa, novelty
    uv run python paper/scripts/g8_g9.py score <seed> <raw dir>   # rt-g8-eval-s<seed>: every read-out, both cost models
    uv run python paper/scripts/g8_g9.py analyze <raw dir> <out dir>

Seed k reads the k8s-2 training of that seed (rsk-k8s-2, -s2, -s3) as ``g_track.py`` does.
Every task is in ``resource_tuner.bench_all.g8_g9``.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, ".")  # run from the subproject root (Flyte names the task module from it)
sys.path.insert(0, "paper/scripts")
from resource_tuner.bench_all import g8_g9 as gg  # noqa: E402
import g_track as gtr  # noqa: E402

RUNS = gtr.RUNS
URL = gtr.URL
#: Relaunches (a run name cannot be reused): name -> the suffix of the run that counts.
RELAUNCH: dict[str, str] = {
    "rt-g9-trees": "-2",  # the first launch's kappa objective held only novel pods (aborted)
}


def name(base: str) -> str:
    return base + RELAUNCH.get(base, "")


def launch_arm(seed: int):
    import flyte

    corpus, dirs = gtr.inputs(RUNS[seed])
    print("corpus", corpus is not None, "dirs", len(dirs), flush=True)
    r = flyte.with_runcontext(name=name(f"rt-g8-numeric-s{seed}")).run(gg.g89_arm, corpus=corpus, arm_dirs=dirs,
                                                                        seed=seed)
    print("arm", seed, r.url, flush=True)


def launch_trees(sfx: str = ""):
    import flyte

    corpus, dirs = gtr.inputs(RUNS[1])  # the corpus and rules-sized's knobs are the same in every seed's release
    task = gg.g9_trees.override(resources=flyte.Resources(cpu=8, memory="24Gi"), interruptible=True, retries=2,
                                timeout=flyte.Timeout(max_runtime=6 * 3600))
    r = flyte.with_runcontext(name=name(f"rt-g9-trees{sfx}")).run(task, corpus=corpus, arm_dirs=dirs)
    print("trees", r.url, flush=True)


#: Seeds whose numeric output comes from a separate read-out run (the arm's read-out failed after training).
NUMERIC_RUN: dict[int, str] = {
    1: "rt-g8-predict-s1",  # rt-g8-numeric-s1 trained, then its T4 read-out was INFEASIBLE as interruptible
}


def output(run: str):
    return gtr.output(run)


def train_output(run: str):
    """The model directory of a run's (succeeded) g89_train action."""
    from flyte.remote import Action

    for a in gtr.sync(Action.listall(for_run_name=run)):
        if a.task_name.endswith("g89_train") and "SUCCEEDED" in str(a.phase).upper():
            d = gtr.sync(gtr.sync(Action.get(run_name=run, name=a.name)).details())
            o = gtr.sync(d.outputs())
            return o[0] if isinstance(o, (list, tuple)) else o
    raise SystemExit(f"no succeeded g89_train in {run}")


def launch_predict(seed: int):
    import flyte

    corpus, _ = gtr.inputs(RUNS[seed])
    model_dir = train_output(name(f"rt-g8-numeric-s{seed}"))
    print("model_dir", model_dir, flush=True)
    task = gg.g89_predict.override(interruptible=False, retries=2)
    r = flyte.with_runcontext(name=f"rt-g8-predict-s{seed}").run(task, corpus=corpus, model_dir=model_dir)
    print("predict", seed, r.url, flush=True)


def launch_eval(seed: int, raw: str, with_numeric: bool = True, sfx: str = ""):
    import flyte

    corpus, dirs = gtr.inputs(RUNS[seed])
    trees = output(name("rt-g9-trees"))
    numeric = output(NUMERIC_RUN.get(seed, name(f"rt-g8-numeric-s{seed}"))) if with_numeric else None
    task = gg.g89_eval.override(resources=flyte.Resources(cpu=4, memory="24Gi"), interruptible=True, retries=2,
                                timeout=flyte.Timeout(max_runtime=4 * 3600))
    run = f"rt-g8-eval-s{seed}{sfx}"
    r = flyte.with_runcontext(name=run).run(task, corpus=corpus, arm_dirs=dirs, trees=trees, numeric=numeric)
    print("eval", seed, r.url, flush=True)
    r.wait(quiet=True)
    v = gtr.sync(r.outputs())
    v = v[0] if isinstance(v, (list, tuple)) else v
    os.makedirs(raw, exist_ok=True)
    with open(os.path.join(raw, f"{run}.b64"), "w") as f:
        f.write(v)
    print("saved", run, len(v), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "analyze":
        import g8_g9_analyze

        g8_g9_analyze.analyze(sys.argv[2], sys.argv[3])
        sys.exit(0)
    gtr.init()
    if cmd == "arm":
        launch_arm(int(sys.argv[2]))
    elif cmd == "predict":
        launch_predict(int(sys.argv[2]))
    elif cmd == "trees":
        launch_trees(os.environ.get("G_SFX", ""))
    elif cmd == "score":
        launch_eval(int(sys.argv[2]), sys.argv[3], os.environ.get("G_NUMERIC", "1") == "1",
                    os.environ.get("G_SFX", ""))
    else:
        raise SystemExit(__doc__)
