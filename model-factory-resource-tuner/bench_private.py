"""Run units and launcher for H-2, the private holdout (round 25).

    uv run python bench_private.py corpus <run name> [<tasks per family> [nopublish]]
        # generate -> measure (RightSizeCPU big-1 pairs) -> k8s-2 rows; publishes rt-private-*
    uv run python bench_private.py dry <run name> <n test runs> [ondemand] [small]
        # the sealed scorer on n k8s-2 test runs (+ twins), with reproduction checks; not private
    uv run python bench_private.py look <run name> <corpus run name> [ondemand] [small]
        # THE look: the sealed scorer on the private corpus; publishes rt-private-score
    uv run python bench_private.py report <score run name> <out dir>
        # the look's aggregates (inline output, no per-pod row) -> <out dir>/h2-score.json, h2-score.md

The tasks live in `resource_tuner/bench_private/`. The protocol is fixed by
`research_log/2026-12-03-round-25-h2-preregistration.md`.
"""

from __future__ import annotations

import sys
from pathlib import Path

from resource_tuner.bench_private.score_stations import score_private
from resource_tuner.bench_private.stations import private_corpus, private_rows, publish_private  # noqa: F401

URL = "https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/"


def _init():
    import flyte

    flyte.init_from_config(".flyte/config.yaml", root_dir=Path(".").resolve())


def launch_corpus(name: str, tasks_per_family: int = 0, publish: bool = True):
    import flyte

    r = flyte.with_runcontext(name=name).run(private_corpus, tasks_per_family=tasks_per_family, publish=publish)
    print("corpus", r.url, flush=True)


#: The frozen k8s-2 seed-1 release (corpus and arm directories) and G-9 trees' stored output.
K8S_RUN = "rsk-k8s-2"
TREES_RUN = "rt-g9-trees-2"


def sync(x):
    import asyncio

    return asyncio.run(x) if asyncio.iscoroutine(x) else x


def _out(run: str):
    from flyte.remote import Run

    o = sync(sync(Run.get(run)).outputs())
    return o[0] if isinstance(o, (list, tuple)) else o


def frozen_inputs():
    """(k8s-2 corpus, its arm directories, rt-g9-trees-2's trees.npz), by reference (nothing downloaded)."""
    from flyte.remote import Action

    corpus, dirs = None, []
    for a in Action.listall(for_run_name=K8S_RUN):
        t = str(a.task_name)
        if "SUCCEEDED" not in str(a.phase):
            continue
        if t.endswith(("join_corpora", "fit_all_arm", "rl_all_policy", "pool_all_arms", "gate_all_arms")):
            o = sync(sync(a.details()).outputs())
            v = o[0] if isinstance(o, (list, tuple)) else o
            if t.endswith("join_corpora"):
                corpus = v
            else:
                dirs.append(v)
    return corpus, dirs, _out(TREES_RUN)


def launch_score(name: str, eval_corpus, dry_run: int, on_demand: bool = False, small: bool = False):
    import flyte

    corpus, dirs, trees = frozen_inputs()
    print(f"k8s-2 corpus {corpus.path}; {len(dirs)} arm dirs; trees {trees.path}", flush=True)
    r = flyte.with_runcontext(name=name).run(score_private, eval_corpus=eval_corpus or corpus, k8s_corpus=corpus,
                                             arm_dirs=dirs, trees=trees, dry_run=dry_run, publish=not dry_run,
                                             on_demand=on_demand, small=small)
    print("score", r.url, flush=True)


def private_corpus_file(run: str):
    import json

    import flyte.io

    return flyte.io.File.from_existing_remote(json.loads(_out(run))["corpus_uri"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    _init()
    if cmd == "corpus":
        launch_corpus(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0,
                      not (len(sys.argv) > 4 and sys.argv[4] == "nopublish"))
    elif cmd == "dry":
        launch_score(sys.argv[2], None, int(sys.argv[3]), "ondemand" in sys.argv[4:], "small" in sys.argv[4:])
    elif cmd == "report":
        import json
        import os

        from resource_tuner.bench_private.report import markdown

        agg = json.loads(_out(sys.argv[2]))
        os.makedirs(sys.argv[3], exist_ok=True)
        with open(os.path.join(sys.argv[3], "h2-score.json"), "w") as f:
            json.dump(agg, f, indent=1, sort_keys=True)
        with open(os.path.join(sys.argv[3], "h2-score.md"), "w") as f:
            f.write(markdown(agg))
        print(markdown(agg))
    elif cmd == "look":
        launch_score(sys.argv[2], private_corpus_file(sys.argv[3]), 0, "ondemand" in sys.argv[4:], "small" in sys.argv[4:])
    else:
        raise SystemExit(__doc__)
