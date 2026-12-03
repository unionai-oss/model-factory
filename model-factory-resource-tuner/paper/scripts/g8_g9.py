"""Round 25, G-8 / G-9: launch the runs, fetch their outputs, tabulate.

    uv run python paper/scripts/g8_g9.py arm <seed>               # rt-g8-numeric-s<seed>: train (L4) + read (T4)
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
RELAUNCH: dict[str, str] = {}


def name(base: str) -> str:
    return base + RELAUNCH.get(base, "")


def launch_arm(seed: int):
    import flyte

    corpus, dirs = gtr.inputs(RUNS[seed])
    print("corpus", corpus is not None, "dirs", len(dirs), flush=True)
    r = flyte.with_runcontext(name=name(f"rt-g8-numeric-s{seed}")).run(gg.g89_arm, corpus=corpus, arm_dirs=dirs,
                                                                        seed=seed)
    print("arm", seed, r.url, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    gtr.init()
    if cmd == "arm":
        launch_arm(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
