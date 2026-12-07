"""Round 25, O-4..O-7 / O-21 / O-22: run ``bench_all.offline_metrics`` on finished k8s-2 trainings.

    uv run python paper/scripts/o_metrics_collect.py <dst dir> k2s1 k2s2 k2s3

For each tag, finds the training run's corpus, arm directories and counterfactual output
(as ``export.py`` / ``export_cf.py`` do), launches ``rt-omet-<tag>`` (a read-only CPU task on
spot), and writes the inline bundle to ``<dst>/<tag>-omet.b64``. ``o_metrics.py`` reads them.
"""
import asyncio
import os
import sys

import flyte
from flyte.remote import Action

flyte.init_from_config(".flyte/config.yaml")
sys.path.insert(0, ".")
from resource_tuner.bench_all.offline_metrics import offline_metrics  # noqa: E402

RUN = {"k2s1": "rsk-k8s-2", "k2s2": "rsk-k8s-2-s2", "k2s3": "rsk-k8s-2-s3"}
ARM_TASKS = ("fit_all_arm", "rl_all_policy", "pool_all_arms", "gate_all_arms")


def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x


def inputs(run):
    corpus, cf, dirs = None, None, []
    for a in Action.listall(for_run_name=run):
        t = str(a.task_name)
        if "SUCCEEDED" not in str(a.phase):
            continue
        if t.endswith(("join_corpora", "staging_counterfactual") + ARM_TASKS):
            o = sync(sync(a.details()).outputs())
            v = o[0] if isinstance(o, (list, tuple)) else o
            if t.endswith("join_corpora"):
                corpus = v
            elif t.endswith("staging_counterfactual"):
                cf = v
            else:
                dirs.append(v)
    return corpus, dirs, cf


dst, tags = sys.argv[1], sys.argv[2:]
suffix = os.environ.get("OMET_SUFFIX", "")
task = offline_metrics.override(interruptible=True, retries=2, timeout=flyte.Timeout(max_runtime=3 * 3600),
                                resources=flyte.Resources(cpu=4, memory="24Gi"))
runs = []
for tag in tags:
    corpus, dirs, cf = inputs(RUN[tag])
    print(tag, "corpus", corpus is not None, "dirs", len(dirs), "cf", cf is not None, flush=True)
    r = flyte.with_runcontext(name=f"rt-omet-{tag}{suffix}").run(task, corpus=corpus, arm_dirs=dirs, cf=cf)
    print(tag, r.url, flush=True)
    runs.append((tag, r))
for tag, r in runs:
    r.wait(quiet=True)
    o = sync(r.outputs())
    v = o[0] if isinstance(o, (list, tuple)) else o
    with open(os.path.join(dst, f"{tag}-omet.b64"), "w") as f:
        f.write(v)
    print(tag, "done", len(v), flush=True)
