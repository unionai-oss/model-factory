"""Run units and launcher for the k8s-3 dataset addendum (round 26).

    uv run python bench_k8s3.py pilot <run name> [<tasks per family>] [families=a,b]
        # 3 tasks/family x 2 runs, every active family; pilot gates; nothing published
    uv run python bench_k8s3.py repeat <run name> [<n runs>]
        # test-retest: n (300) stratified runs measured twice; same-cell share per family
    uv run python bench_k8s3.py offset <run name> [<n runs>]
        # campaign offset: ~550 stratified k8s-2 CPU runs (rt-cpubench-corpus, release=big-1)
        # re-measured on the new harness; stored vs new label per run
    uv run python bench_k8s3.py corpus <run name> [<tasks per family>] [nopublish] [tag=<t>]
        # the corpus (needs dataset.FOLD_SEED committed); publishes rt3-runs/-measured/-corpus
    uv run python bench_k8s3.py report <run name> <out dir>
        # a driver run's JSON output -> <out dir>/<run name>.json and .md (research log tables)
    uv run python bench_k8s3.py folds <seed>
        # print the fold draw a seed gives (local; commit the seed in dataset.FOLD_SEED before `corpus`)

The tasks live in `resource_tuner/bench_k8s3/`; the design is
`research_log/2026-12-04-round-26-k8s3/` (r4). Every launch is logged there (CLAUDE.md).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from resource_tuner.bench_k8s3.stations import (  # noqa: F401
    k8s3_corpus,
    k8s3_offset,
    k8s3_rows,
    publish_k8s3,
)

#: The k8s-2 CPU corpus the campaign offset re-measures from.
K8S2_CPU_ARTIFACT, K8S2_CPU_RELEASE = "rt-cpubench-corpus", "big-1"


def _init():
    import flyte

    flyte.init_from_config(".flyte/config.yaml", root_dir=Path(".").resolve())


def sync(x):
    import asyncio

    return asyncio.run(x) if asyncio.iscoroutine(x) else x


def _out(run: str):
    from flyte.remote import Run

    o = sync(sync(Run.get(run)).outputs())
    return o[0] if isinstance(o, (list, tuple)) else o


def _launch(task, name: str, **kw):
    import flyte

    r = flyte.with_runcontext(name=name).run(task, **kw)
    print(task.name if hasattr(task, "name") else task, r.url, flush=True)
    return r


def k8s2_cpu_corpus():
    """``rt-cpubench-corpus`` at ``release=big-1``, by reference (the s3 blob URI from the
    artifact's spec, never its console URL; partitions read from ``spec.partitions``)."""
    import flyte.io
    from flyte.remote import Artifact

    from resource_tuner.shared.assets import _blob_uri

    found = []
    for a in Artifact.listall(name=K8S2_CPU_ARTIFACT, limit=200):
        spec = a.to_dict().get("spec", {})
        release = (((spec.get("partitions") or {}).get("value") or {}).get("release") or {}).get("staticValue")
        if release == K8S2_CPU_RELEASE and (uri := _blob_uri(a)):
            found.append(uri)
    if not found:
        raise SystemExit(f"no {K8S2_CPU_ARTIFACT} version with release={K8S2_CPU_RELEASE}")
    if len(set(found)) > 1:
        print(f"warning: {len(set(found))} versions of release={K8S2_CPU_RELEASE}; using the first listed", flush=True)
    return flyte.io.File.from_existing_remote(found[0])


def _kv(args: list[str]) -> dict[str, str]:
    return dict(a.split("=", 1) for a in args if "=" in a)


def _ints(args: list[str]) -> list[int]:
    return [int(a) for a in args if a.isdigit()]


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    cmd, rest = argv[1], argv[2:]
    if cmd == "folds":
        from resource_tuner.bench_k8s3 import dataset
        from resource_tuner.bench_k8s3.workloads import active_families

        draw = dataset.assign_folds(active_families(), int(rest[0]))
        for k in range(dataset.N_FOLDS):
            fams = sorted(f for f, v in draw.items() if v == k)
            print(f"fold {k} ({len(fams)}): " + ", ".join(f"{f} {dataset.strata_key(f)}" for f in fams))
        return
    _init()
    name, extra = rest[0], rest[1:]
    kv, ints = _kv(extra), _ints(extra)
    if cmd == "pilot":
        _launch(k8s3_corpus, name, mode="pilot", tasks_per_family=ints[0] if ints else 3,
                families=kv.get("families", ""), publish=False)
    elif cmd == "repeat":
        _launch(k8s3_corpus, name, mode="repeat", n_repeat=ints[0] if ints else 300, publish=False)
    elif cmd == "offset":
        _launch(k8s3_offset, name, k8s2_cpu=k8s2_cpu_corpus(), n=ints[0] if ints else 550)
    elif cmd == "corpus":
        _launch(k8s3_corpus, name, mode="full", tasks_per_family=ints[0] if ints else 0,
                publish="nopublish" not in extra, tag=kv.get("tag", ""))
    elif cmd == "report":
        from resource_tuner.bench_k8s3.dataset import summary_markdown

        out = json.loads(_out(name))
        d = Path(extra[0])
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps(out, indent=1, sort_keys=True))
        (d / f"{name}.md").write_text(summary_markdown(out))
        print(summary_markdown(out))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
