"""Launcher for round 26's training and analysis on the k8s-3 corpus (r4-design §1, §5).

    uv run python k8s3_train.py all <run name> <corpus run> [folds=0,1,2] [nocurve] [ondemand] [rl_t4]
        # the k8s-2 side + every fold + the pooled report, one driver (k8s3_train_all)
    uv run python k8s3_train.py reference <run name> <corpus run> [ondemand]
        # the k8s-2 side alone (stored seed-1 models, v1 / v3 trees on every evaluated row)
    uv run python k8s3_train.py fold <run name> <corpus run> <fold> <reference run> [nocurve] [rl_t4]
        # one fold against a reference run's picks
    uv run python k8s3_train.py pool <run name> <fold run> [<fold run> ...]
        # the pooled report (k8s3_report) over separately launched folds
    uv run python k8s3_train.py report <run name> <out dir>
        # an `all` or `pool` run's output -> <out dir>/<run name>.json and .md

<corpus run> is a ``bench_k8s3.py corpus`` run (its output's ``corpus_uri``); the k8s-2 side is
the frozen seed-1 release ``rsk-k8s-2`` and ``rt-g9-trees-2`` (``bench_private.frozen_inputs``).
Relaunching a failed run with the same arguments resumes from the caches. Every launch is
logged in research_log/ (CLAUDE.md).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from bench_private import _out, frozen_inputs
from resource_tuner.bench_k8s3.train_stations import (
    k8s3_fold,
    k8s3_reference,
    k8s3_report,
    k8s3_train_all,
)


def _init():
    import flyte

    flyte.init_from_config(".flyte/config.yaml", root_dir=Path(".").resolve())


def _launch(task, name: str, **kw):
    import flyte

    r = flyte.with_runcontext(name=name).run(task, **kw)
    print(getattr(task, "name", task), r.url, flush=True)
    return r


def _file(uri: str):
    import flyte.io

    return flyte.io.File.from_existing_remote(uri)


def add_corpus(run: str):
    """A ``bench_k8s3.py corpus`` run's corpus, by reference."""
    return _file(json.loads(_out(run))["corpus_uri"])


def _kv(args: list[str]) -> dict[str, str]:
    return dict(a.split("=", 1) for a in args if "=" in a)


def main(argv: list[str]) -> None:
    if len(argv) < 3:
        raise SystemExit(__doc__)
    cmd, name, rest = argv[1], argv[2], argv[3:]
    kv = _kv(rest)
    _init()
    if cmd in ("all", "reference", "fold"):
        k8s2, dirs, trees = frozen_inputs()
        print(f"k8s-2 corpus {k8s2.path}; {len(dirs)} arm dirs; trees {trees.path}", flush=True)
        add = add_corpus(rest[0])
    if cmd == "all":
        folds = [int(x) for x in kv["folds"].split(",")] if "folds" in kv else None
        _launch(k8s3_train_all, name, k8s2_corpus=k8s2, add_corpus=add, arm_dirs=dirs, trees=trees, folds=folds,
                curve="nocurve" not in rest, rl_on_t4="rl_t4" in rest, on_demand="ondemand" in rest)
    elif cmd == "reference":
        _launch(k8s3_reference, name, k8s2_corpus=k8s2, add_corpus=add, arm_dirs=dirs, trees=trees,
                on_demand="ondemand" in rest)
    elif cmd == "fold":
        ref = _file(json.loads(_out(rest[2]))["reference"])
        _launch(k8s3_fold, name, k8s2_corpus=k8s2, add_corpus=add, fold=int(rest[1]), reference=ref,
                curve="nocurve" not in rest, rl_on_t4="rl_t4" in rest)
    elif cmd == "pool":
        outs = [json.loads(_out(r)) for r in rest]
        _launch(k8s3_report, name, fold_aggs=[_file(o["aggregate"]) for o in outs],
                curves=[_file(c) for o in outs for c in o["curves"]])
    elif cmd == "report":
        from resource_tuner.bench_k8s3.analysis import markdown

        out = json.loads(_out(name))
        rep = out.get("report", out)
        d = Path(rest[0])
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps(out, indent=1, sort_keys=True))
        (d / f"{name}.md").write_text(markdown(rep))
        print(markdown(rep))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
