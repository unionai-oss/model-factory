"""Run units and launcher for H-2, the private holdout (round 25).

    uv run python bench_private.py corpus <run name> [<tasks per family> [nopublish]]
        # generate -> measure (RightSizeCPU big-1 pairs) -> k8s-2 rows; publishes rt-private-*

The tasks live in `resource_tuner/bench_private/`. The protocol is fixed by
`research_log/2026-12-03-round-25-h2-preregistration.md`.
"""

from __future__ import annotations

import sys
from pathlib import Path

from resource_tuner.bench_private.stations import private_corpus, private_rows, publish_private  # noqa: F401

URL = "https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/"


def _init():
    import flyte

    flyte.init_from_config(".flyte/config.yaml", root_dir=Path(".").resolve())


def launch_corpus(name: str, tasks_per_family: int = 0, publish: bool = True):
    import flyte

    r = flyte.with_runcontext(name=name).run(private_corpus, tasks_per_family=tasks_per_family, publish=publish)
    print("corpus", r.url, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    _init()
    if cmd == "corpus":
        launch_corpus(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0,
                      not (len(sys.argv) > 4 and sys.argv[4] == "nopublish"))
    else:
        raise SystemExit(__doc__)
