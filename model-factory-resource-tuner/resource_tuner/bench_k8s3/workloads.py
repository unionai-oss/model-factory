"""The addendum's family registry and rendering.

``FAMILIES`` is assembled from the category modules (``fam_agentic``, ``fam_rl``, ``fam_data``,
``fam_gpu``; each exports ``FAMILIES: tuple[kit.Family, ...]``). A task renders as k8s-2's do
(``bench.workloads.render_task`` / ``render_harness``: the same body lines in the Flyte module an
arm reads and the plain module that runs; the Flyte module's shape is what ``bench_all.k8s``
parses into the Job twin) with one change: **neutral names**. k8s-2 wrote the family name into
``TaskEnvironment(name=...)`` (and from there into the Job's ``generateName``, labels, image and S3
URIs), and every family had exactly one function name, which r3 found descriptive enough to hint
the label (``fork-cow``, ``malloc-arenas``). Here the environment name and the function name are
drawn from shared pools by a hash of the task id: deterministic, independent of the family (every
family draws from the same pools), and never the family name. The environment name's suffix is
letters only, so it adds no numeric literal to the code features.

Also here: ``size_factors`` (H-2's disjoint bands: a task's two runs differ by >= 1.35x),
``program_hash`` (the normalized AST of the code that runs: the unit the within-family split
uses, so a test task never repeats a training program), and the active / reserve bookkeeping.

Pure logic: no flyte.
"""

from __future__ import annotations

import ast
import hashlib
from random import Random

from ..bench.workloads import Task, _ind, render_harness
from . import fam_agentic, fam_data, fam_gpu, fam_rl, fam_systems
from .kit import CATEGORIES, NOVELTY, Family, log_uniform

#: Category module -> the category its families must declare.
CATEGORY_MODULES = ((fam_agentic, "agentic"), (fam_rl, "rl"), (fam_data, "data"), (fam_systems, "data"),
                    (fam_gpu, "gpu"))


def _registry() -> dict[str, Family]:
    out: dict[str, Family] = {}
    for mod, category in CATEGORY_MODULES:
        for f in mod.FAMILIES:
            if f.name in out:
                raise ValueError(f"family {f.name!r} registered twice")
            if f.category != category or f.category not in CATEGORIES or f.novelty not in NOVELTY:
                raise ValueError(f"family {f.name!r}: category {f.category!r} / novelty {f.novelty!r}")
            if f.gpu != (category == "gpu"):
                raise ValueError(f"family {f.name!r}: gpu={f.gpu} in {mod.__name__}")
            out[f.name] = f
    return out


FAMILIES: dict[str, Family] = _registry()

#: The reserve list, in the order a reserve replaces a family that fails the pilot gates.
RESERVE: tuple[str, ...] = ("lightgbm_train", "des_simulation", "rl_vector_env", "dqn_gpu_buffer", "clip_contrastive",
                            "memo_cache")
#: Edited (and logged) after the pilot gate: families dropped, and reserves promoted in their place.
DROPPED: tuple[str, ...] = ("excel_io",)  # rt3-pilot-2: memory spread 1.42x < 1.5x (openpyxl throughput caps a pass near the floor)
PROMOTED: tuple[str, ...] = ("lightgbm_train",)  # first reserve; passed rt3-pilot-1


def active_families() -> list[str]:
    """The families a corpus measures: every non-reserve family not dropped, plus promoted reserves."""
    return sorted(n for n, f in FAMILIES.items()
                  if n not in DROPPED and (not f.reserve or n in PROMOTED))


#: Tasks per family and runs per task (r4: 150 x 2, two disjoint size bands).
TASKS_PER_FAMILY = 150
RUNS_PER_TASK = 2
PROFILE = "big"
#: A task's runs are drawn from disjoint size bands (``bench_private.workloads.SIZE_BANDS``).
SIZE_BANDS = ((0.5, 0.85), (1.15, 2.0))
#: Salt of the addendum's task ids (``x3``): no collision with k8s-2's or H-2's.
ID_SALT = "x3"


def size_factors(rng: Random, n_runs: int) -> list[float]:
    """One factor per run, cycling through ``SIZE_BANDS``, shuffled (history can be bigger or smaller)."""
    out = [log_uniform(rng, *SIZE_BANDS[k % len(SIZE_BANDS)]) for k in range(n_runs)]
    rng.shuffle(out)
    return out


# ── neutral names ───────────────────────────────────────────────────────

#: Environment / Job name prefixes and function names, shared by every family.
ENV_PREFIXES = ("batch-job", "worker", "pipeline-step", "nightly-run", "job-runner", "task-runner", "scheduled-job",
                "compute-step", "daily-job", "team-job", "ops-task", "backfill")
FUNC_NAMES = ("run_task", "process", "main_step", "run_job", "execute", "compute", "run_batch", "handle", "do_work",
              "step", "run_pipeline", "transform", "worker_main", "job", "run_stage", "pipeline_step", "batch_step",
              "run_once", "task_main", "entrypoint", "run", "perform", "go", "invoke", "work", "process_batch",
              "run_step", "execute_job", "handle_batch", "main_job")
_LETTERS = str.maketrans("0123456789", "ghijklmnop")


def _h(kind: str, task_id: str) -> str:
    return hashlib.sha1(f"{kind}:{task_id}".encode()).hexdigest()


def env_name(task_id: str) -> str:
    h = _h("env", task_id)
    return f"{ENV_PREFIXES[int(h[:8], 16) % len(ENV_PREFIXES)]}-{h[8:14].translate(_LETTERS)}"


def func_name(task_id: str) -> str:
    return FUNC_NAMES[int(_h("fn", task_id)[:8], 16) % len(FUNC_NAMES)]


# ── tasks and rendering ─────────────────────────────────────────────────


def make_task(family: str, seed: int, n_runs: int = RUNS_PER_TASK) -> Task:
    """``bench_cpu.workloads.make_task`` for an addendum family (H-2's shape, neutral names)."""
    fam = FAMILIES[family]
    rng = Random(seed)
    spec = fam.make(rng)
    factors = size_factors(rng, n_runs)
    task_id = f"{family}-{hashlib.sha1(f'{ID_SALT}:{family}:{seed}'.encode()).hexdigest()[:10]}"
    imports = spec["imports"]
    if spec.get("helpers"):  # module level: a process pool pickles its function by name
        imports = imports + "\n\n\n" + spec["helpers"]
    return Task(task_id=task_id, family=family, memory_driver=fam.memory_driver, func_name=func_name(task_id),
                imports=imports, body=spec["body"], inputs=spec["inputs"], knobs=spec["knobs"], size_factors=factors,
                packages=fam.packages, preamble=spec.get("preamble", ""))


def render_task(task: Task) -> str:
    """``bench.workloads.render_task`` with the neutral environment name (same lines otherwise:
    ``bench_all.k8s.module_code`` parses this shape)."""
    args = ", ".join(f"{s['name']}: File" for s in task.inputs)
    downloads = "\n".join(f"    {s['name']}_path = await {s['name']}.download()" for s in task.inputs)
    pkgs = ", ".join(f'"{p}"' for p in task.packages)
    head = f"{task.preamble}\n" if task.preamble else ""
    image = f"flyte.Image.from_debian_base().with_pip_packages({pkgs})" if pkgs else "flyte.Image.from_debian_base()"
    return (
        f"{head}import flyte\nfrom flyte.io import File\n{task.imports}\n\n"
        f'env = flyte.TaskEnvironment(name="{env_name(task.task_id)}", image={image})\n\n\n'
        f"@env.task\nasync def {task.func_name}({args}) -> dict:\n{downloads}\n{_ind(task.body)}\n"
    )


def program_hash(harness_code: str) -> str:
    """The code that runs, normalized (its AST: comments and layout dropped)."""
    tree = ast.parse(harness_code)
    return hashlib.sha1(ast.dump(tree, annotate_fields=False, include_attributes=False).encode()).hexdigest()[:16]


def cheapest_task(family: str, seeds: range = range(64), n_runs: int = RUNS_PER_TASK) -> Task:
    """The family's task with the smallest estimated peak among `seeds` (smoke tests)."""
    fam = FAMILIES[family]
    tasks = [make_task(family, s, n_runs) for s in seeds]
    if fam.estimate is None:
        return tasks[0]
    return min(tasks, key=lambda t: fam.estimate(t.knobs))


__all__ = [
    "ENV_PREFIXES",
    "FAMILIES",
    "FUNC_NAMES",
    "PROFILE",
    "RESERVE",
    "RUNS_PER_TASK",
    "SIZE_BANDS",
    "TASKS_PER_FAMILY",
    "Task",
    "active_families",
    "cheapest_task",
    "env_name",
    "func_name",
    "make_task",
    "program_hash",
    "render_harness",
    "render_task",
    "size_factors",
]
