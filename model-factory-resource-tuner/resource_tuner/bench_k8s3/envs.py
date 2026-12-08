"""Images and task environments for k8s-3's addendum.

Two new images, each the k8s-2 measurement image plus exact pins for the libraries the new
families import. ``bench.envs.WORKLOAD_PINS`` / ``bench_image`` and ``bench_gpu.envs`` define the
k8s-2 ground truth and are not touched; these images are built from the same pins so a k8s-2 task
re-measured on ``rt-bench3`` (the campaign offset) runs the same library versions.

- ``rt-bench3``: rt-bench + ``xgboost-cpu`` (5.5 MB, same ``import xgboost``; the plain wheel is
  the CUDA build and drags in ``nvidia-nccl-cu13``), lightgbm (its ``lib_lightgbm.so`` NEEDs the
  system ``libgomp.so.1``, so the apt layer pins it rather than relying on build-essential),
  openpyxl, lxml, faiss-cpu (1.16.0: 1.16.1 was days old at design time), and the transitive
  packages a family may import pinned too (joblib for loky ``n_jobs``, et-xmlfile under openpyxl,
  narwhals under lightgbm), so no label moves with an unpinned upgrade.
- ``rt-gpubench3``: rt-gpubench + ``xgboost`` (the CUDA 13 build, the stack torch 2.14 already
  runs on these T4s) and scipy, which xgboost requires and rt-gpubench lacks.

``CPU_MODULES`` / ``GPU_MODULES`` map every third-party import a family may use to the pinned
distribution that provides it; the tests hold every family's imports to them.

Measurement envs (``bench_private.stations``' patterns):

- ``rt3-measure-pair``: RightSizeCPU big-1's pair pod, 15 CPU / 24Gi / 60Gi disk, two slots of
  7 pinned cores, ``shm="auto"`` (H-2's pilot lost shm_reduce to a 64 MiB /dev/shm), spot.
- ``rt3-measure-t4``: one T4 (g4dn.xlarge: request <= 3 CPU / 13Gi), on demand: there is no spot
  T4 pool, so an interruptible T4 task never schedules.
- ``rt3-measure-l40s``: the climb for a run that CUDA-OOMs a T4; single L40S only (4xL4 and
  4xL40S never admitted reliably in big-2).
- ``rt3-driver``: orchestration, on demand.
"""

from __future__ import annotations

import flyte

from ..bench.envs import PYTHON, WORKLOAD_PINS
from ..config import cluster_env_vars
from ..shared.images import _FLYTE_REPIN_LAYER, _METRICS_LAYER

#: Exact versions for the new libraries (define the addendum's ground truth; bump = new release).
K8S3_CPU_PINS = (
    "xgboost-cpu==3.4.1",
    "lightgbm==4.7.0",
    "narwhals==2.25.0",
    "openpyxl==3.1.5",
    "et-xmlfile==2.0.0",
    "lxml==6.2.1",
    "faiss-cpu==1.16.0",
    "joblib==1.6.0",
)
TORCH_PIN = "torch==2.14.0"
#: rt-gpubench's pins (``bench_gpu.envs.gpu_workload_image``) plus the addendum's.
GPU_BASE_PINS = ("numpy==2.5.2", "pandas==3.0.5", "pyarrow==25.0.1", "nvidia-ml-py>=12.560", "psutil>=7.0")
K8S3_GPU_PINS = ("xgboost==3.4.1", "scipy==1.18.1")

#: import name -> pinned distribution, per image (third-party only; the stdlib is always there).
CPU_MODULES = {
    "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "polars": "polars", "duckdb": "duckdb",
    "sklearn": "scikit-learn", "scipy": "scipy", "psutil": "psutil", "torch": "torch", "xgboost": "xgboost-cpu",
    "lightgbm": "lightgbm", "openpyxl": "openpyxl", "lxml": "lxml", "faiss": "faiss-cpu", "joblib": "joblib",
}
GPU_MODULES = {
    "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "psutil": "psutil", "torch": "torch",
    "xgboost": "xgboost", "scipy": "scipy",
}

bench3_image = (
    flyte.Image.from_debian_base(name="rt-bench3", python_version=PYTHON)
    .with_apt_packages("libgomp1")
    .with_pip_packages(*WORKLOAD_PINS)
    .with_pip_packages(*K8S3_CPU_PINS)
    .with_pip_packages(TORCH_PIN, index_url="https://download.pytorch.org/whl/cpu")
    .with_pip_packages(*_METRICS_LAYER)
    .with_pip_packages(*_FLYTE_REPIN_LAYER)
)

gpubench3_image = (
    flyte.Image.from_debian_base(name="rt-gpubench3", python_version=PYTHON)
    .with_pip_packages(TORCH_PIN, *GPU_BASE_PINS)
    .with_pip_packages(*K8S3_GPU_PINS)
    .with_pip_packages(*_METRICS_LAYER)
    .with_pip_packages(*_FLYTE_REPIN_LAYER)
)

#: The pair pod (``bench_private.stations.PAIR_RESOURCES``).
PAIR_RESOURCES = flyte.Resources(cpu=15, memory="24Gi", disk="60Gi", shm="auto")
T4_RESOURCES = flyte.Resources(cpu=3, memory="13Gi", gpu="T4:1", disk="60Gi", shm="auto")
L40S_RESOURCES = flyte.Resources(cpu=6, memory="44Gi", gpu="L40s:1", disk="80Gi", shm="auto")

_ENV = cluster_env_vars()

pair_env = flyte.TaskEnvironment(name="rt3-measure-pair", image=bench3_image, resources=PAIR_RESOURCES,
                                 interruptible=True, env_vars=_ENV)
t4_env = flyte.TaskEnvironment(name="rt3-measure-t4", image=gpubench3_image, resources=T4_RESOURCES,
                               interruptible=False, env_vars=_ENV)
l40s_env = flyte.TaskEnvironment(name="rt3-measure-l40s", image=gpubench3_image, resources=L40S_RESOURCES,
                                 interruptible=False, env_vars=_ENV)
driver_env = flyte.TaskEnvironment(
    name="rt3-driver",
    image=bench3_image,
    resources=flyte.Resources(cpu=2, memory="8Gi"),
    env_vars=_ENV,
    depends_on=[pair_env, t4_env, l40s_env],
)

__all__ = ["CPU_MODULES", "GPU_MODULES", "K8S3_CPU_PINS", "K8S3_GPU_PINS", "bench3_image", "driver_env",
           "gpubench3_image", "l40s_env", "pair_env", "t4_env"]
