from resource_tuner.bench_all import k8s, grid
from resource_tuner.bench import grid as mgrid
import importlib
peak=300.0
sizes={"x":50*2**20}
for st in k8s.STAGINGS:
    released = k8s.twin_need_mib(k8s.flyte_need_mib(peak), sizes, st)
    probe_mem = k8s.twin_need_mib(mgrid.required_memory_mib(peak), sizes, st)  # what k8s_probe._twin_label_mib computes for a RightSizeMem row today
    print(st, round(released,1), grid.MEMORY_GRID_MIB[grid.mem_cell(released)], round(probe_mem,1), grid.MEMORY_GRID_MIB[grid.mem_cell(probe_mem)])
