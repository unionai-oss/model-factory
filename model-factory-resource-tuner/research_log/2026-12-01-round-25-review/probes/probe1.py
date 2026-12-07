import json, numpy as np
from resource_tuner.bench_all import scoring as S, grid as G
from resource_tuner.bench_cpu.grid import peak_window

def cpurow(need_mib, series=None, mean=None, tpf=0.5, source="cpu"):
    r = {"source": source, "need_mib": need_mib, "t_peak_frac": tpf}
    if series is not None:
        r["cpu_series_json"] = json.dumps(list(series)); nc = peak_window(list(series)); r["mean_cores"]=float(np.mean(series))
    else:
        r["cpu_series_json"] = "[]"; nc = mean; r["mean_cores"]=mean
    r["need_cores"]=nc
    r["label_mem"]=G.mem_cell(need_mib); r["label_cpu"]=G.cpu_cell(nc)
    return r
def fmt(a): m,c,g=a; return f"({G.MEM_OPTIONS[m]}, {G.CPU_OPTIONS[c]}c, {G.GPU_OPTIONS[g]})"

print("== 1. non-dominant axis is free (mem row, 3000MiB need, 0.5 mean cores)")
r = cpurow(3000, mean=0.5, source="mem")
lab = S.oracle_action(r); print("label", fmt(lab), "label cost", round(S.oracle_cost(r),5))
for c in range(0, 8):
    print("  cpu", G.CPU_OPTIONS[c], "ratio vs label", round(S.ratio(r, lab[0], c, 0),3))
print("  cheapest", fmt(S.cheapest_action(r)), round(S.min_cost(r),5))

print("== 2. CPU-heavy pod: memory over-ask free; cheapest tie-break")
r = cpurow(600, series=[4.0]*60, source="cpu")
lab = S.oracle_action(r); print("label", fmt(lab))
for m in (2,5,8,10,12,13):
    print("  mem", G.MEM_OPTIONS[m], "ratio", round(S.ratio(r, m, lab[1], 0),3))
print("  cheapest", fmt(S.cheapest_action(r)))

print("== 3. GPU for tiny CPU task")
r = cpurow(200, mean=0.2, source="mem")
lab=S.oracle_action(r); print("label", fmt(lab), "ratio with T4:", round(S.ratio(r, lab[0], lab[1], 1),1), "with 176GiB:", round(S.ratio(r, lab[0], lab[1], G.N_GPU-1),1))
r = cpurow(20000, mean=6, source="mem")
lab=S.oracle_action(r); print("big pod label", fmt(lab), "ratio with T4:", round(S.ratio(r, lab[0], lab[1], 1),2))

print("== 4. GPU: failure vs success")
def gpurow(peak, sharded=False, tpf=0.1):
    from resource_tuner.bench_gpu import grid as GG
    r={"source":"gpu","peak_gpu_gib":peak,"t_peak_frac":tpf,"sharded":sharded,"gpu_imbalance":1.25}
    oc = GG.oracle_cell(peak, sharded, 1.25); r["label_gpu"]=1+oc; return r
r = gpurow(100, sharded=True)
print("label", fmt(S.oracle_action(r)), "cheapest", fmt(S.cheapest_action(r)))
for g in range(1, G.N_GPU):
    o = S.cost(r,0,0,g); print(f"  ask {G.GPU_OPTIONS[g]:>7} dev {G.DEVICES[G.device_of(g)].name:>6} attempts {o.attempts} failed {o.failed} ratio {o.cost/S.min_cost(r):.3f}")
o=S.cost(r,0,0,0); print("  ask none: attempts", o.attempts, "failed", o.failed, "ratio", round(o.cost/S.min_cost(r),3))
