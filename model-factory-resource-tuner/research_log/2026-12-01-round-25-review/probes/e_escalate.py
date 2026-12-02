"""Area-chair check: price of under- vs over-asking memory under the simulator's free x2 escalation."""
from resource_tuner.bench_all import scoring, grid
def row(need_mib, tpf, cores=1.0):
    return {"source": "mem", "need_mib": need_mib, "t_peak_frac": tpf, "mean_cores": cores,
            "cpu_series_json": "[]", "label_mem": grid.mem_cell(need_mib), "label_cpu": grid.cpu_cell(cores),
            "label_gpu": grid.NO_GPU, "peak_gpu_gib": float("nan")}
for need, tpf in ((3000, 0.5), (3000, 0.9), (12000, 0.5), (700, 0.5)):
    r = row(need, tpf)
    lab = r["label_mem"]; c = r["label_cpu"]
    best = scoring.min_cost(r)
    out = []
    for d in (-4, -3, -2, -1, 0, 1, 2, 3):
        m = lab + d
        if 0 <= m < grid.N_MEM:
            o = scoring.cost(r, m, c, grid.NO_GPU)
            out.append(f"{d:+d}:{o.cost/best:5.2f}({o.attempts})")
    print(f"need {need} MiB tpf {tpf} label {grid.MEMORY_GRID_MIB[lab]:.0f}Mi  ratio(attempts) by cells from label: " + "  ".join(out))
