import numpy as np
from resource_tuner.bench_all import grid, scoring
from resource_tuner.bench.scoring import bayes_mem_index, default_cost_matrix
from resource_tuner.bench_gpu import scoring as gs
from resource_tuner.bench_gpu.grid import DEVICES
rng = np.random.default_rng(0)
N = len(gs.CELLS)
print("GPU cells", gs.CELLS)
print("devices of cells", [grid.device_of(g+1) for g in range(N)])
H = gs.hit_matrix(); C = gs.cost_matrix()
diff_dev = 0; extra = []
for _ in range(20000):
    a = np.zeros(N); centre = rng.integers(0, N); 
    w = rng.dirichlet(np.ones(3)*0.7)
    for k, d in enumerate((-1, 0, 1)):
        a[min(max(centre+d,0),N-1)] += w[k]
    h = gs.decode_index(a); b = gs.bayes_index(a)
    dh, db = grid.device_of(h+1), grid.device_of(b+1)
    if dh != db:
        diff_dev += 1
        extra.append((C[h] @ a) / (C[b] @ a) - 1)
print(f"hit vs bayes pick a different device on {diff_dev/20000:.1%} of random 3-cell dists; "
      f"when they differ, hit-decode expected cost is +{np.mean(extra):.1%} (median {np.median(extra):.1%})")
# memory: GiB-hour C vs dominant-share dollar cost at a fixed CPU request
Cm = default_cost_matrix()
from resource_tuner.bench.scoring import simulate_run
NM = grid.N_MEM
def dollar_C(cpu_idx_in_benchgrid_cores):
    M = np.zeros((NM, NM))
    for j in range(NM):
        need = grid.MEMORY_GRID_MIB[j]*(0.85 if j else 0.5)
        base = None
        for m in range(NM):
            pass
    return M
# use the combined-bench simulator directly with synthetic rows
def row(need, cores):
    return {"source":"mem","need_mib":need,"t_peak_frac":0.5,"mean_cores":cores,"cpu_series_json":"[]",
            "label_mem":grid.mem_cell(need),"label_cpu":grid.cpu_cell(cores)}
diffs=0; ex=[]; T=0
for _ in range(5000):
    cores = float(rng.choice([0.5,1,2,4]))
    centre = rng.integers(2, NM-3); w = rng.dirichlet(np.ones(4)*0.7)
    p = np.zeros(NM)
    for k,d in enumerate((-1,0,1,2)): p[centre+d]+=w[k]
    rows=[row(grid.MEMORY_GRID_MIB[j]*(0.85 if j else 0.5), cores) for j in range(NM)]
    c = grid.cpu_cell(cores)
    costs = np.array([[scoring.cost(rows[j], m, c, 0).cost/scoring.oracle_cost(rows[j]) for j in range(NM)] for m in range(NM)])
    mb = bayes_mem_index(p); mo = int(np.argmin(costs @ p)); T+=1
    if mb!=mo:
        diffs+=1; ex.append((costs[mb]@p)/(costs[mo]@p)-1)
print(f"memory: GiB-hour C vs combined-bench dollar cost at the true CPU cell pick different cells on {diffs/T:.1%}; "
      f"excess expected cost when they differ +{np.mean(ex):.1%} (median {np.median(ex):.1%})")
