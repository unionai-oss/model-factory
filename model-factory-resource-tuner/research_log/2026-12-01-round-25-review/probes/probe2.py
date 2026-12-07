import json, itertools, numpy as np
from resource_tuner.bench_all import scoring as S, grid as G
from resource_tuner.bench import grid as BG
from resource_tuner.bench_cpu.grid import peak_window
rng = np.random.default_rng(0)

def cpurow(need_mib, series, tpf=0.5):
    r = {"source": "cpu", "need_mib": need_mib, "t_peak_frac": tpf, "cpu_series_json": json.dumps(list(series))}
    nc = peak_window(list(series)); r["mean_cores"]=float(np.mean(series)); r["need_cores"]=nc
    r["label_mem"]=G.mem_cell(need_mib); r["label_cpu"]=G.cpu_cell(nc); return r
def fresh(r): return {k:v for k,v in r.items() if not k.startswith("_")}
def fmt(a): m,c,g=a; return f"({G.MEM_OPTIONS[m]},{G.CPU_OPTIONS[c]}c)"

# a population of synthetic CPU rows: bursty series, memory 0.3-8 GiB
rows=[]
for i in range(400):
    n = int(rng.integers(30,61)); base = rng.uniform(0.2,3); burst = base*rng.uniform(1,4); bl=int(rng.integers(3,20))
    s = np.full(n, base); st=int(rng.integers(0,n-bl)); s[st:st+bl]=burst; s = s*rng.uniform(0.9,1.1,n)
    rows.append(cpurow(float(np.exp(rng.uniform(np.log(300), np.log(8000)))), s, tpf=rng.uniform(0.1,0.9)))

def summarize(tag):
    ch=[S.cheapest_action(r) for r in rows]
    lab=[S.oracle_action(r) for r in rows]
    gap=[S.cost(r,*l).cost/S.min_cost(r)-1 for r,l in zip(rows,lab)]
    return ch, np.mean([c!=l for c,l in zip(ch,lab)]), np.mean(gap)

def run(tag, **kw):
    global rows
    saved = (BG.NODE_CPU, BG.NODE_MEM_GIB, BG.NODE_DOLLARS_PER_HR, S.ATTEMPT_OVERHEAD, S.DELAY_PENALTY)
    for k,v in kw.items(): setattr(BG if k.startswith("NODE") else S, k, v)
    rows=[fresh(r) for r in rows]
    ch, frac, gap = summarize(tag)
    BG.NODE_CPU, BG.NODE_MEM_GIB, BG.NODE_DOLLARS_PER_HR, S.ATTEMPT_OVERHEAD, S.DELAY_PENALTY = saved
    return ch, frac, gap

base_ch, f, g = run("base"); print(f"m6i.xlarge (default): cheapest != label on {f:.0%}, label's regret vs cheapest {g:.1%}")
for tag, kw in [("c5.4xlarge 16c/32GiB $0.68", dict(NODE_CPU=16, NODE_MEM_GIB=32, NODE_DOLLARS_PER_HR=0.68)),
                ("r6i.xlarge 4c/32GiB $0.252", dict(NODE_CPU=4, NODE_MEM_GIB=32, NODE_DOLLARS_PER_HR=0.252)),
                ("overhead 1.0 nominal h (60s run, 60s start)", dict(ATTEMPT_OVERHEAD=1.0)),
                ("delay penalty 3", dict(DELAY_PENALTY=3.0)),
                ("delay penalty 0.3", dict(DELAY_PENALTY=0.3))]:
    ch, f, g = run(tag, **kw)
    agree = np.mean([a==b for a,b in zip(ch, base_ch)])
    print(f"{tag}: cheapest != label {f:.0%}; label regret vs cheapest {g:.1%}; cheapest request same as default on {agree:.0%}")

print("--- CPU cell of the cheapest request (memory ties ignored)")
def cpu_cells():
    return [S.cheapest_action(r)[1] for r in rows]
rows=[fresh(r) for r in rows]; b=cpu_cells(); lab=[S.oracle_action(r)[1] for r in rows]
print("default: cheapest CPU cell below label on", f"{np.mean([x<l for x,l in zip(b,lab)]):.0%}", "equal", f"{np.mean([x==l for x,l in zip(b,lab)]):.0%}", "above", f"{np.mean([x>l for x,l in zip(b,lab)]):.0%}")
for tag, kw in [("c5.4xlarge", dict(NODE_CPU=16, NODE_MEM_GIB=32, NODE_DOLLARS_PER_HR=0.68)),("overhead 1.0", dict(ATTEMPT_OVERHEAD=1.0)),("delay 3", dict(DELAY_PENALTY=3.0)),("delay 0.3", dict(DELAY_PENALTY=0.3))]:
    saved = (BG.NODE_CPU, BG.NODE_MEM_GIB, BG.NODE_DOLLARS_PER_HR, S.ATTEMPT_OVERHEAD, S.DELAY_PENALTY)
    for k,v in kw.items(): setattr(BG if k.startswith("NODE") else S, k, v)
    rows=[fresh(r) for r in rows]; x=cpu_cells()
    BG.NODE_CPU, BG.NODE_MEM_GIB, BG.NODE_DOLLARS_PER_HR, S.ATTEMPT_OVERHEAD, S.DELAY_PENALTY = saved
    print(f"{tag}: CPU cell same as default on {np.mean([a==c for a,c in zip(x,b)]):.0%}; mean |diff| {np.mean([abs(a-c) for a,c in zip(x,b)]):.2f} cells")
# memory over-ask that is free under m6i but not c5
rows=[fresh(r) for r in rows]
free=[]
for r in rows:
    l=S.oracle_action(r); m2=min(l[0]+3, G.N_MEM-1)
    free.append(abs(S.ratio(r,m2,l[1],0)-1)<1e-9)
print(f"default pricing: asking 3 memory cells (~2.8x) above the label is free on {np.mean(free):.0%} of these rows")
BG.NODE_CPU, BG.NODE_MEM_GIB, BG.NODE_DOLLARS_PER_HR = 16, 32, 0.68
rows=[fresh(r) for r in rows]
free=[abs(S.ratio(r,min(S.oracle_action(r)[0]+3,G.N_MEM-1),S.oracle_action(r)[1],0)-1)<1e-9 for r in rows]
print(f"c5.4xlarge pricing: same over-ask free on {np.mean(free):.0%}")
