import json, difflib, collections, sys
from resource_tuner.bench import dataset as md
from resource_tuner.bench_cpu import dataset as cd
from resource_tuner.bench_gpu import dataset as gd
import inspect
def gen(mod, n, **kw):
    try:
        return mod.generate_runs(n, seed=0, **kw)
    except TypeError:
        return mod.generate_runs(n, seed=0)
src = sys.argv[1]
mod = {"mem": md, "cpu": cd, "gpu": gd}[src]
n = {"mem": 400, "cpu": 450, "gpu": 500}[src]
kw = {"profile": "big"} if src=="cpu" and "profile" in inspect.signature(cd.generate_runs).parameters else {}
rows = mod.generate_runs(n, seed=0, **kw)
tasks = {}
for r in rows:
    tasks.setdefault(r["task_id"], r)
by = collections.defaultdict(lambda: collections.defaultdict(list))
for t in tasks.values():
    by[t["family"]][t["split"]].append(t["task_code"])
tot_test = seen = 0
for fam, sp in sorted(by.items()):
    train = set(sp.get("train", []))
    allc = set(c for v in sp.values() for c in v)
    test = sp.get("test", [])
    s = sum(c in train for c in test)
    tot_test += len(test); seen += s
    # novelty of new test programs: changed lines vs nearest train program
    nov = []
    trl = [c.splitlines() for c in train]
    for c in set(test) - train:
        cl = c.splitlines()
        best = min((sum(1 for op in difflib.ndiff(cl, t) if op[:1] in "+-") for t in trl), default=-1)
        nov.append(best)
    nov.sort()
    med = nov[len(nov)//2] if nov else None
    print(f"{fam:20s} distinct={len(allc):4d} train_distinct={len(train):4d} test={len(test):4d} test_seen={s/len(test) if test else float('nan'):.2f} novel_test_prog={len(nov)} median_changed_lines_vs_nearest_train={med}")
print("overall test task share with seen code:", seen/max(tot_test,1))
