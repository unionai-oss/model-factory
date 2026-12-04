import collections
from resource_tuner.bench import dataset as md
from resource_tuner.bench_all import k8s
rows = md.generate_runs(400, seed=0)
tasks = {r["task_id"]: r for r in rows}
c = collections.Counter(); cs = collections.Counter(); prog = collections.defaultdict(set)
for t in tasks.values():
    st = k8s.staging_for("mem:"+t["task_id"])
    c[(t["split"], st)] += 1; cs[st]+=1
    if t["split"]=="test": prog[(t["family"], t["task_code"])].add(st)
print(cs)
for sp in ("train","val","test","ood"):
    n = sum(v for (s,_),v in c.items() if s==sp)
    print(sp, {st: round(c[(sp,st)]/n,3) for st in k8s.STAGINGS})
# test programs seen in train under the SAME staging
train_ps = collections.defaultdict(set)
for t in tasks.values():
    if t["split"]=="train": train_ps[(t["family"], t["task_code"])].add(k8s.staging_for("mem:"+t["task_id"]))
same = tot = 0
for t in tasks.values():
    if t["split"]!="test": continue
    tot+=1; same += k8s.staging_for("mem:"+t["task_id"]) in train_ps.get((t["family"],t["task_code"]),set())
print("test tasks whose exact (program, staging) appears in train:", same/tot)
