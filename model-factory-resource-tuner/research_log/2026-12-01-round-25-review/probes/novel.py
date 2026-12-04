from resource_tuner.bench import dataset as md
from resource_tuner.bench_cpu import dataset as cd
from resource_tuner.bench_gpu import dataset as gd
tot = {}
for name, rows in (("mem", md.generate_runs(400, seed=0)), ("cpu", cd.generate_runs(450, seed=0, profile="big")), ("gpu", gd.generate_runs(500, seed=0))):
    train = {(r["family"], r["task_code"]) for r in rows if r["split"]=="train"}
    test = [r for r in rows if r["split"]=="test"]
    nov = sum((r["family"], r["task_code"]) not in train for r in test)
    tot[name] = (len(test), nov)
    print(name, "test runs", len(test), "novel-code test runs", nov)
T = sum(a for a,b in tot.values()); N = sum(b for a,b in tot.values())
print("novel share of test runs (before usability filter):", N/T, "GPU share of novel:", tot["gpu"][1]/N)
