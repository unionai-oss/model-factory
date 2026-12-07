import json, statistics
from resource_tuner.bench import dataset as md
rows = md.generate_runs(400, seed=0)
for fam in ("image_batch","numpy_linalg"):
    rs = [r for r in rows if r["family"]==fam]
    mm = [r for r in rs if 'mmap_mode="r"' in r["task_code"]]
    sizes=[]
    for r in mm:
        s = json.loads(r["inputs_json"])
        b = 0
        for x in s:
            if x["fmt"]=="npy":
                n=1
                for d in x["shape"]: n*=d
                b += n*(1 if x["dtype"]=="uint8" else (4 if "32" in x["dtype"] else 8))
        sizes.append(b/2**20)
    sizes.sort()
    print(fam, "runs", len(rs), "mmap runs", len(mm), f"share {len(mm)/len(rs):.2f}", "input MiB p10/p50/p90", [round(sizes[int(q*len(sizes))]) for q in (.1,.5,.9)] if sizes else None)
