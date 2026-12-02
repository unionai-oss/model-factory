"""Run paper_export on a finished factory run's outputs; write each part to <dst>/<run>-<part>.json.gz.

Parts: rows, picks, prompts, probs (round 25, O-0: the decoded variants' per-pod
distributions, requests and costs; the parquet stays in the object store, its URI and
the acceptance summary come back, and it is published as the artifact
``rt-paper-probs-<tag>``), overlap-<n> (round 25, O-17)."""
import asyncio, base64, gzip, json, os, sys, flyte, flyte.io
from flyte.remote import Action
flyte.init_from_config(".flyte/config.yaml")
sys.path.insert(0, ".")
from resource_tuner.bench_all.paper import paper_export, paper_publish

def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x

#: Every export is a read-only CPU job: spot pools, and a timeout that drives the retry.
EXPORT = dict(interruptible=True, retries=2, timeout=flyte.Timeout(max_runtime=3 * 3600))

run, dst, parts, tag = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
corpus, dirs = None, []
for a in Action.listall(for_run_name=run):
    t = str(a.task_name)
    if "SUCCEEDED" not in str(a.phase):
        continue
    if t.endswith(("join_corpora", "fit_all_arm", "rl_all_policy", "pool_all_arms", "gate_all_arms")):
        o = sync(sync(a.details()).outputs())
        v = o[0] if isinstance(o, (list, tuple)) else o
        if t.endswith("join_corpora"):
            corpus = v
        else:
            dirs.append(v)
print("corpus", corpus is not None, "dirs", len(dirs))
task = paper_export.override(**EXPORT)
runs = [(p, flyte.with_runcontext(name=f"rt-paper-{tag}-{p}").run(task, corpus=corpus, arm_dirs=dirs, part=p))
        for p in parts]
for p, r in runs:
    print(p, r.url, flush=True)
for p, r in runs:
    r.wait(quiet=True)
    o = sync(r.outputs())
    v = o[0] if isinstance(o, (list, tuple)) else o
    with open(os.path.join(dst, f"{run}-{p}.json.gz"), "wb") as f:
        f.write(base64.b64decode(v))
    print(p, "done", len(v), flush=True)
    if p == "probs":
        uri = json.loads(gzip.decompress(base64.b64decode(v)))["uri"]
        pub = flyte.with_runcontext(name=f"rt-paper-{tag}-probs-publish").run(
            paper_publish.override(interruptible=True, timeout=flyte.Timeout(max_runtime=1800)),
            f=flyte.io.File.from_existing_remote(uri), name=f"rt-paper-probs-{tag}",
            description=f"Per-pod probs, requests and costs of every decoded variant of {run} (round 25, O-0)")
        print("publish", pub.url, flush=True)
        pub.wait(quiet=True)
        print("publish done", flush=True)
