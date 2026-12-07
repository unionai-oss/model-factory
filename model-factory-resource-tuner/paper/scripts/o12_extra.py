"""Round 25, O-12(a): paired comparisons beyond ``o12.py analyze``'s rule-1 block, per seed.

    uv run python paper/scripts/o12_extra.py <raw dir> <out json>
"""
import json
import os
import sys

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
from o12 import RUNS, Seed  # noqa: E402
from resource_tuner.bench_all import offline_decode as od  # noqa: E402

PAIRS = [  # (a, b): regret(a) - regret(b) on Job pods
    ("jev-pointer|joint-emp", "rl-pointer|joint-emp"),
    ("jev-pointer|joint-emp", "rl-pointer-argmax|stored"),
    ("jev-pointer|joint-emp", "jev-pointer|stored"),
    ("jev-pointer|joint-emp", "rules-sized|stored"),
    ("jev-pointer|joint-emp", "gate-rl-pointer|stored"),
    ("jev-pointer|joint-emp", "pool-jev-pointer|joint-emp"),
    ("pool-jev-pointer|joint-emp", "pool-jev-pointer|stored"),
    ("pool-jev-pointer|joint-emp", "rules-sized|stored"),
    ("rl-pointer|joint-emp", "rules-sized|stored"),
    ("gbt-dist|joint-emp", "gbt-dist|stored"),
    ("jev-pointer|joint-syn", "rl-pointer-argmax|stored"),
    ("jev-pointer|cost", "rl-pointer-argmax|stored"),
    ("jev-pointer-k8s|joint-emp", "jev-pointer-flyte|joint-emp"),
    ("jev-pointer|joint-emp", "jev-pointer-k8s|joint-emp"),
    ("jev-pointer-flyte-adapt|joint-emp", "jev-pointer-k8s|joint-emp"),
    ("jev-pointer-flyte-adapt-prompt|joint-emp", "jev-pointer-k8s|joint-emp"),
]

out = {}
for tag in RUNS:
    f = os.path.join(sys.argv[1], f"{tag}-decode.b64")
    if not os.path.exists(f):
        continue
    s = Seed(od.decode_payload(open(f).read()))
    out[tag] = {f"{a} - {b}": {sp: s.diff(a, b, sp) for sp in ("test", "ood")} for a, b in PAIRS}
    # the cheapest share of each approach's regret: how much is a GPU given to a CPU task (by source)
for tag, x in out.items():
    for k, v in x.items():
        t, u = v["test"], v["ood"]
        print(tag, f"{k:70s} test {t['diff'][0]*100:+.1f} [{t['diff'][1]*100:+.1f}, {t['diff'][2]*100:+.1f}]"
              f"  unseen {u['diff'][0]*100:+.1f} [{u['diff'][1]*100:+.1f}, {u['diff'][2]*100:+.1f}]"
              f" fam [{u['diff_fam'][1]*100:+.1f}, {u['diff_fam'][2]*100:+.1f}]")
json.dump(out, open(sys.argv[2], "w"))
