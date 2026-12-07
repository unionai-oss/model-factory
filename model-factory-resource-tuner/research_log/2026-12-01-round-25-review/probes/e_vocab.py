"""Area-chair check: does each family own its vocabulary? For each family, the share of its
identifier/attribute tokens that occur in at least one OTHER family's code (same corpus and
across corpora), and how many distinct function names / input names it uses."""
import ast, collections, json, re, sys
from resource_tuner.bench import dataset as md
from resource_tuner.bench_cpu import dataset as cd
from resource_tuner.bench_gpu import dataset as gd

def gen(mod, n, prof=None):
    try:
        return mod.generate_runs(n, seed=0, profile=prof) if prof else mod.generate_runs(n, seed=0)
    except TypeError:
        return mod.generate_runs(n, seed=0)

STOP = set(dir(__builtins__)) | {"self","os","time","json","np","pd","pl","torch","nn","F","flyte","File","env","path","passes","t0","TIME_BUDGET_S","result","out"}
def toks(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    s = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute): s.add("."+n.attr)
        elif isinstance(n, ast.Name): s.add(n.id)
        elif isinstance(n, ast.keyword) and n.arg: s.add(n.arg+"=")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"[A-Za-z_][\w ]{2,30}", n.value): s.add("'"+n.value+"'")
    return s - STOP

fam_tok = collections.defaultdict(collections.Counter); fam_n = collections.Counter()
fnames = collections.defaultdict(set); held = set()
for src, mod, n, prof in (("mem", md, 60, None), ("cpu", cd, 60, "big"), ("gpu", gd, 60, "big")):
    rows = gen(mod, n, prof)
    seen = set()
    for r in rows:
        if r["task_id"] in seen: continue
        seen.add(r["task_id"])
        key = f"{src}:{r['family']}"
        if r["split"] == "ood": held.add(key)
        fam_n[key] += 1
        for t in toks(r["task_code"]): fam_tok[key][t] += 1
        m = re.search(r"async def (\w+)\(", r["task_code"]); fnames[key].add(m.group(1) if m else "?")
# "core" vocabulary of a family = tokens in >=20% of its tasks
core = {k: {t for t, c in v.items() if c >= 0.2 * fam_n[k]} for k, v in fam_tok.items()}
print(f"{'family':28s} {'held':4s} {'core':>4s} {'shared_any':>10s} {'shared_train':>12s} {'func_names':>10s}")
for k in sorted(core):
    others = set().union(*(core[o] for o in core if o != k))
    train_others = set().union(*(core[o] for o in core if o != k and o not in held))
    c = core[k]
    print(f"{k:28s} {'yes' if k in held else '':4s} {len(c):4d} {len(c & others)/max(len(c),1):10.2f} {len(c & train_others)/max(len(c),1):12.2f} {len(fnames[k]):10d}")
# tokens unique to one family (a family fingerprint)
uniq = {k: sorted(core[k] - set().union(*(core[o] for o in core if o != k))) for k in core}
for k in sorted(held):
    print(k, "unique core tokens:", uniq[k][:25])
