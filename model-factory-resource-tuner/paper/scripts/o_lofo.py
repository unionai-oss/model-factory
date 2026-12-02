"""Round 25, O-11 (trees LOFO-33), O-10 (compressibility) and O-20's inputs: launch the
in-cluster tasks (``resource_tuner.bench_all.offline_lofo``), save their inline outputs,
and analyze them.

    uv run python paper/scripts/o_lofo.py launch <dir> [suffix]      O-11's 7 fold tasks + the LM task
    uv run python paper/scripts/o_lofo.py launch-o10 <dir> [suffix]  O-10's perturbation tasks
    uv run python paper/scripts/o_lofo.py analyze <dir>              -> <dir>/o-lofo-analysis.json, .md

Every task is a read-only CPU job on spot (interruptible, 2 retries, 4 h max runtime) that
reads rsk-k8s-2's corpus and the ``rt-paper-probs-k2s{1,2,3}`` exports (O-0) and returns
gzipped JSON inline (the laptop has no data-plane credentials). Runs are named
``rt-olofo-...``; at most 8 run at once.
"""
from __future__ import annotations

import base64
import gzip
import json
import math
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONSOLE = "https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/"
CORPUS = ("s3://union-oc-production-demo-raw/zt/demo/resource-tuner-model-factory/development/rsk-k8s-2/"
          "bdrf62hze3eov64062i7c0uwy/rsk-k8s-2-bdrf62hze3eov64062i7c0uwy-0/cc791b3f06aaaae18fbf98fbff579a49/corpus.parquet")
UNSEEN = ["cpu:duckdb_sql", "cpu:pyarrow_csv", "gpu:knn_search", "gpu:llm_generate", "gpu:recsys_train",
          "mem:duckdb_sql", "mem:image_batch"]
SEEN = ["cpu:io_bound", "cpu:mixed_phases", "cpu:numpy_blas", "cpu:pandas_serial", "cpu:polars_groupby",
        "cpu:process_pool", "cpu:python_threadpool", "cpu:sklearn_ensemble", "cpu:torch_cpu",
        "gpu:blocked_gemm", "gpu:cnn_train", "gpu:encoder_infer", "gpu:gpt_train", "gpu:lm_finetune",
        "gpu:loader_bound", "gpu:mlp_tabular",
        "mem:csv_chunked", "mem:jsonl_records", "mem:numpy_linalg", "mem:pandas_groupby", "mem:pandas_join",
        "mem:polars_pipeline", "mem:python_grouping", "mem:sklearn_fit", "mem:tfidf_text", "mem:torch_train"]
O10 = [("none", 0), ("parquet", 0), ("parquet", 1), ("all", 0)]


# ── launching ───────────────────────────────────────────────────────────


def _cluster():
    import asyncio

    import flyte
    import flyte.io
    from flyte.remote import Artifact

    os.chdir(ROOT)
    flyte.init_from_config(".flyte/config.yaml")
    sys.path.insert(0, ROOT)

    def sync(x):
        return asyncio.run(x) if asyncio.iscoroutine(x) else x

    probs = [flyte.io.File.from_existing_remote(sync(Artifact.get(f"rt-paper-probs-k2s{k}")).pb2.spec.value.scalar.blob.uri)
             for k in (1, 2, 3)]
    return flyte, flyte.io.File.from_existing_remote(CORPUS), probs, sync


def _save(dst, name, r, sync):
    r.wait(quiet=True)
    o = sync(r.outputs())
    v = o[0] if isinstance(o, (list, tuple)) else o
    data = base64.b64decode(v)  # before opening the file: a failed run must not leave an empty one
    with open(os.path.join(dst, f"{name}.json.gz"), "wb") as f:
        f.write(data)
    print(name, "saved", len(v), flush=True)


def launch(dst: str, suffix: str = "") -> None:
    flyte, corpus, probs, sync = _cluster()
    from resource_tuner.bench_all.offline_lofo import _ENV, lofo_folds, lofo_lm

    chunks = [UNSEEN] + [SEEN[i::6] for i in range(6)]
    runs = []
    for k, fams in enumerate(chunks):
        name = f"rt-olofo-lofo-{k}{suffix}"
        r = flyte.with_runcontext(name=name).run(lofo_folds.override(**_ENV), corpus=corpus, families=fams,
                                                 protocols=["flat", "nested"], probs1=probs[0] if k == 0 else None)
        runs.append((f"lofo-{k}", r))
        print(name, r.url, fams, flush=True)
    name = f"rt-olofo-lm{suffix}"
    r = flyte.with_runcontext(name=name).run(lofo_lm.override(**_ENV), corpus=corpus, probs=probs)
    runs.append(("lm", r))
    print(name, r.url, flush=True)
    for n, r in runs:
        _save(dst, n, r, sync)


def relaunch_unseen(dst: str) -> None:
    """The 7 unseen families' folds in two smaller runs with more retries (rt-olofo-lofo-0
    lost two attempts to spot reclaims and was aborted on its last one)."""
    flyte, corpus, probs, sync = _cluster()
    from resource_tuner.bench_all.offline_lofo import _ENV, lofo_folds

    env = {**_ENV, "retries": 6}
    runs = []
    for tag, fams in (("0a", UNSEEN[:4]), ("0b", UNSEEN[4:])):
        name = f"rt-olofo-lofo-{tag}"
        r = flyte.with_runcontext(name=name).run(lofo_folds.override(**env), corpus=corpus, families=fams,
                                                 protocols=["flat", "nested"], probs1=probs[0])
        runs.append((f"lofo-{tag}", r))
        print(name, r.url, fams, flush=True)
    for n, r in runs:
        _save(dst, n, r, sync)


def launch_split(dst: str, tag: str, fams: str) -> None:
    """One run per family (``rt-olofo-lofo-<tag><a, b, ...>``, retries 6): a chunk that kept
    losing its spot node (rt-olofo-lofo-1) re-run in pieces, so a reclaim costs one fold."""
    flyte, corpus, _probs, sync = _cluster()
    from resource_tuner.bench_all.offline_lofo import _ENV, lofo_folds

    runs = []
    for i, f in enumerate(fams.split(",")):
        name = f"rt-olofo-lofo-{tag}{chr(ord('a') + i)}"
        r = flyte.with_runcontext(name=name).run(lofo_folds.override(**{**_ENV, "retries": 6}), corpus=corpus,
                                                 families=[f], protocols=["flat", "nested"])
        runs.append((name.removeprefix("rt-olofo-"), r))
        print(name, r.url, f, flush=True)
    for n, r in runs:
        _save(dst, n, r, sync)


def fetch(dst: str, names: str) -> None:
    """Wait for runs ``rt-olofo-<name>`` and save each one's output as ``<name>.json.gz``."""
    flyte, _corpus, _probs, sync = _cluster()
    from flyte.remote import Run

    for n in names.split(","):
        p = os.path.join(dst, f"{n}.json.gz")
        if os.path.exists(p):
            continue
        try:
            _save(dst, n, Run.get(f"rt-olofo-{n}"), sync)
        except Exception as e:  # noqa: BLE001 -- keep fetching the others
            print(n, "failed:", repr(e)[:300], flush=True)


def launch_o10(dst: str, which: str = "") -> None:
    """`which`: comma-separated ``<variant>-<draw>`` (default all of ``O10``)."""
    flyte, corpus, probs, sync = _cluster()
    from resource_tuner.bench_all.offline_lofo import _ENV, o10_perturb

    runs = []
    suffix = "-r2"  # rt-olofo-o10-parquet-0 (retries 2) was aborted before it started, to stay at 8 runs
    todo = [tuple(w.rsplit("-", 1)) for w in which.split(",")] if which else O10
    for variant, draw in [(v, int(d)) for v, d in todo]:
        name = f"rt-olofo-o10-{variant}-{draw}{suffix}"
        r = flyte.with_runcontext(name=name).run(o10_perturb.override(**{**_ENV, "retries": 6}), corpus=corpus, probs=probs,
                                                 variant=variant, draw=draw)
        runs.append((f"o10-{variant}-{draw}", r))
        print(name, r.url, flush=True)
    for n, r in runs:
        _save(dst, n, r, sync)


# ── statistics over families ────────────────────────────────────────────

RNG = np.random.default_rng(0)
B = 4000


def _weights(k: int) -> np.ndarray:
    """Poisson(1) cluster weights, B replicates with at least one family each."""
    W = RNG.poisson(1.0, size=(2 * B, k))
    return W[W.sum(1) > 0][:B]


def reg(cell) -> float | None:
    return None if not cell else cell[1] / cell[0] - 1


def fam_stats(cells: dict[str, list]) -> dict:
    """cells: family -> [pods, ratio sum, ...]. Equal-weight family mean (t CI), pod-weighted
    mean (family-cluster Poisson bootstrap CI), median, quartiles, worst family."""
    fams = sorted(f for f, c in cells.items() if c)
    n = np.array([cells[f][0] for f in fams], float)
    s = np.array([cells[f][1] for f in fams], float)
    m = s / n - 1
    k = len(fams)
    from scipy import stats

    se = m.std(ddof=1) / math.sqrt(k) if k > 1 else float("nan")
    tq = stats.t.ppf(0.975, k - 1) if k > 1 else float("nan")
    W = _weights(k)
    est = (W @ s) / np.maximum(W @ n, 1e-9) - 1
    return {"k": k, "fam_mean": float(m.mean()), "fam_ci": [float(m.mean() - tq * se), float(m.mean() + tq * se)],
            "pod_mean": float(s.sum() / n.sum() - 1), "pod_ci": [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))],
            "median": float(np.median(m)), "q1": float(np.quantile(m, 0.25)), "q3": float(np.quantile(m, 0.75)),
            "worst": float(m.max()), "worst_family": fams[int(m.argmax())], "per_family": dict(zip(fams, m.tolist()))}


def paired(a: dict[str, list], b: dict[str, list]) -> dict:
    """a - b per family (family means): mean, t CI, sign-flip p, wins of a; and pod-weighted
    difference with a family-cluster bootstrap CI."""
    fams = sorted(f for f in a if a[f] and b.get(f))
    d = np.array([reg(a[f]) - reg(b[f]) for f in fams])
    n = np.array([a[f][0] for f in fams], float)
    k = len(fams)
    from scipy import stats

    se = d.std(ddof=1) / math.sqrt(k)
    tq = stats.t.ppf(0.975, k - 1)
    obs = abs(d.mean())
    if k <= 16:
        signs = np.array([[1 if (i >> j) & 1 else -1 for j in range(k)] for i in range(2 ** k)])
    else:
        signs = RNG.choice([-1, 1], size=(100_000, k))
    p = float(np.mean(np.abs((signs * d).mean(1)) >= obs - 1e-12))
    W = _weights(k)
    est = (W @ (d * n)) / np.maximum(W @ n, 1e-9)
    return {"k": k, "mean": float(d.mean()), "ci": [float(d.mean() - tq * se), float(d.mean() + tq * se)],
            "sign_flip_p": p, "wins": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "pod_mean": float((d * n).sum() / n.sum()),
            "pod_ci": [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]}


def _load(path):
    return json.load(gzip.open(path))


# ── analysis ────────────────────────────────────────────────────────────

T_ARMS = ("static", "rules", "rules-sized", "trees", "trees-argmax", "trees-sel", "gate-knn-q95", "gate-sel",
          "router-trees", "router-gate", "lofo-selected")


def _fmt(x, pct=True):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{100 * x:.1f}" if pct else f"{x:.3g}")


def analyze(d: str) -> None:
    folds = []
    for f in sorted(os.listdir(d)):
        if f.startswith("lofo-") and f.endswith(".json.gz"):
            part = _load(os.path.join(d, f))
            folds += part["folds"]
            if "paper_trees_check" in part:
                paper_check = part["paper_trees_check"]
    res: dict = {"lofo": {}, "paired": {}, "choices": {}, "checks": {}}
    res["checks"]["paper_trees"] = locals().get("paper_check")
    by = {(fo["protocol"], fo["held"]): fo for fo in folds}
    fams_all = sorted({fo["held"] for fo in folds})
    res["checks"]["n_families"] = len(fams_all)
    subsets = {"33": fams_all, "26 seen": [f for f in fams_all if f not in UNSEEN],
               "7 unseen": [f for f in fams_all if f in UNSEEN]}
    md = []
    for proto in ("flat", "nested"):
        for sl in ("k8s", "flyte", "all"):
            for sub, fams in subsets.items():
                for arm in T_ARMS:
                    cells = {f: by[(proto, f)]["arms"][arm].get(sl) for f in fams if (proto, f) in by}
                    if any(cells.values()):
                        res["lofo"][f"{proto}|{sl}|{sub}|{arm}"] = fam_stats(cells)
                for a, b in (("rules-sized", "trees"), ("rules-sized", "trees-sel"), ("rules-sized", "gate-sel"),
                             ("rules-sized", "router-gate"), ("rules-sized", "lofo-selected"), ("trees-sel", "trees"),
                             ("router-gate", "gate-sel"), ("rules-sized", "rules")):
                    A = {f: by[(proto, f)]["arms"][a].get(sl) for f in fams if (proto, f) in by}
                    Bc = {f: by[(proto, f)]["arms"][b].get(sl) for f in fams if (proto, f) in by}
                    if sum(1 for f in A if A[f] and Bc.get(f)) > 2:
                        res["paired"][f"{proto}|{sl}|{sub}|{a} - {b}"] = paired(A, Bc)
        ch = [by[(proto, f)]["choices"] for f in fams_all if (proto, f) in by]
        res["choices"][proto] = {
            "selected": Counter(c["selected"] for c in ch), "readout": Counter(c["readout"] for c in ch),
            "theta": Counter(str(c["theta"]) for c in ch), "gate": Counter(f"{c['gate'][0]}@{c['gate'][1]}" for c in ch),
            "gate_sent_E": {f: by[(proto, f)]["choices"]["gate_sent_E"] for f in fams_all if (proto, f) in by},
            "rules": {f: by[(proto, f)]["choices"]["rules"] for f in fams_all if (proto, f) in by},
            "per_family": {f: {k: by[(proto, f)]["choices"][k] for k in ("selected", "readout", "theta", "gate")}
                           for f in fams_all if (proto, f) in by}}

    # the headline table: Job pods, 33 families
    md.append("## O-11: trees and rules, LOFO-33 (Job pods; regret %, cheapest-request oracle)\n")
    for proto in ("nested", "flat"):
        md.append(f"\n### protocol: {proto}\n")
        md.append("| approach | family mean [t 95%] | pod mean [family bootstrap 95%] | median | IQR | worst (family) | 7 unseen family mean | 26 seen family mean |")
        md.append("|---|---|---|---|---|---|---|---|")
        for arm in T_ARMS:
            x = res["lofo"].get(f"{proto}|k8s|33|{arm}")
            if not x:
                continue
            u = res["lofo"].get(f"{proto}|k8s|7 unseen|{arm}")
            s = res["lofo"].get(f"{proto}|k8s|26 seen|{arm}")
            md.append(f"| {arm} | {_fmt(x['fam_mean'])} [{_fmt(x['fam_ci'][0])}, {_fmt(x['fam_ci'][1])}] | "
                      f"{_fmt(x['pod_mean'])} [{_fmt(x['pod_ci'][0])}, {_fmt(x['pod_ci'][1])}] | {_fmt(x['median'])} | "
                      f"{_fmt(x['q1'])}-{_fmt(x['q3'])} | {_fmt(x['worst'])} ({x['worst_family']}) | "
                      f"{_fmt(u['fam_mean']) if u else '--'} | {_fmt(s['fam_mean']) if s else '--'} |")
        md.append("\nPaired, per family (a - b, Job pods): mean [t 95%], sign-flip p, families where a is better\n")
        md.append("| a - b | families | mean [t 95%] | sign-flip p | a better | pod-weighted [family bootstrap] |")
        md.append("|---|---|---|---|---|---|")
        for key, x in res["paired"].items():
            p, sl, sub, ab = key.split("|")
            if p != proto or sl != "k8s":
                continue
            md.append(f"| {ab} | {sub} | {_fmt(x['mean'])} [{_fmt(x['ci'][0])}, {_fmt(x['ci'][1])}] | {x['sign_flip_p']:.3g} | "
                      f"{x['wins']}/{x['k']} | {_fmt(x['pod_mean'])} [{_fmt(x['pod_ci'][0])}, {_fmt(x['pod_ci'][1])}] |")
        c = res["choices"][proto]
        md.append(f"\nInner selections over the 33 folds: deployed approach {dict(c['selected'])}; read-out {dict(c['readout'])}; "
                  f"theta {dict(c['theta'])}; gate {dict(c['gate'])}.\n")
    # per family
    md.append("\n### Per family (nested, Job pods, regret %)\n")
    cols = ("static", "rules", "rules-sized", "trees", "trees-sel", "gate-sel", "router-gate", "lofo-selected")
    md.append("| family | " + " | ".join(cols) + " | selected | flat: rules-sized | flat: trees |")
    md.append("|---|" + "---|" * (len(cols) + 3))
    for f in fams_all:
        fo, ff = by.get(("nested", f)), by.get(("flat", f))
        if not fo:
            continue
        cells = [_fmt(reg(fo["arms"][a].get("k8s"))) for a in cols]
        md.append(f"| {f}{' (unseen)' if f in UNSEEN else ''} | " + " | ".join(cells) +
                  f" | {fo['choices']['selected']} | {_fmt(reg(ff['arms']['rules-sized'].get('k8s'))) if ff else '--'} | "
                  f"{_fmt(reg(ff['arms']['trees'].get('k8s'))) if ff else '--'} |")

    # the decision models on the 7 unseen families
    lm_path = os.path.join(d, "lm.json.gz")
    if os.path.exists(lm_path):
        lm = _load(lm_path)
        res["lm"] = {"signals": lm["signals"], "seeds": {}}
        md.append("\n## O-11, decision-model half: re-selected by leave-one-of-the-7-unseen-out (Job pods)\n")
        md.append("| approach | seed | family mean [t 95%] | pod mean [family bootstrap] | worst |")
        md.append("|---|---|---|---|---|")
        for s, sd in sorted(lm["seeds"].items()):
            fams = sorted(sd["folds"])
            arms_ = list(next(iter(sd["folds"].values()))["arms"])
            out = {}
            for arm in arms_:
                cells = {f: sd["folds"][f]["arms"][arm].get("k8s") for f in fams}
                out[arm] = fam_stats(cells)
                md.append(f"| {arm} | {s} | {_fmt(out[arm]['fam_mean'])} [{_fmt(out[arm]['fam_ci'][0])}, {_fmt(out[arm]['fam_ci'][1])}] | "
                          f"{_fmt(out[arm]['pod_mean'])} [{_fmt(out[arm]['pod_ci'][0])}, {_fmt(out[arm]['pod_ci'][1])}] | {_fmt(out[arm]['worst'])} |")
            pr = {}
            for a, b in (("rules-sized", "lofo-any"), ("rules-sized", "lofo-gate"), ("rules-sized", "lofo-router"),
                         ("rules-sized", "gate"), ("rules-sized", "rl"), ("lofo-gate", "gate")):
                pr[f"{a} - {b}"] = paired({f: sd["folds"][f]["arms"][a].get("k8s") for f in fams},
                                          {f: sd["folds"][f]["arms"][b].get("k8s") for f in fams})
            chosen = {f: sd["folds"][f]["chosen"] for f in fams}
            res["lm"]["seeds"][s] = {"arms": out, "paired": pr, "chosen": chosen,
                                     "paper": {k: {sl: reg(v.get(sl)) for sl in ("k8s/split=test", "k8s/split=ood")}
                                               for k, v in sd["paper"].items()}}
        md.append("\nSignals (AUROC, val vs unseen / test vs unseen): " + ", ".join(
            f"{k} {v['auroc_val_vs_ood']:.3f} / {v['auroc_test_vs_ood']:.3f}" for k, v in lm["signals"].items()) + "\n")
        for s, x in res["lm"]["seeds"].items():
            md.append(f"\nSeed {s}, paired (a - b over the 7 unseen families, Job pods):\n")
            for k, v in x["paired"].items():
                md.append(f"- {k}: {_fmt(v['mean'])} [{_fmt(v['ci'][0])}, {_fmt(v['ci'][1])}], sign-flip p {v['sign_flip_p']:.3g}, "
                          f"a better in {v['wins']}/{v['k']}; pod-weighted {_fmt(v['pod_mean'])} [{_fmt(v['pod_ci'][0])}, {_fmt(v['pod_ci'][1])}]")
            md.append(f"\nSeed {s} chosen configurations per held-out family: " + "; ".join(
                f"{f}: any={c['any']}, gate={c['gate']}, router={c['router']}" for f, c in x["chosen"].items()) + "\n")
        res["checks"]["lm_paper"] = res["lm"]["seeds"].get("1", {}).get("paper")

    # O-10
    o10 = {}
    for variant, draw in O10:
        p = os.path.join(d, f"o10-{variant}-{draw}.json.gz")
        if not os.path.exists(p):
            p = os.path.join(d, f"o10-{variant}-{draw}-r2.json.gz")
        if os.path.exists(p):
            o10[f"{variant}-{draw}"] = _load(p)
    if o10:
        md.append("\n## O-10: per-task compressibility (Job pods, regret %)\n")
        md.append("| corpus | seed | split | rules-sized | rules | trees | RL | RL argmax | pool x RL argmax | gate | router | rules-sized cold / warm | gate cold / warm | rules-sized - gate [family bootstrap] | rules-sized - RL |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        res["o10"] = {}
        for name, x in o10.items():
            res["o10"][name] = {"twin_check": x.get("twin_check"), "r2_bytes": x.get("r2_bytes"),
                                "r2_bytes_orig": x.get("r2_bytes_orig"), "rules": x.get("rules"), "theta": x.get("theta"),
                                "seeds": {}}
            for s, sd in sorted(x["seeds"].items()):
                bf = sd["by_family"]
                row = {}
                for split in ("test", "ood"):
                    key = f"k8s/split={split}"

                    def agg(arm, k=key):
                        n = sm = 0
                        for f, a in bf.items():
                            c = a[arm].get(k)
                            if c:
                                n, sm = n + c[0], sm + c[1]
                        return sm / n - 1 if n else None

                    def cw(arm, cold):
                        n = sm = 0
                        for f, a in bf.items():
                            if split == "ood" and f not in UNSEEN or split == "test" and f in UNSEEN:
                                continue
                            c = a[arm].get(f"k8s/{'cold' if cold else 'warm'}")
                            if c:
                                n, sm = n + c[0], sm + c[1]
                        return sm / n - 1 if n else None

                    fams = [f for f in bf if (f in UNSEEN) == (split == "ood")]
                    pg = paired({f: bf[f]["rules-sized"].get(key) for f in fams}, {f: bf[f]["gate"].get(key) for f in fams})
                    prl = paired({f: bf[f]["rules-sized"].get(key) for f in fams}, {f: bf[f]["rl"].get(key) for f in fams})
                    arms_ = ("rules-sized", "rules", "trees", "rl", "rl-argmax", "pool-rl-argmax", "gate", "router-gate")
                    row[split] = {a: agg(a) for a in arms_}
                    row[split]["cold_warm"] = {a: [cw(a, True), cw(a, False)] for a in ("rules-sized", "gate", "trees")}
                    row[split]["rs-gate"], row[split]["rs-rl"] = pg, prl
                    md.append(f"| {name} | {s} | {split} | " + " | ".join(_fmt(row[split][a]) for a in arms_) +
                              f" | {_fmt(row[split]['cold_warm']['rules-sized'][0])} / {_fmt(row[split]['cold_warm']['rules-sized'][1])} | "
                              f"{_fmt(row[split]['cold_warm']['gate'][0])} / {_fmt(row[split]['cold_warm']['gate'][1])} | "
                              f"{_fmt(pg['pod_mean'])} [{_fmt(pg['pod_ci'][0])}, {_fmt(pg['pod_ci'][1])}] | "
                              f"{_fmt(prl['pod_mean'])} [{_fmt(prl['pod_ci'][0])}, {_fmt(prl['pod_ci'][1])}] |")
                res["o10"][name]["seeds"][s] = row
        md.append("\nR^2 of log2(need) on log2(input bytes), Flyte CPU-node train rows: " + ", ".join(
            f"{k} {_fmt(v['r2_bytes'], False)} (unperturbed {_fmt(v['r2_bytes_orig'], False)})" for k, v in res["o10"].items()) + "\n")
    with open(os.path.join(d, "o-lofo-analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else float(o))
    with open(os.path.join(d, "o-lofo-analysis.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    cmd, dst = sys.argv[1], os.path.abspath(sys.argv[2])
    os.makedirs(dst, exist_ok=True)
    if cmd == "launch":
        launch(dst, sys.argv[3] if len(sys.argv) > 3 else "")
    elif cmd == "launch-o10":
        launch_o10(dst, sys.argv[3] if len(sys.argv) > 3 else "")
    elif cmd == "relaunch-unseen":
        relaunch_unseen(dst)
    elif cmd == "launch-split":
        launch_split(dst, sys.argv[3], sys.argv[4])
    elif cmd == "fetch":
        fetch(dst, sys.argv[3])
    elif cmd == "analyze":
        analyze(dst)
    else:
        raise SystemExit(__doc__)
