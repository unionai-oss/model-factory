# Round 25: methodology review of the k8s-2 paper, and the work plan it leaves

## Context

The k8s-2 paper (`paper/paper.md`, the arXiv draft from rounds 23 and 24) had three referee reviews in rounds 23
and 24. This round is a fourth review. It focuses on methodology: data generation, labels, the cost simulator,
statistics, models, RL, reward and evaluation design. Its output is a work plan that downstream agents can execute
without re-reading the reviews.

**Nothing ran on the cluster and no repository code changed.** The reviewers read the paper, the code, the generated
tables (`paper/generated/*.tex`) and the research log. They also ran small local probes (on generated tasks and
synthetic rows) through the repository's own code. The per-pod exports (`rt-paper-k2s*`) are not on the laptop, and the
laptop has no data-plane credentials. Anything that needs per-pod data is marked as such and turned into a work item.

### How the review ran

| round | who | output |
|---|---|---|
| 1 | Four independent referees, one lens each, each told to ground every claim in code: **A** data, labels, splits and twins; **B** cost model, oracle, metrics and statistics; **C** models, RL, reward and baselines; **D** claims against evidence and evaluation design | [A](2026-12-01-round-25-review/referees/review-A-data.md), [B](2026-12-01-round-25-review/referees/review-B-cost-stats.md), [C](2026-12-01-round-25-review/referees/review-C-models-rl.md), [D](2026-12-01-round-25-review/referees/review-D-claims.md) |
| 2 | Two verifiers told to *refute* every A–D finding against the code, and to rewrite remedies that would not settle the question | [verify-AB](2026-12-01-round-25-review/referees/verify-AB.md), [verify-CD](2026-12-01-round-25-review/referees/verify-CD.md) |
| 2 | An area chair, told not to re-check A–D but to find what all four missed, and to write next-generation research proposals | [E](2026-12-01-round-25-review/referees/review-E-areachair.md) |
| 3 | Synthesis (this file): duplicates merged, disagreements between reviewers resolved, the two findings that reverse a paper sentence re-checked by hand (D5, V-1), and everything turned into work packages | this file |
| 4 | A fidelity check of this file against the sources: 31 file:line references spot-checked, cross-references, omissions, actionability. All 38 corrections were applied | [fidelity-check](2026-12-01-round-25-review/referees/fidelity-check.md) |

The probe scripts the reviewers ran are in [`2026-12-01-round-25-review/probes/`](2026-12-01-round-25-review/probes/).
Run them from the subproject root with `PYTHONPATH=. uv run python research_log/2026-12-01-round-25-review/probes/<script>`.

Verification outcome:
- 56 findings from A–D, plus 3 new ones from the verifiers (V-1, V1, V2) and 9 from the area chair (E1–E9).
- **None was refuted.** 36 were confirmed and 20 were partly confirmed.
- Of the four findings marked blocking (A-B1, B-01, C1, D1), all but the release claim (D1) were downgraded to major.
  Eleven majors became minor.

## Summary

The benchmark's construction and its familiar-code leaderboard hold up. The macros the referees spot-checked (about 25)
match their tables, apart from the wording errors collected in P0.11. The problems are in five places.

1. **The release claim is false.** The dataset repository and the three model repositories checked return 401 to an
   unauthenticated request, round 24 pushed nothing, and `hub.push` defaults to private. The abstract, contribution 5, §release and the conclusion say the benchmark is
   public.
2. **The simulator is the yardstick, and it has never been checked against real pods at the approaches' own
   requests.** These problems all sit in that unchecked gap:
   - The simulator's OOM line is strict: one cell below the label always fails.
   - Its throttle model is unvalidated, and RightSizeMem has only mean cores.
   - It escalates an OOM by ×2 for free and automatically. No Kubernetes controller does that, and the cost becomes
     non-monotone in how far the request falls short.
   - It treats DuckDB, which sizes itself to its limit, and PyTorch's caching allocator as hard thresholds.
   - History is an oracle history, measured with no limit applied, not what a deployed policy would leave behind.

   Any of these could reorder approaches on held-out families, where the headline rankings are within seed noise.
3. **Several headline sentences overstate what the evidence shows.**
   - "Reads the manifest, three times in four": a "+1 cell if tmpfs" rule scores 100% on the paper's own metric.
   - "Every approach does much worse on held-out families": false for rules-sized, rules and zero-shot.
   - "Flyte data does not help on Jobs": reversed on unseen on every seed. The paper's explanation, that the two pod
     types were "drawn independently, 40% more workloads", is very probably false in code: `dataset.balanced` draws the
     same workloads for both pod types whenever their usable counts match, and O-17 confirms this in minutes.
   - "In dollars": the headline is a per-pod mean ratio, and dollar regret picks other winners.
   - The zero-shot 130-pod sample is set beside full-split numbers.
   - The adapter sentence about platform data.
4. **The RL result is not separated from cheaper explanations.**
   - The supervised model only ever imitated the label cell.
   - No cost-sensitive or cheapest-request target was trained.
   - The decoders do not implement the benchmark's cost model.
   - The RL model's temperature sits at its search bound, and that bound sets the gate's unseen number.
   - Only 375 policy steps, one untuned KL coefficient, and 30.5% new prompts (the paper says "about half").
5. **The generalization design cannot carry the claims made on it.**
   - 81% of familiar test pods repeat a training program.
   - Seven held-out families: family-clustered intervals cover only 78–87% in simulation, and DuckDB counts as two
     families.
   - Every family has its own vocabulary and its own function name, so the novelty gate is a fingerprint detector.
   - The unseen split has been looked at for eight rounds while the baselines and gates were designed.

Beyond fixing the paper, the plan adds **RightSize-Train** (§2 D): a measured training dataset of at least 300k runs
and 50k distinct programs, with real code, realistic data, response curves and provenance, built on a measurement
service that removes the pod start-up bottleneck.

Much of this can be settled offline. The per-pod probabilities are already stored in each arm's `predictions.parquet`
(V2), so decoders, temperatures, pools, gates, metrics, escalation policies and cost constants can all be re-run
without GPUs.

## For agents picking up this work

- **Every work package that runs anything is an experiment under CLAUDE.md.**
  - Use the `run-experiments` skill.
  - Each round gets a `research_log/` entry, with console URLs, findings and code changes, on the same branch as the
    code.
  - Failures are logged too.
- **Where the code is.**
  - The paper's RL is `resource_tuner/bench_all/policy.py:train_rl` (about lines 200–263). `resource_tuner/training/grpo.py` is the older generative-pipeline
    GRPO from rounds 1–15 and is **not** what the paper describes.
  - Supervised training: `policy.py` (CE on `label_mem/label_cpu/label_gpu`, about lines 126–128 and 165–168).
  - Stations: `bench_all/stations.py`. The factory graph: `bench_all/factory.py`.
  - Simulator: `bench_all/scoring.py`. Twin accounting: `bench_all/k8s.py`.
  - Paper analysis: `paper/scripts/analyze.py` and `tables.py`.
- **Reading exports.**
  - The laptop has no data-plane S3 credentials. Read artifacts through a small in-cluster CPU task that returns
    aggregates inline (CLAUDE.md), and use `interruptible=True`.
  - Per-pod probabilities (5 decimals, post-temperature) are in each arm's `predictions.parquet` (`stations.py`
    about lines 128–132 and 199–205).
  - Per-pod requests and costs are in the `rt-paper-k2s{1,2,3}` exports.
- **Factory rules that will bite** (CLAUDE.md):
  - Redeploy stations, then the factory.
  - `--rebuild <artifact> --downstream` is needed to re-run existing partitions.
  - Partition schemas are immutable, so a new dimension needs a new artifact name.
  - `cache="auto"` does not see imported code, so key caches on source hashes.
- **Capacity.**
  - About 30 concurrent actions per project.
  - T4 admits quickly, L4 often does not, and 4×L4 never scheduled.
  - A supervised decision model is about 8 L4-h, an RL stage about 3.6 L4-h, and trainers have a 12 h `max_runtime`.
- **Severity in this file is the verified severity.** IDs refer to the referee files, where the evidence and file:line
  references are.

---

## 1. Findings register (merged, verified)

Severity: **B** blocking, **M** major, **m** minor. "WP" points to the work item in §2 that closes the finding.

### 1.1 Release and claims

| ID (dupes) | finding | sev | WP |
|---|---|---|---|
| D1 | Release claim false: the repos return 401, nothing was pushed (round 24 log), and `hub.py:383,424-425` default to private | **B** | P0.1, R0 |
| D2 (A-M6) | "Moves memory with the volume medium three times in four" is direction-only. A "+1 cell iff tmpfs" rule scores 100% moved-right; on unseen it agrees with the label on 74.2% of all pairs, against at most 64.1% for any model. The init-tmpfs manifest prints 256 Mi + ⌈B⌉, the exact increment (`k8s.py:269-276`). `rules-sized` is missing from the counterfactual station (`stations.py:599`). There are no intervals and only seed 1. The models change their request on 57–80% of unseen pairs where the label did not move. | M | P0.2, O-12 |
| D3 (B-04, A-m1) | "Every approach does much worse on held-out families" is false: rules-sized 44.5→42.7, rules +4, zero-shot 58.5→45.8. By family, only static separates from rules-sized. There is no per-family table. | M | P0.3, O-5 |
| D4 = B-02 | "Scored in dollars" while the headline is a per-pod mean ratio. Test $ regret: pool×RL argmax 18.1, gate 21.9, pool×decision 30.2 (the mean-regret leader). Unseen $: trees 86.9, rules-sized 119.4. "Mostly agree" (§res-sens) is wrong. The dollar metric promised for the abstract in round 23 was dropped. `capped_regret` and `geo_regret` are computed and never shown. | M | P0.4, O-4 |
| D5 | "Flyte data does not make the models better on Jobs" is test-only. On unseen, the both-pod-types model is ahead by 8.4 / 9.3 / 12.5 points on the three seeds. **The paper's explanation is false in code:** `dataset.balanced` sorts each (source, platform) group by `run_id` and shuffles it with `Random(seed)`. A twin id is the Flyte id + `@k8s`, so equal-sized groups get the same permutation and the same workloads (re-checked by hand in the code for this round; that the per-(source, platform) train counts are exactly equal still needs O-17's in-cluster read). So "drawn independently … about 40% more distinct workloads" is wrong, and the comparison is "Flyte twin of each Job row" against "a second epoch of the same Job row". | M | P0.5, O-17, G-12 |
| D6 | The adapter shifts only memory, and CPU and GPU come from a prompt format the Flyte-only model never saw. It cannot support "platform data matters even when the accounting is known". | M | P0.6, O-18 |
| D7 = C10 | The abstract sets zero-shot's 130-pod sample (58.5%) against full-split numbers. On the same sample rules-sized is 34.0, and on unseen zero-shot is level with the best. The zero-shot prompt has no cost model and no accounting constants (`prompting.py:26-39`), and the model was sampled once. | M | P0.7, Z-1, Z-2/3, O-4 |
| D8 = A-M5 = B-05 | Familiar test is mostly seen code: 81% of test Job pods (tab_code); per corpus, 90% (mem), 97% (CPU) and 39% (GPU) of regenerated test tasks, before the usability filter. The "new programs" are a median 2-line edit, and 76% of them are GPU, so the seen/new contrast is confounded with corpus. There is no code-lookup baseline. Intervals treat tasks with identical code as independent. | M | P0.8, O-6, O-7 |
| D11 | External validity: synthetic random data, 30–90 s runs normalized to one hour, 2–3 runs per task, 33–50% cold starts, 81% repeated programs, family names in the code. Checkable now: at 0% cold, rules-sized leads unseen (16.9 vs gate 23.3), so history-weighting strengthens the rule-on-new-code message. | M (scope; not a correctness defect) | H-7, O-5 |
| D10 | "Holds up best when failures are expensive" re-prices requests tuned at penalty 1, and the family interval includes 0. The conclusion drops the hedges that the results text keeps. | m | P0.9 |
| D9 | The neutral-name test replaces only the env name and `generateName`, not function names or schemas. It is scored against the label, not the cheapest request. Already hedged in the text. | m | P0.10, O-12 |
| C12, D15, B-13 | Text and code disagree (the release default is F-10): "about half" new RL prompts (actually 30.5%); "the most likely GPU cell" (actually a ±20% hit decoder); "every language model" (zero-shot is +15/+30); "81% of test tasks" (it is pods); "trained on Jobs" beside a both-trained number; zero-shot vs rules; "13–35%"; stale `generated/fig_leaderboard.dat`. | m | P0.11, F-10 |
| D14 = B-03 | Seed 1 is the headline. It is best for 6 of 11 trained rows on test, and on unseen it is the gate's *worst* seed (42.8 vs a 3-seed mean of 41.1, below rules-sized's 42.7). So the abstract's "as good as anything we trained" uses the seed least favourable to the trained models. | m | P0.12 |
| D16 | Contribution 3 says results carry intervals, but `tab_cf`, `tab_cold`, `tab_code` and `tab_corpus` have none. | m | O-5, O-6, O-22 |
| C8 | Round 21's stacked arm (trees' estimate in the prompt; best in distribution at the time, worst on unseen) was dropped (`bench_all/factory.py:158`, `stack=False`) without a mention in the paper. | M | P0.13, G-7 |

### 1.2 Labels and measurement

| ID (dupes) | finding | sev | WP |
|---|---|---|---|
| A-B1 (B-01) | One cell below the label **always** OOMs in the simulator (`scoring.py:90`; need includes the 5% headroom). In real pods 72 of 97 survived one cell below. The comparison is not like for like:<br>- the headroom band alone is about 12–17% of runs;<br>- the probe sample is capped at 12 GiB and skewed to small memory;<br>- V-1 inflates the 72;<br>- memory is priced only when it is the dominant axis.<br>A residual gap is still likely (allocator retention, DuckDB sizing itself to the cgroup). The paper's explanation, "a third of labels one cell high", does not add up as written. | M | O-1, C-1 |
| V-1 (new) | `k8s_probe.py:576`: `below = grid[max(cell-1, 0)]`. For every 256 Mi label the "one cell below" pod runs *at* the label, and all 100 runs are counted in the 72/97. Bottom-cell labels also can never read as "higher", which deflates @tab:cells. | M | O-1, F-2 |
| A-M2 | A Job's history is the label formula applied to the same measurement (`k8s._twin_history`, `k8s.py:322-342`): no noise, no page cache. GPU history equals the next run's label. Disclosed in §accounting, but §problem says it is "the way the platform's monitoring would show them". | M | O-14, P0.14 |
| E1 (new) | History is an *oracle* history: earlier runs were measured under generous pods. A deployed policy would see its own censored history: OOM at r with no peak, CPU capped at its limit. The validation-chosen CPU margin is 1.0 (`arms.py:122`, grid (1.0, 1.25); tab:hyper), so a rule that once under-asks reads its own limit back forever. Rules-sized with history on unseen (16.9%) carries the paper's main generalization claim. | M | O-14, H-4 |
| A-M3 | The Flyte pod is the Job measurement plus a constant 70 MiB (`dataset.py:71`). Against real containers: 58% same cell, 33% over, 9% under. Flyte download CPU is not modelled. No Flyte pod was run at its label. The Job-vs-Flyte transfer results are partly true by construction. | M | P0.15, C-1 |
| E2 (new) | The replay assumes the trace does not depend on the limit.<br>- DuckDB without `memory_limit` (2 of 5 draws in RightSizeMem, always in RightSizeCPU) sizes its buffer pool to the memory it detects and spills. The simulator kills it. That is an estimated 21% of unseen pods (from generator shares, not counted). Whether DuckDB 1.5.6 reads the cgroup is UNVERIFIED.<br>- GPU labels are NVML `memory.used`, which includes the caching allocator. `torch_max_allocated_mib` is recorded (`bench_gpu/measure.py:54,206`) but dropped by `bench_gpu/dataset.py:75`. | M | C-1, F-6 |
| A-M8 (B-01.3) | The CPU throttle model (1 s fluid, `max(1, u/limit)`) was never checked in real pods. RightSizeMem has only mean cores (`dataset.py:72`), and contribution 1's "15-second CPU" overstates it. | M | O-2, C-1 |
| A-M10 | There is no test–retest noise floor. The top approaches differ by about 1 point. | M | O-9, C-1 |
| A-M1 | The real-pod probe: 4 runs per family, no GPU, nothing above 12 GiB. A 256 Mi waiting primary container gives pod-level slack to init-tmpfs pods only. A latent bug: `_twin_label_mib` and `cell_corpus` still add 180 MiB (`k8s_probe.py:319-320,326-328,514-515`). It does not affect published numbers. | M | F-1, C-1 |
| A-M7 | Process-pool labels record the largest process, not the pool (`os.wait4`). Both at-label OOMs were process pools. Known since round 23 and not fixed. | M (release) / m (paper) | O-8, H-1 |
| A-M4 | Parquet file size ≈ in-memory size (0.95–1.08), and only rows scale between runs. Within one task, stable compressibility is realistic. The real problem is that compressibility is uniform *across* tasks, which flatters the rules-sized cold start. | m (→ M if O-10 flips a ranking) | O-10, H-1 |
| A-M6 | mmap'd inputs count in RSS, and twice on tmpfs. That is 26% of `image_batch` and 35% of `numpy_linalg` runs. Disclosed. | m (conditional) | O-8 |
| A-M9 | About 9% of GPU labels are modelled on machines the run never used: 548 L4 labels from L40S peaks and 214 4×L4 labels from the sharding model. Censored and device-filling runs are dropped. | m (conditional) | O-8 |
| A-m2 = B-08 | `t_peak_frac` is imputed: 1.0 for small RightSizeMem runs (`bench/measure.py:276`) and 0.5 for all of RightSizeCPU (`dataset.py:73`). The paper says "measured". | m | O-3, P0.11 |
| A-m4 | Monitoring-fidelity statements are inaccurate: GPU history is NVML at 0.5 s (DCGM samples every 30 s); Flyte history is `ru_maxrss + 70`; the trees see Flyte history without the runtime and the LMs with it; RightSizeMem history has no busiest-window CPU. | m | P0.14 |
| A-m3, E8 | Failed earlier runs vanish from history (`bench/dataset.py:112`), but the Job URIs still carry `run-{k}` (`k8s.py:265-266`). A Job prompt can say "first run" at `run-1/`, a side channel correlated with expensive failures. | m | O-19, F-5 |
| E9 | No task writes output. `result.json` is a constant 4 KiB, a large and common memory phase missing from batch work. | m | H-1 |

### 1.3 Simulator, oracle and cost

| ID (dupes) | finding | sev | WP |
|---|---|---|---|
| B-01 | The oracle rests on constants nobody varied:<br>- the delay price is the label's hourly cost;<br>- prices are for `m6i.xlarge` while runs were measured on `c5.4xlarge`, and the non-dominant axis is free;<br>- 72 s of attempt overhead against a one-hour normalization;<br>- the 1 s throttle model.<br>The label is about 5% above the cheapest request on average, all from RightSizeCPU rows (6.6→11.7 for pool×decision). This is a level shift, conservative if throttling is optimistic. But approaches trained to under-ask CPU (RL) gain if throttling is optimistic. `delay3` is computed (`analyze.py:34`) and never reported. | M | O-2, O-3, O-13 |
| E3 (new) | The score covers the pair (first request, a free ×2 escalation for up to 8 attempts) (`scoring.py:86-96`). Kubernetes re-creates the *same* template, and the manifest shown says `backoffLimit: 0`. The cost is non-monotone in the under-ask: for a 12 GiB need, asking 6 Gi beats 8 Gi (`probes/e_escalate.py`). RL and the decoders can learn the doubling ladder's aliasing. | M | O-15, H-3 |
| E4 (new) | Request = limit and one request per run.<br>- With no CPU limit, the "throttle on purpose" optimum disappears.<br>- Burstable memory needs two numbers.<br>- Teams size a task once, not each run (a per-run tuning service is assumed and not stated).<br>- Regret is against the best *grid* cell (1.33–1.5× apart), not the need. | M (framing) | O-16, P0.16, H-6 |
| B-07 | A GPU request that exhausts its 4 attempts scores 3.11, better than one that succeeds after retries (4.20). The ladder T4→…→4×L40S needs 6 attempts (`bench_gpu/scoring.py:41,49-56`). The "<0.4% exhaust" claim is UNVERIFIED. | m (bug) | F-3, O-4 |
| B-09 | The released "cheapest request" breaks ties toward the *largest* request (`scoring.py:151`, `act > best[1]`), e.g. 16 Gi for a 768 Mi pod. It ships in `hub.py:115` and the card. Regret is unaffected. | m (bug) | F-4 |
| B-12 | The paper and the code disagree on CPU-task-on-GPU-node pricing. It cannot make regret negative. | m | P0.11 |

### 1.4 Metrics and statistics

| ID (dupes) | finding | sev | WP |
|---|---|---|---|
| B-04 (D3) | The 7-family Poisson bootstrap covers 78–87% in simulation (`probes/boot7.py`), and t(6) still only 82–90%. DuckDB is two of the 7 clusters (`analyze.py:80-81`). Unseen claims quote task-clustered intervals:<br>- −8.4 (by family [−31.2, +10.2]);<br>- +7.8 (by family [−7.5, +26.9]);<br>- −41.4, which **survives** by family at [−88.1, −4.1].<br>Bold on unseen uses the task-clustered difference (`tables.py:101-112`), and the caption does not say so. | M | O-5, O-11, P0.3 |
| E6 (new) | The unseen split is a reused holdout. It has been scored since round 17. The gate's members and signal, RL decoded as the outer member, the cheapest oracle and `rules-sized` itself (round 23) were all chosen after seeing it. Adaptive analysis that no interval accounts for. | M | P0.17, H-2 |
| E5 (new) | Every one of the 33 families renders exactly one function name and has unique core tokens. The held-out families are no more lexically novel than the training families are from each other (shared-vocabulary share 0.54–0.85 vs a training median of 0.77; `probes/e_vocab.py`). AUROC 0.999 is a fingerprint detector. LOFO over 33 families is an equally valid and 4.7× larger test. | M (design) | O-11, G-15, H-1 |
| V1 (new) | θ, the pool weights and the rule margins are tuned against regret over the **label** cost (`scoring.score` default `oracle="label"`, `scoring.py:198-201`; `stations.py:227,447`), while the paper reports regret over the cheapest cost. | m | O-13 |
| B-06 | Bold compares each approach with a best chosen on the same data, with no multiplicity control. | m | O-5 |
| B-11 = C11 | Grid edges: θ = 0.3 (the smallest), the rules-sized cold base 512 MiB (the largest), and RL T = 5.0 (the top). The trees were never tuned. | m | O-13 |
| E7 (new) | The headline averages over an arbitrary family, corpus and cold-start mix, and no conclusion is checked under another mix. | m | O-5 |
| D12 | Missing analyses: LOFO-33 (12.1, major); learning curves (12.2); failure and over-provision rates (12.3); top-1% error analysis and per-axis decomposition (12.4); calibration (12.5); approach inference cost and break-even duration (12.6). | M (12.1) / m (rest) | O-11, O-4, O-21 |

### 1.5 Models, decoding, RL and baselines

| ID (dupes) | finding | sev | WP |
|---|---|---|---|
| C1 (B-10) | The RL gain is not separated from:<br>- cost-sensitive supervision (supervised training is CE to the label cell only; no cheapest-request, soft-cost or expected-cost target was ever trained on this benchmark; round 16's cost loss was a different model and corpus);<br>- extra data (30.5% of RL prompts are new, 1,827 of 6,000);<br>- the decoder (see C4).<br>RL is a baseline here, not the contribution, hence major rather than blocking. | M | G-1–G-5 |
| C4 | The decoders do not implement the cost model.<br>- Memory uses a RightSizeMem **GiB-hour** matrix at a fixed 1 core (`bench/scoring.py:95-123`), not dollars by dominant share.<br>- GPU uses a ±20% hit decoder (`bench_gpu/scoring.py:83-101`), though the paper says "most likely GPU cell". Round 20 already said to read GPU by argmax or by cost.<br>- CPU uses a hit decoder.<br>On synthetic distributions the dollar and GiB-hour matrices disagree 36% of the time (+14% expected cost), and hit vs cost GPU disagree 28% (`probes/check_decode.py`). This touches every decoded number, every pool and the gate. | M | O-12a, P0.11 |
| C5 | RL temperatures sit at the search bound 5.0 (fitted by NLL against the label). The gate's unseen 42.8 is RL decoded at that bound (argmax: 50.6). The pool weight and T are not identifiable. | M | O-12b |
| C9 | The gate has no valid selection protocol (round 24 listed LOFO as "not done"). Free alternative signals are untried: seed disagreement, ensemble spread. | M | O-11, G-15 |
| C2 | REINFORCE with a group baseline:<br>- K = 16;<br>- 375 steps;<br>- β = 0.05 never swept;<br>- std-normalized advantage with ε = 1e-3, which drops the per-prompt weighting of the mean-regret metric;<br>- the reward is capped at 20 while the metric's tail is uncapped;<br>- the exact expected cost is enumerable (17×16×18).<br>The training curves exist (`meta["curve"]`) but are not shown. | m | G-2, P0.18 |
| C3 | One scalar reward across the three axes. A GPU sampled for a CPU task cuts the memory/CPU signal about 100× in its group. The magnitude is probably small: round 20 saw no GPU asked for a CPU task. | m (pending O-12c) | O-12c, G-3 |
| C6 = D13 | History router: rules-sized on pods with history, the gate otherwise, gives **39.4%** on unseen, exactly, from tab_cold (cold shares 0.428 test / 0.465 unseen). It was chosen with unseen in view, and it is wrong on familiar code with history (16.8 vs 8.3). The robust point the paper should state: **on new families with history, the rule beats every model by 6–21 points** (16.9 vs 23.3–37.6). The trees predict absolute need, not a correction to the size-scaled history peak. | m | P0.19, O-11, G-9 |
| C7 | The trees see 36,106 rows and the decision model 27,936 (`per_source=5000`, `bench_all/factory.py:153`; the cap comes from the 12 h trainer budget, `:144-147`). | m | G-6 |
| C8 | Model scale is untested on k8s-2. In rounds 19–21, 4B led some unseen comparisons by a few points, within seed range. The stacked arm is omitted (§1.1). | m (scale) | G-7 |

### Reviewer disagreements and how they were resolved

- **4B and the stacked arm.** C said 4B was the best single model before. E said scale "didn't pay".
  - The log supports both in part. 4B was best on unseen GPU in round 21 (42.1%) and on CPU unseen in round 19, by
    margins within seed range.
  - The stacked arm was best in distribution in round 21 and worst on unseen (102%), and round 21 itself proposed
    family-out-of-fold hints as the fix.
  - Resolution: the omission goes in the paper (P0.13). One 4B run and one family-out-of-fold stacked run are optional
    G-track items, not main levers.
- **A-B1 severity.** Blocking (A) vs major (verifier). Major: the gap is real in kind but inflated by V-1 and by the
  headroom band. Settle it with O-1 before any cluster probe.
- **C6 framing.** The arithmetic is exact. Do not present the router as a winner, because it was selected on unseen.
  Present the robust cell: rule with history on new families.
- **A-M4 remedy.** A's per-*run* compression noise would destroy the within-task stability real data has. Use a
  per-*task* factor (O-10).

---

## 2. Work packages

Each item lists: what it closes, its kind, the steps, the acceptance criterion, its cost, its dependencies, and how the
outcome changes the paper. "In-cluster reader" means a small `interruptible=True` CPU task that reads artifacts and
returns aggregates inline.

Order: **P0 and F** (no data) → **O** (offline re-analysis; it settles or re-scopes everything below) → **C** (one
combined cluster probe) → **G** (GPU) → **H** (new data and protocol) and **D** (the training dataset program, which
absorbs H-1).

### P0 — paper corrections

Edit `paper/paper.md`, then run `make sync` and `make report` from `paper/`.
- P0.1, P0.4, P0.7–P0.11 and P0.13–P0.21 need no new data: do them now.
- P0.2 waits for O-12(d), P0.5 for O-17 and P0.6 for O-18.
- P0.3's switch to family-clustered bold waits for O-5.
- P0.12 waits for `analyze.diff` on the seed-2 and seed-3 analysis JSONs (minutes, local).

| id | change |
|---|---|
| P0.1 | Release: put "is on the Hub" and "are public" in the future tense (l.103, l.1158, l.1272) until R0 lands. Then add revision `k8s-2` and the URLs. |
| P0.2 | Rewrite the manifest claim in the abstract, the intro and §res-manifest: say the metric is direction-only, report `moved_exact` and the tmpfs-minus-disk regret gap (after O-12), put rules-sized beside the models, and state the unmoved-pair over-reaction (57–80% on unseen) in the same sentence. Quote the boto3-disk→boto3-tmpfs pair only; the init pair also changes the init container's printed limit. |
| P0.3 | Replace "every approach does much worse" with the per-approach changes. State that by family only static separates from rules-sized. Say that bold on unseen is task-clustered, or switch it to family-clustered (O-5). |
| P0.4 | Abstract and §cost: name the metric ("mean per-pod regret"), and put dollar regret beside every headline ranking. Fix "mostly agree" and "trees first" in §res-sens. |
| P0.5 | §methods (l.749-751): delete "drawn independently … about 40% more distinct workloads" after O-17 confirms the overlap. §res-training and the discussion: report that on unseen the both-pod-types model is 8–12 points better on every seed. The comparison is a Flyte twin of each Job row against a second epoch of the same Job rows. |
| P0.6 | Remove "platform data matters even when the accounting is known", or restate it after O-18's per-axis attribution. |
| P0.7 | Abstract: quote zero-shot only against the other approaches on its own sample (tab_zs), not against full-split numbers. |
| P0.8 | Rename the familiar split "familiar programs at new sizes". State the per-corpus seen-code shares (90 / 97 / 39% of test tasks, from regeneration; recompute them on usable pods from the audit export before quoting) and that new-program pods are 76% GPU. Add a distinct-programs column to @tab:families (from `paper.paper_audit`; for the held-out families: image_batch 8, pyarrow_csv 30, knn_search 36, duckdb_sql 45 (CPU) and 76 (mem), recsys_train 339, llm_generate 417). |
| P0.9 | Conclusion: restore the hedges from §res-sens (not re-tuned; family CI includes 0). |
| P0.10 | §res-manifest name test: say that function names and schemas remain, and that the scoring is against the label. |
| P0.11 | Fix every C12/D15/B-13 mismatch listed in §1.1. Also: B-12's GPU-node pricing wording; "measured" `t_peak_frac` (A-m2/B-08); the GPU decoder description (C4); contribution 1's "15-second CPU" (RightSizeMem is mean cores). Delete the stale `generated/fig_leaderboard.dat` and `generated/fig_leaderboard_ticks.tex` (round-23 label-oracle numbers; nothing references them), and check that `make sync` does not recreate them. Contribution 3: add "except the gate's outer member". §res-sens l.1098: give both approaches at both penalties and name the read-out "RL decoded (= the gate on unseen)". Abstract and contribution 2: "checked the derived labels". tab_names: move it to the appendix with the label-oracle caveat until O-12(d) recomputes it against `min_cost`. |
| P0.12 | Headline the 3-seed mean, and state claims only when they hold on all three seeds (B-03 remedy). Delete "seed 1 is slightly optimistic", which is split-dependent. |
| P0.13 | Mention the stacked arm and its round-21 numbers (best in distribution, worst unseen) and why it is absent. |
| P0.14 | §problem: history is derived with the label's accounting and is uncensored (A-M2, E1). Say so where the inputs are defined, not only in §accounting. Also state the four A-m4 facts in §problem and §accounting. |
| P0.15 | Say plainly that a Flyte pod is the Job measurement plus a constant runtime, so the transfer results partly follow from construction. |
| P0.16 | §problem: state request = limit, per-run requests and grid-cell regret, and which conclusions depend on them (E4). |
| P0.17 | Limitations: list every design choice made after unseen results were seen (E6): the gate's members and signal, the outer read-out, rules-sized, the oracle. |
| P0.18 | Appendix figure: RL `mean_reward` and `kl` curves from `meta["curve"]` (`stations.py:396-402`). Add B-10's two caveats to §RL: per-group std normalization weights every prompt equally, so the objective is not mean regret; and the reward is capped at 20 while evaluation is uncapped. |
| P0.19 | §res-cold: promote "on new families with history the rule beats every model by 6–21 points" into the text. |
| P0.20 | Appendix: the E5 vocabulary table (the core-vocabulary share each family shares with the training families; one function name per family; per-family fingerprint tokens), from `probes/e_vocab.py`, and the sentence that the 0.999 gate AUROC detects a family fingerprint. |
| P0.21 | §cost: state that the cheapest request throttles CPU on purpose, give the share of regret that comes from it (label-oracle against cheapest-oracle regret; 6.6→11.7 for pool×decision), and state the delay price (the label's hourly price) as an assumption. Update the number by corpus after O-2. |

### F — code fixes, each with a unit test

| id | fix | where |
|---|---|---|
| F-1 | Use the 70 MiB runtime in the probe's label helpers. Test: probe label == `k8s.twin_need_mib(k8s.flyte_need_mib(peak), …)`. | `bench_all/k8s_probe.py:319-320,326-328,514-515` |
| F-2 | Skip the "below" pod when `label_cell == 0`. Report `n` with a cell below. | `k8s_probe.py:576` |
| F-3 | Set GPU `MAX_ATTEMPTS = 6` (reach the top of the ladder from any cell). Test: no failing request scores below a succeeding one on the same row. Add `fail_rate` to `analyze.regret`. | `bench_gpu/scoring.py:41,49-56` |
| F-4 | Break cheapest-request ties toward the smaller request (`act < best[1]`). Re-stage the release column. | `bench_all/scoring.py:151`, `hub.py:115` |
| F-5 | Replace `run-{k}` in URIs with a hash, or show failed earlier runs in history explicitly. | `bench_all/k8s.py:265-266,294,306` |
| F-6 | Keep `torch_max_allocated_mib` in the GPU dataset. Then, offline, re-join the GPU corpus from the raw measurement files (the field is written at `bench_gpu/measure.py:206`), re-derive each device label as allocated + per-device CUDA context (context measured in C-1g), and report how many labels move and the leaderboard without the moved rows. | `bench_gpu/dataset.py:75` |
| F-7 | `reward_tensor(row) -> [17,16,18]` cost ratios, vectorized, with a unit test against `scoring.cost`. Many O, G and H items need it, so build it once in `bench_all/scoring.py`. | new |
| F-8 | `observe(row, action)`: what monitoring would record for a request (OOM at r; capped CPU series; GPU OOM at capacity). Unit-test against `cost()` attempts. | new, `bench_all/scoring.py` |
| F-9 | An `escalation` parameter threaded through `_cpu_task` and `_gpu_task`: `x2` (the current behaviour), `x1.5`, `x4`, `human`, `same`. | `bench_all/scoring.py` |
| F-10 | Ship the decoder with the release: write C, θ and the validation-chosen read-out into `rightsize_config.json`, and make `RightSizePointer.request` follow it per repo (it returns argmax today, although validation chose the decoded read-out for the decision repo, 17.9 vs 36.7). Test: `request` reproduces the leaderboard row's picks for 6 validation prompts. Before R0. | `bench_all/hub_pointer.py:150-155`, `rightsize_pointer.py` |

### O — offline re-analysis of the existing k8s-2 trainings (CPU only)

All of these read `rt-paper-k2s{1,2,3}` and the arms' `predictions.parquet` through in-cluster readers.
- First run **O-0**: export the per-pod `probs`, requests and costs for seeds 1–3 into one artifact.
- Put the new analyses in `paper/scripts/analyze.py` (as `SETTINGS` or new functions) and the tables in
  `tables.py`.

| id | what | settles | acceptance → paper consequence |
|---|---|---|---|
| O-0 | Add `part='probs'` to `bench_all/paper.py:paper_export` (`:96`): one row per (variant, run_id, split) with the `probs` JSON from each arm's `predictions.parquet` (decoded variants only; argmax variants carry none; arm artifacts are `rt-k8sbench-arm`, partitioned by release and arm, `factory.py:76-77`), plus requests and costs. Run `paper/scripts/export.py rsk-k8s-2 <dst> probs k2s1`, then the same for `rsk-k8s-2-s2` (k2s2) and `-s3` (k2s3). Include val rows (`_EVAL` = val, test, ood). No GPU (V2). | unblocks O-* | Per seed, row counts per split match tab:splits for every decoded LM, tree, pool and gate variant; a spot check reproduces 5 decoded picks with `scoring.decode`. |
| O-1 | rt-k8spod-1 reader: drop the bottom-cell runs (V-1). Report one-cell-below survival per staging on the rest, next to the share with `cg_peak < cell[label-1]` and with `need/1.05 < cell[label-1]`. Offline re-score with the failure line at `need/1.05`. | A-B1, V-1 | The residual gap is stated as a number. **Commission C-1's boundary leg only if the corrected survival is above about 40% or a ranking moves under the `need/1.05` re-score.** Fix the "a third high" sentence either way. |
| O-2 | Throttle bound: re-score with `throttled_seconds` × 1.25 and × 1.5 for limits below the busiest window. Add a label-oracle column by corpus, and the leaderboard with the CPU-axis cost removed for RightSizeMem rows (memory and GPU axes only). | B-01, A-M8 | Kendall τ on rankings and the change in the unseen contrast. If any ranking flips, C-1's CPU leg is mandatory. |
| O-3 | Cost-constant sensitivity: delay 0.3 / 3 (report `delay3`); pricing on c5.4xlarge and Fargate; attempt overhead ×0.25 / ×4; `t_peak_frac` 0.1 / 0.5 / 0.9 for RightSizeCPU and recomputed for small RightSizeMem rows. | B-01, A-m2, B-08 | One leaderboard per setting, with Kendall τ. The paper states which rankings are constant-robust. If F-7 has landed, skip O-3 and include its settings as corner points of O-13; otherwise run O-3 as written with `scoring.cost`. |
| O-4 | Metric companion table: $ regret with joint per-cluster bootstrap (`boot_ratio`); capped and geometric regret; median; p95/p99 ratio; CVaR₀.₉; first-attempt OOM rate; exhaust rate (F-3); over-provision rate; GPU-for-a-CPU-task rate; the share of each approach's mean regret from pods with ratio > 10, by cause (GPU on a CPU task, OOM cascade, missing GPU); a cost against first-attempt-failure Pareto figure; dollar regret for every approach on the zero-shot sample (`analyze.py:244` `zs_sample`), with family-clustered intervals on unseen, as two new `tab_zs` columns. | B-02, D4, D12.3, B-07 | A table in the paper body. Every ranking sentence names its metric. |
| O-5 | Per-family table for all 33 families; worst-family regret; family-clustered bold on unseen; exact sign-flip test across families (min p = 1/64 with 7); DuckDB merged as a sensitivity; 2,000 Dirichlet(1) reweightings of `source:family` and of cold/warm, giving P(top-1) and P(top-3); rank intervals instead of bold. | B-04, D3, B-06, E7, D16 | No sentence calls an approach "best" unless P(top-1) ≥ 0.8 and it holds by family. |
| O-6 | Program-clustered intervals on test (cluster by `sha256(task_code)`); a seen/new table stratified by corpus; first runs × seen/new; 26-family clustering of the test split as a bracket. | B-05, A-M5, D8 | `tab_code` gains intervals and a corpus split. |
| O-7 | `code-lookup` baseline: on test, copy the request of the nearest training run with identical `task_code`, scaled by input size (rules-sized logic restricted to code matches). Fall back to rules-sized. | D8 | If it is within the CI of the trained leaders on seen code, the familiar-code leaderboard measures memorization. Say so. |
| O-8 | Exclusion sensitivities: drop mmap families (`image_batch`, `numpy_linalg` with mmap); drop `process_pool`; drop GPU rows with modelled labels (L4-from-L40S, 4×L4). | A-M6, A-M7, A-M9 | Restore major severity to any finding whose exclusion moves a ranking. Otherwise a disclosure line. |
| O-9 | Provisional noise floor: score rt-k8sval-2's 176 memory re-measures and round 20's 44 CPU slot/single-pod pairs as "predictors" through `scoring.cost(oracle="cheapest")`. Join both re-measure sets to k8s-2 rows by the Flyte `run_id` (and the twin as `run_id@k8s`), and re-derive the replicate's label with the same accounting (`k8s.twin_need_mib` / `k8s.flyte_need_mib`). Report the number of rows that join; if fewer than 30 CPU pairs join, report memory only. | A-M10 | A noise-floor row in the leaderboard. Differences below it are not claimed. GPU needs C-1. |
| O-10 | Compressibility perturbation: a per-task factor, log-uniform [1, 8], with σ ≈ 0.1 per-run jitter, applied to the rules-sized cold start and to the trees' byte features. Re-score without retraining the LMs (they see the bytes in the prompt; report that as a caveat) and refit the trees. | A-M4 | If the rules-sized vs gate/RL order on unseen flips, A-M4 goes back to major and H-1 has to fix it. |
| O-11 | **Trees LOFO-33**, nested: for each `source:family`, refit trees and rules-sized without it; re-select θ, w, read-outs, the gate's q and the router by inner LOFO; score the held-out family. Report the gate alternatives: kNN-numeric-only, ensemble spread across seeds (`js-seeds`), and the history router (C6) as a LOFO-selected row. | E5, C9, B-04, C6, D12.1 | The primary generalization figure becomes the 33-family distribution. The gate and router are reported only as LOFO-selected. |
| O-12 | Decoding re-analysis from the stored probs.<br>(a) A dollar memory matrix built with `bench_all.scoring.cost` at the decoded CPU cell; `bench_gpu.scoring.bayes_index` and `bench_cpu.scoring.bayes_index`; then the joint 272-cell empirical decoder only if a gap to RL argmax remains. Re-tune θ.<br>(b) RL temperature sweep from stored probs, p_T′ ∝ p_5^{5/T′}, with T chosen on *validation regret*; two-exponent per-axis pools. Caveat: tails rounded to 0 at 5 decimals stay 0.<br>(c) Validation CPU rows: mean 1 − P(gpu = none) under the SFT model, and the implied contaminated-group share 1 − (1 − p)^16.<br>(d) Counterfactual: `moved_exact`; per-staging regret and tmpfs-minus-disk regret per approach; split by fetcher; add rules-sized to the station's rows; mmap runs excluded as a sensitivity; tab_names against `min_cost`. | C4, C5, C3, D2, D9 | (a) If SFT decoded by cost reaches RL argmax within the CI, **the RL gain is a decoder artifact**. If O-12(a) shows the SFT model decoded by cost within the task-clustered CI of RL argmax on test, the RL gain is a decoder artifact: report it, drop the RL-improvement arms G-3, G-4 and G-5, and keep G-1 and G-2 (the cost-sensitive alternatives, compared against SFT decoded by cost as well as RL argmax). G-6 to G-15 and Z-1 to Z-3 do not depend on O-12(a). (b) Report the unseen gate number at the validation-chosen T next to 42.8. (c) Below 5% contaminated, close C3. (d) The abstract quotes boto3-only exact or regret-gap numbers (the only pair that isolates the medium), with rules-sized alongside. |
| O-13 | Re-tune θ, w and the rule margins with `oracle="cheapest"` (V1). Extend the grids past their edges (θ below 0.3, the rules-sized base above 512 MiB). Then the **global sensitivity analysis** once F-7 exists: 256 Latin-hypercube settings over OOM penalty [0, 20] (log), delay [0.1, 10] (log), attempt overhead [0.005, 0.5] h, node shape {m6i, c5, r6i, Fargate}, escalation (F-9), headroom [1.0, 1.2], and throttle inflation [1.0, 1.5]. For each setting, recompute the oracle, re-decode, re-tune and score. | V1, B-11, C11, B-01, D10 | P(top-1)/P(top-3) per approach over the constant space; Sobol indices for the contrast "rules-sized minus best trained, unseen". Every abstract-level ranking states the share of the constant space where it holds. |
| O-14 | **Self-generated history** (needs F-8): replay each test and unseen task's runs in `run_idx` order. Run k's history is built from what `observe()` returns for *this approach's own* requests on runs < k. Re-predict rules, rules-sized and the trees (CPU); count tasks stuck in a CPU ratchet (for every run k ≥ 1, the approach's CPU request equals the capped busiest-window value `observe()` returned for run k−1, and that request is below run k's busiest-window need). Also inject test–retest noise (O-9) into the oracle history. | E1, A-M2 | A two-column (oracle / self-generated) tab_cold. **If rules-sized no longer leads unseen-with-history, the abstract's generalization sentence changes.** The LM part of this is H-4. |
| O-15 | Escalation sweep (needs F-9): the leaderboard under ×1.5, ×4, `human` (one failure, then a resubmission at the label after a delay penalty) and `same` (capped at 2). Recompute the oracle under each. Plot regret against cells from the label. Count the pods where ×2 makes the cost non-monotone. | E3 | Kendall τ against the default. If the unseen ranking changes under `human`, the paper reports `human` as the raw-Job setting instead of re-pricing ×2 retries (it replaces §res-sens's penalty sweep). |
| O-16 | QoS and protocol variants: `cpu_nolimit` (stretch ≡ 1, priced by request); `per-task` (the first-run request reused for every run of the task); continuous-oracle regret (need × 1.05 priced exactly) beside the grid oracle. | E4 | Three columns. §problem says which conclusions survive. |
| O-17 | D5 overlap: the share of `task_id` shared between the Flyte and Job rows of `balanced(train, 5000)` for rsk-k8s-2 (about 5 min). | D5 | If about 100%, apply P0.5. G-12 then needs only the sample-matched control. |
| O-18 | Adapter per-axis attribution: replace one axis at a time with the cheapest cell and attribute the adapter's gap to memory, CPU and GPU. | D6 | Rewrite or delete the adapter conclusion. |
| O-19 | E8 magnitude: count the rows with `run_idx > n_history` per split and corpus; re-score the LMs with the hashed URIs (F-5) only if this is above 2% of evaluated Job pods (about 1 L4-h per model, inference only). | E8 | A disclosure line, or a re-score. |
| O-20 | Conformal risk control of the OOM rate: one λ per model shifts its memory quantile, chosen by CRC on validation and on the LOFO out-of-family residuals (O-11), for ε ∈ {1, 2, 5}%. Mondrian variants by source and pod type. Code in `paper/scripts/conformal.py`. | new capability (E-B5) | Realized OOM on test within ε + 1 point; the LOFO-calibrated version within ε + 3 points on unseen; the regret price of each ε reported. Approaches are then also compared at equal OOM risk. |
| O-21 | From the O-0 export: per-axis regret decomposition (replace one axis at a time with the cheapest cell) and the top 1% of pods by regret, by family, staging and axis, for every leaderboard approach; NLL, ECE and 80%/95% quantile coverage of trees, decision, RL and the pools on test and unseen. Optional: trees and decision model at 25/50/100% of training tasks (LM part ≈ 3 L4 trainings); measured per-pod inference latency and $ for the 1.7B model, the trees and the kNN gate. | D12.2, D12.4–12.6 | A calibration table and an error-analysis appendix; a sentence giving the break-even task duration against rules-sized. |
| O-22 | Task-clustered (and, on unseen, family-clustered) intervals for every cell of tab_cf, tab_cold, tab_corpus, tab_staging and tab_sens that the prose quotes, using `analyze.boot`. | D16 | Every number in the abstract and conclusion has an interval in some table. |

### C — one combined cluster probe (`rt-k8sval-3`)

Run this after O-1, O-2 and O-8, with the legs they leave open. Use plain single-container Jobs (no 256 Mi waiting
primary; A-M1) and the corrected probe code (F-1, F-2). One action per 3–4 runs; `interruptible=True`; `max_runtime`
near the expected duration.

| leg | design | closes | acceptance |
|---|---|---|---|
| C-1a **sim-to-real replay** (the most important experiment in this plan) | 300 evaluation runs, stratified to over-sample DuckDB, process_pool, mmap, boto3-tmpfs and CPU-throttle-sensitive runs. Run each as real Jobs at the requests of rules-sized, the trees, pool×decision, the gate and the cheapest request, under a real escalation controller that implements ×2. Record success, OOM, wall time, `cpu.stat` throttling and the attempt sequence; price the realized attempts with the benchmark's price model. New: `k8s_probe.replay_requests(rows, picks)` and `paper/scripts/sim2real.py`. | A-B1, A-M8, B-01, E2, E3 (decision level) | Simulated against realized cost ratio per pod (calibration plot, Spearman), realized regret per approach with intervals, and whether the ranking matches. If per-approach realized regret differs from simulated by more than 3 points, recalibrate the simulator before any H item labels data. |
| C-1b memory boundary | About 75 non-bottom runs at {label, −1, −2 cells}, 3 repeats | A-B1 | At-label success pooled over all at-label pods (about 75 non-bottom runs × 3 repeats ≈ 225 pods) ≥ 98%, with a Wilson 95% lower bound ≥ 95%; list every failure by family; one-below survival on non-bottom runs reported per family against the headroom-band share (about 20%). (A's per-family "LB ≥ 90% with 13 runs" is unachievable: 13/13 gives 0.77.) |
| C-1c CPU throttle | About 100 RightSizeCPU runs (over-sample those whose cheapest CPU cell is below the label) and 40 RightSizeMem runs, at limits {label, cheapest, one below cheapest, 0.5×label}, each twice | A-M8, B-01.3 | Median measured/predicted stretch in [0.9, 1.1], with p90 reported. State the share of rows whose cheapest CPU cell changes under the recalibrated model. |
| C-1d elastic engines | 20 DuckDB runs with no `memory_limit` from each corpus and 10 with it, at {label, −1, −2, label/4}. Run `SELECT current_setting('memory_limit')` in the pod. | E2 | If more than 50% complete two cells below, DuckDB labels are wrong as thresholds: add `elastic` and a measured `slowdown(limit)` to the rows, and change `scoring._cpu_task` to slow down instead of OOM (re-score from exports; no retraining). |
| C-1e process pools | All process_pool runs in the probe sample, with a process-tree RssAnon + RssShmem sampler and the cgroup peak | A-M7 | The ratio of pool to largest-process peak, per pool size. Feeds a label fix in H-1 (and a re-label of v2 if cheap). |
| C-1f Flyte at label | 50 runs as Flyte tasks with the limit at the Flyte label and one cell below | A-M3 | At-label success rate. Fit `R = a + b·w` (+ a process-pool indicator), cross-validated; do not fit per family from about 4 runs. |
| C-1g test–retest and GPU | 100 CPU-node runs measured twice; 40 GPU runs on T4/L4 measured twice, recording allocated vs reserved (F-6); optional A10G leg: about 150 runs whose L40S peak is 12–30 GiB, to test the modelled 22 GiB fit (A-M9) | A-M10, E2 (GPU) | Noise-floor regret per corpus; how many GPU labels move under allocated + CUDA context. |

Budget: C-1a about 40 pod-h (about 1,500 pods); C-1b–C-1f about 20 node-h; C-1g about 6 CPU node-h plus about 3 GPU-h
on T4/L4 (and about 5 A10G-h if the optional A-M9 leg runs). About 65 CPU node-h in all. Write it up as a research-log round
with every run's console URL.

### G — model, training and RL track (GPU)

**Gate:** G-1 to G-5 start after O-12. If O-12(a) shows the SFT model decoded by cost within the task-clustered CI of RL argmax on test, the RL gain is a decoder artifact: report it, drop the RL-improvement arms G-3, G-4 and G-5, and keep G-1 and G-2 (the cost-sensitive alternatives, compared against SFT decoded by cost as well as RL argmax). G-6 to G-15 and Z-1 to Z-3 do not depend on O-12(a). The other G items have only the dependencies listed in their rows.

Defaults:
- G-1 to G-5, G-13 and G-14 start from the existing seed-1 SFT checkpoint, on RL's own 6,000 prompts and step count.
  G-6 to G-12 and G-15 train from the base model with the k8s-2 recipe (`K8S_ARM_KNOBS`, `bench_all/factory.py:153`)
  unless the row says otherwise.
- Code:
  - G-1 adds `policy.train_costsens` beside `policy.train_supervised` (`bench_all/policy.py:141`).
  - G-2, G-3 and G-5 add `RLConfig` fields (`estimator`, `adv_norm`, `credit`; `kl_beta` is at `policy.py:67`) used
    in `policy.train_rl` (`policy.py:200-263`; advantage at :237, per-axis `keep` at :243-246).
  - G-4 adds a `fresh_share` argument to `stations.rl_all_policy`, whose fresh and seen pools are built at
    `stations.py:375-380`.
  - Do not edit `resource_tuner/training/grpo.py`.
- Score on Job and Flyte pods, test and unseen, task- and family-clustered, *and* on O-11's LOFO folds where noted.
- Seeds 2 and 3 only for arms within 2 points of the leader on seed 1.

| id | hypothesis / design | cost | compare with | outcome → paper |
|---|---|---|---|---|
| G-1 | **Cost-sensitive CE to the cheapest request.** CE to `scoring.cheapest_action` (after F-4), with the GPU-task mask as now. The target already exists in `hub.py:115`. | ≈3.6 L4-h | RL argmax | If within CI, rename the method section "cost-sensitive fine-tuning", and RL is no longer the lever. |
| G-2 | **Exact expected-cost minimization:** minimize Σₐ p(a)·min(ratio(a), 20) through F-7. There is no sampling; the stretch depends only on c and the retry chain only on m, so enumeration is cheap. Variants: uncapped ratio; dollar-weighted rows (weight = cheapest cost). | ≈3.6 L4-h each | RL argmax, G-1 | If ≥ RL, drop sampled RL from the method claims (E's C-a). The dollar-weighted variant feeds G-13. |
| G-3 | **RL with per-axis counterfactual credit** (via F-7) and `adv_norm="none"`. Only if O-12(c) shows ≥ 5% contaminated groups, or G-2 beats RL. | ≈3.6 L4-h | RL argmax | — |
| G-4 | **RL data control:** prompts from SFT-seen rows only. | ≈3.6 L4-h | RL argmax | Separates "RL" from "30% more data". |
| G-5 | RL β ∈ {0.01, 0.2}, 3 epochs. Only if G-3 beats RL. | ≈7 L4-h | G-3 | — |
| G-6 | **SFT data slope:** `per_source=2500`. If halving costs less than the seed range (decision test 17.9–20.3), stop; otherwise train uncapped (36,106 rows; split the trainer, since it exceeds the 12 h `max_runtime`). | ≈4 L4-h (+14) | capped SFT | Closes C7. |
| G-7 | Optional: Qwen3-4B decision model (+RL), and a family-out-of-fold stacked arm (`STACK_ARMS`, hints from trees fit without the run's family, per round 21's own proposal). | ≈25 + 12 L4-h | 1.7B; pool×decision | A row with both splits. Closes the C8 omission empirically. |
| G-8 | **Density head + exact Bayes decoding** (E-B1). A `NumericHead` in `policy.head_module`: a 4-component log-normal mixture per axis on the last-token state, trained by the NLL of log₂ need, with cell CE as an auxiliary loss. Decode by argminₐ E[cost(a, need)] using F-7. The trees get the same treatment (`gbt-bayes`, from the 19-quantile CDF; CPU). Variant `-acct`: predict the workload peak w and apply the staging accounting analytically (an upper bound on manifest reading; circular with A-M2, so label it so). | ≈16 L4-h | pool×decision, RL argmax | Success: one model ≤ pool×decision on test and better than RL argmax on unseen by more than the seed range. PIT and 80%-coverage calibration reported per split. |
| G-9 | **Residual on the rule** (E-B4 / C6): request = rule(x)·exp(r). The trees regress log₂ need − log₂ rule; the pointer uses a residual numeric head. The shrinkage s(x) = 1/(1 + κ·novelty) has κ tuned on LOFO, not on validation. | trees CPU; ≈8 L4-h | rules-sized, pool×decision | Success: family-clustered paired difference ≤ 0 against rules-sized on unseen, and within 2 points of pool×decision on test. |
| G-10 | **Numeric late fusion** (E-B2): head input = [LN(a); MLP(f)], with f = the 27 numeric tree features + log bytes, rows, history-scaled peak and size ratio. | ≈8 L4-h | pool×decision | If it is ≤ pool×decision on test and no worse than the decision model on unseen, the pools become unnecessary. |
| G-11 | **Retrieval of measured neighbours** (E-B3): an index on tree features plus the frozen torso's code embedding; k = 4 neighbours in a "### Similar measured runs" prompt block; in training, with p = 0.5, neighbours come only from other families. Baselines: a non-LM kNN regressor, and that regressor pooled with the trees. | ≈10 L4-h | decision; O-11 folds | Must win on LOFO and unseen by more than the seed range with no loss on test. |
| G-12 | D5 control: Job-only on all 18,053 train Job rows, **sample-matched** to 27,936 (≈1.55 epochs), 3 seeds. | ≈3×8 L4-h | both-pod-types model | Isolates workload diversity from Flyte-twin information. |
| G-13 | **Train on the metric you deploy on** (E-D-c): G-2 under three objectives (mean ratio, dollar-weighted, CVaR₀.₉), each evaluated under all three metrics. | ≈11 L4-h | 3×3 table | If the diagonal does not dominate, B-02's metric choice matters less than feared. |
| G-14 | **Risk-constrained objectives** (E-C-c): CVaR₀.₉ (Rockafellar–Uryasev), and a Lagrangian on P(OOM) ≤ ε with dual ascent. | ≈7 L4-h | O-20 conformal frontier | Kept only if it dominates O-20's (regret, OOM rate) frontier. |
| G-15 | LM LOFO: 5 family-grouped folds, seed 1 (`stations.train_all_policy(exclude_families=...)`). | ≈40 L4-h | O-11 trees LOFO | LM members of the gate and pools selected without unseen in view. |
| Z-1 | Zero-shot with a cost-model system prompt: prices, penalties and the accounting constants rules-sized gets. **Use a separate system string**, because `prompting.SYSTEM` is shared with the trained models. | hosted 27B | zero-shot; rules-sized | Settles whether zero-shot's gap is information or ability. |
| Z-2/3 | Retrieval few-shot (O-11-style neighbours), JSON-constrained; then 5-sample self-consistency on 500 runs per split. | hosted 27B | rules-sized, gate | Only if Z-1 closes more than half the gap to rules-sized. |

Not proposed again as main levers (log rounds 7, 11, 15, 17–21): reward-shape menus, full fine-tuning, generative
SFT, and stacked hints fitted in-family.

### H — next generation: data, protocol and deployment realism

These are larger efforts. Start them only after C-1a says whether the simulator ranks approaches the way real pods do.

#### H-1. Synthetic data v3 (`resource_tuner/bench_v3/`, artifacts `rt3-*`)

H-1 is the generated source of the D package (RightSize-Train). Build its generator here and run its measurements
through D-1's measurement service.

Hypotheses:
- **H-a1.** With realistic data (compressed, skewed, nested), file size stops predicting memory, and size-scaling rules
  lose their unseen-family advantage.
- **H-a2.** When held-out programs reuse familiar tokens but combine them in new ways, token-novelty gates fail (AUROC
  ≤ 0.7), and approaches that read code semantics separate from those that memorize templates.
- **H-a3.** With histories that drift, scaling the nearest run no longer solves the with-history regime.

Design (full detail in [E §(a)](2026-12-01-round-25-review/referees/review-E-areachair.md)):

1. **`data.py`.** Column generators:
   - log-normal, sorted or clustered numerics, so RLE and dictionary encoding bite;
   - Zipf keys, s ∈ {0, 1.1, 1.5}, cardinality from 10 to 10⁷;
   - strings with log-normal length and a vocabulary size V;
   - null rate ∈ {0, 5, 40}%;
   - nested JSON with fan-out ∈ {1, 8, 64} and depth 1–3.

   Writers: Parquet (codec ∈ {none, snappy, zstd}, dictionary on or off, row-group size), CSV and JSONL with optional
   gzip, npy, and JPEG/PNG. The in-memory to on-disk ratio should span 1–20× across tasks and be stable within a
   task.

   Scheduler-visible metadata is what each format really exposes: the Parquet footer (including per-column
   `total_uncompressed_size`, null counts, min and max), the CSV header, the first JSONL record, the npy header. A fair
   path to the answer exists, but raw bytes mislead.
2. **`primitives.py`.** About 40 operators × engines (pandas, polars eager/lazy/streaming, DuckDB, pyarrow, pure
   Python):
   - read with and without projection and filter pushdown;
   - cast, filter, derive, group-by, hash join (including skewed keys), window, sort, dedup, explode, regex, pivot,
     top-k;
   - **write output** (E9);
   - `to_pandas` and `from_arrow` conversions;
   - ML: featurization, linear, tree ensembles with `n_jobs`, k-means, small torch loops.

   Each operator has its own knobs: threads, chunk size, memory limit, precision.
3. **`compose.py`.** A program is a DAG of 3–8 operators, with the engine chosen per segment.
   - **Identifiers come from one shared pool**, so vocabulary is decoupled from mechanism (E5).
   - Code mutations (add a column, change a projection, swap an engine, insert a join) create program versions.
4. **`pipelines.py`.** 300 recurring pipelines × 20–40 runs on a simulated daily clock:
   - volume trend of 0–3% a day plus weekly seasonality;
   - cardinality and skew drift;
   - schema additions;
   - a code-version bump with probability 0.1 per run.

   History carries the code-version hash.
5. **`measure.py`.**
   - Memory label = RssAnon + RssShmem summed over the process tree, at 20 ms. This fixes the `ru_maxrss` floor
     (A-B1), mmap (A-M6) and process pools (A-M7).
   - Store 1 s memory and CPU series for every run, `torch_max_allocated_mib` and the CUDA context.
   - Up to 4 workloads per pod on disjoint 3-core affinity slots.
   - **Survival subsample:** 10% of runs alone in Jobs at {label, −1, −2} with completion and slowdown recorded. This
     gives `slowdown(limit)` for elastic rows and calibrates the failure line.
   - **Test–retest:** 300 runs measured twice.
6. **`splits.py`.** Assign splits by **program hash** (A-M5).
   - S0: in-distribution, 70/10/20.
   - **S1 compositional:** hold out about 15% of (operator, engine) pairs and about 10% of operator bigrams. Every S1
     token must appear in S0 train; `check_vocab` enforces ≥ 95% core-token overlap.
   - **S2 lexical:** one engine never seen in training (e.g. DataFusion), on familiar operators. S1 × S2 gives the
     2×2 of mechanism novelty against token novelty.
   - **S3 data regime:** fan-out 64 and Zipf 1.5 unseen.
   - **S4 temporal:** for pipelines, the first 60% of runs train and the last 40% evaluate, plus 50 new pipelines.
   - **S5 private:** see H-2.
7. **Budget.**
   - 8,000 programs × 3 runs plus 300 pipelines × 30 runs: about 33,000 runs, about 140 pod-h, about 6 h of wall time
     at 25 spot pods. Budget one day with reclaims.
   - Survival subsample: about 180 pod-h.
   - GPU: 1,500 composed PyTorch programs × 2 runs, about 75 T4-h, models ≤ 22 GiB.
   - Retraining: about 36 L4-h for 3 seeds.
8. **Success.**
   - Median within-task R² of log need on log input bytes < 0.5.
   - S1 kNN-token AUROC ≤ 0.7, and rules-sized cold-start regret on S1 ≥ 1.5× its S0 value.
   - At least 20 held-out (operator, engine) groups.
   - A reported noise floor.
9. **Depends on** C-1 (failure line, throttle and elastic model), F-6 and F-8.

#### H-2. Private holdout and pre-registration

- Generate and measure 6–8 new families with familiar tokens and new mechanisms: v3 S5, or hand-written before v3.
  About 3,000 runs, about half a cluster day.
- Publish them only to `rt-private-*`, read only by a sealed `score_private` station that emits aggregates with
  family-clustered intervals, never per-pod rows.
- Pre-register the members, read-outs, metrics and decision rules as a research-log entry **before** the first look.
  Allow one look per release, and log each look.
- The next paper's generalization claim rests on this set (E6).

#### H-3. First request plus escalation as one decision

Hypothesis: once escalation is part of the decision, the best first request is more aggressive, and escalation that
updates on the failure (OOM at r, time to OOM) cuts unseen cold-start regret by at least 10 points against single-shot
decoding under the same cost model.

1. `bench_all/escalation.py`. The episode is attempts until success, at most 8. The state is (x, failures so far, time
   to each failure). The action is the next request. The cost is the sum over attempts.
2. **Bayesian escalation, with no learning:** using G-8's density (or the trees' CDF), update to p(need | need > r)
   after each OOM, and choose the next request by exact dynamic programming over 17 cells × 8 attempts. Compare with
   ×2, `human` and `same` (F-9). CPU only.
3. **The LM reads the failure:** a multi-turn prompt with "OOMKilled at 2Gi after 41 s", trained by distillation from
   step 2's DP targets. Use PPO on the pointer torso only if distillation is clearly worse than the DP. About 8 L4-h.
   This is where RL-type training is justified: the feedback is sequential.

#### H-4. Deployment simulation (`bench_all/deploy_sim.py`)

- Tasks arrive interleaved, and each task's runs come in order (v3 S4 pipelines for long histories).
- Each approach sees history from `observe()` (F-8) on its own requests, with its own escalation (H-3).
- The trees refit every 1,000 runs on *observed, censored* data: naive and Tobit.
- LM heads are frozen, or refit every 5,000 runs.
- Metrics: cumulative regret, OOM count, regret by run index, and time to the first success.
- The output is a deployment leaderboard beside the static one, saying which approach to deploy at cold start and in
  steady state.
- Cost: CPU about 1 day, plus 1–2 L4-h per LM pass.

#### H-5. Offline learning from logged, censored requests

- Hypothesis: a doubly robust learner whose direct method is a censored-likelihood (Tobit) model of need recovers at
  least 80% of the full-information model's improvement over the behaviour policy, from logs at ε = 0.1. IPS alone does
  not, because 272 actions have poor support.
- `bench_all/logged.py`:
  - The behaviour policy π_b = rules-sized, perturbed by ±1–2 cells with probability ε ∈ {0, 0.1, 0.3}.
  - Log the action, its propensity, `observe()` and the cost.
- Learners:
  - DM: the censored log-likelihood (observed peaks contribute log p(y); OOMs contribute log P(need > r)), via the G-8
    heads or censored-quantile trees;
  - SNIPS/POEM on the pointer policy, with clipped weights;
  - DR.
- Evaluate on full-information test. The DR off-policy estimate should fall within ±2 points of each policy's true
  regret; that check is what a team needs before a safe rollout.
- Cost: CPU, plus about 12 L4-h.

#### H-6. Simulator v2

- **Measured constants.** Mine `Action.details()` → `attempts[-1].clusterEvents` for `rsb-v2-corpus-2`, `rsc-big-1`,
  `rsg-big2-1` and the probes:
  - image pull plus start time by image and node type;
  - spot reclaims per node-hour.

  Replace `ATTEMPT_OVERHEAD` and `NO_GPU_FAIL_HOURS` with measured distributions. CPU scripting, about 1 day, no new
  pods.
- **A cluster simulator** (`bench_all/cluster_sim.py`):
  - arrivals drawn from the test mix;
  - node pools c5.4xlarge, m6i.xlarge, m6i.4xlarge and r6i, at on-demand and spot prices with an interruption hazard;
  - first-fit or most-allocated scheduling;
  - OOM when need > limit; with burstable QoS (request < limit), node-pressure eviction.

  It reports cluster $, evictions and latency, and lets the decision be (request, limit). About 3 days of engineering,
  CPU only. Success: Kendall τ between the per-pod and cluster rankings.
- **In-flight resizing.** Use RightSizeCPU's 1 s series to simulate in-place CPU resize after W ∈ {15, 60} s of
  throttling, with a per-resize overhead. If CPU regret collapses, stop investing in pre-start CPU prediction.

#### H-7. External validity

- **Real workloads.** 20–40 real batch jobs, measured the same way:
  - TPC-H at scale factors 1, 3 and 10, through DuckDB, polars and pandas;
  - NYC-taxi monthly Parquet as natural recurring drift;
  - a few open-source Flyte example workflows.
- Score every released model and rule without retraining, through the simulator and through C-1a's live replay.
- Cost: about 1 week of engineering plus 1–2 cluster days. GPU work on T4 or a single L4 only.
- **Online learning on the cluster.**
  - Use `tune_service.py` and `tune_store.py` as the loop.
  - Stream programs as real Jobs at the policy's request.
  - Explore by Thompson sampling from G-8's posterior under an O-20 OOM cap.
  - Refit the trees nightly.
  - Cost: about 2,000 pods over a week (about 40 pod-h).
  - Success: a cumulative-regret curve within H-4's prediction interval. That validates the deployment simulation
    itself.

### D — a training dataset program: RightSize-Train

Everything above repairs or extends a benchmark of about 32,000 measured runs. That benchmark is too small, too narrow
and too regular to train models that size real workloads.
- 33 families, several with 3–8 distinct programs.
- Random inputs whose file size equals their memory size.
- One function name per family.
- One environment, one library version, runs of seconds.
- Single-point labels under one generous limit.

This package builds a training dataset that is larger, more varied, measured more faithfully, and reusable beyond this
paper. Its evaluation slices become the next benchmark. **H-1 (synthetic data v3) is folded into it** as its generated
source; H-2's private holdout is carved from it.

#### What earlier rounds teach (do not repeat)

- **Fitted labels are not measurements.** Rounds 4 and 12–15 reached 1M rows by measuring each teacher archetype at 3
  points and fitting the rest. The models learned the fit's shape. Here, every training label is either measured or
  marked with its provenance and uncertainty, and evaluation uses measured labels only.
- **Throughput is pod wall clock, not workload time.**
  - Round 13: about 17 minutes per pod for 1–2 minutes of work.
  - Round 20: never more than 5 CPU shards running at once (node-group limits).
  - RightSizeCPU big-1: 9,900 runs in 23 h, about 430 runs an hour. At that rate 10⁶ runs takes 97 days.
  - Long-lived measurement workers are therefore the first deliverable (D-1), not an optimization.
- **Gates must measure what ships.** Round 12's quality gate passed candidates, not the released rows.
- **Labels derived by formula carry the formula's errors.** k8s-1's Flyte constant and init containers were wrong. Store
  raw measurements, and derive labels with versioned code so an accounting fix does not need re-measurement.
- **Teacher LLM generation fails mostly before execution.** In round 13, 326 of 600 attempts never reached the oracle.
  Screen cheaply (AST, import contract, viability at the smallest input) before spending a measurement.

#### Design targets

| property | k8s-2 today | RightSize-Train target |
|---|---|---|
| measured runs | 34,300 (32,082 usable) | ≥ 300k measured (tier A), plus ≥ 1M rows with provenance (tiers B and C) |
| distinct programs | a few thousand, many repeated; 3 programs in some families | ≥ 50k distinct programs (by normalized AST hash), no family under 200 |
| code sources | one generator per family | composed programs, LLM-written programs with execution screening, mined real code (D-2) |
| input data | random floats, uniform ints, file ≈ memory | real public datasets and statistics-matched synthetic data; memory-to-disk ratio 1–20× across tasks |
| label | one peak under a generous limit (`ru_maxrss`, with its floor) | the cgroup / process-tree anon+shmem peak, 1 s memory and CPU series, GPU allocated and reserved, plus a **response curve**: success and slowdown at several limits for a measured subsample |
| repeats | none | ≥ 2 measurements for 10% of runs (a noise floor per family and environment) |
| environment | one node type, one library set | ≥ 3 CPU instance families (c-, m-, r-class; arm64 as a stretch), 2 library-version sets, node type recorded as a feature |
| run length | 30–90 s loops, or seconds | a long-run stratum of 5–30 minutes (memory growth, leaks, checkpoints), at 5% of runs |
| history | 1–2 earlier runs | recurring pipelines with 20–40 runs, drift and code versions (H-1 S4) |
| splits | by task id, 7 held-out families | by program hash; compositional, lexical, data-regime, temporal and environment holdouts; private holdout (H-2) |

#### D-1. A measurement service that is not bound by pod start-up

Hypothesis: long-lived workers that each run hundreds of measurements raise throughput at least 10× over one shard per
pod, without changing labels.

- **Workers.** A Flyte task, `interruptible=True` with `max_runtime` about 4 h, that pulls measurement specs from a work
  queue (an artifact of shard manifests; idempotent, keyed by spec hash) until the queue or its time runs out.
  - It runs each workload as a child process, as `bench/measure.py:241-266` already does.
  - It runs up to 4 workloads at once on disjoint core sets.
  - It writes one result file per spec, so a spot reclaim loses only the in-flight specs.
- **Peak labels without a pod per run.** Sample RssAnon + RssShmem summed over the child's process tree every 20 ms, plus
  CPU time every 1 s. This removes the `ru_maxrss` floor, mmap counting and the process-pool undercount in one change.
- **Response curves without a pod per limit: "limit buckets".** A worker pod with memory limit L runs, one at a time,
  every queued workload whose predicted need is near L.
  - Give the child `oom_score_adj=1000` and the harness `-1000`, so the kernel's cgroup OOM killer picks the child.
  - Record kill or completion and wall time. Clean up tmpfs and page cache between runs.
  - CPU buckets do the same with the pod's CPU limit.
  - **Pilot first:** confirm on 50 runs that the harness survives every child OOM, and that bucket results match
    single-workload Jobs (C-1b) within the noise floor. If the harness is killed, fall back to single-workload Jobs for
    the curve subsample only.
- **Capacity.**
  - The project runs about 30 actions at once. Ask the cluster owner for a dedicated measurement project or a raised
    action limit, and a node group sized for it. This is a decision for the user.
  - Plan at 25 workers × 4 slots on spot c-class nodes, about 3,000–4,000 measurements an hour with reclaims. That is
    roughly 300k runs in 4 days of cluster time.
- **GPU.** The same worker design on T4 (admits quickly) and L4 where it admits: sequential workloads per pod, NVML and
  `torch.cuda.max_memory_allocated` per child. The ladder is walked within a pod type before moving to the next.
- **Files.** New `resource_tuner/measure_svc/` (`queue.py`, `worker.py`, `sampler.py`, `buckets.py`), reusing
  `bench*/measure.py` child execution. New artifact names `rst-*` (partition schemas are immutable).
- **Acceptance.**
  - The pilot reproduces 300 v2 runs' cgroup peaks within the noise floor.
  - Sustained throughput is at least 10× rsc-big-1's 430 runs an hour.
  - Fewer than 1% of specs are lost or duplicated after reclaims.

#### D-2. Program sources, each tagged with its provenance

1. **Composed programs (the H-1 generator).**
   - About 40 operators × 5 engines × DAGs of 3–8 operators, identifiers from a shared pool, code mutations for
     versions, output writing.
   - Target: 30k programs. This is the backbone, because mechanism and vocabulary are controlled.
2. **LLM-written programs, screened by execution.**
   - A hosted model writes task functions against a *specification*: an operator list, an engine, a data schema and a
     scale parameter, so coverage is steered rather than left to the teacher's habits.
   - Keep round 14's per-library pitfall contracts and its viability probe at the smallest input.
   - Reject on AST screen, forbidden imports or a failed viability run *before* any measurement.
   - Deduplicate by normalized AST hash and by embedding near-duplicates (cosine > 0.95), and cap programs per
     specification.
   - Target: 15k programs. Labels are measured, never the teacher's estimate and never fitted.
3. **Mined real code**, licence-filtered (Apache-2.0, MIT, BSD), executed in the sandboxed worker:
   - flytesnacks and Flyte examples;
   - Airflow, Dagster and Prefect example DAG task bodies;
   - TPC-H, TPC-DS and ClickBench queries through DuckDB, polars and pandas;
   - Hugging Face `transformers` and `datasets` example scripts at small scale;
   - TorchBench-style training and inference loops;
   - scikit-learn examples.

   Each is adapted to the task interface (typed inputs and outputs) by a small LLM-assisted rewrite that is checked to
   preserve the original call graph. Target: 3–5k programs. This is the realism anchor, and it doubles as H-7's
   external validation set when held out.
4. **Platform telemetry (optional, needs approval).** Union's own execution history of real Flyte tasks: requested
   resources, observed peak, OOMs and retries, with task code where customers have opted in.
   - This is the only source of real production workloads and real censored histories.
   - It requires a privacy, consent and contractual review that this plan cannot make. It is listed so the user can
     decide.
   - If approved: aggregated or anonymized features and labels only, never customer code in a public release; use it as
     a private training and evaluation tier.
5. **Public cluster traces** (Google Borg 2019, Alibaba cluster and GPU traces, Azure VM traces). These have no code, so
   they cannot train a code reader. Use them only to set realistic distributions for task recurrence, input growth,
   drift and the share of first runs in H-1's pipeline simulator, and to pretrain or validate the history-only part of a
   model.

#### D-3. Input data that behaves like real data

- **Real public datasets** as a base: NYC taxi Parquet by month, GH Archive JSON, Wikipedia and Common Crawl text
  samples, OpenML tabular sets, Hugging Face text and image datasets. Each is sliced and resampled to the program's scale
  parameter.
- **Statistics-matched synthetic data** fitted to real column profiles (marginals, cardinality, null rate, string length,
  sortedness; a Gaussian copula for correlations), so scale can grow past the real data without losing its compression
  and skew behaviour.
- **Writers vary per task:** Parquet codec, dictionary on or off, row-group size; CSV and JSONL with optional gzip; JPEG
  and PNG; nested JSON with fan-out.
- **Metadata shown to a model is what a scheduler can read:** the Parquet footer (including per-column uncompressed
  sizes and null counts), the CSV header, the first JSONL record, the npy header, image dimensions.
- **Acceptance:** median within-task R² of log need on log input bytes below 0.5 across the corpus, against about 1 today
  (A-M4).

#### D-4. Labels as stored measurements plus versioned derivations

- **Raw store (immutable).** Per measurement:
  - the spec (program hash, input spec, scale, environment, threads);
  - the process-tree memory series, the CPU series, and GPU allocated and reserved;
  - exit status and wall time;
  - for response-curve runs, outcome and wall time at each limit.
- **Derived views (versioned by a hash of the derivation code), never edited in place.**
  - Pod-type labels: Job under each staging, Flyte with a runtime model fitted from C-1f, burstable QoS.
  - Busiest-window CPU.
  - The device ladder label from *allocated* memory plus CUDA context.
  - Elastic flags and `slowdown(limit)` from response curves.
  - The full cost vector over the request grid under the current simulator, so G-1, G-2 and G-8 train on it directly.
  - Self-generated histories under a given behaviour policy (F-8), for H-4 and H-5.
- **Provenance tiers on every row.**
  - **A:** measured at this input and environment.
  - **B:** interpolated from ≥ 5 measured scale points of the same program, with a fit residual recorded as label
    uncertainty.
  - **C:** derived analytically from an A or B row: another staging, pod type or QoS class.
  - Training may use all three with per-tier weights. Every evaluation number uses tier A only.
- **Uncertainty.** The repeat-measurement subsample gives a per-family and per-environment noise model. Each label
  carries an interval, and metrics report whether a model's error is within it.

#### D-5. Quality gates on the shipped dataset

All gates are computed on the rows that ship (round 12's lesson) and published in the dataset card. A failed gate blocks
the release.

| gate | threshold |
|---|---|
| distinct programs per source and per operator-engine pair | no source under its target; no operator-engine pair under 50 programs |
| near-duplicates | under 2% of programs with an AST or embedding near-duplicate in another split |
| size shortcut | median within-task R²(log need ~ log bytes) < 0.5; per-source values reported |
| vocabulary shortcut | compositional holdout core-token overlap ≥ 95% (`splits.check_vocab`); novelty-detector AUROC on it ≤ 0.7 |
| label noise | test–retest: ≥ 90% of repeats in the same memory cell |
| response-curve agreement | buckets against single-workload Jobs within the noise floor (D-1 pilot) |
| failure accounting | every failed or censored measurement kept with its reason; under 5% unexplained failures |
| leakage | the unit test that hidden knobs, family and measured fields do not change features or prompts, extended to the new sources; no run index or measurement in any URI |
| licence | every mined program has a recorded permissive licence and source URL |

#### D-6. Splits and the evaluation slices carved from the dataset

- Assign by program hash. The training split never contains a program, or an AST near-duplicate, that appears in any
  evaluation slice.
- Evaluation slices (all tier A):
  - in-distribution;
  - compositional (H-1 S1);
  - lexical / new engine (S2);
  - data regime (S3);
  - temporal (S4);
  - **new environment** (one instance family or library-version set held out);
  - **mined real code**, held out by repository;
  - **private** (H-2), sealed.
- LOFO over operator groups replaces the fixed seven families as the primary generalization analysis (O-11 and G-15
  carry over).

#### D-7. Show that the dataset makes better models

The dataset is worth building only if models trained on it size real workloads better. Train on it with the G-track's
best recipe (or the k8s-2 recipe if G has not finished).

- **Scaling curves:** trees and the 1.7B pointer model at 10k, 30k, 100k and 300k tier-A runs. Does held-out regret still
  fall at 300k?
- **Source ablations:** composed only; + LLM-written; + mined real code; + tiers B and C. Each is evaluated on every
  slice, with the mined-real-code and private slices as the deciding ones.
- **Against k8s-2:** models trained on k8s-2 against models trained on RightSize-Train, both scored on the k8s-2 test set
  and on the new real-code slice, and through C-1a's live replay.
- **Acceptance:**
  - on the mined-real-code and private slices, the best RightSize-Train model beats the best k8s-2-trained model and
    rules-sized by more than the family-clustered interval;
  - no slice gets worse by more than the seed range;
  - the scaling curve and the source ablation are reported in the dataset paper.

#### D-8. Release

- A dataset card and datasheet: sources, licences, generation and measurement procedure, provenance tiers, gate results,
  known biases, intended use.
- Raw measurements and derived views as separate configurations, so others can re-derive labels.
- Code: generator, measurement service and derivations.
- Training splits public; private holdout sealed (H-2). Canary strings in the public evaluation data, to detect training
  contamination later.

#### Phasing and budget

| phase | what | cluster | engineering |
|---|---|---|---|
| D-α | D-1 measurement service and its pilots (bucket OOM behaviour, cgroup-vs-v2 agreement, throughput); D-4 raw store schema | about 1 day CPU | about 1 week |
| D-β | 10k-run pilot across all sources; every D-5 gate computed; first scaling point | about 0.5 day CPU, about 10 T4-h | about 1 week (D-2, D-3) |
| D-γ | 100k tier A plus response-curve subsample (10%) plus repeats (10%); 2 environments | about 2 days CPU, about 60 T4-h | — |
| D-δ | 300k tier A, 3 environments, long-run stratum, tiers B and C to ≥ 1M rows; D-7 scaling and ablations | about 5 days CPU, about 150 T4/L4-h; training about 100 L4-h | about 1 week |
| D-ε | Release (D-8) and the next benchmark paper's evaluation | — | — |

**Dependencies.**
- C-1a, C-1b and C-1d must settle the failure line, the throttle model and the elastic behaviour before D-γ labels at
  scale.
- F-7 and F-8 give the cost vectors and observed histories.
- H-2 seals its private slice from D-β onward.
- **User decisions before D-γ:**
  - the measurement capacity (a dedicated project, or a raised action limit and node group);
  - whether platform telemetry (D-2.4) may be used, and under what terms;
  - the release licence for mixed-provenance data.

### R — release action

- **R0.** After F-4 and F-10:
  1. Re-stage the k8s-2 release (`hub.release(..., push_to_hub=False)`; `hub_release.py`,
     `docs/huggingface-release.md`) and check `release.json`: `families == 33`, unseen families listed as
     "name (source)".
  2. Push with `push_to_hub=True, private=True`, and review the private repos.
  3. Flip them public (`docs/huggingface-release.md` §3–4) and tag `k8s-2`.
- Needs: an HF write token for the `unionai` org.
- Acceptance:
  - an unauthenticated `curl -s -o /dev/null -w '%{http_code}'` returns 200 for the dataset and all five model
    repositories;
  - `load_dataset('unionai/rightsize-bench', revision='k8s-2')` reproduces `tab_leaderboard.tex`;
  - the card reports 33 `source:family` families.
- Then revert P0.1's future tense.

---

## 3. Critical path and decision points

```
P0-now (text) ──────────────────────────────────────────────────────────────┐
F-1..F-10 ─┬─> R0 release (after F-4, F-10)                                  │
           └─> O-0 export ─┬─> O-1, O-2, O-8 ──> C-1 probe (open legs only) ─┼─> paper k8s-3
                           ├─> O-12 ──> P0.2; G-1..G-5 (gated on O-12a) ──────┤
                           ├─> O-17 ──> P0.5; G-12                            │
                           ├─> O-18 ──> P0.6                                  │
                           └─> O-3..O-7, O-9..O-11, O-13..O-16, O-19..O-22 ───┘
G-6..G-11, G-13..G-15, Z-1..Z-3: after O-0 (G-15 also after O-11)
F-9 ──> O-15 ──> H-3 escalation ─┐
F-8 ──> O-14 ───────────────────┴─> H-4 deployment sim ──> H-7 (also needs G-8, O-20)
F-8 + G-8 ──> H-5;   H-6 (no dependency; uses C-1c for throttle constants)
C-1a sim-to-real ──> H-1 v3 data ──> H-2 private holdout
D-α measurement service ──> D-β 10k pilot ──(C-1a/b/d settled; user capacity decision)──> D-γ 100k ──> D-δ 300k+ ──> D-ε release
```

Decision rules that change the paper:

1. **O-12(a):** If O-12(a) shows the SFT model decoded by cost within the task-clustered CI of RL argmax on test, the RL gain is a decoder artifact: report it, drop the RL-improvement arms G-3, G-4 and G-5, and keep G-1 and G-2 (the cost-sensitive alternatives, compared against SFT decoded by cost as well as RL argmax). G-6 to G-15 and Z-1 to Z-3 do not depend on O-12(a).
2. **O-1 and C-1b:** the corrected one-below survival is not explained by the headroom → move the failure line, or label
   from the cgroup, before any new training.
3. **O-2, O-13, O-15 or C-1a:** any of them flips the unseen ranking between rules-sized and the best trained approach →
   the abstract's generalization sentence becomes conditional on the cost model, stating the share of the constant
   space where it holds.
4. **O-14:** rules-sized loses its unseen-with-history lead under self-generated history → drop "a careful rule … does
   as well as any model".
5. **O-11 (LOFO-33):** it disagrees with the 7-family result → LOFO-33 becomes the headline, and the 7 families become a
   case study.
6. **O-7 (code lookup):** within the CI of the leaders on seen code → the familiar-code leaderboard is reported as
   "memorization plus size scaling", and the new-program column becomes the familiar-family headline.
7. **D-7:** if RightSize-Train models do not beat k8s-2-trained models on the mined-real-code and private slices,
   stop scaling the generator and put the effort into real code and telemetry sources.

## Code changes

None to the package. Added:
- `research_log/2026-12-01-round-25-methodology-review.md` (this file);
- `research_log/2026-12-01-round-25-review/referees/`: the five referee reports, the two verification reports and the
  fidelity check, with file:line evidence for every finding ID above;
- `research_log/2026-12-01-round-25-review/probes/`: the probe scripts the reviewers ran (`check_decode.py`,
  `probe1.py`, `probe2.py`, `boot7.py`, `chk1.py`, `comp.py`, `mm.py`, `novel.py`, `progs.py`, `stg.py`,
  `e_vocab.py`, `e_escalate.py`).

## Links

- Paper: [`paper/paper.md`](../paper/paper.md); report: [`benchmarks/rightsize-bench-k8s.html`](../benchmarks/rightsize-bench-k8s.html)
- Previous reviews: [round 23](2026-11-08-round-23-review-real-pods.md) §6, [round 24](2026-11-10-round-24-review-release.md) "Findings"
- Trainings reviewed: [rsk-k8s-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsk-k8s-2),
  [rsk-k8s-2-s2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsk-k8s-2-s2),
  [rsk-k8s-2-s3](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsk-k8s-2-s3)
