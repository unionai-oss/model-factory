# Referee D: claims and evaluation design (RightSize Bench, k8s-2 paper)

Scope: abstract, contributions, results narrative, discussion, conclusion and limitations, and the experiments behind them.
Sources: `paper/paper.md`, `paper/generated/*.tex`, `resource_tuner/bench_all/{counterfactual,stations,hub,k8s}.py`,
and research logs for rounds 23 and 24. I did not re-raise round-23 §6 or round-24 "Findings" items unless the fix
falls short. Per-pod exports (`rt-paper-k2s*`) are not local, so every "offline" remedy below means reading those
exports, or the `counterfactual.json` station output, through a small in-cluster CPU task. The laptop has no
data-plane S3 credentials.

Summary judgement: on familiar code the benchmark's numbers are internally consistent. Every macro I checked
matches its table. Five things need fixing before submission:

- One release claim is false.
- The manifest-reading claim rests on a metric that a no-model heuristic beats on unseen code.
- The held-out-family conclusions are stated more strongly than seven families, the paper's own dollar metric, or
  the zero-shot result allow.
- The Flyte-vs-Job ablation is confounded, and its headline sentence is contradicted on the unseen split.
- The paper reports per-pod mean ratio while framing everything as "in dollars", and the two disagree on which
  approach is best.

---

## D1. "The dataset and models are on the Hugging Face Hub" is false. BLOCKING

**Evidence.**
- Abstract ("We release the benchmark…").
- Contribution 5: "are on the Hugging Face Hub".
- §Release: "The benchmark and the models are on the Hugging Face Hub, in the `unionai` organization's 'RightSize
  Bench' collection".
- Conclusion: "The dataset, the models and the factory that builds them are public."
- Checked 2026-12-01: `curl https://huggingface.co/api/datasets/unionai/rightsize-bench` returns 401. So do
  `api/models/unionai/rightsize-trees`, `-decision-qwen3-1.7b` and `-rl-qwen3-1.7b`.
- Round 24 log, Finding 9: "Nothing was pushed."
- `bench_all/hub.py:383` `push(..., private=True)` and `release(..., push_to_hub=False, private=True)`. Even a push
  with default arguments creates private repositories.
- The staged dataset card has a known wrong family count (round 24, Finding 9: "this run's card still has the old
  count"), so the staged folder is not the version to publish.
- The GitHub repository `unionai-oss/model-factory` is public (API returns `"private": false`).

**Why it matters.** For a D&B-track paper, availability is a primary contribution, and reviewers check it.
"Public" stated as fact while untrue is a desk-reject risk.

**Remedy.**
- Kind: release action, plus paper text.
- Steps:
  1. Re-stage with the fixed card (`hub.release(..., push_to_hub=False)`), and check `release.json`:
     `families == 33`, and unseen families listed as "name (source)".
  2. Push with `push_to_hub=True, private=True`, review, then flip the repositories public
     (`docs/huggingface-release.md` §3–4).
  3. Tag `k8s-2`.
  4. Otherwise, rewrite §Release, contribution 5 and the conclusion in the future tense ("will be released at…")
     until the flip happens.
- Acceptance: unauthenticated `curl -s -o /dev/null -w '%{http_code}'` returns 200 for the dataset and all five
  model repositories, `load_dataset("unionai/rightsize-bench", revision="k8s-2")` works, and the leaderboard config
  reproduces `tab_leaderboard.tex`.
- Cost: about 4 h of cluster time (the staging run took 3 h 41 min) plus review.
- Dependencies: HF org write token.

## D2. "Models trained on Jobs read the manifest… about three times in four". MAJOR (headline claim)

**Evidence.**
- Abstract: "Models trained on Jobs move their memory request with the volume medium in the manifest about three
  times in four."
- Intro: "move their memory request the right way about three times in four."
- Conclusion: "the decision model reads the manifest."
- Data: `tab_cf.tex` (seed 1 only, no intervals).
- Code: `counterfactual.py:report`.

Five design problems, each verified in code or tables:

**(a) Direction is a weak criterion, and on this contrast "right direction" just means "went up".**
- Under disk→tmpfs the label can only rise, because the need adds B ≥ 0. So "moved, right" is
  P(request rose | label rose).
- A request that adds one cell whenever it sees `medium: Memory` scores 100%.
- `report()` computes `moved_exact` (`counterfactual.py:106,113`) and the station prints it
  (`stations.py:636`), but the paper never reports it. Nor does it report magnitude: a model that moves one cell
  when the label moves five scores the same as one that moves five.

**(b) A no-model heuristic beats every trained model on unseen pairs.**
- I combined moved and unmoved pairs into one agreement rate (label-moved share × moved-right + (1 − share) ×
  unmoved-kept), using `num_cf` (48.6% test, 74.2% unseen) and `tab_cf`.
- The trivial rule "+1 cell iff tmpfs" agrees on 48.6% of test pairs and **74.2% of unseen pairs**. "Never move"
  agrees on 51.4% and 25.8%.

| approach | test | unseen |
|---|---|---|
| trees | 75.7 | 63.3 |
| decision | 75.1 | 61.8 |
| Job-only | 78.2 | 54.9 |
| RL | 69.4 | 64.1 |
| pool × decision | 77.4 | 62.7 |
| pool × RL argmax | 79.9 | 62.2 |

- On unseen code, every trained model is about 10–20 points worse than the trivial rule. The 57–80% overreaction
  on unmoved pairs (which the paper does disclose) is the reason, so "reads the manifest" holds on familiar code
  only.

**(c) The baseline that should be compared is missing.**
- `rules-sized` reads `medium: Memory` and adds the staged bytes on a first run (§Approaches), so it is the
  hand-written way to read the manifest.
- The counterfactual station fits only `("static", "rules", "gbt-dist")` (`stations.py:598`). `rules-sized` is
  absent from `tab_cf`.
- The figure caption and text say "Static requests and rules never move on a first run". That is true but beside
  the point, and it leaves readers to infer that no rule can do this.

**(d) The medium contrast changes two manifest fields at the init fetcher, and one of them prints the answer.**
- `k8s.init_limit_mib` (`k8s.py:269–276`) sets the init container's limit to 256 Mi + ⌈B MiB⌉ for init-tmpfs and to
  a flat 256 Mi for init-disk. Appendix B: "The init container's memory limit is 281 Mi: 256 Mi plus the 25 MiB it
  stages".
- So the init-disk→init-tmpfs pair differs in `medium` and in a number that equals the label increment.
- Only the boto3-disk→boto3-tmpfs pair isolates the volume medium.
- `CONTRASTS["medium"]` pools both pairs.

**(e) The evidence is thin.**
- No intervals.
- Seed 1 only. Whether seeds 2 and 3 ran the station is UNVERIFIED.
- The unseen arm is three family *names*: `sample_runs` keys on `family` alone, so the two `duckdb_sql` families
  merge, giving 200 + 200 + 200 runs.
- CPU-node families only.

On the out-of-distribution renditions: for test tasks the effect probably biases *against* manifest reading.
Most seen programs appear in training under one hash-assigned staging, so a memorizing model would ignore the
manifest. I do not count it as a defect.

**Why it matters.** This is the paper's only causal claim about what the models use, and it is in the abstract.
As measured, it would be satisfied by a one-line rule, and on new code the trained models are worse than that rule.

**Remedy.**
- Kind: offline re-analysis, plus one small CPU task, plus paper text.
- Steps:
  1. Load each seed's `counterfactual.json` (keys `picks`, `rows`). Extend `counterfactual.report` to emit:
     - moved_exact;
     - mean signed error in cells, request change minus label change (dp − dl), on moved pairs;
     - overall sign agreement over all pairs;
     - all of the above **split by fetcher** (init vs boto3).
     Add two reference rows: "+1 cell iff tmpfs" and "+⌈B⌉ via accounting".
  2. Add `rules-sized` to the station's CPU arms (`stations.py:598`). As a cheaper alternative, run a CPU-only task
     that calls `all_arms.ARMS["rules-sized"]` fit/predict on `counterfactual_rows`.
  3. Task-clustered bootstrap intervals (cluster = `task_id` without the `#staging` suffix), and family-clustered
     intervals for unseen, keying families on `source:family`.
  4. Run on seeds 2 and 3 if their station outputs exist; otherwise run the station for `rsk-k8s-2-s2/-s3`
     (about 1–2 L4 hours each).
  5. Rewrite the abstract, intro and conclusion. Use exact-cell and sign-agreement numbers, state the boto3-only
     result, and state that on unseen code the models overreact and do worse than the bump rule.
- Acceptance: `tab_cf` gains exact, mean dp−dl, all-pair agreement, per-fetcher columns, the two reference rows and
  `rules-sized`, with 95% intervals and three seeds. The abstract sentence quotes the boto3-only, all-pair metric.
- Cost: about 0.5 day offline, plus optionally 2–4 L4 GPU hours.

## D3. Held-out-family conclusions are stronger than the evidence. MAJOR

**Evidence.**
- Abstract: "On seven held-out families every approach does much worse, and the rule (42.7%) is as good as anything
  we trained."
- Results: "On the seven held-out families every approach does worse".
- Discussion: "a rule … is as good as anything we trained".
- Conclusion: "a careful rule does as well as any model we trained, and it holds up best when failures are
  expensive."

Problems:
1. **"Every approach does (much) worse" is false.**
   - `tab_leaderboard`: rules-sized is 44.5 on test and **42.7** on unseen, so it does better.
   - Rules go from 49.2 to 53.3 (+4). Zero-shot goes from 58.5 to 45.8 on its sample, also better.
   - Only trained approaches degrade.
2. **Family clustering gives almost no power.**
   - The paper concedes "only the static request is clearly worse than rules-sized" by family. So by family, the
     trees (73.8 [30.4, 132.5]) cannot be told apart from rules-sized either.
   - "As good as anything" is therefore equally "not distinguishable from the worst trained model".
   - The abstract's last sentence calls the held-out families "the benchmark's test of new code", but the test
     cannot rank approaches at the family level.
3. **The paper's own dollar metric reverses the ranking.**
   - Unseen Job dollar regret (`tab_leaderboard`): trees **86.9**, pool × decision 96.4, RL argmax 107.9,
     pool × RL 113.1, rules-sized 119.4, gate 129.5.
   - In the unit the research question names ("in dollars"), two trained approaches beat the rule on unseen code.
     §res-sens says so, but the abstract and conclusion do not.
4. **Zero-shot is level on unseen.**
   - On the matched sample (`tab_zs`): zero-shot 45.8 against rules-sized 40.4, gate 43.5, RL argmax 47.1,
     decision 52.1, pool × decision 72.2 and trees 89.1.
   - So "no training needed" ties the rule on new code. The abstract mentions zero-shot only as the worst on test
     (see D7).
5. **Seeds.** The gate is 38.7 on seed 3 and RL decoded is 38.7–42.8. "As good as" depends on the seed; the paper
   notes this in §res-seeds but not in the abstract.
6. **Per-family breakdown is missing.**
   - DuckDB is 2 of the 7 held-out families and the only new library.
   - `tab_corpus` shows rules-sized at 24.5 on unseen CPU against 50.9 Mem and 48.6 GPU.
   - Nothing shows whether one family drives the result.

**Why it matters.** These are the paper's main take-aways on generalization, and each is stated without the
qualifier its own tables require.

**Remedy.**
- Kind: offline re-analysis, plus paper text.
- Steps:
  1. In `paper/scripts/analyze.py` and `tables.py`, add `tab_unseen_family`: Job regret and dollar regret per
     `source:family` (7 rows) × leaderboard approaches, seed 1, with the 3-seed range and task-clustered
     intervals.
  2. Add family-clustered paired differences against rules-sized for every trained approach, in both mean regret
     and dollar regret.
  3. Rewrite the abstract and conclusion along these lines: "trained approaches degrade on held-out families
     (rules do not); with seven families, no trained approach is distinguishable from a size-scaling rule in mean
     regret, and in total dollars the trees are cheapest".
  4. Delete "every approach does much worse".
- Acceptance:
  - The per-family table exists.
  - The abstract contains no claim contradicted by `tab_leaderboard` dollar columns, `tab_zs`, or the
    family-clustered intervals.
  - Each unseen claim cites its clustering.
- Cost: about 0.5 day.

## D4. "Scored in dollars" vs a per-pod mean-ratio headline. MAJOR

**Evidence.**
- Abstract: "scores this decision in dollars"; "come within 11.7% of the cheapest request".
- Intro: "measures the answer in dollars".
- §cost: the headline is the mean over pods of cost ratio minus one, and "dollar regret" is reported separately.
- `tab_leaderboard`, test, Job $ regret:

| approach | Job $ regret (test) | mean regret (test) |
|---|---|---|
| pool × decision | **30.2** | 11.7 |
| pool × RL argmax | **18.1** | 12.5 |
| gate | 21.9 | 13.4 |
| trees | 33.2 | 16.8 |

- So the abstract's winner is not the cheapest in dollars on familiar code either.
- Every run is also normalized to "one nominal hour of work" (§cost). "Dollars" are therefore an hourly price rate
  times a slowdown, not job cost. The paper says these are "priced dollars, not a cloud bill", but the dollar
  regret then weights pods by node price, so GPU pods dominate.
- The cost model itself is referee B's lane; I raise only the framing.

**Why it matters.** The research question is stated in dollars. A reader will take "within 11.7% of the cheapest
request" to mean 11.7% more spend, but the measured total overspend for that approach is 30.2%.

**Remedy.**
- Kind: paper text, plus offline re-analysis.
- Steps:
  1. Either say "mean per-pod cost ratio" everywhere the abstract and intro say "dollars", or make dollar regret
     co-primary and state both in the abstract. Example: "11.7% mean per-pod regret; 18–30% total overspend for
     the top approaches".
  2. Add task-clustered intervals to the dollar-regret columns (`analyze.py`; cluster = `task_id`).
  3. Add one sentence explaining the nominal-hour weighting and that GPU pods dominate dollar regret. Add a
     dollar-regret breakdown by corpus.
- Acceptance: no sentence uses "dollars" for the mean-ratio metric, and the dollar columns carry intervals.
- Cost: about 2 h.

## D5. "Flyte data does not make the models better on Jobs" is confounded and contradicted on unseen. MAJOR

**Evidence.**
- §res-training: "Flyte data does not make the models better on Jobs."
- Discussion: "Flyte tasks add little to that model's accuracy on Jobs".
- §Approaches: the two-pod-type model and the ablations are compute-matched, but "the two pod types are drawn
  independently, so the model trained on both sees about 40% more distinct workloads".
- `tab_seeds`: decision (both) is better than Job-only on unseen on every seed: 51.9 / 48.3 / 60.7 against
  60.3 / 57.6 / 73.2 (−8.4, −9.3, −12.5). The paper reports −8.4 [−10.5, −6.3] and attributes it to "more distinct
  workloads", but those extra workloads arrive *as Flyte data*. So the data is Flyte data, and it does help on new
  code.
- On test, the difference is −0.6 [−1.9, +0.7]. That is absence of evidence from one comparison, not evidence of no
  effect.

**Why it matters.**
- The ablation cannot separate three explanations: (i) Flyte pod-type rows, (ii) more distinct workloads, (iii) 1
  vs 2 epochs on the Job rows.
- The stated conclusion follows from none of them alone, and it is reversed on the split the paper calls the test
  of new code.
- The practical advice in the discussion ("train on the pods it actually runs") follows from this conclusion.

**Remedy.**
- Kind: new cluster experiment, plus paper text.
- Steps:
  1. Train two controls with `policy.train_supervised`, three seeds each.
     - Control (a), **paired-both**: the Flyte rows are the Flyte pods *of the same runs* as the Job rows, so the
       distinct-workload count equals Job-only's.
     - Control (b), **Job-only-wide**: Job-only without the 5,000-per-corpus cap (all 18,053 train Job pods, one
       epoch), to test workload diversity alone.
  2. Report test and unseen Job regret with paired task-clustered and family-clustered differences.
  3. Until then, change the text to "on familiar families, adding Flyte rows does not change Job regret; on held-out
     families the model trained on both is 8–12 points better on every seed, which this design cannot attribute to
     the pod type or to the larger number of workloads."
- Acceptance: the claim in §res-training and the discussion cites (a) and (b), or is limited to familiar families.
- Cost: about 6 L4 trainings (2 variants × 3 seeds) of about 2–3 h each, plus evaluation. Uses the existing factory
  stations with new arm names.

## D6. "Platform data matters even when the accounting is known" (adapter). MAJOR

**Evidence.**
- §res-training ¶Adapter: the adapter stays 34.6% (rendition variant) / 44.9% (deployable variant), against
  17–20% for Job-trained models, "platform data matters even when the accounting is known".
- §Approaches ¶Adapter: only **memory** is shifted. "CPU and GPU come from the model's own reading of the Job's
  prompt": a Flyte-only model reading a prompt format it never saw.
- The accounting also changes CPU: the boto3 download window is prepended to the CPU series (§accounting). The
  adapter does not apply that.
- No per-axis decomposition is reported.

**Why it matters.** The residual gap may be almost entirely CPU and GPU errors from an out-of-format prompt.
In that case the experiment shows "a Flyte model can't read Job prompts", not "accounting is insufficient".

**Remedy.**
- Kind: offline re-analysis (exports hold the adapted picks and the Flyte-only picks on the twin Flyte pods).
- Steps:
  1. In `analyze.py`, build an "adapter, full" variant per Job pod:
     - memory = the adapted cell (rendition variant);
     - CPU = the Flyte-only model's CPU cell on the twin Flyte pod (`twin_of`), shifted up by the download window
       for boto3 stagings using the label accounting;
     - GPU = the Flyte-only model's GPU cell on the twin.
  2. Score with `scoring.cost` against `min_cost`.
  3. Add a per-axis attribution for the adapter, the Flyte-only model and the decision model: regret when each axis
     in turn is replaced by the cheapest request's cell.
- Acceptance: a table of adapter regret with memory-only, memory+CPU and full accounting, plus per-axis
  attribution. Keep the "platform data matters" sentence only if the full-accounting adapter stays clearly worse
  than Job-trained models, with a paired interval.
- Cost: about 0.5 day.

## D7. Zero-shot is reported selectively, and its comparison design is weak. MAJOR

**Evidence.**
- Abstract: "…and 58.5% for a zero-shot 27B model". That number is from a 130-pod sample. The 11.7 and 44.5 beside it
  are full-split numbers.
- On the matched sample (`tab_zs`), test is rules-sized 34.0 and pool × decision 14.2, and **unseen is zero-shot
  45.8, level with rules-sized 40.4 and gate 43.5, and ahead of every other trained read-out**. The abstract omits
  this.
- `tab_leaderboard` prints zero-shot unseen Job dollar regret **30.5** (sample) in the same column as full-split
  numbers (86.9–260.7). On the sample, no other approach's dollar regret is reported
  (`analyze.py:244` computes only mean regret for `zs_sample`). Zero-shot could be the cheapest in dollars on new
  code; the paper cannot say.
- Single prompt, no few-shot, no accounting hints. Round 24's "not done" list already includes a few-shot baseline.

**Remedy.**
- Kind: offline re-analysis, plus paper text. Optionally a cluster run.
- Steps:
  1. Add dollar regret to `zs_sample` for every approach in `analyze.py`, with family-clustered intervals on
     unseen, and add both columns to `tab_zs`.
  2. Rewrite the abstract to compare like with like, for example "on a 150-run sample, zero-shot is 58.5% on
     familiar code (rules-sized 34.0%) and level with the best approaches on held-out families".
  3. Optional: score a few-shot variant on the same sample, with k = 5 training prompts and labels per family
     retrieved by code-token kNN. That is about 1–2 h on the shared vLLM service.
- Acceptance: no abstract number compares a sample result with a full-split result, and `tab_zs` has dollar regret.
- Cost: about 2 h offline; few-shot about 0.5 day.

## D8. Familiar-code results are not separated from memorization. MAJOR

**Evidence.**
- 81% of test Job pods run code identical to a training task's (`tab_code`).
- The seen/new split is confounded by family mix. Rules, which do not read code semantics, go from **52.0 (seen) to
  36.7 (new)**, so the two halves differ in composition. New programs concentrate in families with large knob spaces
  (`torch_train` has 327 programs and `gpt_train` 444, per round 24 Finding 2).
- "decision 14.0 → 34.3" may therefore be family mix as much as novelty.
- First-run results on test ("pooled decision model holds at 16.4%", `tab_cold`) are mostly first runs of programs
  whose sibling training tasks the model has seen. Those are not cold starts in the sense the intro motivates.
- No exact-code lookup baseline exists.

**Why it matters.** The headline 11.7% is mainly a measure of interpolation over seen programs. Without a lookup
baseline, readers cannot tell how much of it any learned model adds over a table keyed by code hash.

**Remedy.**
- Kind: offline re-analysis. The released or exported data has `task_code`, input sizes and labels.
- Steps:
  1. Add a `code-lookup` arm in `bench_all/arms.py` (CPU only). Key on the sha256 of `task_code`. For pods whose
     code is in train, take the training runs' needs, fit need = a + k·input MiB per program (or nearest-size
     scaling), apply the pod's accounting, and choose the cell. Otherwise fall back to rules-sized.
  2. Re-weight the seen half to the new half's `source:family` mix and report both. Equivalently, report the
     within-family seen-minus-new difference averaged over families that have both.
  3. Cross `tab_cold` with seen/new: four cells per split.
- Acceptance:
  - `tab_code` gains a `code-lookup` row and a family-reweighted column.
  - `tab_cold` gains seen/new columns.
  - The abstract and conclusion phrase "familiar code" as "programs seen in training" when that is what the number
    measures.
- Cost: about 1 day of CPU work.

## D9. The neutral-name test cannot support "names barely matter". MAJOR (claim) / minor (text)

**Evidence.**
- `counterfactual.neutral` regex-replaces only the `TaskEnvironment` name and the manifest `generateName`. Function
  names, parameter names, schema column names, variable names and code structure are untouched, as the paper
  concedes.
- No retraining, so the test measures sensitivity to an out-of-distribution token, not reliance on family identity.
- Regret in `tab_names` is against the *label*, not the cheapest request (caption), and it mixes Flyte and Job pods.
  It is not comparable with any other table.
- CPU-node first runs only, seed 1, no intervals.

The text is appropriately hedged ("bounds the name's effect"). But round 23's log heading "The task's name barely
matters" and the Limitations framing invite a stronger reading than the test supports.

**Remedy.**
- Kind: offline evaluation (inference only) first, then a cluster retrain.
- Steps:
  1. Write `counterfactual.deidentify(row)`:
     - alpha-rename every identifier in `task_code` and `job.py` (function, parameters, locals) with a stable
       per-task hash, using the Python `ast` module;
     - rename and permute input schema columns consistently in `inputs_desc` and the code's string literals;
     - strip comments and docstrings;
     - reformat with `ast.unparse`;
     - neutralize names in the manifest.
  2. Score all trained arms on de-identified test, unseen and counterfactual first runs (inference only, 1 L4 run).
  3. Retrain decision + pool on de-identified training rows (1 seed, about 3 L4 hours) and evaluate on de-identified
     splits.
  4. Report against the cheapest request, Job pods only, with intervals.
- Acceptance: a table of named / neutral-name / fully de-identified (no retrain) / de-identified-retrained regret.
  Claims about family identity are then based on the de-identified results.
- Cost: about 1 day of code plus about 4 L4 hours.

## D10. "Holds up best when failures are expensive". MAJOR in the conclusion / minor in the results

**Evidence.**
- §res-sens is properly hedged: by family, [−263.7, +15.9]; "does not rule out the trained models"; "re-prices
  fixed requests".
- The conclusion drops both hedges: "it holds up best when failures are expensive."
- Every approach was tuned at penalty 1, and the penalty enters the decoded read-out (the memory cost matrix) and
  θ. An approach that knows retries cost 20× would decode to larger cells.
- `probs` are not exported, so this cannot be redone from the release (round 24 "Not done").

**Remedy.**
- Kind: paper text now, then a cluster run.
- Steps:
  1. Change the conclusion to "re-priced without re-tuning, the rule has the lowest unseen regret at penalties 5–20
     when clustered by task; by family the difference is not resolved."
  2. Re-export per-pod `probs` for all LM and tree arms (new export task, about 1 L4 hour per seed).
  3. Re-tune the decoders, θ and w at penalties 5 and 20 on validation (`analyze.py`, offline).
  4. Re-tune the rules-sized margin likewise.
  5. Add `probs` to the release's predictions config so others can re-decode.
- Acceptance: `tab_sens` has re-tuned rows for penalties 5 and 20, and the conclusion's claim matches them.
- Cost: about 3 L4 hours plus 0.5 day.

## D11. External validity: the research question is not answered for the setting that motivates it. MAJOR

**Evidence.**
- The intro motivates production batch work ("the first run of a batch task has no history and later runs often see
  inputs of a different size").
- The benchmark:
  - synthetic random data;
  - 30–90 s loops normalized to one nominal hour;
  - 2–3 runs per task, so history has at most 1–2 earlier runs;
  - 33–50% cold starts;
  - 81% repeated programs;
  - family names in the code.
- `tab_cold`: with history, rules-sized is 16.8–16.9 and the trained models 6–26. With production-like
  history-heavy mixes, the rankings (especially on unseen) would be dominated by the history column. The paper
  never reweights.
- Limitations and Intended use disclose synthetic workloads, but no experiment checks how far the conclusions
  transfer.

**Remedy.** Two items, both new experiments.

Item A: a minimal real-workload probe.
- Kind: new data plus a new cluster experiment.
- Pick 20–40 real open-source batch jobs across the same axes, for example:
  - TPC-H Q1/Q5/Q9 in DuckDB and polars at SF 1/3/10;
  - pandas and pyarrow ETL on NYC-taxi Parquet;
  - scikit-learn examples on OpenML datasets;
  - HF `datasets` tokenization;
  - torchvision ResNet fine-tuning;
  - nanoGPT;
  - vLLM batch generation;
  - flytesnacks example workflows (real Flyte tasks).
- Run each at 3 input scales with the existing measure harness (`bench.measure`, `bench_gpu`). Render twins with
  `k8s.task_twins` and score every released model and rule **without retraining**.
- Acceptance: a new "external" split row in the leaderboard, with family-clustered intervals, and a sentence on
  whether the familiar/unseen conclusions transfer.
- Cost: about 1 week of engineering plus about 1–2 days of cluster time (GPU capacity limits apply).

Item B: reweighting by history.
- Kind: offline re-analysis.
- Report regret as a function of cold-start share (0%, 10%, 33%, 50%), using `tab_cold` cell means with bootstrap
  intervals, so readers can map results to their own mix.
- Cost: about 2 h.

## D12. Analyses an expert will ask for are missing. MAJOR (as a group)

Each item is an offline re-analysis of the exports unless marked otherwise.

1. **Leave-one-family-out (LOFO) over all 33 families.**
   - Trees, rules, rules-sized and static: CPU only.
   - Steps: write `paper/scripts/lofo.py` that, for each `source:family`, refits trees and rules-sized on the train
     split minus that family and scores it. Report the per-family distribution and the mean with a
     family-clustered interval over 33 families.
   - For the decision model, use 5-fold family-grouped CV instead: 5 L4 trainings.
   - Acceptance: a figure of per-family unseen regret for each approach, and a family-level paired comparison of
     trees vs rules-sized with n = 33.
   - Cost: CPU about 1 day; LM about 15 L4 hours.
   - This alone would replace the 7-family result as the generalization claim.
2. **Learning curves.**
   - Trees and the decision model at 10/25/50/100% of training tasks, and separately by number of distinct programs.
   - Cost: trees CPU-cheap; LM 3–4 L4 trainings.
3. **Failure and over-provision rates reported separately**, per approach and split:
   - first-attempt OOM rate;
   - CPU throttle share;
   - GPU under- and over-tier rate;
   - mean cells above the cheapest request.
   Today only `tab_training` has "first OK", for three approaches. Cost: 2 h.
4. **Error analysis of the largest-regret pods.**
   - Decompose regret per axis (replace one axis with the cheapest request's cell).
   - List the top 1% of pods by regret, by family, staging and axis.
   - Cost: 0.5 day.
5. **Calibration.**
   - NLL, ECE and quantile coverage of each distribution (trees, decision, pools) on test and unseen. The pools
     and the decoded read-out rely on calibration, and RL's temperature sits at its bound.
   - Needs `probs` (see D10). Trees can be done from the refit in `stage_trees`.
6. **The cost of the approaches themselves.**
   - Measure per-pod inference latency and $ (1.7B model on an L4, about 1.4–1.8k-token prompts; the trees; the
     kNN gate over 36k × 209 features).
   - Report break-even task duration against the savings over rules-sized. The cost model normalizes each run to
     one hour, while real runs are seconds to minutes.
   - Cost: 2 L4 hours.

## D13. An obvious baseline is missing: a gate whose outer member is the rule. MAJOR (cheap)

**Evidence.**
- The paper's own conclusion is "pool on familiar code, rule on new code", and it already has a router.
- The gate's outer member is RL decoded, chosen with the unseen families in view.
- Round 24's "not done" list includes this baseline.
- It needs no training: route by the existing kNN score with the same τ.

**Remedy.**
- Kind: offline re-analysis.
- Add `gate-rules-sized` in `analyze.py`: route with the seed's gate routing (`gate-rl-pointer` routes are
  recoverable from the predictions, or recompute s(x) from the features config). The inner member is
  pool × decision; the outer member is rules-sized.
- Report it on the leaderboard with intervals.
- Acceptance: one leaderboard row. If it dominates the RL gate, say so in the abstract.
- Cost: 2 h.

## D14. Reporting seed 1 as the headline. MINOR

**Evidence.**
- §setup: "Seed 1 is the best or tied-best test seed for most trained approaches".
- `tab_seeds`, for the five read-outs the leaderboard reports:

| approach | seed 1 | other seeds |
|---|---|---|
| decision | 17.9 (best) | 18.6, 20.3 |
| pool × decision | 11.7 (best) | 11.9, 12.0 |
| RL argmax | 13.5 | 13.1 on seed 3 |
| pool × RL argmax | 12.5 | 12.1 on seed 2 |
| gate | 13.4 | 13.3 on seed 2 |

- Seed 1 is best for 2 of 5. The claim holds only if one counts the non-selected read-outs.
- The family-clustered intervals ignore training variance.

**Remedy.**
- Kind: paper text plus `tables.py`.
- Make the 3-seed mean the headline number in the abstract, the leaderboard's first column and the conclusion.
  Report seed-1 intervals as within-seed uncertainty.
- Correct the "most" sentence.
- Cost: 1 h.

## D15. Small factual and consistency errors in the text. MINOR

| location | text | problem | fix |
|---|---|---|---|
| §res-training ¶gap | "under two points on familiar code for every language model" | zero-shot's gaps are +15.3 and +30.3 (`tab_gap`) | "every trained language model" |
| Abstract | "81% of the test tasks share their exact code" | the macro counts Job **pods** (4,135/5,095) | "test pods" |
| Conclusion | "trees pooled with a small decision model trained on Jobs come within 12%" | the 11.7% pool is trained on **both** pod types (Job-only pool: 12.8) | drop "trained on Jobs" or quote 12.8 |
| Contribution 3 | "each approach's read-out is chosen on validation" | the gate's outer member's read-out was chosen with unseen in view (§res-gate) | "except the gate's" |
| §res-sens | "ahead of RL and the gate (140.1% and 505.1%)" | pairs a penalty-5 number with a penalty-20 number; "RL" here is decoded RL, which is not a leaderboard read-out and not in `tab_sens` | give both approaches at both penalties, or name "RL decoded (= the gate on unseen)" |
| Abstract and contribution 2 | "We checked the Job labels … which found two errors" | one of the two errors is the Flyte runtime constant | "checked the derived labels" |
| `generated/fig_leaderboard.dat`, `fig_leaderboard_ticks.tex` | — | stale round-23 numbers (label oracle: static 89.27 …); referenced by nothing in the paper | delete them so the release or anyone reading `generated/` does not pick them up |
| `tab_names` | — | regret is against the label, unlike every other regret in the paper | recompute against `scoring.min_cost` (the counterfactual station JSON has picks), or move it to the appendix with the caveat in the main text |

Cost: about 2 h.

## D16. Contribution 3 says "Results carry intervals", but several claim-bearing tables have none. MINOR

**Evidence.**
- No intervals in `tab_cf`, `tab_pairs`, `tab_names`, `tab_cold`, `tab_code`, `tab_corpus`, `tab_staging`, or most
  of `tab_sens` (only two differences are bootstrapped).
- The abstract's counterfactual claim and the seen/new claim come from tables without intervals.

**Remedy.**
- Kind: offline.
- Add task-clustered (and, for unseen, family-clustered) intervals to every cell quoted in the prose, using
  `analyze.py`'s existing bootstrap.
- Acceptance: every number in the abstract and conclusion has an interval in some table.
- Cost: 0.5 day.

---

## Claim → verdict → fix

### Abstract

| claim | verdict | fix |
|---|---|---|
| Scores the decision "in dollars"… "compared with the cheapest request" | **overstated**: the headline is per-pod mean ratio over hour-normalized runs; dollar regret ranks differently | D4 |
| 32,082 measured runs, 33 families, Job with four stagings + Flyte | supported (`tab_corpora`, `tab_splits` sum correctly) | — |
| Flyte runtime about 70 MiB per pod | supported (median of 100 real task pods; p10–p90 53–242 above the Job peak) | — |
| Checked the Job labels in about 480 real pods, found two errors | supported, minor wording (one error is the Flyte constant; Mem and CPU only, no GPU) | D15 |
| Trees + decision model within 11.7% on Job pods, familiar families | supported as mean per-pod regret, seed 1. Overstated as "dollars" (30.2% total) and as "new tasks" (81% seen code) | D4, D8, D14 |
| vs 44.5% for rules-sized | supported | — |
| vs 58.5% for zero-shot 27B | **overstated / misleading**: 130-pod sample against full-split numbers; on the same sample rules-sized is 34.0, and on unseen zero-shot is level with the best | D7 |
| On seven held-out families every approach does much worse | **false** for rules-sized (44.5 → 42.7), rules (+4) and zero-shot (58.5 → 45.8) | D3 |
| The rule (42.7%) is as good as anything we trained | **overstated**: true in task-clustered mean regret. By family, nothing but static is separable. In dollar regret, trees (86.9) and pool × decision (96.4) beat it (119.4) | D3 |
| Models trained on Jobs move memory with the volume medium about three times in four | **overstated**: direction-only, which on this contrast means "went up". On unseen, a "+1 cell if tmpfs" rule out-agrees every model (74.2 vs ≤ 64.1). The init-tmpfs manifest prints B. No rules-sized row, no intervals, seed 1 only | D2 |
| 81% of test tasks share exact code, so held-out families are the test of new code | supported in substance (pods, not tasks). But that test has 7 families and no family-level power | D3, D15 |

### Contributions

| claim | verdict | fix |
|---|---|---|
| 1. RightSize Bench: 32,082 runs, 33 families, 7 machine shapes, 64,164 pods | supported | — |
| 2. Labels checked in about 480 real pods; two errors found | supported (Mem and CPU only; Flyte pods never run at their label) | Limitations already say so |
| 3. Cost-based evaluation; intervals by task, and by family for unseen; read-outs chosen on validation; three trainings | **overstated**: many claim-bearing tables lack intervals; the gate's member read-out was not validation-chosen; trees "trained three times" are deterministic | D15, D16 |
| 4. Baselines: trees, pointer decision model, RL; compared with static, rules, zero-shot, pools, gate | supported as a description. Missing the obvious baselines: code lookup, rule-gate, few-shot | D8, D13, D7 |
| 5. Dataset and models are on the HF Hub; the benchmark is a factory | **false** (401 everywhere; nothing pushed; private by default) | D1 |

### Intro closing paragraph and conclusion

| claim | verdict | fix |
|---|---|---|
| "The models trained on Jobs read the pod spec" | overstated | D2 |
| "On familiar code the best come within 12–14%" | supported as mean regret (11.7–13.5, seed 1; 3-seed means 11.9–15.0) | D4, D14 |
| "On held-out families, a rule… does as well as any of them" | overstated | D3 |
| "Flyte data does not make the models better on Jobs" / "add little" | **overstated**: test only; reversed on unseen on every seed; confounded design | D5 |
| "Platform data matters even when the accounting is known" | **unsupported**: the adapter applies only the memory accounting, and CPU and GPU come from an out-of-format prompt | D6 |
| "A careful rule… holds up best when failures are expensive" | **overstated**: not re-tuned, and the family CI includes 0 | D10 |
| "The dataset, the models and the factory… are public" | **false** | D1 |
