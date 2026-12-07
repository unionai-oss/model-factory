# Verification of referee reports C (models/RL) and D (claims)

Repo: `/Users/nielsbantilan/git/model-factory/model-factory-resource-tuner` (read-only). Paths below are relative to it.
Local checks used `PYTHONPATH=. uv run python`. Per-pod exports are not local.

**Scope note.** The paper's RL is `resource_tuner/bench_all/policy.py:train_rl`. `resource_tuner/training/grpo.py` is
the older resource-tuner GRPO (the LLM generator from rounds 1-15). Nothing in `bench_all/` or `paper/scripts/` imports
it, so every "grpo.py" pointer in the brief resolves to `policy.py:200-263`.

## Summary table

| ID | verdict | severity (referee → corrected) | duplicates |
|---|---|---|---|
| C1 | PARTLY | blocking → **major** | B-10 |
| C2 | PARTLY | major → **minor** | B-10, C1 |
| C3 | PARTLY | major → **minor (pending a 10-min check)** | — |
| C4 | CONFIRMED (+ new evidence) | major | D10, B-11 (needs probs) |
| C5 | CONFIRMED | major | B-11, D12.5 |
| C6 | PARTLY (arithmetic exact; the framing is not) | major → **minor** | D13, D11-B |
| C7 | PARTLY | major → **minor** | — |
| C8 | PARTLY | major (stacked-arm omission); scale curve **minor** | — |
| C9 | CONFIRMED | major | D12.1, B-04, D15 row 4 |
| C10 | CONFIRMED | major (merge with D7) | D7 |
| C11 | CONFIRMED | minor | B-11 |
| C12 | CONFIRMED | minor | C1, C4 |
| D1 | CONFIRMED | blocking (for submission; cheap to fix) | — |
| D2 | CONFIRMED (stronger than stated) | major | A-M6 (interaction) |
| D3 | CONFIRMED | major | B-02, B-04, D7 |
| D4 | CONFIRMED | major | **B-02** (same finding) |
| D5 | PARTLY; **the paper's own explanation looks false in code** | major | — |
| D6 | CONFIRMED | major | — |
| D7 | CONFIRMED | major | C10, B-02 |
| D8 | CONFIRMED | major | A-M5, A-m1 |
| D9 | PARTLY | major → **minor** | D15 last row |
| D10 | CONFIRMED (text) | major → **minor** | B-01 (penalty), C4/C5 (probs) |
| D11 | PARTLY | major → **major (scope), not a defect** | A-M4 |
| D12 | PARTLY | major group → **major for 12.1 only**; rest minor | C9, B-04, B-07 |
| D13 | CONFIRMED but nearly derivable | major → **minor** | C6 |
| D14 | CONFIRMED | minor | B-03 |
| D15 | CONFIRMED (spot-checked) | minor | — |
| D16 | CONFIRMED | minor | B-04, B-05 |
| V1 (new) | — | minor | — |
| V2 (new) | — | n/a (cuts remedy cost) | C4, C5, C11, D10, B-11 |

Counts: 17 CONFIRMED, 11 PARTLY, 0 REFUTED, 0 UNVERIFIABLE-LOCALLY. Part of D5 needs one in-cluster check; see below.

---

## C1. RL vs cost-sensitive supervision, data and steps

**Verdict: PARTLY.** The facts hold. The severity and one inference do not.

Evidence:
- `policy.py:126-128,165-168`: supervised training uses CE on `label_mem/label_cpu/label_gpu`. CONFIRMED.
- Cost-sensitive or cheapest targets on this benchmark: none found.
  - `grep -rn cheapest_action` outside `scoring.py` hits only `hub.py:115`, the release's oracle column.
  - The only research-log hits are earlier systems:
    - Round 7 (`2026-09-04-round-7-reward-shaping.md`) shapes the reward of the old generative GRPO.
    - Round 16 (`2026-10-02-round-16-...md:26,158`) trains `expected_cost_loss` (`training/decision_model.py:265`) on
      an MLP over the synthetic 10^6-row corpus.
  - Neither touches RightSize Bench. CONFIRMED.
- **"About 30%, not half": CONFIRMED by recomputation.**
  - `factory.py:153`: `per_source=5000`. Train usable counts per pod type, from tab:splits: mem 8,457, cpu 5,628,
    gpu 3,968.
  - SFT-seen rows: 5,000 + 5,000 + 3,968 per pod type, ×2 = 27,936, matching paper l.746.
  - `stations.py:377-380`, fresh pool: `balanced(fresh, 2000)` = mem 2,000×2 + cpu 628×2 + gpu 0 = 5,256.
  - Seen pool: `balanced(seen, 2000)` = 2,000×6 = 12,000.
  - `policy.py:206-208` shuffles the 17,256 and keeps 6,000. Expected fresh = 6,000 × 5,256/17,256 = **1,827 (30.5%)**.
  - GPU share: 4,000/17,256 = 23.2% of RL prompts, against 7,936/27,936 = 28.4% of SFT rows.
  - Paper l.771 says "about half". That is a factual error (also C12).
- Steps: 6,000/(8×2) = 375. CONFIRMED.
- Read-outs: tab_readouts has decision decoded 17.9 and RL argmax 13.5, each chosen on validation. Comparing each
  model's validation-chosen read-out is legitimate. The referee's real point is C4: the SFT model's best read-out is
  capped by a decoder that is not the cost model.
- r20 finding 1 (`round-20...md:296-298`): "RL's lead shrinks to 1.7 points" at 2.4× SFT data. CONFIRMED.

Severity: **major, not blocking.**
- RightSize Bench is a benchmark paper, and RL is listed as a *baseline* (contribution 4, abstract l.37-39).
- The paper never claims RL beats cost-sensitive supervision. Its only causal language is the motivation at
  l.763-766, and results l.879 report RL as "about two points behind" the pool.
- A missing cost-sensitive baseline weakens the RL section. It does not invalidate the benchmark.

Remedy critique: correct but over-sized (8 runs). Reorder it so the free test runs first:
1. **0 GPU-h (decisive, run first).** Apply C4's cost decoder to the supervised model's stored probabilities (see V2).
   If SFT decoded by cost comes within the task-clustered CI of RL argmax on test, the RL gain is a decoder artifact.
   Report that and stop.
2. **One L4 stage, about 3.6 h.** From the SFT checkpoint, on RL's own 6,000 prompts and step count, run CE to
   `scoring.cheapest_action` with the GPU-task mask as now. `hub.py:115` already computes the target.
   Add the `expected` mode (exact Σ p·min(ratio, 20)) only if `cheapest` lands within 2 points of RL.
   Drop the three-τ soft-target sweep unless `cheapest` is competitive.
3. **Data control.** `rl_all_policy` with fresh rows excluded (one stage).
4. Seeds 2-3 only for arms within 2 points of RL on seed 1.

Acceptance: paired task-clustered difference against RL argmax on test, plus family-clustered on unseen. Do not
require "3 seeds" before deciding the section's name. The rename rule ("cost-sensitive fine-tuning" if within CI)
is right.

## C2. Estimator and objective

**Verdict: PARTLY.**

The facts are right:
- `policy.py:230-237`: K = 16 samples, advantage `(R-mean)/(std+1e-3)`.
- `scoring.py:52,174-176`: reward capped at 20.
- β = 0.05 was never swept (only r20 l.97,303 mention β).
- r20 logged KL of about 1.7-2.1 nats.

One claim is wrong: "no diagnostics" is not true of the data. `train_rl` logs `mean_reward` and `kl` every 10 steps
(`policy.py:257-261`), and `rl_all_policy` stores them in `meta["curve"]` and charts them (`stations.py:396-402`).
The paper does not show them, but they exist.

Exact enumeration is real but costs more than implied: 17 × 16 × 18 = 4,896 cells per CPU row. It is tractable
because stretch depends only on c and the retry chain only on m.

Severity: **minor.**
- These are design suggestions for a baseline, and nothing in the paper depends on the estimator being optimal.
- The std-normalisation point duplicates B-10.

Remedy critique:
- Put the existing `meta["curve"]` in an appendix figure (0 GPU-h).
- Of the six variants, run only (b) `estimator="exact"`. It subsumes C1's `expected` mode, so run it once, not twice.
- Add (a) `adv_norm="none"` only if (b) beats the current RL.
- Drop the β/epochs sweep unless (a) or (b) wins.
- Acceptance as written is fine.

## C3. One scalar reward across axes; a sampled GPU on a CPU task drowns the mem/CPU signal

**Verdict: PARTLY.** The mechanism is CONFIRMED; its magnitude is unestablished and probably small.
- `policy.py:243-246`: for a CPU task, `keep` = 1 on all three axes (GPU always; mem/CPU = `~gpu_task`), so every axis
  shares one advantage.
- I reproduced the worked example (15 samples at ratio 1.10 ± 0.05, 1 at 20). Group mean −2.27, std 4.58.
  - Good-sample advantages: +0.258 ± 0.0098.
  - Outlier advantage: −3.87.
  - Without the outlier the spread would be ±0.98. So the within-group mem/CPU signal falls about 100×, as claimed.
- Against the magnitude:
  - Every CPU row (about 72% of SFT rows) has GPU label "none", so the supervised GPU head is very sharp on CPU tasks.
  - r20 (`round-20...md:321-322`): "No arm asked for a GPU on a CPU task".
  - The estimator is still unbiased; this is a variance and credit-assignment cost.
  - The referee's p = 2% is an assumption.

Severity: **minor**, unless the check below shows P(any GPU | CPU task) ≥ 1%.

Remedy critique: run the cheap decisive test before any GPU work.
- Read the `jev-pointer` decoded rows' `probs` column from the arm's `predictions.parquet` (V2), on validation CPU-node
  rows. Compute mean 1 − P(none) and the implied share of contaminated groups, 1 − (1 − p)^16.
- These probabilities are temperature-scaled (T ≈ 1 for SFT), which is close enough.
- If contaminated groups are under 5%, close C3.
- Otherwise, per-axis counterfactual credit via `reward_tensor` is the right fix. It shares infrastructure with C2(b).

## C4. Decoders are not the benchmark's cost model; the paper misdescribes the GPU decoder

**Verdict: CONFIRMED,** with additional evidence from the logs.
- Memory:
  - `stations.py:202` calls `bayes_mem_index`. `bench/scoring.py:95-123` defines its matrix as *memory GiB-hours*
    (`o.gib_hours`) at `cpu_idx=1`, `avg_cores=1.0`, `t_peak_frac=0.5`.
  - The benchmark prices dollars by dominant share (`bench_all/scoring.py:89`, `dollars_per_hr`).
  - Paper l.757-759 says "RightSizeMem's memory cost". That is literally true, but it hides the GiB-hour unit and
    the fixed CPU cell.
- GPU:
  - `stations.py:39,202` uses `bench_gpu.scoring.decode_index`, a ±20% hit matrix (`bench_gpu/scoring.py:83-101`).
  - The paper (l.756-757) says "the most likely GPU cell". **The text is wrong.**
  - Round 20 finding 3 (`round-20...md:251-256`) already said: "For dollars, read the GPU arms by argmax or by the
    cost decoder, not by the accuracy decoder." The combined benchmark kept the accuracy decoder anyway.
- CPU:
  - `bench_cpu.scoring.decode_index` is a hit decoder. Round 18 finding 5 (`round-18...md:160-164`) chose accuracy
    over cost deliberately, because "a cost-optimal decoder predicts low on purpose".
  - That rationale belonged to the accuracy headline of the time. The paper now scores cost against the cheapest
    request, so it no longer applies.
- Re-ran `check_decode.py`:
  - hit vs cost GPU decoder pick a different device on 28.4% of synthetic distributions;
  - GiB-hour vs dollar memory C pick a different cell on 36.2%, with +14.4% mean excess (median +11.7%).
  - Both match the referee. These are existence proofs on synthetic distributions, not estimates.

Severity: **major** (it touches every decoded number, every pool and the gate).

Remedy critique: correct, but step 1 is cheaper than stated, and the remedy should go in two stages.
- **No re-export or inference run is needed.** `_decode` writes `probs` into every arm's `predictions.parquet`
  (`stations.py:199-205,128-132`) for the decoded variants and pools. Reading them needs only an in-cluster CPU task
  (V2).
- Stage 1 (an hour): swap in the existing `bench_gpu.scoring.bayes_index` and `bench_cpu.scoring.bayes_index`, plus a
  dollar memory matrix built with `bench_all.scoring.cost` at the decoded CPU cell. Re-tune θ on validation.
- Stage 2: the joint 272-cell empirical decoder, only if stage 1 leaves a gap to RL argmax.
- Acceptance is right. Also fix l.756-760 regardless of the outcome.

## C5. Temperature at its bound; pool weights not interpretable

**Verdict: CONFIRMED.**
- `bench/llm_arms.py:373-382` searches T over [0.3, 5] by NLL against the label. tab_hyper l.1328 has T = 5.0/5.0/5.0.
- The gate's unseen number is 42.8, against 50.6 for RL argmax (+7.8).
- `hybrid.py:37`: `POOL_WEIGHTS` = linspace(0, 1, 11), with one w shared across axes (`stations.py:435-450`).

Remedy critique: correct and cheap.
- The T-sweep needs no logits: the stored RL probabilities are at T = 5, so p_T′ ∝ p_5^(5/T′).
- Caveat: probabilities are rounded to 5 decimals, so tails that rounded to 0 stay 0 for T′ > 5.
- Acceptance is right. Add: choose T on *validation regret*, and report the unseen number at that T next to 42.8.

## C6. History router from tab_cold

**Verdict: PARTLY.** The arithmetic is exact. The framing ("obvious", "beats the headline") is not.

Recomputed from tab_cold and tab_leaderboard:

- Cold share, solving overall = x·cold + (1 − x)·history:
  - test: static (97.8 − 90.4)/(107.7 − 90.4) = **0.428**; rules-sized (44.5 − 16.8)/(81.5 − 16.8) = 0.428.
  - unseen: static (120.7 − 106.2)/(137.4 − 106.2) = **0.465**; rules-sized (42.7 − 16.9)/(72.4 − 16.9) = 0.465.
  - Two approaches give the same shares, so the mixture is consistent.
- On unseen, the gate routes 100% of pods to its outer member (tab_gate), so gate = RL decoded on every unseen pod.
  The gate's cold-unseen 65.2 is therefore RL decoded's.
- Hybrid on unseen: 0.465 × 65.2 + 0.535 × 16.9 = 30.3 + 9.0 = **39.4**. This is exact (up to the tables' 0.1
  rounding) because regret is a per-pod mean and the router partitions pods by `n_history`. **No per-pod data is
  needed for the point estimate.** Per-pod data is needed for intervals and for the test number.

Why the framing fails:
- The router is chosen with unseen in view.
- On familiar code the same rule is wrong: with history, rules-sized is 16.8 on test against 8.3 for the gate and 6.2
  for RL argmax.
- So a validation-chosen router would never send history pods to the rule. The hybrid works only because the kNN
  detector sends all of unseen to the outer branch.
- Its 3.3-point lead over rules-sized (42.7) is small next to rules-sized's family interval [27.8, 60.4].

What the arithmetic does establish is the robust part: **on new families with history, a rule beats every model by
6-21 points** (16.9 vs 23.3-37.6). The paper should state this, and it already has the table.

Severity: **minor** as a missing baseline. Promote the tab_cold observation into the text.

Remedy critique:
- Report `gate_history` as a post-hoc row, flagged as such, with family-clustered intervals.
- Selection must go through C9's leave-family-out protocol.
- Residual trees are a reasonable suggestion but optional. Tree hyperparameters at fixed values are a minor point
  (tab_hyper discloses them).

## C7. Unequal training data

**Verdict: PARTLY.**
- 36,106 vs 27,936 rows: CONFIRMED (r24 F9; tab:splits; l.746).
- The cap comes from the 12 h budget: `factory.py:136-139`.
- The gap is 29% more rows, all of them memory and CPU rows (GPU is uncapped), and the paper states the cap.
- Trees vs decision (16.8 vs 17.9) is not a claim the paper leans on.

Severity: **minor.**

Remedy critique:
- Run a cheaper slope test first: `per_source=2500` (about 4 L4-h).
- If halving the data costs less than the seed range (decision test 17.9-20.3), the remaining 29% will not matter.
  Stop there.
- Train uncapped only if the slope is steep.

## C8. Model scale and the stacked arm

**Verdict: PARTLY.**
- Stacked arm:
  - Round 21 table (`round-21...md:88-99`): stack-rl-pointer-argmax 3.2% test against 6.9% for pool-jev-pointer.
    That was against the *label* oracle, on Flyte rows only.
  - It is also the worst on unseen (102%).
  - Dropped from the k8s factory with only "no stacked arm" (`round-22...md:392`; `factory.py:161` `stack=False`).
  - The paper never mentions it. CONFIRMED.
- 4B: r17 25.8% vs 33.2% for 1.7B, on an earlier bench and metric. CONFIRMED but not comparable.

Severity:
- **Major** for silently omitting a known stronger in-distribution approach. At minimum, one sentence and the r21
  numbers.
- **Minor** for the scale curve.

Remedy critique:
- Re-adding `stack-jev-pointer` (`STACK_ARMS` exists; flip `stack=True` for a release) costs about 12 L4-h.
- 4B/0.6B are optional.
- Acceptance: the stacked row on the leaderboard with both splits.

## C9. Gate selection protocol

**Verdict: CONFIRMED.**
- r24 "Not done" lists leave-family-out validation (`round-24...md` §Not done).
- tab_gate AUROC 0.999, and 0.673 numeric-only.

Duplicates: D12.1, B-04, D15 row 4 (contribution 3).

Remedy critique:
- Trees LOFO on CPU is cheap and sufficient to choose w, θ, q and the router. LM LOFO is 2 folds.
- The `js-seeds` signal can be computed now from the stored probabilities (V2).
- Acceptance is right.

## C10. Zero-shot under-powered

**Verdict: CONFIRMED.**
- `bench_all/prompting.py:26-39` gives GPU prices and qualitative failure modes. It gives no CPU price, penalty
  magnitudes, or accounting constants.
- tab_zs: unseen 45.8 against 40.4 / 43.5.

Merge with D7.

Remedy critique:
- Run Z1 (the cost-model prompt) on the same 280 pods first. It needs no training and is the decisive step.
- **Caveat:** `SYSTEM` is shared with the trained decision models through `prompting.messages`. The enriched prompt
  needs a separate zero-shot system string, or every trained arm's input changes.

## C11. Grid edges

**Verdict: CONFIRMED** (`arms.py:42`, θ minimum 0.3; tab_hyper). Duplicate of B-11. **Minor.**

Remedy: the probabilities for θ are available (V2).

## C12. Paper-code mismatches and the release default

**Verdict: CONFIRMED.**
- l.771 "about half": actually 30.5% (C1).
- l.757 GPU decoder: wrong (C4).
- `hub_pointer.py:150-155`: `request` is argmax.
  - The docstring (l.17-21) discloses it.
  - For the decision repo, validation chose decoded (17.9 vs 36.7).

**Minor.** Remedy: correct as written.

---

## D1. Release claim

**Verdict: CONFIRMED.**
- Ran today, unauthenticated (`curl -s -o /dev/null -w "%{http_code}" https://huggingface.co/api/...`):
  - `datasets/unionai/rightsize-bench`: 401;
  - `models/unionai/rightsize-trees`, `rightsize-decision-qwen3-1.7b`, `rightsize-rl-qwen3-1.7b`: 401 each;
  - `api/organizations/unionai/overview`: 200.
- HF returns 401 for both private and missing repos, so curl alone cannot tell them apart. r24 F9 settles it:
  "Nothing was pushed."
- `hub.py:383` defaults `push(..., private=True)`; `hub.py:424-425` defaults `release(..., push_to_hub=False, private=True)`.
- The paper says "are on the Hugging Face Hub" (l.103, l.1158) and "are public" (l.1272).

Severity: **blocking for submission.** The fix is cheap.

Remedy critique:
- Correct. The cheapest interim fix is future tense in three places.
- Acceptance (unauthenticated 200, plus `load_dataset` at revision `k8s-2` reproducing the leaderboard) is right.
- Add a check that the re-staged card reports 33 `source:family` families.

## D2. "Move their memory request with the volume medium about three times in four"

**Verdict: CONFIRMED,** and the problem is worse than stated.

The derivation:
- In `counterfactual.py:102-110`, under disk→tmpfs `dl ≥ 0` (the need gains staged bytes), so a "+1 cell iff tmpfs"
  rule scores:
  - moved-right = **100%** on both splits. That beats every model on the *paper's own* reported metric (72-78% test,
    64-78% unseen), not only on D's combined metric.
  - unmoved-kept = 0%.
- `num_cf` macros come from `static`'s `label_moved` (`tables.py:341-344`). The medium contrast moves the label on
  48.6% (test) and 74.2% (unseen) of pairs.
- D's all-pair agreement reproduces:
  - trees unseen 0.742 × 78.1 + 0.258 × 20.6 = 63.3;
  - decision 0.742 × 72.6 + 0.258 × 30.6 = 61.8.
- So 74.2% for the trivial rule is derivable from the paper's numbers.

Is the comparator fair?
- The +1 rule encodes the accounting fact (tmpfs only adds), so it is a floor for the metric, not a competitor.
- It does show that "direction" cannot distinguish reading the manifest from adding a constant on a keyword.
- The fair comparator is `rules-sized`, which adds the staged bytes on first runs and is absent from the station
  (`stations.py:599`).

Also confirmed:
- `k8s.py:269-276`: the init-tmpfs init-container limit is 256 + ⌈B⌉ MiB, which leaks B.
- `sample_runs` keys on `family` alone (`counterfactual.py:58`), so the two `duckdb_sql` families merge.
- The 74.2% unseen moved share is partly inflated by A-M6 (mapped inputs counted twice on tmpfs, `image_batch`).

Remedy critique: good. Add one decisive metric the station already computes:
- per-staging regret (`counterfactual.py:115-121`, `rec["staging=..."]`);
- tmpfs-minus-disk regret per approach: a model that reads the manifest should show no tmpfs penalty.

Also:
- Report `moved_exact` (already computed, `counterfactual.py:113`).
- Split by fetcher, as D says.
- Exclude A-M6's mmap runs as a sensitivity.
- Acceptance: the abstract sentence quotes boto3-only exact or regret-gap numbers, with `rules-sized` alongside.

## D3. "Every approach does much worse" on held-out families

**Verdict: CONFIRMED** from tab_leaderboard:
- rules-sized 44.5 → 42.7;
- rules 49.2 → 53.3 (+4, not "much");
- zero-shot 58.5 → 45.8 (its sample);
- dollar regret on unseen: trees 86.9, pool × decision 96.4, rules-sized 119.4;
- gate seed-3 38.7 (tab_seeds).

Duplicates: B-02, B-04, D7.

Remedy critique:
- Correct. The per-family table is the key item.
- Acceptance: also require the abstract to name the metric ("mean per-pod regret") whenever it states a ranking.

## D4. "In dollars" vs per-pod mean ratio

**Verdict: CONFIRMED** (tab_leaderboard: test $ regret pool × decision 30.2, pool × RL argmax 18.1). Same finding as
**B-02**: fold the two together, keeping B-02's tail analysis and D4's wording fix.

## D5. "Flyte data does not make the models better on Jobs"

**Verdict: PARTLY.** The confound is real, and the paper's own hedge looks false in code.
- Confirmed: unseen paired differences of −8.4 / −9.3 / −12.5 across seeds (tab_seeds); test −0.6 [−1.9, +0.7].
- **New:** paper l.749-751 says "the two pod types are drawn independently, so the model trained on both sees about
  40% more distinct workloads". The code says otherwise:
  - `dataset.balanced` (`dataset.py:125-138`) sorts each (source, platform) group by `run_id` and shuffles it with
    `Random(0)`.
  - A twin's `run_id` is the Flyte id + "@k8s" (`k8s.py:353`). Ids are `{family}-{digest}-r{k}`, none a prefix of
    another, so the suffix preserves sort order.
  - Equal-length groups therefore get the **same permutation**, so the same workloads.
  - Local simulation with the real `balanced`, 8,457 mem rows per pod type:
    - equal lengths: overlap 5,000/5,000, **0 extra distinct workloads**;
    - one twin missing: overlap 4,784/5,000.
  - tab:splits shows identical usable counts per pod type.
  - Even under true independence the gain would be ~+19%, not 40%: mem union 7,043 + cpu 5,558 + gpu 3,968 = 16,569,
    against 13,968.
  - The Job-only ablation's rows are exactly the Job rows of the "both" draw (`stations.py:263-265,311-314`: same
    pool, same seed).
- So the existing design is very probably already D's control (a), "paired-both". The −8.4 unseen gain is "a Flyte
  twin of each Job row" vs "a second epoch of the same Job row". The paper's "more distinct workloads" explanation is
  probably wrong, and Flyte data *does* help on new code.

One part needs a cluster read: whether the train-split usable counts match exactly per (source, platform).

Severity: **major** (the claim reverses on unseen, and the methods sentence is likely false).

Remedy rewrite:
1. **About 5 min, in-cluster CPU.** Compute the overlap of Flyte and Job `task_id`s in `balanced(train, 5000)` for
   rsk-k8s-2. If it is about 100%, delete "drawn independently ... 40%". Restate: the two-pod-type model sees each
   workload once as a Job and once as a Flyte task, while the Job-only model sees the Job twice; on unseen families
   the former is 8-12 points better on every seed.
2. Control (b) only (3 seeds): Job-only on all 18,053 train Job rows, **matched in samples** (27,936 ≈ 1.55 epochs),
   not 1 epoch as D proposed. That isolates workload diversity. Control (a) is unnecessary if step 1 confirms pairing.
3. Acceptance: §res-training and the discussion state the unseen result and cite step 1 and (b).

## D6. Adapter "platform data matters even when the accounting is known"

**Verdict: CONFIRMED.**
- Paper l.831-837: only memory is shifted; "CPU and GPU come from the model's own reading of the Job's prompt".
- The boto3 download also shifts CPU (`k8s._twin_cpu`, `k8s.py:330-340`).

Severity: **major** for the sentence; the fix is cheap.

Remedy critique: correct. The per-axis attribution (replace each axis with the cheapest cell) is the decisive and
cheapest part, so do it first. The "full" adapter's twin-based CPU and GPU are fine because the reported variant
already reads the Flyte task.

## D7. Zero-shot reported selectively

**Verdict: CONFIRMED.**
- tab_zs: unseen 45.8 vs 40.4 / 43.5.
- tab_leaderboard puts the zero-shot unseen $ regret (30.5, sample) next to full-split numbers.

Duplicates: C10, B-02. **Major.**

Remedy: as written, plus C10's Z1.

## D8. Familiar code vs memorization

**Verdict: CONFIRMED.**
- tab_code: rules 52.0 seen vs 36.7 new; decision 14.0 vs 34.3; 4,135 of 5,095 test pods seen.

Duplicates: A-M5, A-m1. **Major.**

Remedy critique: the `code-lookup` arm (sha256 of `task_code`) is the cheapest decisive test. Run it before the
reweighting.

## D9. Neutral-name test

**Verdict: PARTLY.**
- The facts are right: `counterfactual.py:127-138` replaces only the env name and `generateName`; tab_names is against
  the label (caption l.1396-1398).
- The paper already hedges in two places:
  - "bounds the name's effect without removing the family's identity" (l.1027-1029);
  - Limitations: "the neutral-name test removes only the first".

Severity: **minor.**

Remedy: recompute tab_names against `min_cost` (one station read). The AST de-identification and retraining are
optional research.

## D10. "Holds up best when failures are expensive"

**Verdict: CONFIRMED.**
- The conclusion (l.1270-1271) drops the hedges that the results text (l.1096-1099) and Limitations keep.

Severity: **minor** (a one-sentence fix).

Remedy: step 1 (text) suffices. The re-tune is optional and needs no re-export (V2).

## D11. External validity

**Verdict: PARTLY.**
- Synthetic workloads and few runs per task are disclosed (Limitations l.1237-1243).
- D's implication that history-heavy mixes would reorder the rankings is checkable now from tab_cold. At 0% cold:
  - unseen: rules-sized 16.9, ahead of gate 23.3 and pool × decision 23.8;
  - test: RL argmax 6.2, ahead of pool × RL 7.4.
- So history-weighting *strengthens* the paper's "rule on new code" message rather than threatening it.

Severity: major as a venue-level scope concern; not a correctness defect.

Remedy critique: item B takes minutes (the mixture is exact; see C6). Item A (real workloads, about a week) is the
real fix and should be framed as future work unless the venue requires it.

## D12. Missing analyses

**Verdict: PARTLY.**
- 12.1 (LOFO) duplicates C9 and B-04, and is major.
- 12.2-12.6 are useful but are a wishlist: **minor**.
- 12.5 (calibration) and 12.6 (latency) are cheap. 12.3 partly overlaps B-07.

## D13. Gate with rules-sized as outer member

**Verdict: CONFIRMED** as missing, but it is nearly derivable without running anything.
- tab_gate: the kNN gate sends 100% of unseen pods outward. So `gate-rules-sized` on unseen ≡ rules-sized = **42.7**
  exactly.
- On test it differs from the gate only on the 5.3% of pods routed out.
- It adds almost no information. C6's history router dominates it (39.4).

Severity: **minor.**

Remedy: compute it offline in about 2 h as stated, and fold it into C6's post-hoc rows.

## D14. Seed-1 headline

**Verdict: CONFIRMED** (tab_seeds: seed 1 is best for 2 of 5 reported read-outs; l.861). Duplicate of B-03. **Minor.**

## D15. Small factual errors

**Verdict: CONFIRMED** (spot-checked).
- tab_gap: zero-shot +15.3 / +30.3.
- 4,135/5,095 are pods, not tasks.
- l.1268-1269 says "trained on Jobs" next to the both-trained 11.7.

**Minor.**

## D16. Intervals missing on claim-bearing tables

**Verdict: CONFIRMED** (tab_cf, tab_cold, tab_code, tab_corpus have none). Duplicates: B-04, B-05. **Minor.**

---

## New findings from verification

### V1 (minor)
- Tuned scalars are fitted against a different denominator from the one reported:
  - θ: `stations.py:227`; `arms.py` `_tune`.
  - w: `stations.py:447`.
  - The rules margins.
- All three call `scoring.score(...)` with its default `oracle="label"` (`scoring.py:198-201`). The paper reports
  regret against `min_cost`, and `analyze.py` only re-selects read-outs.
- The argmax per row is denominator-invariant, but a mean of ratios over rows is not, so the tuned θ, w and margins
  are tuned for a slightly different objective.
- Fix: re-tune on validation with `oracle="cheapest"`, offline (V2).

### V2 (cuts remedy cost)
- Per-pod probabilities are already stored: `_pred_table` writes `probs` (5 decimals, post-temperature) for every
  decoded variant and pool into each arm's `predictions.parquet` (`stations.py:128-132,199-205`).
- r24's "needs `probs` re-exported" therefore means one in-cluster CPU read of the arm directories. No GPU inference
  or re-run is needed.
- This makes C4, C5, C11, C3's check, D10's re-tune and B-11 all offline.
- RL logits are recoverable as T · log p up to a constant.
