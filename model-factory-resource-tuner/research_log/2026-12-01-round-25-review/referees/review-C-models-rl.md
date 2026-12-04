# Referee C: approaches, models and RL (RightSize Bench)

Scope: the pointer decision model, its supervised training, the RL stage and its reward, read-outs and
decoders, calibration, opinion pools, the novelty gate, the trees, the rules, the zero-shot baseline, and the
approaches that are missing. I read `paper/paper.md` (Approaches §669-838, Results §865-1155, App. hyper
§1305-1335), the generated tables, `bench_all/{policy,scoring,arms,stations,gating,features,prompting,hub_pointer}.py`,
`bench/{scoring,arms,hybrid,llm_arms}.py`, and research-log rounds 16, 17, 20, 21, 22, 23 §6, 24.

Not re-raised (already fixed or already stated in the paper): the label-vs-cheapest oracle (r24 F1), the kNN 1e-9
scaling (r23), read-out selection on validation (r24 F4), the "GRPO" naming (r24 F8), seed-1 optimism, the
family-clustered intervals. Items on round 24's "not done" list are re-raised only where I add evidence or a
concrete design (C6, C9, C10).

Local checks were run with `PYTHONPATH=. uv run python` against the repo's own scoring code; the script is
`../probes/check_decode.py`. No per-pod exports were available, so any claim about
per-pod behaviour is marked UNVERIFIED.

GPU-hour anchors (research log r22 ledger): one decision-model training plus evaluation takes about 8 h on an L4.
One RL stage takes about 3.6 h on an L4. A trainer has a 12 h `max_runtime`.

---

## C1. "RL against the cost model" is not separated from cost-sensitive supervision, extra data or extra steps (blocking)

**Evidence**
- Paper §"Reinforcement learning against the cost model" (l.763-772) motivates RL by what imitation misses:
  "Matching the label misses two things the cost model cares about ... asking for too little costs more than
  asking for too much." The comparison it offers is RL against an SFT model trained on the *label* cell:
  `policy.labels()` returns `label_mem/label_cpu/label_gpu` (policy.py:126-128), and `train_supervised` takes plain
  CE to them (policy.py:165-168).
- At train time each row's whole cost vector is known and enumerable. `scoring.candidate_actions`/`cheapest_action`
  (scoring.py:130-154) already compute the cheapest of the 272 (CPU task) or 18 (GPU task) requests per row.
  Round 24 F1 found the cheapest request differs from the label on 46.5% of CPU-node rows. No supervised variant
  ever trains on the cheapest action or on the cost vector. Round 16's cost-weighted CE was a different model (an
  MLP over synthetic data), not this benchmark.
- RL sees data the SFT model did not. `rl_all_policy` builds its prompts from rows the SFT model did not see plus
  rows it did (stations.py:376-380). The paper says "about half of them unseen by the supervised model" (l.771). From
  the split counts (tab:splits) and `dataset.balanced`:
  - fresh pool = mem 2,000x2 + cpu 628x2 = 5,256 rows; seen pool = 2,000x6 = 12,000 rows;
  - 6,000 are drawn from the 17,256, so about **30% fresh (~1,830 rows, all mem/cpu)**, not half;
  - the corpus mix also shifts: GPU is ~23% of RL prompts against 28% of SFT rows.
- RL also adds 375 optimizer steps on top of SFT (6,000 / (8x2)), with no matched-steps supervised control.
- The read-outs differ too. SFT is reported decoded (17.9%) and RL by argmax (13.5%). The decoders do not implement
  the cost model (C4), so part of the 4.4-point gap may be decoder misspecification and not RL. Round 20 showed the gap
  shrinking from 11 to 1.7 points when the SFT data grew 2.4x (r20, rsa-big-1 finding 1).

**Why it matters.** The paper's RL story is "optimising the cost beats imitating the label". With four confounds
(objective, data, steps, read-out) and no cost-sensitive supervised baseline, a reviewer at an RL-for-systems venue
will say the gain belongs to cost-sensitive learning, not to RL. That is the standard, cheaper method for a
one-step problem with a known cost matrix.

**Remedy (new baselines + ablation; all start from the same SFT checkpoint, so they are matched to RL in steps and prompts)**
1. `policy.train_costsens(tok, model, head, rows, cfg, mode)`, using RL's own prompt pool and step count
   (6,000 prompts, batch 8x2, lr 3e-5/1e-4, cosine, same KL to SFT at beta 0.05), with three modes:
   - `cheapest`: CE to `scoring.cheapest_action(row)` per axis. Mask memory and CPU for GPU tasks.
   - `soft`: per row, q(m,c) ∝ exp(-ratio(row,m,c,none)/tau) over the 272 CPU cells. Take its marginals as per-axis
     soft targets; for GPU tasks use q(g) over 18 cells. This minimises KL(q || p_m p_c) up to a constant.
     Try tau in {0.03, 0.1, 0.3}.
   - `expected`: the exact expected cost, L = sum_{m,c,g} p_m p_c p_g * min(ratio, 20) (see C2). Full-batch exact,
     no sampling.
2. Data control: `rl_all_policy(..., fresh_share=0)`, which draws RL prompts only from rows SFT already saw.
3. Score each one decoded and by argmax, with temperature fitted as now.

**Acceptance.** Paired Job-regret differences against `RL, argmax` on test and unseen, task-clustered, over 3 seeds:
- If `soft` or `expected` comes within the CI of RL, rename the section "cost-sensitive fine-tuning". Report RL as
  one optimiser among several.
- If RL is ahead with a CI that excludes zero, the RL claim stands and is now supported.
- The data control shows how much of RL's lead the ~1,830 fresh rows explain.

**Cost.** 4 stages (3 modes + data control) x 3.6 h ≈ 15 L4-h for seed 1, then the best two x seeds 2-3 ≈ 15 L4-h.
About 6-8 cluster runs. Depends on a vectorised reward tensor (C2, step 1) for `soft`/`expected`.

---

## C2. The RL estimator and objective are weak and misaligned with the metric (major)

**Evidence**
- *Sampling where enumeration is exact.* Given the row, the reward `-min(cost/label_cost, 20)` (scoring.py:174-176)
  is deterministic and defined on at most 17x16x18 joint actions. For a CPU task with a GPU, the cost depends only
  on the device (7 values) and the memory retry chain. The policy factorises (policy.py:228-230), so
  E_pi[r] = sum p_m p_c p_g R[m,c,g] is a tensor contraction. Sampling K=16 (policy.py:230-236) turns an exact
  gradient into a noisy one.
- *Std normalisation decouples the objective from the metric.* `adv = (R - mean)/(std + 1e-3)` (policy.py:237) gives
  every prompt the same gradient scale. A group whose 16 actions differ by 0.5% of cost gets as large a push as one
  whose actions differ 20x. The headline metric is the *unnormalised* mean ratio, so prompts with large regret
  should dominate. This is the std-normalisation bias described for GRPO (the "Dr. GRPO" correction removes the std
  division). The 1e-3 epsilon is tiny next to ratio differences of about 0.01, so near-tie groups get full-size,
  mostly noisy advantages.
- *The denominator and the cap.* The paper (alg. caption) correctly notes that the per-row argmax does not depend on
  the denominator. After per-group std normalisation, the denominator only matters through the cap. That makes the
  r24 statement "RL does not need retraining" true but beside the point: the RL objective is not the evaluation
  objective, whichever denominator is used.
- *Little optimisation, no diagnostics.* 375 optimizer steps, 1 epoch over 6,000 prompts, lr 3e-5, one seed of
  hyperparameters ("fixed, not tuned", tab:hyper). The paper reports no reward curve, KL, entropy or fraction of
  zero-variance groups.
  - Round 20 logged KL to SFT of ~1.7-2.1 nats (summed over axes), reached within ~20 steps and then held. So beta
    0.05 pins the policy after a fast jump. No beta was ever swept.
  - With a sharp SFT policy, many groups have all 16 samples identical: zero advantage, wasted prompts
    (UNVERIFIED; the curve logs only mean reward and KL, policy.py:251-261).

**Why it matters.** An RL-for-systems referee will ask why a sampled policy gradient is used on an enumerable one-step
bandit. They will also ask whether the reported gain is robust to beta, steps and the normalisation. With no
curves, the reader cannot tell whether RL converged, collapsed, or is still moving.

**Remedy (RL method change + ablations)**
1. Add `scoring.reward_tensor(row) -> np.ndarray[17,16,18]`. Vectorise it: stretch depends only on c (16 calls to
   `throttled_seconds`); the memory retry chain only on m; the rate on (m,c) or the device. Unit test: equal to
   `scoring.reward` on every cell for 50 random rows of each source. Cache it per row (CPU job, minutes).
2. Ablations in `train_rl` (new `RLConfig` fields), all from the SFT checkpoint, seed 1:
   - (a) `adv_norm="none"`: A = R - mean, the Dr. GRPO style;
   - (b) `estimator="exact"`: loss = -sum p·R + beta·KL, no sampling (the C1 `expected` mode with the RL reward);
   - (c) `beta in {0.01, 0.2}`;
   - (d) `epochs=3` (≈1,125 steps);
   - (e) per-axis credit (C3).
3. Log every 10 steps: mean and median sampled ratio, per-axis KL and entropy, the fraction of groups with
   std < 1e-6, the fraction of CPU-task groups that sampled a GPU. Put the curves in an appendix figure.

**Acceptance.** On val (selection) and then test/unseen Job regret, argmax read-out, paired against the current RL.
The paper reports the best variant chosen on validation, plus the curve for the reported one. If (b) matches or beats
the sampled estimator, report (b) and drop the sampling.

**Cost.** 6 variants x 3.6 h ≈ 22 L4-h (seed 1), then the winner x 2 seeds ≈ 7 L4-h. Step 1 is CPU only.

---

## C3. Joint sampling with one scalar reward crushes the memory/CPU signal whenever a GPU is sampled for a CPU task (major)

**Evidence.** For a CPU task, all three axes' log-probs share one advantage (policy.py:243-246, `keep` = 1 for every
axis). A needless GPU on a small CPU task costs ~50x the label, capped at 20 (scoring.py:50-52). Worked example
(the arithmetic follows from policy.py:237):
- 15 samples have ratio ~1.10 ± 0.05 (mem/cpu differences) and 1 sample drew a GPU (ratio 20).
- Group mean -2.28, std 4.58.
- The 15 good samples get advantages +0.26 ± 0.011. Without the outlier the spread would be ± ~1.
- So the memory/CPU learning signal in that group drops about 90x. Meanwhile all 15 mem/cpu choices are reinforced
  equally (noise), and the GPU sample's mem/cpu choices are punished at -3.9 for a mistake they did not make.
- If the SFT policy puts p = 2% on any GPU for a CPU task, a group of 16 contains one with probability 1-(0.98)^16 = 28%.
  The actual p is UNVERIFIED; log it (C2 step 3).

The paper's own motivation for RL is the axes' interaction (l.764-766). The estimator handles that interaction
badly.

**Why it matters.** RL's gain is claimed on memory and CPU (r20: "the gain on the memory rows ... and the CPU rows").
The estimator spends much of its CPU-task budget on the GPU-vs-none decision.

**Remedy (RL method change).** Because the reward is enumerable, use per-axis counterfactual credit:
- for CPU tasks, the memory and CPU heads get the advantage computed from r(m,c,none) (the reward with the GPU decision
  removed), and the GPU head gets r(m,c,g) - r(m,c,none);
- or a leave-one-axis-out baseline, b_axis = E_{a'_axis ~ pi} r(a with a_axis replaced).

Both are exact given `reward_tensor`. Implement as `RLConfig(credit="per_axis")`.

**Acceptance.** Same protocol as C2 (val, then test/unseen paired against the current RL), plus memory- and CPU-corpus
regret (tab:corpus) on test. Expect gains on the Mem/CPU columns.

**Cost.** Included in C2 variant (e); +3.6 L4-h per extra seed.

---

## C4. The decoders do not implement the paper's cost model, and the paper misdescribes the GPU decoder (major)

**Evidence**
- *Memory.* Paper l.757-759: decoding minimises sum_j C[m,j] P(j), "RightSizeMem's memory cost ... retries included (a
  fixed matrix, not the per-run simulator)". In code, `bayes_mem_index` uses `bench.scoring.default_cost_matrix()`
  (bench/scoring.py:95-112): **memory GiB-hours**, at a fixed CPU cell (`cpu_idx=1`), `avg_cores=1`,
  `t_peak_frac=0.5`. This benchmark prices a pod in dollars by dominant share, 0.192·max(c/4, GiB/16) (paper l.630;
  `bench.grid.dollars_per_hr` "packed"). Under that price, memory up to 4 GiB per requested core costs nothing extra,
  a coupling the GiB-hour matrix cannot see.
  - Local check: on synthetic need distributions (4-cell Dirichlet), the GiB-hour C and the benchmark's own
    `scoring.cost` at the true CPU cell pick different memory cells on **36.2%** of draws.
  - When they differ, the GiB-hour choice has **+14.4%** higher expected cost (median +11.7%).
- *CPU.* "the cell most likely to fall within 25% of the busiest window" (l.760). This is an accuracy decoder
  (`bench_cpu.scoring.decode_index`, a hit matrix). It ignores that a cell *below* the busiest window is often
  cheapest (r24 F1). A cost decoder, `bench_cpu.scoring.bayes_index`, exists and is unused.
- *GPU.* The paper says "otherwise the most likely GPU cell" (l.757). The code uses `bench_gpu.scoring.decode_index`
  (stations.py:199-205; arms.py:233): the cell most likely to be within ±20% of the peak. GPU cost depends only on the
  device: cells 1-15 GiB all land on a T4. A cost decoder, `bench_gpu.scoring.bayes_index`, exists and is unused.
  - Local check: on synthetic 3-cell distributions, the hit decoder and the cost decoder choose different devices on
    **28.4%** of draws, with much higher expected cost when they differ. The magnitude depends on the synthetic
    distribution, so read it as an existence proof, not an estimate.
- *Independent axes.* Memory and CPU are decoded independently (scoring.py:311-324), although the price couples them
  through max(). The cheapest-request oracle searches the 272 cells jointly.
- *Read-out evidence.* The supervised model's argmax is 36.7% and its decoded read-out 17.9% (tab:readouts), so the
  decoder carries about half of that model's quality. Every pool and the gate inherit it.

**Why it matters.** A decoder that is not the benchmark's cost model makes every decoded number, and the
SFT-vs-RL comparison (C1), depend on an arbitrary decoder. The paper's description is also wrong for GPU.

**Remedy (decoding change, offline; CPU only)**
1. Re-export per-pod `probs`, which the stations already write (stations.py:199-205), for seeds 1-3:
   `paper.paper_export` with probs, one CPU cluster run per seed. Round 24 already lists this as needed.
2. Build empirical cost tensors from training rows, as regret ratios to the cheapest request:
   - CPU tasks: C_cpu[(m,c),(j,k)] = mean over train rows with label (j,k) of cost(row,m,c,none)/min_cost(row),
     separately per platform. Fall back to pooled cells where a (j,k) has fewer than 20 rows.
   - GPU tasks: C_gpu[g,j] the same way.
   - GPU-vs-none: compare E[cost | none] and min_g E[cost | g] under P(none). Keep theta as a tunable prior
     correction.
3. New decoder `scoring.decode_joint(probs, tensors)`: argmin over 272 (m,c) cells of sum_{j,k} C·P_m(j)P_c(k).
4. Re-tune theta (and w for pools) on val with the new decoder, then re-score test/unseen.
5. Fix paper l.757-760 to describe what the code does, or what the new decoder does.

**Acceptance.** Val-selected decoder per model. Test and unseen Job regret for decision, trees, both pools and the gate,
paired against the current decoder, 3 seeds. If the new decoder closes most of the decision-vs-RL-argmax gap, C1's
conclusion follows without any GPU work.

**Cost.** 0 GPU-h. 3 CPU export runs plus an offline script (an hour or two of CPU).

---

## C5. Temperature, pools and the gate's outer member are set by a calibration bound, not by the objective (major)

**Evidence**
- `fit_temperature` searches T in [0.3, 5] by validation NLL *of the label cell* (llm_arms.py:373-382;
  policy.py:266-273). Every RL model lands at 5.0 (tab:hyper; r20 and r22 logs too). The paper admits that "its decoded
  read-out is set by that bound" (l.774-777).
- That decoded read-out is the gate's outer member, so the gate's headline unseen number (42.8%, 7.8 points better than
  RL argmax) is a function of an arbitrary search bound. Validation would have chosen argmax (l.1059-1061).
- Every other setting is tuned on validation *regret*, but T is tuned on *NLL against the label*. For RL that target is
  wrong by construction (l.776).
- Log pools: p ∝ p_trees^w · p_LM^(1-w) with p_LM ∝ exp(z/T). The effective logit weights are w and (1-w)/T, so for RL
  (T=5) the LM member is shrunk 5x before w is tuned. The single w grid {0,...,1} (hybrid.py:37) then cannot represent
  an LM-dominant pool of a sharp model. One w is shared across the three axes (stations.py:432-440), although the
  trees lead on GPU and trail on CPU on new code (tab:corpus).

**Why it matters.** The gate is presented as the paper's best compromise, and its unseen advantage rests on an
unvalidated temperature at a bound. The pools' w values ("0.5", "0.6") are not interpretable as weights.

**Remedy (decoding/calibration change, offline after the C4 export)**
1. Report RL decoded unseen regret as a function of T in {1, 2, 3, 5, 8, 12, 20, 50}. Overlay validation regret.
2. Replace NLL calibration with regret-tuned T for decoded read-outs (grid over [0.3, 50], chosen on val regret). Or
   calibrate RL against `cheapest_action` rather than the label. Report both.
3. Generalised pools: p ∝ p_trees^alpha · p_LM^beta per axis, alpha, beta in {0, 0.25, ..., 2}, with theta, tuned on
   val regret (a 9x9 grid per axis; tune axes coordinate-wise).

**Acceptance.**
- If the unseen benefit of RL decoded disappears for any T that validation would pick, state that the gate's unseen
  result depends on an unvalidated temperature, and rebuild the gate with a validation-chosen member (see C6, C9).
- For pools, report alpha/beta and the paired change on test/unseen.

**Cost.** 0 GPU-h, offline, after the C4 export.

---

## C6. An obvious history-aware hybrid, computable from the paper's own tables, beats the headline gate on new code; the trees miss the rule's structure (major)

**Evidence**
- tab:cold gives regret by first run versus with-history. Solving each split's mixture from the paper's own rows (exact,
  because regret is a per-pod mean): cold pods are **42.5%** of test and **46.5%** of unseen Job pods.
  - Check: static, trees and rules-sized all reproduce their overall numbers to ±0.2 with these weights.
- On unseen with history, rules-sized is 16.9% against 23.3% (gate), 24.6% (RL argmax) and 37.6% (trees).
  - Gate whose outer branch is "rules-sized if the pod has history, else RL decoded": unseen ≈ 0.465·65.2 + 0.535·16.9
    = **39.4%**, against 42.8% (gate) and 42.7% (rules-sized). Test is essentially unchanged (only 5.3% of test pods
    are routed out).
  - `n_history` is known before the pod starts, so this needs no training.
  - It is a post-hoc construction in the same sense the paper's gate is; see C9 for the selection protocol.
- The trees already have the rule's key quantity, `log_hist_mem_scaled` (features.py:51), yet lose to the rule by 20.7
  points on unseen-with-history. They regress the absolute log2(need) (arms.py:204-206). Splits on unfamiliar code
  tokens then pick leaves whose levels do not track the scaled history, and trees cannot extrapolate.
- The tree hyperparameters (300 rounds, lr 0.06, 31 leaves) are fixed, not tuned (tab:hyper), though l.671 says
  settings are tuned on validation.
- Round 24's "not done" list includes "a gate with rules-sized as its outer member". The estimate above makes it a
  priority.

**Why it matters.** The paper's discussion concludes that no approach is good on both splits and that a sized rule wins
on new code. A zero-training router that a referee can compute from tab:cold beats both, so leaving it out reads as an
oversight.

**Remedy (new baselines, CPU only)**
1. `gate_history`: the outer branch uses `rules-sized` when `n_history > 0`, else RL decoded (or whichever member C5/C9
   validates). Also an in-distribution variant that routes by history inside the inner branch: with history, the best
   val member; cold, the best val member.
   - Score from the existing per-pod requests export (`rt-paper-k2s*-picks` plus `n_history` from rows). No new run is
     needed for seed 1.
2. Residual trees (`gbt-resid`): for rows with history, target log2(need) - log_hist_mem_scaled (memory),
   log2(need_cores) - log2(hist_peak_cores) (CPU), log2(peak_gpu) - log_hist_gpu (GPU). Cold rows keep the absolute
   model. Same 19 quantiles and CDF read-out.
   - Variant with `monotonic_cst=+1` on log input-size features.
   - Tune max_iter {300, 1000}, lr {0.03, 0.06, 0.1}, leaves {15, 31, 63} on val regret.

**Acceptance.** Test and unseen Job regret, task- and family-clustered, paired against the gate and rules-sized, 3 seeds.
For residual trees, unseen-with-history ≤ 16.9% with test-with-history ≤ 12.9%. Pool them with the LMs as now.

**Cost.** 0 GPU-h. One CPU cluster run for the trees (a few CPU-hours on spot); the hybrid is offline.

---

## C7. Unequal training data across approaches (major)

**Evidence**
- The trees fit on all 36,106 training pods (r24 F9 "refit on 36,106 training rows"). The decision model is capped at
  5,000 per corpus x pod type, 27,936 rows (l.746). The cap comes from the trainer's 12 h budget (r22 l.23-24), not
  from validation.
- RL adds ~1,830 rows the SFT model never saw (C1).
- tab:training already shows that seeing more distinct workloads matters: "the model trained on both pod types is
  ahead by 8.4 points ... which may reflect the larger number of distinct workloads it saw".
- The pools combine a model trained on 36k rows with one trained on 28k, and "decision vs trees" (17.9 vs 16.8) is
  within the data gap.

**Remedy (ablation).** `train_all_policy(per_source=0)` (all rows, 1 epoch) with `max_runtime` raised to 16 h, or train
on an L40S. RL from it on the same prompt rule. Seed 1 first.

**Acceptance.** Paired test/unseen Job regret of decision, RL argmax and pool x decision against the capped versions.
If the gains exceed the seed range, report the uncapped models as the headline, or state the cap's cost.

**Cost.** ~10.5 L4-h (SFT) + 3.6 L4-h (RL) per seed; one seed ≈ 14 L4-h, three ≈ 42.

---

## C8. Model scale, architecture and previously stronger arms are missing (major)

**Evidence**
- Only Qwen3-1.7B with LoRA r16 is evaluated. Earlier rounds found the 4B pointer model the best single arm
  (r17: 25.8% vs 33.2% for the 1.7B; r19: best on unseen CPU). The paper has no scale point, so it cannot say whether the
  open problem (unseen families) yields to capacity.
- The stacked arm (the trees' estimate written into the prompt, `STACK_ARMS`, stations.py) and RL from it were the best
  in-distribution approach in round 21 (3.2% test regret against the label vs 6.9% for the pool; r21 table). They were
  dropped from the k8s releases ("no stacked arm", r22 l.392) and are not mentioned in the paper.
- No generative fine-tuned LM is evaluated in this release. The pointer head's justification (one pass, no generation)
  rests on round 17's single-axis results.
- One epoch, no epoch or LoRA-rank sweep, no full fine-tune (r11 found full FT > LoRA on fit).

**Remedy (ablation + restored baseline)**
1. `model_name="Qwen/Qwen3-4B"`, the same recipe (~20 L4-h, or ~8 h on an L40S; raise `max_runtime`) and
   `Qwen/Qwen3-0.6B` (~4 L4-h): a three-point scale curve for decision and RL (+RL ~1.5x and 0.5x of 3.6 h).
2. Re-add `stack-jev-pointer` and its RL and pool to the k8s factory: ~8 + 3.6 L4-h. Report it, including its known
   failure on new families.
3. Optional: generative SFT (`llm_arms.train_sft`) on the same rows, decoded by sampling 8 answers and taking the
   expected-cost cell (round 17's `sft-sampled`): ~8-10 L4-h.

**Acceptance.** A table of test/unseen Job regret by model size, seed 1, with task-clustered CIs. The stacked arm on the
leaderboard. If 4B moves unseen regret by more than the seed range, discuss it.

**Cost.** ≈ 45 L4-h for seed 1 (4B ≈ 25, 0.6B ≈ 6, stacked ≈ 12), plus optional generative SFT ≈ 10.

---

## C9. The gate still has no valid selection protocol, and cheap alternative signals are untested (major; re-raised because the r24 fix was not done)

**Evidence**
- Gate members, signal and q were chosen with the unseen split in view (l.817-821). The threshold sends 5% of
  validation pods by construction (l.815-816).
- The kNN signal on tree features is in effect a family detector (AUROC 0.999; 0.67 without code tokens, tab:gate).
- Round 24 lists leave-family-out validation as not done, so every post-hoc choice remains unvalidated:
  - read-out per model;
  - w and theta;
  - the gate's members and q;
  - the C6 hybrid.
- Signals that come almost free with the existing runs are not tried:
  - disagreement *across the three seeds* of the RL model, an epistemic-uncertainty signal;
  - density of the decision torso's own last-token embedding;
  - conformal novelty scores.

**Remedy (protocol + ablation)**
1. Leave-family-out (LOFO) validation over training families:
   - Group-5-fold by `source:family` on train+val.
   - Trees: refit per fold (CPU).
   - LMs: two folds only (2 x 8 h per seed) to bound the cost.
   - Choose read-outs, theta, w, the gate's members, its signal and q, and the C6 router on LOFO-held-out families.
     Then score unseen once.
2. New signals, offline:
   - `js-seeds`: mean pairwise JS of the three seeds' RL distributions (needs the C4 export);
   - `knn-emb`: kNN on the decision model's last-token hidden state over train vs eval. This needs a GPU inference
     pass: ~2 L4-h per seed over 48k pods. A `logits` variant can return H[last].

**Acceptance.** The gate and hybrid chosen on LOFO, with unseen regret reported once with family-clustered CIs and
compared to rules-sized. AUROC against held-out-family pods for each signal.

**Cost.** Trees LOFO: CPU only. LM LOFO: 2 folds x 8 h ≈ 16 L4-h per seed (seed 1 only ≈ 16). Embedding pass ≈ 2 L4-h.

---

## C10. The zero-shot baseline is under-powered and not like-for-like with rules-sized (major)

**Evidence**
- The prompt (prompting.py:24-38) gives the GPU price ladder. It does not give:
  - the CPU pod price (dominant share of an m6i.xlarge);
  - the retry and lateness penalties;
  - the 1-hour normalisation;
  - the accounting constants that rules-sized is given outright (runtime ~70 MiB, boto3 48 MiB, 5% headroom; l.689-691).
- The model can therefore not reason about the throttle-vs-cost trade-off the cheapest request exploits. Other gaps:
  - one sample at T=0 (l.708-709);
  - no exemplars;
  - no tool to compute a size ratio;
  - scored on 130/150 Job pods only.
- Even so, it is level with the best approaches on unseen (45.8% vs 40.4%/43.5% on its sample, tab:zs). A modestly
  stronger LLM baseline could be the best approach on new code, which is the paper's open problem.
- No frontier model and no retrieval-augmented prompt are evaluated.

**Remedy (new baselines)**
1. `zeroshot-27b-cost`: add the cost model (pricing formula, penalties, accounting constants) to `SYSTEM`.
2. `fewshot-27b-rag`: prepend the k=5 nearest training pods by tree-feature kNN (the gate's own `novelty_knn` space),
   each as inputs + history + its cheapest request.
3. Self-consistency: 5 samples at T=0.7, per-axis median cell.
4. Enlarge the sample to 500 runs per split (stratified as now).
5. If allowed by policy, one frontier API model on the same sample with the same prompt.

**Acceptance.** Paired regret on the shared sample against rules-sized, the gate and the C6 hybrid, task- and
family-clustered.

**Cost.** No training GPU. Shared vLLM 27B service time: at ~1 token/s under load (CLAUDE.md), 8k-token reasoning is
the bottleneck, so prefer the JSON-constrained variant for steps 2-3. Budget a dedicated replica for ~1 day.

---

## C11. Grid edges and untuned knobs (minor)

**Evidence**
- theta = 0.3 is "the grid's smallest" for the trees, the decision model and the pools (tab:hyper;
  GPU_THRESHOLDS arms.py:42). The optimum may lie below it (a needless GPU costs ~10x a missing one).
- The rules' margin and quantile grids are coarse (arms.py:40-41, 133-135). The rules-sized base sits at 512 MiB, "the
  grid's largest base" (tab:hyper), also at an edge.

**Remedy.** Extend theta to {0.01, 0.03, 0.1, 0.2} ∪ the current grid, SIZED_BASE_MIB to {..., 768, 1024}, and
SIZED_K to {..., 16}. Re-tune on val offline (needs the C4 export for theta).

**Acceptance.** Report the new tuned values. No value may sit at a grid edge without saying so.

**Cost.** 0 GPU-h.

---

## C12. Paper-code mismatches and a release default (minor)

**Evidence**
- l.771 says "about half of them unseen by the supervised model". The code gives ~30% (C1 arithmetic,
  stations.py:376-380).
- l.757 says "most likely GPU cell". The code uses the ±20% hit decoder (C4).
- l.760's CPU decoder is an accuracy rule while l.671 says every tuned setting minimises regret.
- The paper does not state that the memory C is in GiB-hours at a fixed 0.5 core (C4).
- The released `RightSizePointer.request` returns the argmax read-out (hub_pointer.py:18-21, 151-155). For the
  supervised decision repo, validation chose decoded (17.9%), against 36.7% for argmax, so the default API gives
  users the read-out the paper rejected for that model.

**Remedy (paper text + release).**
- Correct the four statements.
- Ship the decoder in `rightsize_pointer.py`: C, theta and the read-out choice in `rightsize_config.json`. Make
  `request` follow the validation-chosen read-out per repo.
- Add a test asserting that `request` reproduces the leaderboard row for 6 validation prompts.

**Cost.** None (CPU).

---

## Proposed experiment matrix for the model/RL track

Order is chosen so that cheap offline work can settle or re-scope the GPU work. "vs" names the paired comparison. All
scored on Job (and Flyte) pods, test and unseen, task- and family-clustered.

**Phase 0: offline, CPU only, no retraining (one export run per seed)**

| id | what | vs | settles |
|---|---|---|---|
| E0 | `paper_export` with per-pod `probs`, seeds 1-3 | n/a | unblocks E1-E4 |
| E1 | Joint empirical-cost decoder (C4) for decision, trees, pools, RL | current decoder | C4; how much of C1's gap is the decoder |
| E2 | RL decoded T-sweep and regret-tuned T; two-exponent per-axis pools (C5) | current T=5 / single w | C5; whether the gate's unseen edge survives |
| E3 | `gate_history` router (C6.1) from the existing picks | gate, rules-sized | C6 |
| E4 | theta/rules grid extension (C11); seed-ensemble JS gate signal (C9) | current | C11, part of C9 |

**Phase 1: CPU cluster**

| id | what | vs |
|---|---|---|
| T1 | Residual + monotone + tuned trees (`gbt-resid`), pooled with the existing LMs | gbt-dist, rules-sized |
| T2 | Trees LOFO (5 family folds) to select read-outs, w, gate members, q, router | the selections made with unseen in view |

**Phase 2: GPU, from the existing SFT checkpoint, seed 1 (each ~3.6 L4-h, ~25 L4-h total)**

| id | stage after SFT | vs |
|---|---|---|
| R0 | `reward_tensor` + unit test (CPU) | `scoring.reward` |
| R1 | Cost-sensitive CE to `cheapest_action` | RL argmax |
| R2 | Soft-target CE, tau = 0.1 (tau 0.03/0.3 if R2 is competitive) | RL argmax |
| R3 | Exact expected-cost minimisation (no sampling) | RL argmax |
| R4 | RL, adv_norm=none + per-axis credit | RL argmax |
| R5 | RL, prompts from SFT-seen rows only | RL argmax (data control) |
| R6 | RL, beta 0.01 / 0.2, epochs 3 (only if R4 > RL) | R4 |

Then the two best of R1-R6 at seeds 2 and 3 (~15 L4-h).

**Phase 3: GPU, from scratch, seed 1**

| id | what | cost | vs |
|---|---|---|---|
| S1 | SFT on all 36,106 rows (+RL) | ~14 L4-h | capped SFT/RL (C7) |
| S2 | Qwen3-4B decision (+RL) | ~25 L4-h or ~10 L40S-h | 1.7B (C8) |
| S3 | Qwen3-0.6B decision (+RL) | ~6 L4-h | 1.7B (C8) |
| S4 | stacked decision (+RL, pool) | ~12 L4-h | pool x decision (C8) |
| S5 | LM LOFO, 2 family folds | ~16 L4-h | T2 selections for LM members (C9) |

**Phase 4: hosted 27B (no training GPU)**

| id | what | vs |
|---|---|---|
| Z1 | cost-model system prompt | zero-shot |
| Z2 | kNN-retrieval few-shot, JSON-constrained | rules-sized, gate, gate_history |
| Z3 | Z2 + 5-sample self-consistency, 500 runs per split | the same |

Minimal set if budget is tight: E0-E3 (offline), R1, R3, R4, R5 (≈15 L4-h), and S1 (≈14 L4-h). That is enough to
decide whether the paper's RL section stands, whether its decoders are sound, and whether the gate is the right
headline.
