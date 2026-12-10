# Research log

Audit trail of resource-tuner experiments: what ran, where it ran, what it
showed, and what changed because of it. One entry file per experiment
round, newest last in the index.

Conventions:
- Every cluster run gets its console URL. Base:
  `https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/<run>`
- Failed runs stay in the log — a failure that changed the code is a
  result. Each failure links the commit that fixed it.
- Metrics come from the eval-report artifacts (also served by the
  [lineage dashboard](https://rt-lineage-resource-tuner-model-factory-development.apps.demo.hosted.unionai.cloud)
  and its `/api/lineage` JSON).
- New entries: copy the structure of an existing entry — context, run
  table, findings, code changes, links. Add the entry here.

## Entries

| date | entry | tl;dr |
|---|---|---|
| 2026-09-02 | [design-and-scaffold](2026-09-02-design-and-scaffold.md) | Research + design phase; project scaffold, sim-first env, PR #6 |
| 2026-09-03 | [round-1-smoke-experiments](2026-09-03-round-1-smoke-experiments.md) | First cluster runs: env works, thinking-budget + batch-divisibility + unschedulable-proposal bugs found and fixed; stage-A saturates |
| 2026-09-03 | [round-2-dark-loop-and-teacher](2026-09-03-round-2-dark-loop-and-teacher.md) | Triggers live (dark runs), synthetic pipeline via qwen38-27b + execution oracle, dev-scale training moves waste 83%→47% |
| 2026-09-03 | [round-3-flyte-2.7-metrics](2026-09-03-round-3-flyte-2.7-metrics.md) | flyte 2.7 + public metrics plugin; teacher auth via LLM_SERVICE_API_KEY; Cloudflare 1010 UA-ban diagnosed; per-task live reports |
| 2026-09-04 | [round-4-archetype-100k](2026-09-04-round-4-archetype-100k.md) | 100k-pipeline corpus via teacher archetypes × oracle-calibrated instantiation; hash-salt reproducibility fix |
| 2026-09-04 | [round-5-last-mile-tune-service](2026-09-04-round-5-last-mile-tune-service.md) | Tune service + @tune.resources; FINAL A/B: OOM 13%→0%, fit 87%→100%, waste 54%→47% vs hard-coded prior; serve-best + batcher-await lessons |
| 2026-09-04 | [round-6-value-ledger](2026-09-04-round-6-value-ledger.md) | Append-only Dir value ledger + rt-tune dashboard (cumulative savings, task registry); 3-workflow × 2-scale demo; TunedTask duck-typing + weakref-prior fixes; uniform-4Gi OOMs embed/large |
| 2026-09-04 | [round-7-reward-shaping](2026-09-04-round-7-reward-shaping.md) | Reward-shape menu + \$ pricing + GPU estimation; all dev-scale arms LOSE money; c-cost least bad; GPU proposals 0% valid |
| 2026-09-05 | [round-8-scale-arms](2026-09-05-round-8-scale-arms.md) | Same arms at 250k/4096-ctx/300-step scale: ALL arms save \$52-55/1k task-hrs (+31%); shapes barely separate; gate still fails on waste/fit |
| 2026-09-04 | [round-9-checkpointing](2026-09-04-round-9-checkpointing.md) | Intra-task + artifact checkpoints + warm start, all proven via chaos runs (2 bugs caught); Qwen3.5 RL unblocked; 500k corpus + ambitious 4B run launched |
| 2026-09-05 | [round-10-ml-baseline](2026-09-05-round-10-ml-baseline.md) | Quantile-GBT baseline: 99% fit vs policy 55%; TIED at ~\$0.22/successful task-hr — the LLM has not yet earned its GPU |
| 2026-09-06 | [round-11-format-capacity-composition](2026-09-06-round-11-format-capacity-composition.md) | Graded JSON reward -> 100% validity on every arm; **FIRST GATE PASS** (Qwen3.5-4B, +\$40.52/1k task-hrs); GBT-hint hits 93% fit but copies the anchor's padding; full FT > LoRA on fit |
| 2026-09-09 | [round-12-14-corpus-at-scale](2026-09-09-round-12-14-corpus-at-scale.md) | Corpus quality gates (2 gate bugs, recovered via `flyte fork`) + stack axis + teacher tiers; **the 1M release shipped 31,704 rows and reported success** — post-mortem: deadline unenforceable inside a wave, retries feeding dead endpoints, 7 pods to reject broken code, ~17 min/pod at 1/10 the available fan-out |
| 2026-09-16 | [round-15-fullft-1day](2026-09-16-round-15-fullft-1day.md) | Artifact cards on every published artifact; **the 1M corpus target is met** (1,016,896 rows); 1-day Qwen3-4B FULL fine-tune launched after 3 dead runs that each fixed something real — `flyte run` re-registers trainer resources, 10⁶ rows can't be read with pandas, preflight was blind to full-FT optimizer state |
| 2026-10-15 | [round-17-rightsize-bench](2026-10-15-round-17-rightsize-bench.md) | **RightSize Bench**: 21,323 runs of real task code measured in pods; rules vs quantile GBT vs zero-shot 27B vs SFT vs Jev-style decision heads, one cost model, 600 live pods. 4B decision model 25.8% memory regret vs GBT 34.0%; GBT x decision pool **20.8% at 1.7% OOM**; decision head beats generation at 1/9-1/17 the latency; unseen families still 79-91% for all |
| 2026-10-02 | [round-16-decision-arm-and-factory](2026-10-02-round-16-decision-arm-and-factory.md) | Third arm: a multi-head **decision model** that picks a grid cell directly, trained with a cost-asymmetry loss; the arm suite is a Union **factory** fanning out over an `under_penalty` partition with the corpus as a `factory.source` (LLM path untouched). The knob is monotone across all 3 arms (fit 54%→71%→89%) but only the paranoid arm beats the rule baseline on fit, and at +5% cost — 3 dead runs first (1M rows OOM the station, `Reporter` API, `baseline_proposal` arity) |
| 2026-10-23 | [round-18-rightsize-cpu-gpu](2026-10-23-round-18-rightsize-cpu-gpu.md) | RightSize Bench renamed **RightSizeMem**; **RightSizeCPU** (peak cores in Union's 15 s monitoring window, cgroup-measured) and **RightSizeGPU** (peak GPU memory -> device on the T4/L4/L40S ladder, mean utilization; NVML at DCGM's 30 s cadence) small releases, one factory materialization each. CPU: zero-shot 27B 79%/93% within ±25%, code-rule 81%/95% (fails the GIL), 1.7B decision head 71%/83% from 116 rows. GPU: no arm above 55% within ±20% at 62 training rows; utilization saturates (88% of runs 90-100%). Factory deploy pins station versions (rsg-small-3 re-ran old code) |
| 2026-10-24 | [round-19-rightsize-cpu-gpu-full](2026-10-23-round-19-rightsize-cpu-gpu-full.md) | Full releases (880 CPU / 640 GPU runs; 3-run shards, `full-*` sizing, 4B decision arm). **CPU ordering flips**: 4B decision head 89.6% / 88.7% within ±25% (test / unseen), trees 89.6% / 76.2%, zero-shot 27B falls to 74.6% / 83.8% and still fails phased code (8%). **GPU memory stays near 50%** (gbt-dist 50.5% test, SFT 37.3% unseen); 26 encoder runs unmeasurable (outputs accumulate on device); utilization still saturated |
| 2026-10-26 | [round-20-rightsize-big-and-combined](2026-10-24-round-20-rightsize-big-and-combined.md) | **big** releases at ~10^4 runs, plus a combined memory+CPU+GPU bench with a GRPO-style RL arm. CPU big-1 (rsc-big-1, 23 h): 1.7B decision head 97.9% within ±25% on test, but unseen families stay at 84-86% (4B 86.1%, 27B zero-shot 83.7%, gbt-dist 68.4%), no better than full-1. Combined shakedown (rsa-full-3): RL head argmax 12.6% test regret vs 23.6% supervised. **Combined big-1 (rsa-big-1)**: with 10,500 supervised runs the decision model reaches 9.7% and RL argmax 8.0% (lead 11 -> 1.7 points); on unseen families RL is worse (37.3% vs 34.1%) and `rules` is best (32.5%). **GPU big-1 (rsg-big-3)**: gbt-dist 71.3% within ±20% on test, 4B decision model 50.5% on unseen (trees 25.7%); accuracy decoding never leaves the T4 (6.4% OOM), argmax reads cost 13-16% |
| 2026-10-28 | [round-21-gpu-big-2-hybrids](2026-10-26-round-21-gpu-big-2-hybrids.md) | **GPU big-2** on the cluster's whole machine ladder (T4 -> 4xL40S; sharded lm_finetune / llm_generate / recsys_train): 74.7% of runs fit a T4 (big-1: 94.8%), but 4xL4 / 4xL40S capacity never came and 1,569 large runs are censored. **Trees x LLM hybrids** (stacked hints, log pools) on CPU, GPU and combined: best in distribution everywhere (CPU 98.5%, GPU 74.8%, combined **3.2% regret** for RL from the stacked model), worst learned arm on unseen families (combined 77-126% vs rl-pointer 35.5%): the trust in the trees is learned where the trees are right. Only the combined pool beats its LLM on both splits |
| 2026-11-08 | [round-22-k8s-twins](2026-11-06-round-22-k8s-twins.md) | **Every run gets a Kubernetes twin**: the same body as `job.py` plus a Job manifest, four stagings (init container / boto3 x disk / tmpfs), labels by exact accounting from the Flyte measurement, checked on 176 measured runs. Combined bench with twins (test n=10,190, unseen n=12,832). Trained on both platforms, K8s regret is within 1-3 points of Flyte, and the decision model moves memory with the one-line tmpfs difference in 77-81% of pairs (rules 43%). A Flyte-only model does not transfer (K8s memory right 30-40%); a staging adapter fixes accuracy but not regret. **A label-free kNN novelty gate** (pooled trees on familiar runs, rl-pointer on novel ones) scores **6.9% test / 36.8% unseen**, the best arm on each split, on two independent trainings. Its detector is perfect here only because unseen families import unseen libraries (numbers-only: AUROC 0.67) |

| 2026-11-09 | [round-23-review-real-pods](2026-11-08-round-23-review-real-pods.md) | **Review, real pods, and the k8s-2 release.** ~480 real pods check the Job labels against per-container cgroups: the Flyte runtime is ~70 MiB, not the unmeasured 180 (2/3 of Flyte labels were a cell high), and k8s-1's 256Mi init containers could not hold tmpfs inputs over ~250 MiB (7% of Job rows); both fixed in k8s-2, trained 3 times. Job pods: pool x decision **6.6%** test; on unseen families RL, the pre-registered gate and a new `rules-sized` baseline tie at **~39%**, and `rules-sized` wins when an OOM costs a resubmission. Models trained on Jobs read the manifest (72-78% right on a disk-to-tmpfs counterfactual; Flyte-only 21%); Flyte rows add nothing on Jobs. Paper rewritten Kubernetes-first, as LaTeX (`paper/`) + HTML |
| 2026-11-10 | [round-24-review-release](2026-11-10-round-24-review-release.md) | **Third review, the cheapest-request oracle, and the Hugging Face release.** Regret is now measured against the cheapest request under the cost model (the label is often a CPU cell too generous; against it, some arms had negative regret), with read-outs chosen on validation and family-clustered intervals on unseen. Job pods: pool x decision **11.7%** test; on held-out families `rules-sized` **42.7%** is as good as anything trained, and none of the leaderboard's trained arms is separable from it by family. 81% of test tasks repeat a training program (decision 14.0% seen vs 34.3% new). "Six of seven held-out families bring a new library" was false (only DuckDB). Paper and report rewritten with new figures; dataset + models staged for huggingface.co/unionai (`hub_release.py`, `docs/huggingface-release.md`) |
| 2026-12-01 | [round-25-methodology-review](2026-12-01-round-25-methodology-review.md) | **Fourth review, methodology only, no runs.** Four referees (data, cost/stats, models/RL, claims), two verifiers who tried to refute them (0 of 56 refuted), and an area chair who found 9 more (oracle history, limit-dependent workloads such as DuckDB, a free x2 escalation that makes cost non-monotone, request = limit, family-unique vocabulary, a reused holdout). Release claim false (repos 401); "reads the manifest" is direction-only (a +1-cell-if-tmpfs rule scores 100%); "Flyte data does not help" reverses on unseen and its "drawn independently" explanation is false in code; RL not separated from cost-sensitive SFT or the decoders. Output: a work plan in packages P0 (text), F (fixes), O (offline, from stored probs), C (one sim-to-real probe), G (GPU), H (data v3, private holdout, escalation, deployment sim), and D: **RightSize-Train**, a training dataset of at least 300k measured runs and 50k distinct programs (composed, LLM-written and mined real code; real-data inputs; response curves; provenance tiers) on a measurement service built to beat the pod start-up bottleneck |
| 2026-12-02 | [round-25-o0-o17](2026-12-02-round-25-o0-o17.md) | **O-0 and O-17, offline.** Every decoded variant's per-pod `probs`, request and cost for the three k8s-2 seeds (17 variants x 28,058 val/test/unseen pods per seed, matching tab:splits; 15/15 spot re-decodes reproduce) published as artifacts `rt-paper-probs-k2s{1,2,3}`. O-17: `balanced(train, 5000)` draws **the same workloads** for Flyte and Job rows (100% of task and run ids shared, 0% more distinct workloads), so D5 holds and P0.5 applies. `artifacts.new` without `produces_artifacts=True` publishes nothing and still succeeds |
| 2026-12-02 | [round-25-fixes-and-text](2026-12-02-round-25-fixes-and-text.md) | **F-1 to F-10 and the no-data P0 paper corrections, no runs.** Probe label helpers on the 70 MiB runtime, no below-pod at the bottom cell, GPU ladder reachable (`MAX_ATTEMPTS=6`), cheapest-request ties to the smaller request, hashed Job URIs, `torch_max_allocated_mib` kept, and new `scoring.reward_tensor`, `observe` and an `escalation` switch (default byte-identical on 763k pairs); the pointer ships its validation-chosen read-out. Paper: release in the future tense, metric named, zero-shot on its own sample, familiar split renamed, history/accounting/request=limit/reused-holdout disclosures, vocabulary appendix; P0.5 applied after O-17 |
| 2026-12-02 | [round-25-o-sim](2026-12-02-round-25-o-sim.md) | **O-1, O-2, O-3, O-8, O-9, offline.** Without bottom-cell runs (V-1), real-pod one-below survival is 67.5% (52/77); the container's anon+shmem peak explains most of it, and the label sits one cell above that peak for 39% of non-bottom runs. A failure line at need/1.05 flips the test top-1 on 2 seeds; throttle x1.25 flips the unseen rules-sized-vs-gate contrast on every seed, and so do delay 0.3 and 3. Exclusions and pricing do not. Memory noise floor about 1 point. Decision rules 2 and 3 fire: C-1a, C-1b, C-1c and the CPU part of C-1g are mandatory |
| 2026-12-02 | [round-25-o-metrics](2026-12-02-round-25-o-metrics.md) | **O-4 to O-7, O-21, O-22, offline, 3 seeds.** Reproduces the paper's seed-1 numbers exactly. Dollar regret reorders both splits on every seed; no approach passes P(top-1) >= 0.8 and by-family on either split; the gate's unseen rank interval is 1-4. A code-lookup baseline does not match the trained models on familiar code overall (rule 6 not triggered), but ties the leaders on RightSizeCPU. Held-out 80% memory intervals cover 45-56%. Static exhausts 0.56% ("<0.4%" wrong) |
| 2026-12-02 | [round-25-o-lofo](2026-12-02-round-25-o-lofo.md) | **O-11, O-10, O-20, offline.** Nested LOFO-33: rules-sized 48.6% vs trees 83.6% (paired -35.0 [-64.0, -5.9], better on 20 of 33, p = 0.004), so the 7-family result holds and becomes significant (rule 5 does not fire). The kNN gate sends every pod to the fallback in 27 of 33 held-out families; chosen leave-family-out, the gate and router collapse to rules-sized. Compressibility does not flip the order. Conformal OOM control calibrated on validation fails on unseen (trees 22% at epsilon 2-5%); calibrated out-of-family it holds |
| 2026-12-02 | [round-25-o12-o18](2026-12-02-round-25-o12-o18.md) | **O-12 and O-18, offline, 3 seeds.** **Decision rule 1 fires:** the supervised model decoded by a joint empirical cost decoder scores 9.0-10.1% on test against RL argmax 13.1-13.6% (paired -3.1 to -4.6, every CI excludes 0), so the RL gain is a decoder artifact; G-3/G-4/G-5 are dropped. The same decoder puts the supervised model 11-15 points below rules-sized on unseen, but it was designed with unseen in view (needs H-2). The plan's literal per-axis decoder does not reach RL. Validation picks RL temperature 1, not the bound 5, and the gate's unseen number worsens to 40-48. C3 closed (GPU mass on CPU pods <= 9e-5). Manifest: 40-64% move exactly on test; models change the request on 43-81% of unseen unmoved pairs. Adapter gap only half memory |
| 2026-12-02 | [round-25-o-cost](2026-12-02-round-25-o-cost.md) | **O-13 to O-16, O-19, offline.** Tuning on the cheapest oracle picks the same knobs (V1 moot); the rules-sized cold base and RL temperature sit at grid edges again. Over 256 Latin-hypercube cost settings x 3 seeds, rules-sized is top-1 on unseen in 82% of the space (delay, OOM penalty and escalation dominate); **rule 3 fires** (flips in 18%). Self-generated history: rules-sized 16.9 -> 17.8, trees 37.6 -> 45.1, still ahead (**rule 4 does not fire**); a CPU ratchet in 23-39% of tasks. Under `human` escalation rules-sized leads unseen; one request per task removes the history advantage; no-CPU-limit needs a contention model. Run-index side channel 1.9% |
| 2026-12-02 | [round-25-c1-probe](2026-12-02-round-25-c1-probe.md) | **C-1 real-pod probe rt-k8sval-3, about 40 node-h.** Sim-to-real replay of 298 rows at five approaches' requests under a real x2 controller: per-pod Spearman 0.49, ranking tau -0.33 test / 0.47 unseen; on unseen the trained approaches' realized regret is far above simulated (gate 41.8 -> 89.3, trees 77.7 -> 128.3) because real CPU slowdown exceeds the model, and rules-sized becomes best or tied. OOM rates match. At-label success 93.8% (fails the 98% bar; 97.7% without process pools). One-below survival 42.7%, explained by the cgroup peak. Throttle stretch median 1.10, 1.14 below the busiest window. Noise floor 3.1 (mem) / 0.8 (CPU) points. DuckDB sets memory_limit to 80% of the container limit. **Rules 2 and 3 fire; recalibrate scoring (failure line at cgroup peak x 1.05; throttle excess 1.38) before any new labels.** GPU, C-1e and C-1f not run |
| 2026-12-02 | [round-25-recal](2026-12-02-round-25-recal.md) | **Simulator recalibrated on rt-k8sval-3, re-scored offline.** `scoring.calibration="rt-k8sval-3"` (default `k8s-2` byte-identical): failure at need/1.06 (the corpora have no cgroup peak) and throttle k = 1.56 / 1.10. tau vs k8s-2 0.94 test / 1.00 unseen. On familiar code RL argmax and pool x decision are level (12.4 / 12.6); on unseen the gate and rules-sized are level (42.6 / 42.7; rules-sized P(top-1) 0.55). Expected-cost read-outs lead both splits. Sim-to-real Spearman only 0.49 -> 0.51; trained approaches' gap 2-5 points, rules-sized still about 10 points overpriced (undiagnosed) |
| 2026-12-02 | [round-25-g1-g2-g12](2026-12-02-round-25-g1-g2-g12.md) | **G-1, G-2, G-12, about 23 L4-h + 59 T4-h.** From the seed-1 SFT checkpoint on RL's prompts: CE to the cheapest request is worse at every read-out (27.3 argmax, 16.8 expected-cost on test); exact expected-cost minimization (no sampling; capped, uncapped, dollar-weighted; 3 seeds) reproduces RL by argmax and beats it by expected cost, but every post-SFT fine-tune is worse than SFT itself once read by expected cost (SFT 9.0-10.1 < exact 10.2-12.2 < RL 12.3-13.8 on test; level on unseen). **RL is not a lever; sampled RL dropped from the method.** G-12: a row-matched Job-only model is level with the both-pod-types model on Jobs; the twin helps Flyte pods only; D5's unseen gap vanishes under the expected-cost read-out |
| 2026-12-03 | [round-25-g8-g9](2026-12-03-round-25-g8-g9.md) | **G-8, G-9, seed 1, about 8 L4-h.** Mixture-density head with exact expected-cost decoding: best calibrated on unseen (cov80 0.51-0.77) but 34.2% test / 70.7% unseen, a negative result. Residual on the rule (trees, shrunk by kNN novelty, kappa chosen leave-family-out): 6.9% test (best of any approach), 32.2% unseen, level with SFT expected-cost and -11.4 vs rules-sized (family CI -24.0 to +2.9). Pointer residual: -8.8 [-17.4, -0.1] vs rules-sized on unseen, 15.6% test. T4 tasks must not be interruptible (no spot T4 pool) |
| 2026-12-03 | [round-25-g15](2026-12-03-round-25-g15.md) | **G-15, LM leave-family-out, 54 T4-h.** Five decision models retrained without a fifth of the 26 training families each (k8s-2 recipe, no RL); with the k8s-2 model every one of the 33 families is held out once and all selection is inner LOFO. Expected-cost decision 39.4% vs rules-sized 48.8% over 33 families (-9.4 [-21.9, +3.1], p = 0.14); **on the 26 newly held-out families -9.5 (p = 0.25), -0.5 recalibrated: the O-12 held-out lead is not confirmed.** Lead is all memory families; loses median CPU family, wins no GPU family. The paper's read-out is 20.4 worse than rules-sized (p = 0.017). Pool, gate and router with LM members 40.8-41.7; none survives recalibration. kNN gate AUROC > 0.99 on held-out families |
| 2026-12-04 | [round-25-h2-private-holdout](2026-12-03-round-25-h2-private-holdout.md) | **H-2, the pre-registered private holdout, one look.** Seven new CPU families (arrow_scan, polars_join, sqlite_query, sparse_cooccur, shm_reduce, stream_compress, fft_filter), generators committed before measuring; 3,462/3,500 runs measured (big-1 pairs), 6,924 pods. **g9-trees − rules-sized on Job pods: −11.9 [−15.6, −8.1], p = 0.016, 7/7 families: decision rule 1, the residual beats the rule on new code**; rt-k8sval-3 −6.6 [−11.1, −1.6], p = 0.047 (same sign, half the size). Secondary: gbt-dist\|joint-emp is level with g9-trees (+0.2); SFT expected-cost level with rules-sized; stored RL/gate/gbt-dist read-outs fail 22-27% of first attempts. Measurement pods need a sized /dev/shm |
| 2026-12-06 | [round-26-k8s3](2026-12-04-round-26-k8s3.md) | **k8s-3: 33 new families (agentic, RL, data/systems; 27 CPU + 6 GPU), 9,795/9,900 runs with a process-tree memory label; pre-registered ([prereg](2026-12-05-round-26-k8s3-preregistration.md)) 3-fold test, one look.** On the 27 CPU new families all three ordered tests confirmed: residual trees - rules-sized -61.1 [-83.8, -39.6]; training on the new families lowers trees read by expected cost -27.9 [-41.4, -16.1] and the decision model -10.6 [-19.6, -4.0] (p = 0.001) vs k8s-2, at equal LM rows; same sign under rt-k8sval-3 and ru_maxrss. The residual trees do not improve (+0.8); gains come from families not rows (learning curve still falling at 22); k8s-3 trees double their regret on k8s-2 unseen (60 -> 122). GPU stratum level. H-2 second look not run |
| 2026-12-08 | [hub-release-k8s-2](2026-12-08-hub-release-k8s-2.md) | **Hugging Face release, k8s-2: public.** Staged by rt-hub-k8s-2-stage-6 after fixing CI auth (`init_from_api_key`), a now-required queue, and spot reclaims of the trees refit (on demand now). Pushed by rt-hub-k8s-2-push-3 once a dead `DEMO_HOSTED_FLYTE_API_KEY` was replaced; the collection step needed `collection.write` on the token's *org* scope. Dataset + 5 model repos public 2026-12-09 |
| 2026-12-09 | [hub-release-k8s-3](2026-12-09-hub-release-k8s-3.md) | **Hugging Face release, k8s-3: public.** round 25 additions (joint-emp decode, both calibrations, probs, sim2real, residual-trees repo), k8s-3 addendum (configs + fold models as `k8s3-fold-<k>` branches), H-2 holdout as a forced-private repo kept out of the collection. Pushed by rt-hub-k8s-3-push-1/-2. Joint-emp verify disagreements are equal-cost ties. The fold trees and G-9 models were refit, checked exactly against rt3-train-2 and published as artifacts `rt3-trees-fold<k>` / `rt3-g9-fold<k>` (rt3-foldfit-2), after a float32 memory-order fix to the shipped kNN |

## Standing results — round 24: k8s-2 against the cheapest request (as of 2026-11-10)

The same k8s-2 trainings as round 23, re-analysed. Regret is the mean cost ratio to the
**cheapest request under the cost model** minus 1, on **Job pods**, seed 1, each trained
model with the read-out validation chose; 95% intervals by task (unseen also by family).
Paper: [`paper/`](../paper/), pages: [`benchmarks/rightsize-bench-k8s.html`](../benchmarks/rightsize-bench-k8s.html),
round: [round 24](2026-11-10-round-24-review-release.md).

| approach | Job test | Job unseen (by family) | 3 seeds, test / unseen | $ per 1k Job runs, test / unseen (cheapest $276 / $513) |
|---|---|---|---|---|
| static | 97.8% | 120.7% [76.2, 167.6] | fixed | $797 / $1,850 |
| rules | 49.2% | 53.3% [27.8, 84.0] | fixed | $442 / $1,138 |
| rules-sized | 44.5% | **42.7%** [27.8, 60.4] | fixed | $439 / $1,126 |
| gbt-dist | 16.8% | 73.8% [30.4, 132.5] | fixed | $368 / **$959** |
| jev-pointer (decoded) | 17.9% | 51.9% [24.7, 85.3] | 18.9 / 53.6 | $393 / $1,131 |
| rl-pointer (argmax) | 13.5% | 50.6% [22.0, 83.5] | 13.4 / 49.0 | $381 / $1,067 |
| pool x jev-pointer (decoded) | **11.7%** [10.8, 12.7] | 61.0% [26.5, 106.6] | 11.9 / 59.9 | $359 / $1,007 |
| pool x rl-pointer (argmax) | 12.5% | 84.1% [31.3, 150.4] | 14.0 / 94.6 | **$326** / $1,093 |
| gate (kNN q0.95, fixed before k8s-2) | 13.4% | 42.8% [24.2, 65.1] | 15.0 / 41.1 | $337 / $1,177 |

## Standing results — round 23: Kubernetes Jobs and Flyte tasks, k8s-2 (as of 2026-11-09)

From [rsk-k8s-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsk-k8s-2) (seed 1), with
[rsk-k8s-2-s2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsk-k8s-2-s2) and [rsk-k8s-2-s3](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsk-k8s-2-s3)
for the range across trainings. The combined bench (v2 + CPU big-1 + GPU big-2),
each run as a raw Job and as a Flyte task: 5,095 test and 6,416 unseen pods of each kind.
Regret is the mean cost ratio to the oracle minus 1, on **Job pods**, with 95%
task-clustered intervals. Paper: [`paper/`](../paper/), pages: [`benchmarks/rightsize-bench-k8s.html`](../benchmarks/rightsize-bench-k8s.html).

| arm | Job test | Job unseen | 3 seeds, test / unseen | $ per 1k Job runs, test / unseen (oracle $282 / $517) |
|---|---|---|---|---|
| static | 89.3% | 115.1% | fixed | $797 / $1,850 |
| rules | 42.4% | 49.8% | fixed | $442 / $1,138 |
| rules-sized | 37.7% | **39.2%** [37.3, 41.2] | fixed | $439 / $1,126 |
| gbt-dist | 11.5% | 69.1% | fixed | $368 / **$959** |
| jev-pointer (1.7B, both pod types) | 12.6% | 47.8% | 12.6-15.0 / 44.2-56.6 | $393 / $1,131 |
| rl-pointer | 14.6% | 39.3% | 14.6-17.4 / 35.5-39.3 | $424 / $1,177 |
| pool x jev-pointer | **6.6%** [5.6, 7.6] | 56.8% | 6.6-6.9 / 52.1-58.3 | $359 / $1,007 |
| pool x rl-pointer, argmax | 7.2% | 79.4% | 6.8-11.8 / 78.6-110.9 | **$326** / $1,093 |
| gate (kNN q0.95, pre-registered) | 8.1% | 39.3% | 8.1-12.7 / 35.5-39.3 | $337 / $1,177 |

## Standing results — round 21: big releases with trees x LLM hybrids (as of 2026-10-28)

From [rsc-big-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsc-big-2)
(CPU big-1, test n=1,634 / unseen n=1,800),
[rsg-big2-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsg-big2-1)
(GPU big-2, new workloads over the whole machine ladder, n=1,202 / 2,390)
and [rsa-big-2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsa-big-2)
(combined: v2 + CPU big-1 + GPU big-2, n=5,095 / 6,416). The GPU big-2
numbers are not comparable with GPU big-1 below.

| arm | CPU: within ±25% (test / unseen) | GPU big-2: within ±20% (test / unseen) | combined: regret (test / unseen) |
|---|---|---|---|
| rules (code-rule / size-rule) | 73.6% / 79.4% | 37.1% / 31.6% | 39.4% / 48.0% |
| gbt-dist | 94.6% / 68.4% | 71.9% / 9.8% | 15.4% / 90.8% |
| jev-pointer (1.7B) | 97.7% / 85.6% | 58.2% / 33.6% | 14.0% / 58.8% |
| jev-pointer-4b | 97.9% / **86.3%** | 55.5% / **42.1%** | -- |
| rl-pointer / -argmax | -- | -- | 20.3% / **35.5%** ; 9.8% / 47.8% |
| stack-jev-pointer | **98.5%** / 71.7% | 73.4% / 20.5% | 10.1% / 94.6% |
| stack-rl-pointer-argmax | -- | -- | **3.2%** / 102.0% |
| pool-jev-pointer | 97.6% / 73.1% | 73.7% / 27.7% | 6.9% / 52.2% |
| best pool | pool-jev-pointer-4b 98.3% / 82.2% | pool-stack-jev-pointer **74.8%** / 16.2% | pool-jev-pointer 6.9% / 52.2% |

Details: [round-21](2026-10-26-round-21-gpu-big-2-hybrids.md).

## Standing results — RightSizeCPU / RightSizeGPU big-1 (as of 2026-10-26)

Test n=1,634 / 1,413, unseen n=1,800 / 2,411 (zeroshot-27b: ~300 per
split). From
[rsc-big-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsc-big-1)
and [rsg-big-3](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsg-big-3).

| arm | CPU: peak within ±25% (test / unseen) | GPU: peak memory within ±20% (test / unseen) |
|---|---|---|
| static | 31.0% / 26.7% | 8.7% / 10.3% |
| vpa | 64.6% / 60.6% | 35.3% / 33.1% |
| code-rule (CPU) / size-rule (GPU) | 73.6% / 79.4% | 37.1% / 34.8% |
| gbt-dist | 94.6% / 68.4% | **71.3%** / 25.7% |
| zeroshot-27b | 68.4% / 83.7% | 37.5% / 37.3% |
| sft-greedy (1.7B) | 94.9% / 75.2% | 58.5% / 44.5% |
| jev-pointer (1.7B) | **97.9%** / 83.9% | 63.3% / 45.0% |
| jev-pointer-4b | 97.6% / **86.1%** | 64.9% / **50.5%** |

Combined bench (memory + CPU + GPU, mean regret vs the oracle, test /
unseen, [rsa-big-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsa-big-1)):
rules 34.0% / **32.5%**, gbt-dist 14.1% / 33.2%, jev-pointer 9.7% / 34.1%,
**rl-pointer-argmax 8.0%** / 37.3%.

Details and caveats: [round-20](2026-10-24-round-20-rightsize-big-and-combined.md);
full releases in [round-19](2026-10-23-round-19-rightsize-cpu-gpu-full.md),
small in [round-18](2026-10-23-round-18-rightsize-cpu-gpu.md).

## Standing results — RightSizeMem Bench (as of 2026-10-17; called RightSize Bench then)

Measured labels (`ru_maxrss` in pods), scheduler-visible inputs only, memory
regret vs oracle (lower is better), v2 corpus (14,234 runs), from
[rsb-v2-board-1](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rsb-v2-board-1).

| arm | test | OOM | unseen families | per decision |
|---|---|---|---|---|
| static | 255.6% | 8.9% | 231.8% | -- |
| size-rule | 118.7% | 23.0% | 81.3% | -- |
| gbt-dist | 34.0% | 2.5% | 84.9% | ~1 ms |
| zeroshot-27b | 154.5% | 9.7% | 192.6% | ~630 tokens, ~93 s |
| sft-sampled (1.7B) | 39.1% | 2.2% | 91.5% | 2,087 ms (T4) |
| jev-pointer (1.7B) | 33.2% | 3.2% | 90.8% | 126 ms, 0 tokens |
| jev-pointer-4b | 25.8% | 3.0% | 86.6% | 256 ms, 0 tokens |
| **gbt-dist x jev-pointer, pooled** | **20.8%** | **1.7%** | **79.0%** | both |

Full tables, live validation and caveats: [round-17](2026-10-15-round-17-rightsize-bench.md).
Results page: `model-factory-resource-tuner/benchmarks/rightsize-mem-bench.html`;
every bench's pages are indexed in [`benchmarks/README.md`](../benchmarks/README.md).

The rounds 1-16 tables below were scored against analytic footprints, not
measurements, and are superseded by the bench.

## Standing results — LLM arm (as of 2026-09-03)

Eval reports across checkpoints (policy vs rule-based baseline, held-out split):

| producing run | profile/steps | validity | fit vs baseline | median waste vs baseline | gate |
|---|---|---|---|---|---|
| [utxxsdc7529ngc855rxg](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/utxxsdc7529ngc855rxg) | smoke/10 (pre-no_think) | 0% | 0% vs 69% | – vs 27% | fail |
| [udc23ee7b0f53c7d2](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/udc23ee7b0f53c7d2) | dark eval | 100% | 88% vs 75% | 84% vs 28% | fail |
| [us4xhjj2z48kshwkkdpd](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/us4xhjj2z48kshwkkdpd) | smoke-composite/30 | 100% | 91% vs 75% | 83% vs 28% | fail |
| [uafafffa71dc77534](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/uafafffa71dc77534) | dark eval | 100% | 91% vs 75% | 83% vs 28% | fail |
| [u5f66af9fdeb76356](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/u5f66af9fdeb76356) | dark eval | 100% | 81% vs 84% | 83% vs 22% | fail |
| [u76392a10c7169269](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/u76392a10c7169269) | dark eval | 100% | 75% vs 84% | 83% vs 22% | fail |
| [u5e6d929fd544e39f](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/u5e6d929fd544e39f) | dark eval | 100% | 94% vs 84% | **46% vs 22%** | fail |
| [u859bl7b9xp7xsnl899v](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/u859bl7b9xp7xsnl899v) | **dev/150** | 100% | **98% vs 64%** | **47% vs 25%** | fail |

Reading: the reward curriculum moved each metric in order — validity
0→100%, fit 0→98%, waste 83→47%. The gate still fails on waste vs the
baseline (47% vs 25%); closing that gap is a training-scale problem
(next: longer runs / larger corpus / stage-B weight tuning), not a
machinery problem.

## Standing results — decision arm (as of 2026-10-02)

Heldout split, 512 workloads, corpus `uhrmbq9th9pw` (1,016,896 rows; 60,000
sampled for training). Rule baseline = per-family median, fitted on the same
train rows. From [rt-decision-r4](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/rt-decision-r4).

| arm | `under_penalty` | fit | OOM | median waste | grid floor | $/task-hr | $ saved / 1k task-hr |
|---|---|---|---|---|---|---|---|
| **oom-paranoid** (champion) | 40 | **89.1%** | 10.9% | 69.1% | 36.1% | 0.1558 | **-7.68** |
| oom-averse | 12 | 70.9% | 29.1% | 61.8% | 36.1% | 0.1495 | -1.34 |
| balanced | 2 | 54.3% | 45.7% | 38.4% | 36.1% | 0.1418 | +6.34 |
| *rule baseline* | - | *76.0%* | *24.0%* | *54.1%* | - | *0.1481* | - |

Reading: the `under_penalty` knob is **monotone on every metric** across all
three arms, which is what the arm was built to demonstrate. But only the
paranoid arm beats the rule baseline on fit rate, and it costs ~5% more per
task-hour — so like the LLM arm in round 10, the decision arm has not yet
earned its place on cost. The grid itself forces 36.1% median
over-provisioning, so roughly half the champion's waste is the action space
rather than the model; the unrun `fine` action space is the next experiment
and is one extra partition value.

## Key links

- Product context: [AI Resource Tuning PRD](https://app.notion.com/p/AI-Resource-Tuning-3cb8cc06513d81f4b381c8294419a920)
  ([markdown source](https://github.com/unionai/prds/blob/main/product_prds/ai_resource_tuning/prd.md))
- Design doc: [../docs/DESIGN.md](../docs/DESIGN.md)
- Dashboard (lineage graph + eval charts):
  <https://rt-lineage-resource-tuner-model-factory-development.apps.demo.hosted.unionai.cloud>
- Cluster project: [resource-tuner-model-factory / development](https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs)
- Metrics plugin: [flyteplugins-union @ niels/get-metrics](https://github.com/unionai/flyteplugins-union/tree/niels/get-metrics)
- Teacher LLMs: [qwen38-27b](https://demo.hosted.unionai.cloud/v2/domain/development/project/llm-service/apps/qwen38-27b) ·
  [minimax-m3](https://demo.hosted.unionai.cloud/v2/domain/development/project/llm-service/apps/minimax-m3) ·
  [qwen35-397b](https://demo.hosted.unionai.cloud/v2/domain/development/project/llm-service/apps/qwen35-397b) ·
  [llm-service source](https://github.com/unionai/internal-union-apps/tree/main/llm-service)
  (`glm-5-2` retired from the roster 2026-09-15; rounds 12-14 corpora were
  generated with it in the pool)
- PRs: [#6 project + reorg](https://github.com/unionai-oss/model-factory/pull/6) ·
  [#7 experiments + dark loop + dashboard](https://github.com/unionai-oss/model-factory/pull/7)
- Upstream blockers for Qwen3.5 RL: [trl#5269](https://github.com/huggingface/trl/issues/5269) ·
  [vllm#39993](https://github.com/vllm-project/vllm/issues/39993)
