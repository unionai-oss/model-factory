# Round 26, k8s-3: pre-registration

Written and committed **after the pilot and the generator freeze, before the full measurement**. Nothing below changes
after the full measurement starts; any deviation is logged in the results entry
([2026-12-04-round-26-k8s3.md](2026-12-04-round-26-k8s3.md)) as a deviation, with its reason. The design and its
reviews are in [2026-12-04-round-26-k8s3/design/](2026-12-04-round-26-k8s3/design/) (r4 is the final design).

## Questions

Does adding many new workload families to the training data make trained approaches size **new** families better, and
does the residual on the rule still beat the rule on them?

## Data

- **k8s-3 = the k8s-2 corpus, unchanged, + the k8s-3 addendum.** The addendum is the families registered as active in
  `resource_tuner/bench_k8s3/workloads.py` at the freeze commit (33: 27 CPU-node, 6 single-GPU; listed in the results
  entry), 150 tasks per family, 2 runs per task in disjoint size bands (0.5-0.85x, 1.15-2.0x), generation seed
  `dataset.SEED`. Measured with the k8s-3 harness (process-tree memory label, max of ru_maxrss and the tree's Pss).
- **Folds.** The addendum families are drawn into 3 folds by `dataset.folds()` with `FOLD_SEED = 2612`, stratified by
  category, process tree and token novelty. Each family is held out in exactly one fold.
- **Splits within a family:** 70/10/20 train/val/test by program hash.
- H-2's private families are not in k8s-3.

## Approaches (fixed recipes, no tuning on held-out families)

For each fold k (seed 1), trained on k8s-2 training rows (minus `process_pool`) + the addendum training rows of the
other two folds:
- `static`, `rules`, `rules-sized`;
- `gbt-dist` (tree features v3), read by expected cost (`joint-emp`) and as stored;
- `g9-trees`: the G-9 residual on `rules-sized`, `joint-emp`, q 0.9, kappa 0.3 (frozen; the novelty scale from the
  fold's own validation rows);
- `jev-pointer` (the 1.7B decision model, k8s-2 recipe, LM row budget held at k8s-2's per source x platform, the cpu
  and gpu budgets drawn uniformly over families from k8s-2 + addendum rows), read by expected cost and as stored;
- the RL node, pool and gate, as in the k8s-2 release.

The **k8s-2 comparators**: the stored k8s-2 seed-1 decision model, and `gbt-dist` / `g9-trees` refit on k8s-2's own
rows with tree features v3. All are scored on the addendum rows with the same scorer.

## Metrics

- **Primary metric:** mean per-pod regret against the cheapest request, Job pods, six-attempt scorer, `x2` escalation,
  default `k8s-2` calibration.
- For each new family, its numbers come from the fold that held it out. Per family: the mean of paired per-pod
  differences. Across families: the family-clustered 95% bootstrap interval (10,000 resamples) and the exact
  two-sided sign-flip test.
- **Primary population: the 27 CPU-node new families.** The 6 GPU families are a separate stratum.

## Ordered tests (fixed sequence; a later test is reported as confirmed only if every earlier one is)

1. **Q-A.** `g9-trees` (k8s-3 fold model) - `rules-sized`.
2. **Q-B.** `gbt-dist|joint-emp`, k8s-3 fold model - k8s-2 model (v3 features).
3. **Q-C.** `jev-pointer|joint-emp`, k8s-3 fold model - k8s-2 model.

## Decision rules

1. A test is **confirmed better** if its interval lies entirely below zero **and** the sign-flip p < 0.05.
2. **Level** if the interval includes zero; **worse** if it lies entirely above zero.
3. Q-B or Q-C confirmed means: on new families, training on more families helps that approach at an equal LM row
   budget. If neither is confirmed, the paper says that adding these 33 families did not measurably improve trained
   approaches on new families.
4. Every primary result is reported beside the recalibrated scorer (`rt-k8sval-3`) and the ru_maxrss-only label
   sensitivity; if either flips the sign of the point estimate, the paper says so in the same sentence.
5. No secondary result is promoted to a headline claim.

## Secondary (reported, not decisive)

- The GPU stratum (6 families), same tests.
- Leaderboards on k8s-2 test, k8s-2 unseen (noting overlaps with new training families), new-family test (in
  distribution) and new held-out.
- Trees rows-matched (subsampled to k8s-2's tree training row count).
- The trees' family-count learning curve (random subsets of 0, 6, 12 and 22 addendum training families).
- Dollar regret and first-attempt failure rates.
- **One look at H-2's sealed families** with the k8s-3 fold models (each approach averaged over the three fold models)
  against the k8s-2 models, aggregates only, H-2's scorer and protocol. This is H-2's second look; this document is its
  pre-registration.

## Looks

One look at the primary tests, after every fold and comparator has been scored on every addendum family. Logged with
run URLs and times in the results entry. A second look needs a new pre-registration.

## Freeze (filled at the freeze commit)

- Pilots: rt3-pilot-1 (38 families) and rt3-pilot-2 (15 changed families). `excel_io` failed the spread gate in
  rt3-pilot-2 (1.42x) and is dropped; the first reserve, `lightgbm_train` (passed rt3-pilot-1), is promoted.
- **The 33 active families and their folds (`FOLD_SEED = 2612`):**
  - fold 0: agent_fanout, agent_sandbox, blas_oversub, diffusion_infer*, gnn_sampling*, kmer_count, malloc_arenas,
    partitioned_write, rl_ppo, synth_data_pipeline, xml_parse
  - fold 1: agent_local_infer, agent_memory_store, grpo_lm*, hash_pipeline, lightgbm_train, minhash_dedup,
    montecarlo_risk, perseries_fit, rl_replay_buffer, xgboost_cuda*, xgboost_hist
  - fold 2: agent_context, alloc_fragment*, eval_harness, evolution_strategies, fork_cow, kdtree_pairs,
    league_snapshots*, mcts_selfplay, onehot_expand, record_linkage, seq_align

  (* GPU stratum: 6 families; the other 27 are the primary population.)
- No generator changes after this commit. Gate deviation: `evolution_strategies` keeps its process-tree tag although
  its fork-start workers share pages (tree > ru_maxrss on 2/6 pilot runs); this is the correct measurement, not a
  harness fault.
