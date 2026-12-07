# Fidelity and actionability check: round-25 methodology review

Report under test: `research_log/2026-12-01-round-25-methodology-review.md` (called "the report" below).
Sources: `research_log/2026-12-01-round-25-review/referees/{review-A..E, verify-AB, verify-CD}.md`. Where a verifier
corrected a referee, the verifier wins.

What I checked:
- I compared every row in §1 against its referee and verifier entries.
- I checked every number in the Summary and in "Verification outcome" against the source files.
- I spot-checked 31 file:line references against the code. 26 are exact or within a line or two. The 5 that are wrong
  are items 4–6 below.
- I checked every WP id in §1 against §2, and the order in §3.

Line numbers for the report ("R l.N") refer to the file as it is now.

Spot-check results:
- **Correct (26):**
  - `hub.py:383`, `hub.py:424-425`, `hub.py:115`;
  - `k8s.py:269-276`, `k8s.py:322-342`, `k8s.py:265-266,294,306` (`backoffLimit: 0` at :289);
  - `stations.py:599`, `:128-132`, `:199-205`, `:227`, `:447`, `:396-402` (curve at 398-400), `:376-380`;
  - `prompting.py:26-39`;
  - `scoring.py:86-96`, `:90`, `:151`, `:198-201`;
  - `k8s_probe.py:576`;
  - `bench_all/dataset.py:71`, `:72`, `:73`;
  - `bench_gpu/measure.py:54,206`, `bench_gpu/dataset.py:75`;
  - `bench/measure.py:276`, `bench/dataset.py:112`;
  - `analyze.py:34`, `analyze.py:80-81`, `tables.py:101-112`;
  - `policy.py:126-128`, `:165-168`, `:200-263` (`adv` at :237);
  - `bench_gpu/scoring.py:41,49-56`, `bench/scoring.py:95-123`;
  - `dataset.balanced` (`dataset.py:125-138`, which does call `Random(seed)` per group).
- **Wrong (5):** `factory.py:161`, `factory.py:136-139`, `arms.py:121`, `k8s_probe.py:314-328`, and the D7 row's WP
  (see below).

Every Summary number matches its source except those in items 1–3.

---

## A. Fidelity: misstatements, wrong numbers, wrong file:line references

1. **Summary, first paragraph (R l.35-36).**
   - **Problem.** "Every number quoted in the text matches its table" overstates the sources.
   - **Evidence.**
     - D says "Every macro I checked matches its table". B spot-checked about 25 paired-difference macros.
     - B-13 and D15 then list text numbers that do *not* match the tables. Examples: "13–35%" against tab_code's 44.4
       for rules-sized; "81% of test tasks" against a macro that counts pods; "under two points … every language
       model" against zero-shot's +15.3 and +30.3.
   - **Replacement.** "The macros the referees spot-checked (about 25) match their tables, apart from the wording errors
     collected in P0.11."

2. **Summary item 1 (R l.38).**
   - **Problem.** "All six Hugging Face repositories return 401" says more than was checked.
   - **Evidence.**
     - D1 and verify-CD checked four repos: `datasets/unionai/rightsize-bench`, `models/unionai/rightsize-trees`,
       `-decision-qwen3-1.7b` and `-rl-qwen3-1.7b`.
     - verify-CD also notes that HF returns 401 for both private and missing repos. That nothing was pushed comes from
       round 24, Finding 9.
   - **Replacement.** "The dataset repository and the three model repositories checked return 401 to an
     unauthenticated request, round 24 pushed nothing, and `hub.push` defaults to private."

3. **Summary item 3, third bullet (R l.54-55), and the D5 row (R l.122).**
   - **Problem.** The explanation is stated as "false in code" outright. The verifier rated D5 PARTLY: the explanation
     "looks false in code" and "One part needs a cluster read". It holds only if the usable train counts are equal for
     each (source, platform).
   - **Evidence.**
     - verify-CD §D5: "The paper's 'more distinct workloads' explanation is probably wrong."
     - The code check (`dataset.py:134-135`) confirms the mechanism, not the equal group sizes. P0.5 is itself gated
       on O-17.
   - **Replacement for Summary item 3.** "… The paper's explanation, that the two pod types were 'drawn independently,
     40% more workloads', is very probably false in code: `dataset.balanced` draws the same workloads for both pod
     types whenever their usable counts match, and O-17 confirms this in minutes."
   - **Replacement for the D5 row.** Change "(re-checked by hand for this round)" to "(re-checked by hand in the code
     for this round; that the per-(source, platform) train counts are exactly equal still needs O-17's in-cluster
     read)".

4. **§1.1 C8 row (R l.131) and §1.5 C7 row (R l.188): wrong `factory.py` lines.**
   - **Evidence.** `grep -n` on `resource_tuner/bench_all/factory.py` gives:
     - `stack=False` at **:158**;
     - `K8S_ARM_KNOBS = {"per_source": 5000, …}` at **:153**;
     - the "12 h allows … 5,000 rows per source and platform" comment at **:144-147**.
     - Lines 136-139 hold the leaderboard build, and line 161 is blank or `__main__`.
     - Both errors come from verify-CD, which the report copied.
   - **Replacement for C8.** "dropped (`bench_all/factory.py:158`, `stack=False`)".
   - **Replacement for C7.** "(`per_source=5000`, `bench_all/factory.py:153`; the cap comes from the 12 h trainer budget,
     `:144-147`)".

5. **§1.2 E1 row (R l.140).**
   - **Problem.** `arms.py:121` is off by one.
   - **Evidence.** The CPU margin grid `(1.0, 1.25)` is at `bench_all/arms.py:122`, in
     `_tune(list(itertools.product(MARGINS, (1.0, 1.25), MARGINS)), …)`.
   - **Replacement.** "The validation-chosen CPU margin is 1.0 (`arms.py:122`, grid (1.0, 1.25); tab:hyper)".

6. **§1.2 A-M1 row (R l.145) and the F-1 "where" column (R l.248).**
   - **Problem.** `k8s_probe.py:314-328` is too wide, and :314-318 hold unrelated dict keys.
   - **Evidence.** `cell_corpus` is at :319-320, `_flyte_need` at :326-328, and `_twin_label_mib` at :514-515.
   - **Replacement.** "`k8s_probe.py:319-320,326-328,514-515`" in both places.

7. **P0.11 (R l.234).**
   - **Problem.** "Regenerate `generated/fig_leaderboard.dat`" contradicts the source.
   - **Evidence.** D15: `fig_leaderboard.dat` and `fig_leaderboard_ticks.tex` hold stale round-23 numbers, are
     "referenced by nothing in the paper", and the fix is "delete them".
   - **Replacement.** "Delete the stale `generated/fig_leaderboard.dat` and `generated/fig_leaderboard_ticks.tex`
     (round-23 label-oracle numbers; nothing references them), and check that `make sync` does not recreate them."

8. **§1.1 D8 row (R l.125) and P0.8 (R l.231).**
   - **Problem.** "81% of test *pods* (mem 90%, CPU 97%, GPU 39%)" mixes two populations.
   - **Evidence.** The 90/97/39% figures come from A's `progs.py` on the *regenerated* corpus, before the usability
     filter, and are counted over test tasks. 81% is the paper's macro over usable Job pods.
   - **Replacement for D8.** "Familiar test is mostly seen code: 81% of test Job pods (tab_code); per corpus, 90% (mem),
     97% (CPU) and 39% (GPU) of regenerated test tasks, before the usability filter."
   - **Replacement for P0.8.** "State the per-corpus seen-code shares (90 / 97 / 39% of test tasks, from regeneration;
     recompute them on usable pods from the audit export before quoting)."

9. **§1.1 D2 row, P0.2 and O-12(d) (R l.119, 225, 279): "boto3-only" was dropped from the remedy.**
   - **Evidence.**
     - verify-CD §D2: "Acceptance: the abstract sentence quotes **boto3-only** exact or regret-gap numbers, with
       `rules-sized` alongside."
     - D2(d): only the boto3-disk→boto3-tmpfs pair isolates the medium. The init pair also changes the init limit,
       which prints B.
   - **Replacement for O-12(d)'s outcome cell.** "(d) The abstract quotes boto3-only exact or regret-gap numbers (the
     only pair that isolates the medium), with rules-sized alongside."
   - **Replacement for P0.2.** Add: "Quote the boto3-disk→boto3-tmpfs pair only; the init pair also changes the init
     container's printed limit."

10. **R0 (R l.512-518).**
    - **Problem.** "Push … with `private=False`" contradicts D1's remedy, which the verifier endorsed. The step list is
      incomplete, and the repo count is unstated.
    - **Evidence.** D1, Remedy steps 1–4:
      - re-stage with the fixed card and check `release.json` `families == 33`;
      - push with `push_to_hub=True, private=True`;
      - review;
      - flip the repos public (`docs/huggingface-release.md` §3–4);
      - tag `k8s-2`.
      - Dependency: an HF org write token.
      - D1 acceptance: "the dataset and all five model repositories".
    - **Replacement for R0.** "R0. After F-4, re-stage the k8s-2 release (`hub.release(..., push_to_hub=False)`) and
      check `release.json`: `families == 33`, unseen families listed as 'name (source)'. Push with
      `push_to_hub=True, private=True`, review the private repos, then flip them public
      (`docs/huggingface-release.md` §3–4) and tag `k8s-2`. Needs: an HF write token for the `unionai` org. Acceptance:
      an unauthenticated `curl -s -o /dev/null -w '%{http_code}'` returns 200 for the dataset and all five model
      repositories; `load_dataset('unionai/rightsize-bench', revision='k8s-2')` reproduces `tab_leaderboard.tex`; the
      card reports 33 `source:family` families. Then revert P0.1's future tense."

## B. Wrong cross-references between §1 and §2

11. **§1.1 D7 row, WP (R l.124).**
    - **Problem.** "P0.7, G-10" points at the wrong item. G-10 is numeric late fusion.
    - **Evidence.** D7's and C10's remedies are the cost-model prompt, the retrieval few-shot and dollar regret on the
      zero-shot sample. Those are Z-1 and Z-2/3, and the dollar column is item 24 below.
    - **Replacement.** "P0.7, Z-1, Z-2/3, O-4".

12. **§1.3 E4 row, WP (R l.160).**
    - **Problem.** "O-16, P0.16, H-5" points at the wrong H item. H-5 is offline learning from logged requests.
    - **Evidence.** E4 remedy 4, "Burstable memory needs the cluster simulator (D-b)". D-b is H-6.
    - **Replacement.** "O-16, P0.16, H-6".

13. **§1.4 E6 row, WP (R l.170).**
    - **Problem.** "P0.17, G-11" points at the wrong item. G-11 is retrieval of measured neighbours.
    - **Evidence.** E6's remedy is the limitations text plus the private holdout and pre-registration (E-b), which is
      H-2.
    - **Replacement.** "P0.17, H-2".

14. **§1.4 E5 row (R l.171) and §1.5 C9 row (R l.184): "G-11" should be G-15.**
    - **Evidence.**
      - E5's remedy is LOFO-33 (E-a), whose LM half is G-15.
      - C9's remedy is LOFO selection (verify-CD §C9: "LM LOFO …"), also G-15.
      - Neither source mentions retrieval.
    - **Replacement for E5.** "O-11, G-15, H-1".
    - **Replacement for C9.** "O-11, G-15".

15. **G gate (R l.310-311), O-12's outcome (R l.279) and §3 decision rule 1 (R l.535-536) disagree.**
    - **Problem.** The same O-12(a) outcome is given three different consequences:
      - "run only G-1, G-3 and G-10";
      - "narrow G-track to G-1 and G-3";
      - "narrow the G track to G-1 and G-2".

      G-3 is an RL improvement, which makes no sense once RL is shown not to be the lever. G-10 is unrelated to RL.
    - **Evidence.**
      - verify-CD §C1: "If SFT decoded by cost comes within the task-clustered CI of RL argmax on test, the RL gain is a
        decoder artifact. Report that and stop."
      - G-6–G-15 and Z-* do not depend on the RL comparison.
    - **Replacement, used verbatim in all three places.** "If O-12(a) shows the SFT model decoded by cost within the
      task-clustered CI of RL argmax on test, the RL gain is a decoder artifact: report it, drop the RL-improvement arms
      G-3, G-4 and G-5, and keep G-1 and G-2 (the cost-sensitive alternatives, compared against SFT decoded by cost as
      well as RL argmax). G-6 to G-15 and Z-1 to Z-3 do not depend on O-12(a)."

## C. Omissions: findings or remedies missing from the register and plan

16. **D11 is missing from §1.**
    - **Evidence.** verify-CD rated D11 "major (scope), not a defect". The report has no D11 row (grep), although
      H-7 implements its item A.
    - **Replacement.** Add to §1.1: "| D11 | External validity: synthetic random data, 30–90 s runs normalized to one
      hour, 2–3 runs per task, 33–50% cold starts, 81% repeated programs, family names in the code. Checkable now:
      at 0% cold, rules-sized leads unseen (16.9 vs gate 23.3), so history-weighting strengthens the rule-on-new-code
      message. | M (scope; not a correctness defect) | H-7, O-5 |"

17. **The D12 group is missing from §1.**
    - **Evidence.**
      - verify-CD: "D12 … major for 12.1 only; rest minor". 12.1 is covered by O-11, and 12.3 by O-4.
      - Nothing in the plan covers:
        - 12.2, learning curves;
        - 12.4, top-1% error analysis and per-axis regret decomposition (O-18 does this for the adapter only);
        - 12.5, calibration: NLL, ECE and quantile coverage. These need probs and are now offline (V2).
        - 12.6, inference latency, $ and break-even task duration.
    - **Replacement.**
      - Add to §1.4: "| D12 | Missing analyses: LOFO-33 (12.1, major); learning curves (12.2); failure and
        over-provision rates (12.3); top-1% error analysis and per-axis decomposition (12.4); calibration (12.5);
        approach inference cost and break-even duration (12.6). | M (12.1) / m (rest) | O-11, O-4, O-21 |"
      - Add an O item: "| O-21 | From the O-0 export: per-axis regret decomposition (replace one axis at a time with the
        cheapest cell) and the top 1% of pods by regret, by family, staging and axis, for every leaderboard approach;
        NLL, ECE and 80%/95% quantile coverage of trees, decision, RL and the pools on test and unseen. Optional: trees
        and decision model at 25/50/100% of training tasks (LM part ≈ 3 L4 trainings); measured per-pod inference
        latency and $ for the 1.7B model, the trees and the kNN gate. | D12.2, D12.4–12.6 | A calibration table and
        an error-analysis appendix; a sentence giving the break-even task duration against rules-sized. |"

18. **A-m4 (monitoring-fidelity statements) is missing from §1 and §2.**
    - **Evidence.**
      - A-m4 lists four problems:
        1. GPU history is NVML at 0.5 s, while DCGM samples every 30 s (`bench_gpu/grid.py:69`).
        2. Flyte history is `ru_maxrss + 70`.
        3. The trees see Flyte history without the runtime, while the LMs see it with the runtime.
        4. RightSizeMem history has no busiest-window CPU.
      - verify-AB rated it CONFIRMED, minor, text only.
    - **Replacement.**
      - Add a §1.2 row: "| A-m4 | Monitoring-fidelity statements are inaccurate: GPU history is NVML at 0.5 s (DCGM
        samples every 30 s); Flyte history is `ru_maxrss + 70`; the trees see Flyte history without the runtime and the
        LMs with it; RightSizeMem history has no busiest-window CPU. | m | P0.14 |"
      - Append to P0.14: "Also state the four A-m4 facts in §problem and §accounting."

19. **C12's release default is lost.**
    - **Evidence.**
      - C12: `hub_pointer.py:150-155` `RightSizePointer.request` returns argmax, but validation chose the decoded
        read-out for the decision repo (17.9 vs 36.7).
      - The remedy is to ship C, θ and the read-out in `rightsize_config.json` and add a test.
      - verify-CD: "Remedy: correct as written."
      - The report keeps only C12's text items (P0.11).
    - **Replacement.** Add "| F-10 | Ship the decoder with the release: write C, θ and the validation-chosen read-out
      into `rightsize_config.json`; make `RightSizePointer.request` follow it per repo. Test: `request` reproduces the
      leaderboard row's picks for 6 validation prompts. Before R0. | `bench_all/hub_pointer.py:150-155`,
      `rightsize_pointer.py` |". Add "F-10" to R0's prerequisites.

20. **A-m1's remedy is missing.**
    - **Evidence.**
      - A-m1: add the distinct-program count per family to @tab:families, via `paper.paper_audit`.
      - verify-AB: CONFIRMED, "fine".
      - The report lists A-m1 only as a duplicate of D3.
    - **Replacement.** Append to P0.8: "Add a distinct-programs column to @tab:families (from `paper.paper_audit`; for
      the held-out families: image_batch 8, pyarrow_csv 30, knn_search 36, duckdb_sql 45 (CPU) and 76 (mem),
      recsys_train 339, llm_generate 417)."

21. **E5's offline text remedy is missing.**
    - **Evidence.** E5 remedy: "Offline: put the table above, with the distinct-program counts, into the appendix." No
      P0 item does this.
    - **Replacement.** Add "| P0.20 | Appendix: the E5 vocabulary table (core-vocabulary share each family shares with
      the training families; one function name per family; per-family fingerprint tokens), from
      `probes/e_vocab.py`, and the sentence that the 0.999 gate AUROC detects a family fingerprint. |"

22. **B-01's paper-text remedy (item 4) and B-10's text caveats are missing from P0.**
    - **Evidence.**
      - B-01 item 4: state that the denominator throttles by design, give the label-oracle minus cheapest-oracle share
        of regret, and state the delay price as an assumption. verify-AB: "Item 4, the text: fine".
      - B-10: per-group std normalization removes per-row weighting, and the reward cap at 20 applies only in
        training. Remedy: "one sentence on each".
    - **Replacement.**
      - Add "| P0.21 | §cost: state that the cheapest request throttles CPU on purpose, give the share of regret that
        comes from it (label-oracle against cheapest-oracle regret; 6.6→11.7 for pool×decision), and state the delay
        price (the label's hourly price) as an assumption. Update the number by corpus after O-2. |"
      - Append to P0.18: "Add B-10's two caveats to §RL: per-group std normalization weights every prompt equally, so
        the objective is not mean regret; and the reward is capped at 20 while evaluation is uncapped."

23. **P0.11 misses several D15 and B-13 items.**
    - **Evidence.** These rows have no work item:
      - D15 row 4: contribution 3 says "read-out chosen on validation", which is false for the gate's member.
      - D15 row 5 and B-13 item 5: "ahead of RL and the gate (140.1% and 505.1%)" pairs penalties and names decoded RL.
      - D15 row 6: "checked the Job labels … two errors". One error is the Flyte constant.
      - D15 row 8: tab_names is scored against the label. P0.10 states the label scoring but not the move or recompute.
    - **Replacement.** Append to P0.11: "Contribution 3: 'except the gate's outer member'. §res-sens l.1098: give both
      approaches at both penalties and name the read-out 'RL decoded (= the gate on unseen)'. Abstract and contribution
      2: 'checked the derived labels'. tab_names: move it to the appendix with the label-oracle caveat until O-12(d)
      recomputes it against `min_cost`."

24. **D7's offline step 1 is missing.**
    - **Evidence.**
      - D7: "Add dollar regret to `zs_sample` for every approach in `analyze.py`, with family-clustered intervals on
        unseen, and add both columns to `tab_zs`." `analyze.py:244` computes only mean regret for `zs_sample`.
      - verify-CD: "Remedy: as written."
      - P0.7 is text only.
    - **Replacement.** Append to O-4's "what" cell: "dollar regret for every approach on the zero-shot sample
      (`analyze.py:244` `zs_sample`), with family-clustered intervals on unseen, as two new `tab_zs` columns."

25. **D16 is not fully covered.**
    - **Evidence.** D16 lists `tab_cf`, `tab_pairs`, `tab_names`, `tab_cold`, `tab_code`, `tab_corpus`, `tab_staging`
      and most of `tab_sens`. The WPs given, O-5 and O-6, cover only tab_code and per-family regret.
    - **Replacement.** Change the D16 row's WP to "O-5, O-6, O-22". Add "| O-22 | Task-clustered (and, on unseen,
      family-clustered) intervals for every cell of tab_cf, tab_cold, tab_corpus, tab_staging and tab_sens that the
      prose quotes, using `analyze.boot`. | D16 | Every number in the abstract and conclusion has an interval in some
      table. |"

26. **E2's offline GPU relabel is missing.**
    - **Evidence.**
      - E2 remedy 3: keep `torch_max_allocated_mib`, re-derive the device labels as allocated + CUDA context, and
        report how many labels move. "If the raw measurement files still hold the field, this is CPU work only."
      - F-6 only keeps the field. C-1g measures new runs.
    - **Replacement.** Append to F-6: "Then, offline, re-join the GPU corpus from the raw measurement files (the field
      is written at `bench_gpu/measure.py:206`), re-derive each device label as allocated + per-device CUDA context
      (context measured in C-1g), and report how many labels move and the leaderboard without the moved rows."

27. **Smaller remedy pieces were dropped. Each is one line to add.**
    - **O-2.** Add A-M8 remedy 2: "the leaderboard with the CPU-axis cost removed for RightSizeMem rows (memory and GPU
      axes only)".
    - **O-4.** Add B-02 remedy 2 and part of item 3: "share of each approach's mean regret from pods with ratio > 10,
      by cause (GPU on a CPU task, OOM cascade, missing GPU); a cost against first-attempt-failure Pareto figure".
    - **O-6.** Add B-05's "26-family clustering of the test split as a bracket".
    - **C-1g.** Add "optional A10G leg: about 150 runs whose L40S peak is 12–30 GiB, to test the modelled 22 GiB fit
      (A-M9; verify-AB: merge it here)".

## D. Actionability

28. **The "Default for every arm" bullets under G (R l.313-316) cannot apply to most G items.**
    - **Problem.** "From the existing seed-1 SFT checkpoint, on RL's own 6,000 prompts and step count" is impossible
      or wrong for:
      - G-6, the SFT data slope, which trains from scratch;
      - G-7, 4B and the stacked arm, which need a new SFT;
      - G-8, G-10 and G-11, which use a new head or a new prompt block and need SFT from the base model;
      - G-12, Job-only, from scratch with 3 seeds;
      - G-15, LOFO folds from scratch.
    - **Replacement.** "Default for G-1 to G-5, G-13 and G-14: start from the existing seed-1 SFT checkpoint, on RL's
      own 6,000 prompts and step count. G-6 to G-12 and G-15 train from the base model with the k8s-2 recipe
      (`K8S_ARM_KNOBS`, `bench_all/factory.py:153`) unless the row says otherwise."

29. **G items do not say which code to change, so the grpo.py trap stays open.**
    - **Problem.** "For agents" warns about `training/grpo.py`, but G-1 to G-5 never name a function, and the RLConfig
      fields they need (`adv_norm`, `estimator`, `credit`, and a fresh-share parameter) do not exist yet (grep).
    - **Replacement.** Add under the G defaults: "Code: G-1 adds `policy.train_costsens` beside
      `policy.train_supervised` (`bench_all/policy.py:141`). G-2, G-3 and G-5 add `RLConfig` fields (`estimator`,
      `adv_norm`, `credit`; `kl_beta` is at `policy.py:67`) used in `policy.train_rl` (`policy.py:200-263`; advantage at
      :237, per-axis `keep` at :243-246). G-4 adds a `fresh_share` argument to `stations.rl_all_policy`, whose fresh and
      seen pools are built at `stations.py:375-380`. Do not edit `resource_tuner/training/grpo.py`."

30. **The P0 header conflicts with its own dependencies (R l.218, 225, 228, 229) and with §3.**
    - **Problem.** "Paper corrections that need no new data … Do these … now" does not fit:
      - P0.2, which waits on O-12(d) ("after O-12");
      - P0.5, which waits on O-17;
      - P0.6, which waits on O-18;
      - P0.3's family-clustered bold, which waits on O-5;
      - P0.12, which needs per-seed paired differences run for seeds 2 and 3 (verify-AB §B-03).

      §3 draws all of P0 before O-0.
    - **Replacement for the P0 intro.** "P0.1, P0.4, P0.7–P0.11, P0.13–P0.21 need no new data: do them now. P0.2 waits
      for O-12(d), P0.5 for O-17, P0.6 for O-18, P0.3's bold switch for O-5, and P0.12 for `analyze.diff` on the seed-2
      and seed-3 analysis JSONs (minutes, local)." Update §3 as in item 31.

31. **§3 diagram ordering errors (R l.524-531).**
    - **Problems.**
      - R0 is drawn alongside F, but R0 needs F-4 (and F-10, item 19).
      - The P0 items that wait on O results are drawn before O-0.
      - H-3 and H-6 are missing.
      - H-4 needs H-3 (each approach runs "with its own escalation").
      - H-5 depends on F-8 and G-8 (its DM uses the G-8 heads), not on H-4.
      - H-7 online learning also needs G-8 and O-20.
      - G-12 needs only O-17, but is drawn behind the O-12 gate.
    - **Replacement diagram.**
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
      ```

32. **O-0 (R l.261, 267) has no inputs, no code location and no acceptance.**
    - **Evidence.**
      - The arm directories are the `rt-k8sbench-arm` artifact, partitioned by release and arm (`factory.py:76-77`,
        `PARTITION_ARM`).
      - The export path is `paper/scripts/export.py` → `bench_all/paper.py:paper_export(part=…)` (`paper.py:96`), which
        names runs `rt-paper-<tag>-<part>`.
      - `_decode` writes probs; the argmax variants carry none (`stations.py:203,207-209`).
    - **Replacement for the O-0 row.** "| O-0 | Add `part='probs'` to `bench_all/paper.py:paper_export` (`:96`): one row
      per (variant, run_id, split) with the `probs` JSON from each arm's `predictions.parquet` (decoded variants only;
      argmax variants carry none), plus requests and costs. Run `paper/scripts/export.py rsk-k8s-2 <dst> probs k2s1`,
      then the same for `rsk-k8s-2-s2` (k2s2) and `-s3` (k2s3). Include val rows (`_EVAL` = val, test, ood). | unblocks
      O-* | Per seed, row counts per split match tab:splits for every decoded LM, tree, pool and gate variant; a spot
      check reproduces 5 decoded picks with `scoring.decode`. |"

33. **G gate start condition (R l.310) is too restrictive.**
    - **Problem.** "Start after O-12" blocks G-12 (needs only O-17), G-6 and G-7 (need nothing), and G-15 (needs O-11).
    - **Replacement.** "Gate: G-1 to G-5 start after O-12 and follow the rule in item 15. The other G items have only the
      dependencies listed in their rows."

34. **O-3 (R l.270): the subsumption note is ambiguous.**
    - **Problem.** "(Subsumed by O-13 once F-7 exists.)" does not say whether to run O-3.
    - **Replacement.** "If F-7 has landed, skip O-3 and include its settings as corner points of O-13. Otherwise run O-3
      as written with `scoring.cost`."

35. **O-9 (R l.276): inputs are ambiguous.**
    - **Problem.** Round 20's 44 CPU slot/single-pod pairs are RightSizeCPU big-1 measurements, not k8s-2 rows. The item
      does not say how to turn them into predictors on k8s-2 rows.
    - **Replacement.** Append: "Join both re-measure sets to k8s-2 rows by the Flyte `run_id` (and the twin as
      `run_id@k8s`). Re-derive the replicate's label with the same accounting (`k8s.twin_need_mib` /
      `k8s.flyte_need_mib`). Report the number of rows that join; if fewer than 30 CPU pairs join, report memory only."

36. **O-14 (R l.281): "stuck in a CPU ratchet" is undefined.**
    - **Replacement.** "A task is stuck in a CPU ratchet when, for every run k ≥ 1, the approach's CPU request equals
      the capped busiest-window value `observe()` returned for run k−1, and that request is below run k's
      busiest-window need."

37. **C-1b acceptance (R l.298) does not say what is pooled.**
    - **Problem.** With "75 runs … 3 repeats", it is unclear whether the ≥ 98% / Wilson ≥ 95% criterion counts runs or
      pods.
      - 75/75 runs gives a Wilson lower bound of 0.951, so a single failure breaks it.
      - About 221 successes in 225 pods gives 0.955.
    - **Replacement.** "At-label success pooled over all at-label pods (about 75 non-bottom runs × 3 repeats ≈ 225
      pods) ≥ 98%, with a Wilson 95% lower bound ≥ 95%; list every failure by family."

38. **The C budget (R l.305) does not match the legs.**
    - **Problem.**
      - "About 3 T4-hours" omits C-1g's L4 runs.
      - "Merges A's and E's estimates" equals A's figure alone (60 CPU node-h + 3 GPU-h for a larger design).
      - E's sim-to-real alone is about 40 pod-h for about 1,500 pods.
    - **Replacement.** "Budget: C-1a about 40 pod-h (about 1,500 pods, E-f); C-1b–C-1f about 20 node-h; C-1g about 6 CPU
      node-h plus about 3 GPU-h on T4/L4 (and about 5 A10G-h if the optional A-M9 leg runs). About 65 CPU node-h in
      all."
