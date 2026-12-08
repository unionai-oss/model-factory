"""Round 26, k8s-3: the addendum to the k8s-2 corpus.

k8s-3 is the k8s-2 corpus, byte-identical and with its splits, plus an addendum of new task
families (agentic, RL, data/systems, single-GPU) measured by copies of the k8s-2 harnesses with
the fixes the round-26 reviews asked for (process-group kills, a per-slot memory guard, the
process-tree memory sampler). The design is ``research_log/2026-12-04-round-26-k8s3/``
(``r4-design.md``). Nothing here edits a module that is in a k8s-2 corpus or training cache key:
images, input writers, harnesses, cache versions and artifact names (``rt3-*``) are all this
package's own.

Modules:

- ``envs``        images ``rt-bench3`` / ``rt-gpubench3`` and the measurement / driver envs;
- ``inputs``      input writers for the new specs (Parquet codec / dictionary / row groups, Zipf
                  keys and nulls on existing column kinds, nested JSONL, xml, xlsx, gzip CSV /
                  JSONL), the prep child, and what a scheduler can read of each input;
- ``measure``     the pinned-pair CPU harness and the GPU harness, copied and fixed;
- ``kit``         what a family module may use (``Family``, budgets, pools, the chat client);
- ``fam_*``       the families, by category; ``workloads`` assembles and renders them;
- ``dataset``     tasks -> runs -> measured -> k8s-2-format rows; folds; pilot / retest /
                  offset summaries;
- ``features``    tree features v3 (v1 unchanged, selectable by name);
- ``stations``    the Flyte tasks (pilot, repeat, offset, full corpus) and ``rt3-*`` publishing.

Everything but ``envs`` and ``stations`` is pure logic: no flyte.
"""
