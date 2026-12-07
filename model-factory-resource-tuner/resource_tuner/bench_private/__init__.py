"""Round 25, H-2: the private holdout.

Seven CPU-node task families that no model, read-out, threshold or rule in this project
has seen. Each reuses libraries and identifiers that already appear in training (pandas,
polars, numpy, pyarrow, scipy, sqlite3/csv, zlib, thread and process pools) but decides its
memory or CPU by a mechanism no existing family has (``workloads``). The protocol is fixed by
``research_log/2026-12-03-round-25-h2-preregistration.md``.

Modules:

- ``workloads``  the generators (committed before anything was measured);
- ``dataset``    tasks -> runs -> measured rows -> rows in the k8s-2 format (Flyte + Job twins);
- ``score``      the sealed scorer's pure logic: frozen approaches, aggregates, paired tests;
- ``stations``   the Flyte tasks: generate, measure (RightSizeCPU big-1's pinned pairs),
                 build rows, publish ``rt-private-*`` artifacts, ``score_private``.
"""
