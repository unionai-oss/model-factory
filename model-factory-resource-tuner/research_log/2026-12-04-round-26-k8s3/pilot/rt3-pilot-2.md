# k8s-3 pilot

## Pilot gates

| family | pass | ok | peak MiB (min-max) | spread | tree wins | wall/budget | reasons |
|---|---|---|---|---|---|---|---|
| agent_context | yes | 8/8 | 176-681 | 6.81 | 2 | 1.16 |  |
| agent_fanout | yes | 8/8 | 209-982 | 4.7 | 6 | 1.15 |  |
| eval_harness | yes | 8/8 | 373-657 | 1.96 | 8 | 1.09 |  |
| excel_io | NO | 8/8 | 162-230 | 1.42 | 5 | 1.15 | spread 1.42x < 1.5x |
| fork_cow | yes | 8/8 | 193-1954 | 10.13 | 8 | 1.07 |  |
| kdtree_pairs | yes | 8/8 | 305-1326 | 4.34 | 7 | 1.10 |  |
| kmer_count | yes | 8/8 | 234-562 | 2.4 | 8 | 1.13 |  |
| malloc_arenas | yes | 8/8 | 344-2991 | 8.7 | 8 | 1.10 |  |
| minhash_dedup | yes | 8/8 | 318-1553 | 4.89 | 4 | 1.15 |  |
| montecarlo_risk | yes | 8/8 | 207-2306 | 11.11 | 8 | 1.12 |  |
| partitioned_write | yes | 8/8 | 304-861 | 2.83 | 6 | 1.04 |  |
| perseries_fit | yes | 8/8 | 202-799 | 3.95 | 7 | 1.35 |  |
| record_linkage | yes | 8/8 | 519-2875 | 5.54 | 4 | 1.13 |  |
| synth_data_pipeline | yes | 8/8 | 162-1594 | 9.87 | 7 | 1.04 |  |
| xml_parse | yes | 8/8 | 162-838 | 5.18 | 6 | 1.07 |  |

## Counts

120/120 ok; label kind {'tree': 94, 'ru_maxrss': 26, 'gpu': 0}

| family | runs | ok | censored |
|---|---|---|---|
| agent_context | 8 | 8 | 0 |
| agent_fanout | 8 | 8 | 0 |
| synth_data_pipeline | 8 | 8 | 0 |
| eval_harness | 8 | 8 | 0 |
| fork_cow | 8 | 8 | 0 |
| minhash_dedup | 8 | 8 | 0 |
| record_linkage | 8 | 8 | 0 |
| xml_parse | 8 | 8 | 0 |
| excel_io | 8 | 8 | 0 |
| malloc_arenas | 8 | 8 | 0 |
| kmer_count | 8 | 8 | 0 |
| montecarlo_risk | 8 | 8 | 0 |
| perseries_fit | 8 | 8 | 0 |
| kdtree_pairs | 8 | 8 | 0 |
| partitioned_write | 8 | 8 | 0 |

## Measurement

```
{
 "cpu_runs": 120,
 "gpu_runs": 0,
 "pair_shards_lost": 0,
 "t4_lost": 0,
 "climbed": 0,
 "l40s_lost": 0,
 "minutes": 13.2
}
```
