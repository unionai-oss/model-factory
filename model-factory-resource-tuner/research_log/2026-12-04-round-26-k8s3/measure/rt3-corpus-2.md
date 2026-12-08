# k8s-3 full

## Counts

9766/9900 ok; label kind {'tree': 6101, 'ru_maxrss': 1996, 'gpu': 1669}

| family | runs | ok | censored |
|---|---|---|---|
| agent_context | 300 | 300 | 0 |
| agent_fanout | 300 | 300 | 0 |
| agent_local_infer | 300 | 300 | 0 |
| agent_memory_store | 300 | 300 | 0 |
| agent_sandbox | 300 | 300 | 0 |
| blas_oversub | 300 | 300 | 0 |
| eval_harness | 300 | 300 | 0 |
| evolution_strategies | 300 | 300 | 0 |
| fork_cow | 300 | 300 | 0 |
| hash_pipeline | 300 | 300 | 0 |
| kdtree_pairs | 300 | 300 | 0 |
| kmer_count | 300 | 300 | 0 |
| lightgbm_train | 300 | 300 | 0 |
| malloc_arenas | 300 | 300 | 0 |
| mcts_selfplay | 300 | 300 | 0 |
| minhash_dedup | 300 | 300 | 0 |
| montecarlo_risk | 300 | 300 | 0 |
| onehot_expand | 300 | 297 | 3 |
| partitioned_write | 300 | 300 | 0 |
| perseries_fit | 300 | 300 | 0 |
| record_linkage | 300 | 300 | 0 |
| rl_ppo | 300 | 300 | 0 |
| rl_replay_buffer | 300 | 300 | 0 |
| seq_align | 300 | 300 | 0 |
| synth_data_pipeline | 300 | 300 | 0 |
| xgboost_hist | 300 | 300 | 0 |
| xml_parse | 300 | 300 | 0 |
| alloc_fragment | 300 | 292 | 8 |
| diffusion_infer | 300 | 254 | 46 |
| gnn_sampling | 300 | 268 | 30 |
| grpo_lm | 300 | 269 | 31 |
| league_snapshots | 300 | 292 | 8 |
| xgboost_cuda | 300 | 294 | 0 |

| error | n |
|---|---|
| OutOfMemoryError: CUDA out of memory. Tried to allocate 8.00 GiB. GPU 0 has a total capacity of 14.7 | 17 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 3.07 GiB. GPU 0 has a total capacity of 14.7 | 7 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 GiB. GPU 0 has a total capacity of 14. | 5 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 1.95 GiB. GPU 0 has a total capacity of 14.7 | 5 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 1.54 GiB. GPU 0 has a total capacity of 14.7 | 5 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 1000.00 MiB. GPU 0 has a total capacity of 1 | 5 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 9.00 GiB. GPU 0 has a total capacity of 14.7 | 4 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 MiB. GPU 0 has a total capacity of 14. | 4 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB. GPU 0 has a total capacity of 14. | 4 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 10.12 GiB. GPU 0 has a total capacity of 14. | 3 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 GiB. GPU 0 has a total capacity of 44. | 3 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 4.50 GiB. GPU 0 has a total capacity of 14.7 | 3 |

## Measurement

```
{
 "cpu_runs": 8100,
 "gpu_runs": 1800,
 "pair_shards_lost": 0,
 "t4_lost": 0,
 "climbed": 142,
 "l40s_lost": 29,
 "minutes": 526.3
}
```
