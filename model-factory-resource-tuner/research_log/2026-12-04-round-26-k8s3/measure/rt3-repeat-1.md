# k8s-3 repeat

## Test-retest

326 pairs, 98.8% in the same memory cell

| family | pairs | same cell | median CV | max CV | label-kind flips |
|---|---|---|---|---|---|
| agent_context | 10 | 100.0% | 0.0003 | 0.037 | 2 |
| agent_fanout | 10 | 100.0% | 0.0002 | 0.012 | 1 |
| agent_local_infer | 10 | 90.0% | 0.0005 | 0.0262 | 0 |
| agent_memory_store | 10 | 100.0% | 0.0001 | 0.001 | 2 |
| agent_sandbox | 10 | 100.0% | 0.0008 | 0.0111 | 0 |
| alloc_fragment | 10 | 100.0% | 0.0 | 0.0014 | 0 |
| blas_oversub | 10 | 100.0% | 0.0005 | 0.0014 | 0 |
| diffusion_infer | 9 | 100.0% | 0.0 | 0.0 | 0 |
| eval_harness | 10 | 100.0% | 0.0001 | 0.001 | 0 |
| evolution_strategies | 10 | 100.0% | 0.0005 | 0.0176 | 0 |
| fork_cow | 10 | 90.0% | 0.0006 | 0.069 | 1 |
| gnn_sampling | 9 | 100.0% | 0.0 | 0.0 | 0 |
| grpo_lm | 9 | 100.0% | 0.0 | 0.0 | 0 |
| hash_pipeline | 10 | 100.0% | 0.0004 | 0.003 | 1 |
| kdtree_pairs | 10 | 100.0% | 0.0015 | 0.015 | 1 |
| kmer_count | 10 | 100.0% | 0.0003 | 0.0013 | 1 |
| league_snapshots | 10 | 100.0% | 0.0 | 0.0 | 0 |
| lightgbm_train | 10 | 100.0% | 0.0041 | 0.0126 | 0 |
| malloc_arenas | 10 | 100.0% | 0.0002 | 0.0004 | 0 |
| mcts_selfplay | 10 | 100.0% | 0.0003 | 0.0059 | 0 |
| minhash_dedup | 10 | 100.0% | 0.002 | 0.0099 | 2 |
| montecarlo_risk | 10 | 100.0% | 0.0006 | 0.0249 | 0 |
| onehot_expand | 10 | 100.0% | 0.0002 | 0.0026 | 0 |
| partitioned_write | 10 | 100.0% | 0.0063 | 0.0268 | 2 |
| perseries_fit | 10 | 100.0% | 0.0004 | 0.0389 | 1 |
| record_linkage | 10 | 100.0% | 0.0006 | 0.0012 | 4 |
| rl_ppo | 10 | 100.0% | 0.0014 | 0.0184 | 1 |
| rl_replay_buffer | 10 | 100.0% | 0.0006 | 0.007 | 0 |
| seq_align | 10 | 100.0% | 0.0007 | 0.0063 | 0 |
| synth_data_pipeline | 10 | 100.0% | 0.0005 | 0.0022 | 1 |
| xgboost_cuda | 9 | 77.8% | 0.0 | 0.1226 | 0 |
| xgboost_hist | 10 | 100.0% | 0.002 | 0.0068 | 0 |
| xml_parse | 10 | 100.0% | 0.0005 | 0.0015 | 2 |

## Counts

654/660 ok; label kind {'tree': 416, 'ru_maxrss': 124, 'gpu': 114}

| family | runs | ok | censored |
|---|---|---|---|
| agent_context | 20 | 20 | 0 |
| agent_fanout | 20 | 20 | 0 |
| agent_local_infer | 20 | 20 | 0 |
| agent_memory_store | 20 | 20 | 0 |
| agent_sandbox | 20 | 20 | 0 |
| blas_oversub | 20 | 20 | 0 |
| eval_harness | 20 | 20 | 0 |
| evolution_strategies | 20 | 20 | 0 |
| fork_cow | 20 | 20 | 0 |
| hash_pipeline | 20 | 20 | 0 |
| kdtree_pairs | 20 | 20 | 0 |
| kmer_count | 20 | 20 | 0 |
| lightgbm_train | 20 | 20 | 0 |
| malloc_arenas | 20 | 20 | 0 |
| mcts_selfplay | 20 | 20 | 0 |
| minhash_dedup | 20 | 20 | 0 |
| montecarlo_risk | 20 | 20 | 0 |
| onehot_expand | 20 | 20 | 0 |
| partitioned_write | 20 | 20 | 0 |
| perseries_fit | 20 | 20 | 0 |
| record_linkage | 20 | 20 | 0 |
| rl_ppo | 20 | 20 | 0 |
| rl_replay_buffer | 20 | 20 | 0 |
| seq_align | 20 | 20 | 0 |
| synth_data_pipeline | 20 | 20 | 0 |
| xgboost_hist | 20 | 20 | 0 |
| xml_parse | 20 | 20 | 0 |
| alloc_fragment | 20 | 20 | 0 |
| diffusion_infer | 20 | 18 | 2 |
| gnn_sampling | 20 | 19 | 1 |
| grpo_lm | 20 | 19 | 1 |
| league_snapshots | 20 | 20 | 0 |
| xgboost_cuda | 20 | 18 | 0 |

| error | n |
|---|---|
| OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 GiB. GPU 0 has a total capacity of 44. | 1 |
| XGBoostError: [22:26:26] /__w/xgboost/xgboost/src/common/device_vector.cu:53: Memory allocation erro | 1 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 GiB. GPU 0 has a total capacity of 14. | 1 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 7.36 GiB. GPU 0 has a total capacity of 14.7 | 1 |
| OutOfMemoryError: CUDA out of memory. Tried to allocate 1.95 GiB. GPU 0 has a total capacity of 14.7 | 1 |
| XGBoostError: [22:32:34] /__w/xgboost/xgboost/src/common/device_vector.cu:53: Memory allocation erro | 1 |

## Measurement

```
{
 "a": {
  "cpu_runs": 270,
  "gpu_runs": 60,
  "pair_shards_lost": 0,
  "t4_lost": 0,
  "climbed": 3,
  "l40s_lost": 0,
  "minutes": 115.3
 },
 "b": {
  "cpu_runs": 270,
  "gpu_runs": 60,
  "pair_shards_lost": 0,
  "t4_lost": 0,
  "climbed": 3,
  "l40s_lost": 1,
  "minutes": 112.7
 }
}
```
