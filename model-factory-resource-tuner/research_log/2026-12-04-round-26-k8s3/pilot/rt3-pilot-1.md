# k8s-3 pilot

## Pilot gates

| family | pass | ok | peak MiB (min-max) | spread | tree wins | wall/budget | reasons |
|---|---|---|---|---|---|---|---|
| agent_context | yes | 6/6 | 160-162 | 5.21 | 0 | 1.02 |  |
| agent_fanout | yes | 6/6 | 161-162 | 4.3 | 0 | 1.06 |  |
| agent_local_infer | yes | 6/6 | 267-293 | 1.5 | 5 | 1.12 |  |
| agent_memory_store | yes | 6/6 | 162-1428 | 8.84 | 5 | 1.05 |  |
| agent_sandbox | yes | 6/6 | 260-871 | 3.35 | 6 | 1.06 |  |
| alloc_fragment | yes | 6/6 | 1840-15284 | 8.31 | 1 | 1.33 |  |
| blas_oversub | yes | 6/6 | 162-637 | 3.94 | 5 | 1.06 |  |
| clip_contrastive | yes | 6/6 | 1414-4596 | 3.25 | 6 | 1.10 |  |
| des_simulation | yes | 6/6 | 214-1614 | 7.53 | 5 | 1.23 |  |
| diffusion_infer | yes | 6/6 | 516-7588 | 14.71 | 0 | 1.11 |  |
| dqn_gpu_buffer | yes | 6/6 | 1840-22821 | 12.4 | 4 | 1.25 |  |
| eval_harness | NO | 6/6 | 160-162 | 1.61 | 0 | 1.08 | tree > ru_maxrss on only 0/6 runs |
| evolution_strategies | NO | 6/6 | 161-1123 | 6.99 | 2 | 1.02 | tree > ru_maxrss on only 2/6 runs |
| excel_io | yes | 6/6 | 162-295 | 1.83 | 5 | 1.29 |  |
| fork_cow | NO | 5/6 | 262-5454 | 20.79 | 4 | 1.73 | 1/6 runs not ok: guard: tree 10249MiB > 10240MiB; 1 runs over 1.5x budget |
| gnn_sampling | yes | 6/6 | 920-2370 | 2.58 | 6 | 1.45 |  |
| grpo_lm | yes | 6/6 | 2714-13698 | 5.05 | 0 | 1.11 |  |
| hash_pipeline | yes | 6/6 | 184-2036 | 11.09 | 6 | 1.08 |  |
| kdtree_pairs | yes | 6/6 | 519-2911 | 5.61 | 5 | 1.08 |  |
| kmer_count | yes | 6/6 | 297-1736 | 5.84 | 5 | 1.22 |  |
| league_snapshots | yes | 6/6 | 492-5140 | 10.45 | 1 | 1.25 |  |
| lightgbm_train | yes | 6/6 | 263-700 | 2.67 | 6 | 1.10 |  |
| malloc_arenas | yes | 6/6 | 483-2079 | 4.3 | 6 | 1.07 |  |
| mcts_selfplay | yes | 6/6 | 162-521 | 3.23 | 3 | 1.23 |  |
| minhash_dedup | NO | 6/6 | 827-4587 | 5.55 | 0 | 4.04 | 1 runs over 1.5x budget |
| montecarlo_risk | yes | 6/6 | 196-1940 | 9.91 | 6 | 1.05 |  |
| onehot_expand | yes | 6/6 | 194-2603 | 13.39 | 4 | 1.15 |  |
| partitioned_write | yes | 6/6 | 290-793 | 2.74 | 4 | 1.05 |  |
| perseries_fit | yes | 6/6 | 193-4393 | 22.74 | 4 | 1.13 |  |
| record_linkage | NO | 6/6 | 161-226 | 1.43 | 5 | 1.02 | spread 1.43x < 1.5x |
| rl_ppo | yes | 6/6 | 565-1620 | 3.26 | 5 | 1.26 |  |
| rl_replay_buffer | yes | 6/6 | 162-2176 | 13.45 | 5 | 1.17 |  |
| rl_vector_env | yes | 6/6 | 162-1415 | 8.73 | 4 | 1.20 |  |
| seq_align | yes | 6/6 | 162-1450 | 8.97 | 3 | 1.04 |  |
| synth_data_pipeline | yes | 6/6 | 161-162 | 2.01 | 0 | 1.04 |  |
| xgboost_cuda | yes | 6/6 | 496-6644 | 13.4 | 0 | 1.26 |  |
| xgboost_hist | yes | 6/6 | 239-522 | 2.19 | 6 | 1.07 |  |
| xml_parse | yes | 6/6 | 204-640 | 3.14 | 5 | 1.07 |  |

## Counts

227/228 ok; label kind {'tree': 119, 'ru_maxrss': 60, 'gpu': 48}

| family | runs | ok | censored |
|---|---|---|---|
| agent_context | 6 | 6 | 0 |
| agent_fanout | 6 | 6 | 0 |
| agent_local_infer | 6 | 6 | 0 |
| agent_memory_store | 6 | 6 | 0 |
| agent_sandbox | 6 | 6 | 0 |
| blas_oversub | 6 | 6 | 0 |
| eval_harness | 6 | 6 | 0 |
| evolution_strategies | 6 | 6 | 0 |
| excel_io | 6 | 6 | 0 |
| fork_cow | 6 | 5 | 1 |
| hash_pipeline | 6 | 6 | 0 |
| kdtree_pairs | 6 | 6 | 0 |
| kmer_count | 6 | 6 | 0 |
| malloc_arenas | 6 | 6 | 0 |
| mcts_selfplay | 6 | 6 | 0 |
| minhash_dedup | 6 | 6 | 0 |
| montecarlo_risk | 6 | 6 | 0 |
| onehot_expand | 6 | 6 | 0 |
| partitioned_write | 6 | 6 | 0 |
| perseries_fit | 6 | 6 | 0 |
| record_linkage | 6 | 6 | 0 |
| rl_ppo | 6 | 6 | 0 |
| rl_replay_buffer | 6 | 6 | 0 |
| seq_align | 6 | 6 | 0 |
| synth_data_pipeline | 6 | 6 | 0 |
| xgboost_hist | 6 | 6 | 0 |
| xml_parse | 6 | 6 | 0 |
| lightgbm_train | 6 | 6 | 0 |
| des_simulation | 6 | 6 | 0 |
| rl_vector_env | 6 | 6 | 0 |
| alloc_fragment | 6 | 6 | 0 |
| diffusion_infer | 6 | 6 | 0 |
| gnn_sampling | 6 | 6 | 0 |
| grpo_lm | 6 | 6 | 0 |
| league_snapshots | 6 | 6 | 0 |
| xgboost_cuda | 6 | 6 | 0 |
| dqn_gpu_buffer | 6 | 6 | 0 |
| clip_contrastive | 6 | 6 | 0 |

| error | n |
|---|---|
| guard: tree 10249MiB > 10240MiB | 1 |

## Measurement

```
{
 "cpu_runs": 180,
 "gpu_runs": 48,
 "pair_shards_lost": 0,
 "t4_lost": 0,
 "climbed": 2,
 "l40s_lost": 0,
 "minutes": 162.2
}
```
