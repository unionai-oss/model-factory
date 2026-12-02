## O-11: trees and rules, LOFO-33 (Job pods; regret %, cheapest-request oracle)


### protocol: nested

| approach | family mean [t 95%] | pod mean [family bootstrap 95%] | median | IQR | worst (family) | 7 unseen family mean | 26 seen family mean |
|---|---|---|---|---|---|---|---|
| static | 108.7 [86.1, 131.3] | 98.7 [78.1, 121.3] | 125.5 | 43.8-153.3 | 233.8 (gpu:llm_generate) | 128.8 | 103.3 |
| rules | 53.3 [23.1, 83.5] | 52.4 [31.9, 83.4] | 32.3 | 20.2-53.0 | 499.0 (cpu:io_bound) | 54.7 | 52.9 |
| rules-sized | 48.6 [21.0, 76.2] | 47.0 [28.1, 77.5] | 26.8 | 17.9-46.3 | 452.8 (cpu:io_bound) | 45.6 | 49.4 |
| trees | 83.6 [39.0, 128.2] | 79.1 [45.4, 124.3] | 39.9 | 15.5-86.8 | 574.5 (cpu:io_bound) | 105.5 | 77.7 |
| trees-argmax | 103.6 [56.9, 150.3] | 99.2 [63.7, 147.8] | 57.8 | 32.3-108.0 | 636.1 (cpu:io_bound) | 155.5 | 89.6 |
| trees-sel | 83.6 [39.0, 128.2] | 79.1 [44.8, 124.2] | 39.9 | 15.5-86.8 | 574.5 (cpu:io_bound) | 105.5 | 77.7 |
| gate-knn-q95 | 48.8 [21.2, 76.3] | 47.1 [28.8, 76.9] | 27.4 | 19.9-45.0 | 452.8 (cpu:io_bound) | 44.4 | 50.0 |
| gate-sel | 49.0 [21.5, 76.6] | 47.4 [28.4, 77.0] | 27.4 | 19.9-46.1 | 452.8 (cpu:io_bound) | 45.6 | 50.0 |
| router-trees | 71.1 [37.0, 105.2] | 67.6 [40.4, 101.5] | 32.3 | 20.6-83.7 | 376.6 (cpu:python_threadpool) | 92.6 | 65.3 |
| router-gate | 49.0 [21.5, 76.6] | 47.4 [28.6, 78.2] | 27.4 | 19.9-46.1 | 452.8 (cpu:io_bound) | 45.6 | 49.9 |
| lofo-selected | 49.0 [21.5, 76.6] | 47.4 [28.4, 77.2] | 27.4 | 19.9-46.1 | 452.8 (cpu:io_bound) | 45.6 | 49.9 |

Paired, per family (a - b, Job pods): mean [t 95%], sign-flip p, families where a is better

| a - b | families | mean [t 95%] | sign-flip p | a better | pod-weighted [family bootstrap] |
|---|---|---|---|---|---|
| rules-sized - trees | 33 | -35.0 [-64.0, -5.9] | 0.00381 | 20/33 | -32.0 [-60.3, -9.9] |
| rules-sized - trees-sel | 33 | -35.0 [-64.0, -5.9] | 0.00391 | 20/33 | -32.0 [-60.7, -9.4] |
| rules-sized - gate-sel | 33 | -0.4 [-1.5, 0.7] | 0.876 | 2/33 | -0.3 [-1.5, 0.4] |
| rules-sized - router-gate | 33 | -0.4 [-1.5, 0.7] | 1 | 1/33 | -0.3 [-1.5, 0.4] |
| rules-sized - lofo-selected | 33 | -0.4 [-1.5, 0.7] | 1 | 1/33 | -0.3 [-1.5, 0.4] |
| trees-sel - trees | 33 | 0.0 [0.0, 0.0] | 1 | 0/33 | 0.0 [0.0, 0.0] |
| router-gate - gate-sel | 33 | -0.0 [-0.1, 0.0] | 0.371 | 3/33 | -0.0 [-0.1, 0.0] |
| rules-sized - rules | 33 | -4.7 [-11.5, 2.2] | 0.176 | 11/33 | -5.3 [-12.8, 2.1] |
| rules-sized - trees | 26 seen | -28.3 [-56.9, 0.4] | 0.00906 | 17/26 | -27.3 [-57.1, -5.0] |
| rules-sized - trees-sel | 26 seen | -28.3 [-56.9, 0.4] | 0.00885 | 17/26 | -27.3 [-56.9, -5.8] |
| rules-sized - gate-sel | 26 seen | -0.5 [-2.0, 0.9] | 0.75 | 2/26 | -0.4 [-1.9, 0.5] |
| rules-sized - router-gate | 26 seen | -0.5 [-1.9, 0.9] | 1 | 1/26 | -0.4 [-1.9, 0.4] |
| rules-sized - lofo-selected | 26 seen | -0.5 [-1.9, 0.9] | 1 | 1/26 | -0.4 [-1.9, 0.5] |
| trees-sel - trees | 26 seen | 0.0 [0.0, 0.0] | 1 | 0/26 | 0.0 [0.0, 0.0] |
| router-gate - gate-sel | 26 seen | -0.0 [-0.1, 0.0] | 0.372 | 3/26 | -0.0 [-0.1, 0.0] |
| rules-sized - rules | 26 seen | -3.5 [-10.8, 3.8] | 0.34 | 9/26 | -3.9 [-11.6, 4.3] |
| rules-sized - trees | 7 unseen | -59.8 [-169.3, 49.6] | 0.297 | 3/7 | -51.0 [-147.9, 8.9] |
| rules-sized - trees-sel | 7 unseen | -59.8 [-169.3, 49.6] | 0.297 | 3/7 | -51.0 [-151.5, 8.6] |
| rules-sized - gate-sel | 7 unseen | 0.0 [-0.0, 0.1] | 1 | 0/7 | 0.0 [0.0, 0.1] |
| rules-sized - router-gate | 7 unseen | 0.0 [-0.0, 0.1] | 1 | 0/7 | 0.0 [0.0, 0.1] |
| rules-sized - lofo-selected | 7 unseen | 0.0 [-0.0, 0.1] | 1 | 0/7 | 0.0 [0.0, 0.1] |
| trees-sel - trees | 7 unseen | 0.0 [0.0, 0.0] | 1 | 0/7 | 0.0 [0.0, 0.0] |
| router-gate - gate-sel | 7 unseen | 0.0 [0.0, 0.0] | 1 | 0/7 | 0.0 [0.0, 0.0] |
| rules-sized - rules | 7 unseen | -9.0 [-31.4, 13.3] | 0.75 | 2/7 | -11.0 [-34.9, 0.6] |

Inner selections over the 33 folds: deployed approach {'rules-sized': 11, 'router-gate': 16, 'gate-sel': 6}; read-out {'trees': 33}; theta {'0.3': 33}; gate {'knn@0.7': 11, 'knn@0.95': 14, 'knn@0.99': 2, 'knn@0.8': 4, 'knn@0.9': 2}.


### protocol: flat

| approach | family mean [t 95%] | pod mean [family bootstrap 95%] | median | IQR | worst (family) | 7 unseen family mean | 26 seen family mean |
|---|---|---|---|---|---|---|---|
| static | 114.9 [86.5, 143.3] | 104.5 [80.3, 133.5] | 126.5 | 43.8-153.3 | 399.1 (cpu:io_bound) | 132.9 | 110.1 |
| rules | 56.3 [19.7, 92.9] | 55.0 [32.0, 94.6] | 32.3 | 20.2-53.0 | 608.2 (cpu:io_bound) | 54.4 | 56.8 |
| rules-sized | 49.0 [21.4, 76.7] | 47.5 [28.6, 76.7] | 26.8 | 17.9-46.3 | 452.8 (cpu:io_bound) | 45.6 | 49.9 |
| trees | 78.7 [40.2, 117.3] | 76.0 [45.1, 116.0] | 39.2 | 22.2-97.9 | 540.8 (cpu:io_bound) | 81.8 | 77.9 |
| trees-argmax | 105.2 [58.7, 151.6] | 100.9 [64.4, 148.4] | 59.8 | 30.9-116.1 | 648.7 (cpu:io_bound) | 145.1 | 94.4 |
| trees-sel | 78.7 [40.2, 117.3] | 76.0 [44.8, 115.1] | 39.2 | 22.2-97.9 | 540.8 (cpu:io_bound) | 81.8 | 77.9 |
| gate-knn-q95 | 49.7 [22.1, 77.2] | 48.1 [28.8, 79.1] | 27.4 | 19.9-46.3 | 452.8 (cpu:io_bound) | 45.6 | 50.7 |
| gate-sel | 61.1 [27.4, 94.9] | 59.7 [34.3, 96.5] | 31.9 | 21.9-54.8 | 528.5 (cpu:io_bound) | 61.1 | 61.2 |
| router-trees | 65.8 [37.5, 94.2] | 64.2 [39.9, 93.9] | 31.5 | 20.4-98.4 | 336.9 (cpu:io_bound) | 68.5 | 65.1 |
| router-gate | 54.8 [26.5, 83.1] | 53.5 [32.8, 83.7] | 30.7 | 20.4-53.0 | 452.0 (cpu:io_bound) | 55.1 | 54.8 |
| lofo-selected | 78.9 [40.3, 117.4] | 76.1 [43.8, 115.5] | 39.2 | 22.2-97.9 | 540.8 (cpu:io_bound) | 81.8 | 78.1 |

Paired, per family (a - b, Job pods): mean [t 95%], sign-flip p, families where a is better

| a - b | families | mean [t 95%] | sign-flip p | a better | pod-weighted [family bootstrap] |
|---|---|---|---|---|---|
| rules-sized - trees | 33 | -29.7 [-50.7, -8.7] | 0.00071 | 22/33 | -28.5 [-49.6, -10.9] |
| rules-sized - trees-sel | 33 | -29.7 [-50.7, -8.7] | 0.00075 | 22/33 | -28.5 [-50.1, -10.8] |
| rules-sized - gate-sel | 33 | -12.1 [-23.5, -0.8] | 0.0231 | 14/33 | -12.2 [-24.5, -2.3] |
| rules-sized - router-gate | 33 | -5.8 [-12.2, 0.5] | 0.0627 | 12/33 | -6.0 [-13.1, -0.2] |
| rules-sized - lofo-selected | 33 | -29.9 [-50.9, -8.8] | 0.00085 | 22/33 | -28.6 [-49.2, -11.3] |
| trees-sel - trees | 33 | 0.0 [0.0, 0.0] | 1 | 0/33 | 0.0 [0.0, 0.0] |
| router-gate - gate-sel | 33 | -6.3 [-12.7, 0.0] | 0.0217 | 14/33 | -6.2 [-12.9, -0.9] |
| rules-sized - rules | 33 | -7.2 [-18.3, 3.8] | 0.201 | 11/33 | -7.5 [-19.6, 1.9] |
| rules-sized - trees | 26 seen | -28.0 [-52.1, -3.9] | 0.00175 | 18/26 | -28.0 [-53.1, -9.3] |
| rules-sized - trees-sel | 26 seen | -28.0 [-52.1, -3.9] | 0.00207 | 18/26 | -28.0 [-52.8, -8.5] |
| rules-sized - gate-sel | 26 seen | -11.3 [-22.5, -0.0] | 0.0126 | 11/26 | -11.8 [-24.3, -2.1] |
| rules-sized - router-gate | 26 seen | -4.8 [-10.6, 1.0] | 0.0572 | 9/26 | -5.4 [-12.4, -0.5] |
| rules-sized - lofo-selected | 26 seen | -28.2 [-52.3, -4.1] | 0.00168 | 18/26 | -28.2 [-53.5, -9.2] |
| trees-sel - trees | 26 seen | 0.0 [0.0, 0.0] | 1 | 0/26 | 0.0 [0.0, 0.0] |
| router-gate - gate-sel | 26 seen | -6.4 [-13.6, 0.8] | 0.00865 | 12/26 | -6.4 [-14.2, -0.9] |
| rules-sized - rules | 26 seen | -6.9 [-20.3, 6.6] | 0.382 | 9/26 | -6.7 [-21.4, 3.7] |
| rules-sized - trees | 7 unseen | -36.1 [-93.4, 21.2] | 0.25 | 4/7 | -30.3 [-82.5, 10.3] |
| rules-sized - trees-sel | 7 unseen | -36.1 [-93.4, 21.2] | 0.25 | 4/7 | -30.3 [-86.2, 10.8] |
| rules-sized - gate-sel | 7 unseen | -15.4 [-59.2, 28.3] | 0.688 | 3/7 | -14.0 [-56.7, 14.2] |
| rules-sized - router-gate | 7 unseen | -9.4 [-36.1, 17.3] | 0.625 | 3/7 | -8.5 [-34.7, 11.4] |
| rules-sized - lofo-selected | 7 unseen | -36.1 [-93.4, 21.2] | 0.25 | 4/7 | -30.3 [-86.2, 9.7] |
| trees-sel - trees | 7 unseen | 0.0 [0.0, 0.0] | 1 | 0/7 | 0.0 [0.0, 0.0] |
| router-gate - gate-sel | 7 unseen | -6.0 [-24.1, 12.1] | 0.875 | 2/7 | -5.5 [-23.8, 3.3] |
| rules-sized - rules | 7 unseen | -8.7 [-30.3, 12.8] | 0.75 | 2/7 | -10.6 [-33.7, 0.6] |

Inner selections over the 33 folds: deployed approach {'trees': 32, 'router-trees': 1}; read-out {'trees': 33}; theta {'0.3': 33}; gate {'knn@1.0': 33}.


### Per family (nested, Job pods, regret %)

| family | static | rules | rules-sized | trees | trees-sel | gate-sel | router-gate | lofo-selected | selected | flat: rules-sized | flat: trees |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu:duckdb_sql (unseen) | 114.1 | 17.4 | 17.4 | 15.0 | 15.0 | 17.4 | 17.4 | 17.4 | rules-sized | 17.4 | 11.8 |
| cpu:io_bound | 213.5 | 499.0 | 452.8 | 574.5 | 574.5 | 452.8 | 452.8 | 452.8 | router-gate | 452.8 | 540.8 |
| cpu:mixed_phases | 52.1 | 24.7 | 24.7 | 15.5 | 15.5 | 24.7 | 24.7 | 24.7 | router-gate | 24.7 | 18.6 |
| cpu:numpy_blas | 163.2 | 17.8 | 17.9 | 43.3 | 43.3 | 17.9 | 17.9 | 17.9 | router-gate | 17.9 | 44.9 |
| cpu:pandas_serial | 23.2 | 5.7 | 5.7 | 13.5 | 13.5 | 5.7 | 5.7 | 5.7 | router-gate | 5.7 | 22.2 |
| cpu:polars_groupby | 126.7 | 14.2 | 14.4 | 46.1 | 46.1 | 31.9 | 31.3 | 31.3 | router-gate | 14.4 | 54.8 |
| cpu:process_pool | 127.2 | 20.2 | 20.2 | 13.9 | 13.9 | 20.2 | 20.2 | 20.2 | router-gate | 20.2 | 23.9 |
| cpu:pyarrow_csv (unseen) | 158.1 | 32.3 | 31.6 | 152.7 | 152.7 | 31.6 | 31.6 | 31.6 | router-gate | 31.6 | 162.7 |
| cpu:python_threadpool | 126.5 | 53.0 | 53.0 | 380.0 | 380.0 | 53.0 | 53.0 | 53.0 | router-gate | 53.0 | 328.1 |
| cpu:sklearn_ensemble | 132.0 | 10.6 | 10.6 | 14.7 | 14.7 | 10.6 | 10.6 | 10.6 | router-gate | 10.6 | 13.2 |
| cpu:torch_cpu | 192.5 | 3.5 | 12.5 | 27.4 | 27.4 | 12.5 | 12.5 | 12.5 | router-gate | 12.5 | 25.1 |
| gpu:blocked_gemm | 147.6 | 44.2 | 44.2 | 40.9 | 40.9 | 44.2 | 44.2 | 44.2 | rules-sized | 44.2 | 40.9 |
| gpu:cnn_train | 157.0 | 28.6 | 28.6 | 39.9 | 39.9 | 28.6 | 28.6 | 28.6 | rules-sized | 28.6 | 39.2 |
| gpu:encoder_infer | 144.1 | 21.8 | 21.8 | 32.1 | 32.1 | 21.8 | 21.8 | 21.8 | rules-sized | 21.8 | 32.2 |
| gpu:gpt_train | 153.3 | 26.5 | 26.5 | 34.7 | 34.7 | 26.5 | 26.5 | 26.5 | rules-sized | 26.5 | 30.8 |
| gpu:knn_search (unseen) | 125.5 | 24.2 | 24.2 | 52.2 | 52.2 | 24.2 | 24.2 | 24.2 | rules-sized | 24.2 | 47.5 |
| gpu:llm_generate (unseen) | 233.8 | 99.2 | 99.2 | 86.8 | 86.8 | 99.2 | 99.2 | 99.2 | rules-sized | 99.2 | 121.8 |
| gpu:lm_finetune | 231.6 | 98.8 | 98.8 | 103.5 | 103.5 | 98.8 | 98.8 | 98.8 | rules-sized | 98.8 | 91.4 |
| gpu:loader_bound | 100.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | rules-sized | 0.0 | 0.0 |
| gpu:mlp_tabular | 129.2 | 15.0 | 15.0 | 19.2 | 19.2 | 15.0 | 15.0 | 15.0 | rules-sized | 15.0 | 22.6 |
| gpu:recsys_train (unseen) | 161.3 | 45.0 | 45.0 | 350.3 | 350.3 | 45.0 | 45.0 | 45.0 | rules-sized | 45.0 | 159.0 |
| mem:csv_chunked | 22.0 | 27.5 | 23.5 | 12.3 | 12.3 | 23.5 | 23.5 | 23.5 | router-gate | 23.5 | 12.4 |
| mem:duckdb_sql (unseen) | 28.7 | 45.1 | 46.3 | 32.1 | 32.1 | 46.1 | 46.1 | 46.1 | gate-sel | 46.3 | 17.0 |
| mem:image_batch (unseen) | 80.1 | 119.8 | 55.9 | 49.3 | 49.3 | 55.9 | 55.9 | 55.9 | router-gate | 55.9 | 52.5 |
| mem:jsonl_records | 39.2 | 44.7 | 27.4 | 93.2 | 93.2 | 27.4 | 27.4 | 27.4 | router-gate | 27.4 | 97.9 |
| mem:numpy_linalg | 84.3 | 94.8 | 48.3 | 48.1 | 48.1 | 48.4 | 47.9 | 47.9 | router-gate | 55.2 | 102.7 |
| mem:pandas_groupby | 28.4 | 45.1 | 26.8 | 15.1 | 15.1 | 26.8 | 26.8 | 26.8 | router-gate | 26.8 | 12.3 |
| mem:pandas_join | 21.8 | 32.6 | 19.9 | 42.3 | 42.3 | 19.9 | 19.9 | 19.9 | gate-sel | 19.9 | 43.3 |
| mem:polars_pipeline | 43.8 | 54.7 | 38.4 | 27.9 | 27.9 | 34.6 | 34.9 | 34.9 | router-gate | 38.4 | 35.5 |
| mem:python_grouping | 18.5 | 21.2 | 11.2 | 22.3 | 22.3 | 11.2 | 11.2 | 11.2 | gate-sel | 11.2 | 26.0 |
| mem:sklearn_fit | 34.7 | 37.0 | 35.3 | 14.3 | 14.3 | 35.3 | 35.3 | 35.3 | gate-sel | 35.3 | 19.7 |
| mem:tfidf_text | 79.5 | 73.4 | 96.0 | 224.7 | 224.7 | 96.0 | 96.0 | 96.0 | gate-sel | 101.7 | 220.1 |
| mem:torch_train | 93.6 | 61.8 | 111.8 | 120.4 | 120.4 | 111.8 | 111.8 | 111.8 | gate-sel | 111.8 | 127.1 |

## O-11, decision-model half: re-selected by leave-one-of-the-7-unseen-out (Job pods)

| approach | seed | family mean [t 95%] | pod mean [family bootstrap] | worst |
|---|---|---|---|---|
| lofo-pool-jev | 1 | 57.2 [20.0, 94.5] | 53.4 [26.8, 87.4] | 112.3 |
| lofo-pool-rl | 1 | 50.4 [18.6, 82.3] | 46.6 [25.6, 73.0] | 106.7 |
| lofo-gate | 1 | 57.8 [22.7, 92.9] | 55.5 [31.5, 84.9] | 115.6 |
| lofo-router | 1 | 43.4 [17.5, 69.2] | 40.1 [25.2, 60.9] | 98.9 |
| lofo-rl-readout | 1 | 47.3 [18.1, 76.6] | 43.6 [25.5, 68.0] | 106.6 |
| lofo-jev-readout | 1 | 56.0 [19.7, 92.2] | 52.3 [24.6, 83.6] | 109.2 |
| lofo-any | 1 | 48.7 [19.6, 77.8] | 45.3 [26.4, 68.4] | 98.9 |
| static | 1 | 132.9 [75.0, 190.7] | 121.9 [75.1, 170.3] | 233.8 |
| rules | 1 | 54.4 [18.7, 90.0] | 54.1 [27.9, 87.6] | 117.4 |
| rules-sized | 1 | 45.6 [20.5, 70.8] | 43.5 [27.8, 62.4] | 99.2 |
| trees | 1 | 81.8 [21.8, 141.7] | 73.8 [30.1, 130.7] | 162.7 |
| trees-argmax | 1 | 145.1 [29.6, 260.6] | 129.8 [54.1, 234.8] | 362.5 |
| jev | 1 | 56.0 [19.7, 92.2] | 52.3 [24.3, 86.1] | 109.2 |
| jev-argmax | 1 | 77.5 [25.3, 129.7] | 74.5 [33.6, 120.8] | 174.3 |
| rl | 1 | 47.3 [18.1, 76.6] | 43.6 [24.4, 66.2] | 106.6 |
| rl-argmax | 1 | 53.4 [18.5, 88.2] | 50.9 [23.7, 82.9] | 110.9 |
| pool-jev | 1 | 67.5 [18.9, 116.2] | 61.0 [26.5, 105.6] | 131.4 |
| pool-jev-argmax | 1 | 97.9 [32.0, 163.7] | 89.3 [40.4, 150.8] | 195.5 |
| pool-rl | 1 | 59.6 [19.0, 100.2] | 53.6 [25.0, 89.4] | 108.5 |
| pool-rl-argmax | 1 | 95.1 [23.1, 167.2] | 84.2 [32.8, 147.5] | 177.8 |
| gate | 1 | 47.3 [18.1, 76.6] | 43.6 [25.1, 67.9] | 106.6 |
| router-gate | 1 | 43.4 [17.5, 69.2] | 40.1 [25.4, 61.2] | 98.9 |
| lofo-pool-jev | 2 | 52.3 [13.9, 90.6] | 48.3 [22.1, 86.2] | 123.9 |
| lofo-pool-rl | 2 | 50.7 [15.0, 86.5] | 46.3 [21.6, 75.5] | 111.2 |
| lofo-gate | 2 | 59.4 [20.3, 98.4] | 57.0 [30.2, 93.1] | 132.6 |
| lofo-router | 2 | 40.5 [17.7, 63.2] | 37.5 [23.3, 56.0] | 85.7 |
| lofo-rl-readout | 2 | 53.7 [14.6, 92.9] | 50.2 [22.9, 88.5] | 125.1 |
| lofo-jev-readout | 2 | 52.3 [13.9, 90.7] | 48.3 [21.8, 83.0] | 123.9 |
| lofo-any | 2 | 40.5 [17.7, 63.2] | 37.5 [23.3, 54.8] | 85.7 |
| static | 2 | 132.9 [75.0, 190.7] | 121.9 [76.8, 170.9] | 233.8 |
| rules | 2 | 54.4 [18.7, 90.0] | 54.1 [28.3, 88.9] | 117.4 |
| rules-sized | 2 | 45.6 [20.5, 70.8] | 43.5 [28.3, 62.5] | 99.2 |
| trees | 2 | 81.8 [21.8, 141.7] | 73.8 [32.1, 129.4] | 162.7 |
| trees-argmax | 2 | 145.1 [29.6, 260.6] | 129.8 [54.0, 235.5] | 362.5 |
| jev | 2 | 52.3 [13.9, 90.7] | 48.3 [22.2, 82.9] | 123.9 |
| jev-argmax | 2 | 77.9 [24.4, 131.4] | 73.1 [33.8, 125.7] | 180.2 |
| rl | 2 | 45.5 [17.8, 73.2] | 42.2 [22.6, 64.7] | 93.6 |
| rl-argmax | 2 | 55.8 [13.0, 98.7] | 51.5 [21.7, 91.7] | 125.1 |
| pool-jev | 2 | 61.7 [19.2, 104.2] | 56.3 [27.8, 97.2] | 134.7 |
| pool-jev-argmax | 2 | 92.9 [30.3, 155.4] | 85.4 [41.8, 145.6] | 195.6 |
| pool-rl | 2 | 61.0 [18.0, 104.0] | 55.1 [23.3, 94.5] | 118.2 |
| pool-rl-argmax | 2 | 93.2 [27.0, 159.5] | 83.5 [35.6, 144.0] | 180.8 |
| gate | 2 | 45.5 [17.8, 73.2] | 42.2 [22.4, 65.5] | 93.6 |
| router-gate | 2 | 40.5 [17.7, 63.2] | 37.5 [22.9, 54.7] | 85.7 |
| lofo-pool-jev | 3 | 75.0 [30.4, 119.7] | 69.1 [34.5, 108.4] | 137.4 |
| lofo-pool-rl | 3 | 51.0 [17.7, 84.2] | 47.7 [23.7, 78.3] | 107.5 |
| lofo-gate | 3 | 58.3 [22.3, 94.2] | 55.5 [30.2, 86.6] | 118.3 |
| lofo-router | 3 | 40.4 [15.8, 65.1] | 37.3 [24.0, 56.9] | 94.5 |
| lofo-rl-readout | 3 | 51.0 [19.0, 83.0] | 47.3 [24.0, 72.9] | 103.3 |
| lofo-jev-readout | 3 | 64.9 [31.2, 98.5] | 61.0 [34.0, 91.0] | 109.6 |
| lofo-any | 3 | 53.3 [17.1, 89.5] | 50.1 [26.0, 83.6] | 118.3 |
| static | 3 | 132.9 [75.0, 190.7] | 121.9 [76.3, 172.5] | 233.8 |
| rules | 3 | 54.4 [18.7, 90.0] | 54.1 [28.4, 87.3] | 117.4 |
| rules-sized | 3 | 45.6 [20.5, 70.8] | 43.5 [27.8, 62.5] | 99.2 |
| trees | 3 | 81.8 [21.8, 141.7] | 73.8 [32.4, 130.1] | 162.7 |
| trees-argmax | 3 | 145.1 [29.6, 260.6] | 129.8 [50.8, 234.4] | 362.5 |
| jev | 3 | 64.9 [31.2, 98.5] | 61.0 [35.1, 90.1] | 109.6 |
| jev-argmax | 3 | 88.8 [37.7, 139.9] | 86.1 [45.8, 134.8] | 185.6 |
| rl | 3 | 42.9 [15.0, 70.9] | 39.4 [23.8, 61.9] | 103.3 |
| rl-argmax | 3 | 48.5 [17.9, 79.1] | 45.5 [22.7, 72.7] | 90.3 |
| pool-jev | 3 | 69.0 [20.3, 117.7] | 62.5 [27.1, 107.0] | 137.3 |
| pool-jev-argmax | 3 | 111.1 [43.3, 179.0] | 101.7 [49.7, 161.1] | 196.7 |
| pool-rl | 3 | 73.0 [20.0, 126.0] | 65.6 [27.9, 112.5] | 144.4 |
| pool-rl-argmax | 3 | 130.9 [23.6, 238.2] | 116.0 [42.1, 214.4] | 337.4 |
| gate | 3 | 42.9 [15.0, 70.9] | 39.4 [23.5, 61.3] | 103.3 |
| router-gate | 3 | 40.4 [15.8, 65.1] | 37.3 [23.4, 57.5] | 94.5 |

Signals (AUROC, val vs unseen / test vs unseen): knn 0.999 / 0.999, knn-numeric 0.673 / 0.676, js 0.729 / 0.724, js-seeds 0.611 / 0.603


Seed 1, paired (a - b over the 7 unseen families, Job pods):

- rules-sized - lofo-any: -3.0 [-23.1, 17.0], sign-flip p 0.938, a better in 2/7; pod-weighted -1.8 [-22.5, 11.5]
- rules-sized - lofo-gate: -12.1 [-41.5, 17.3], sign-flip p 0.5, a better in 3/7; pod-weighted -12.0 [-40.6, 1.8]
- rules-sized - lofo-router: 2.3 [-6.6, 11.2], sign-flip p 0.594, a better in 2/7; pod-weighted 3.4 [-4.7, 11.2]
- rules-sized - gate: -1.7 [-15.2, 11.8], sign-flip p 0.641, a better in 4/7; pod-weighted -0.1 [-13.1, 11.5]
- rules-sized - rl: -1.7 [-15.2, 11.8], sign-flip p 0.641, a better in 4/7; pod-weighted -0.1 [-13.2, 12.0]
- lofo-gate - gate: 10.4 [-11.1, 32.0], sign-flip p 0.375, a better in 3/7; pod-weighted 11.9 [-3.1, 29.6]

Seed 1 chosen configurations per held-out family: cpu:duckdb_sql: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl; cpu:pyarrow_csv: any=pool-rl|w=0.4|t=0.3, gate=gate|pool-jev|rl-argmax|js|q=0.8, router=router|rl; gpu:knn_search: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl; gpu:llm_generate: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.7, router=router|rl; gpu:recsys_train: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl; mem:duckdb_sql: any=router-gate, gate=gate|pool-rl-argmax|rules-sized|knn|q=0.5, router=router|rl; mem:image_batch: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl


Seed 2, paired (a - b over the 7 unseen families, Job pods):

- rules-sized - lofo-any: 5.2 [-6.9, 17.3], sign-flip p 0.375, a better in 1/7; pod-weighted 6.0 [-5.5, 16.1]
- rules-sized - lofo-gate: -13.7 [-49.3, 21.9], sign-flip p 0.875, a better in 2/7; pod-weighted -13.4 [-46.7, 1.9]
- rules-sized - lofo-router: 5.2 [-6.9, 17.3], sign-flip p 0.375, a better in 1/7; pod-weighted 6.0 [-4.8, 16.3]
- rules-sized - gate: 0.1 [-17.5, 17.8], sign-flip p 0.922, a better in 2/7; pod-weighted 1.4 [-15.9, 15.6]
- rules-sized - rl: 0.1 [-17.5, 17.8], sign-flip p 0.922, a better in 2/7; pod-weighted 1.4 [-15.2, 15.5]
- lofo-gate - gate: 13.9 [-9.2, 36.9], sign-flip p 0.172, a better in 2/7; pod-weighted 14.8 [-0.7, 35.5]

Seed 2 chosen configurations per held-out family: cpu:duckdb_sql: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl; cpu:pyarrow_csv: any=router-gate, gate=gate|pool-jev|rl|js-seeds|q=0.7, router=router|rl; gpu:knn_search: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl; gpu:llm_generate: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl; gpu:recsys_train: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl; mem:duckdb_sql: any=router-gate, gate=gate|pool-rl-argmax|rules-sized|knn|q=0.5, router=router|rl; mem:image_batch: any=router-gate, gate=gate|pool-jev|rules-sized|js|q=0.5, router=router|rl


Seed 3, paired (a - b over the 7 unseen families, Job pods):

- rules-sized - lofo-any: -7.6 [-40.5, 25.2], sign-flip p 1, a better in 1/7; pod-weighted -6.6 [-41.3, 12.1]
- rules-sized - lofo-gate: -12.6 [-42.9, 17.7], sign-flip p 0.438, a better in 3/7; pod-weighted -12.0 [-41.0, 1.6]
- rules-sized - lofo-router: 5.2 [-1.6, 12.1], sign-flip p 0.125, a better in 1/7; pod-weighted 6.2 [0.3, 12.8]
- rules-sized - gate: 2.7 [-5.9, 11.3], sign-flip p 0.688, a better in 3/7; pod-weighted 4.1 [-2.1, 13.0]
- rules-sized - rl: 2.7 [-5.9, 11.3], sign-flip p 0.688, a better in 3/7; pod-weighted 4.1 [-2.2, 13.0]
- lofo-gate - gate: 15.3 [-13.9, 44.6], sign-flip p 0.5, a better in 0/7; pod-weighted 16.1 [0.0, 42.2]

Seed 3 chosen configurations per held-out family: cpu:duckdb_sql: any=router-gate, gate=gate|pool-rl-argmax|rl|knn|q=0.5, router=router|rl; cpu:pyarrow_csv: any=gate|pool-jev|rl-argmax|js|q=0.8, gate=gate|pool-jev|rl-argmax|js|q=0.8, router=router|rl; gpu:knn_search: any=router-gate, gate=gate|pool-rl-argmax|rl|knn|q=0.5, router=router|rl; gpu:llm_generate: any=router-gate, gate=gate|pool-rl-argmax|rl|knn|q=0.5, router=router|rl; gpu:recsys_train: any=router-gate, gate=gate|pool-rl-argmax|rl|knn|q=0.5, router=router|rl; mem:duckdb_sql: any=router-gate, gate=gate|pool-rl-argmax|rules-sized|knn|q=0.5, router=router|rl; mem:image_batch: any=pool-rl|w=0.1|t=0.3, gate=gate|pool-rl-argmax|rl|knn|q=0.5, router=router|rl


## O-10: per-task compressibility (Job pods, regret %)

| corpus | seed | split | rules-sized | rules | trees | RL | RL argmax | pool x RL argmax | gate | router | rules-sized cold / warm | gate cold / warm | rules-sized - gate [family bootstrap] | rules-sized - RL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none-0 | 1 | test | 44.6 | 49.3 | 16.8 | 19.6 | 13.5 | 14.5 | 15.3 | 19.2 | 85.2 / 16.9 | 22.1 / 9.7 | 29.3 [10.5, 60.5] | 25.0 [5.6, 56.2] |
| none-0 | 1 | ood | 43.5 | 54.1 | 73.8 | 43.6 | 50.9 | 107.3 | 43.6 | 40.1 | 74.2 / 16.9 | 66.9 / 23.4 | -0.1 [-12.7, 11.3] | -0.1 [-13.1, 11.5] |
| none-0 | 2 | test | 44.6 | 49.3 | 16.8 | 21.8 | 13.6 | 12.1 | 13.3 | 18.0 | 85.2 / 16.9 | 20.1 / 8.4 | 31.3 [11.3, 60.1] | 22.9 [3.6, 54.0] |
| none-0 | 2 | ood | 43.5 | 54.1 | 73.8 | 42.2 | 51.5 | 83.5 | 42.2 | 37.5 | 74.2 / 16.9 | 61.3 / 25.6 | 1.4 [-16.3, 15.8] | 1.4 [-15.3, 15.9] |
| none-0 | 3 | test | 44.6 | 49.3 | 16.8 | 22.7 | 13.1 | 17.5 | 18.4 | 20.7 | 85.2 / 16.9 | 26.4 / 12.0 | 26.3 [6.8, 55.2] | 22.0 [2.9, 53.1] |
| none-0 | 3 | ood | 43.5 | 54.1 | 73.8 | 39.4 | 45.5 | 116.0 | 39.4 | 37.3 | 74.2 / 16.9 | 60.9 / 20.8 | 4.1 [-2.1, 12.5] | 4.1 [-2.2, 12.8] |
| parquet-0 | 1 | test | 48.1 | 48.6 | 17.9 | 19.5 | 13.2 | 11.1 | 11.7 | 18.6 | 91.5 / 18.1 | 19.3 / 6.2 | 36.3 [15.8, 69.5] | 28.6 [8.1, 61.9] |
| parquet-0 | 1 | ood | 42.1 | 53.2 | 75.0 | 43.4 | 51.3 | 57.0 | 43.4 | 40.2 | 71.1 / 17.1 | 66.9 / 23.1 | -1.3 [-12.9, 8.3] | -1.3 [-13.2, 8.3] |
| parquet-0 | 2 | test | 48.1 | 48.6 | 17.9 | 21.5 | 13.0 | 13.4 | 14.2 | 19.1 | 91.5 / 18.1 | 20.2 / 9.1 | 33.8 [13.4, 65.3] | 26.6 [6.2, 57.8] |
| parquet-0 | 2 | ood | 42.1 | 53.2 | 75.0 | 41.9 | 51.7 | 92.3 | 41.9 | 37.6 | 71.1 / 17.1 | 61.3 / 25.2 | 0.2 [-15.9, 12.2] | 0.2 [-15.9, 12.8] |
| parquet-0 | 3 | test | 48.1 | 48.6 | 17.9 | 22.4 | 12.9 | 16.6 | 17.3 | 20.8 | 91.5 / 18.1 | 24.5 / 11.7 | 30.8 [10.8, 60.8] | 25.7 [5.8, 58.3] |
| parquet-0 | 3 | ood | 42.1 | 53.2 | 75.0 | 39.2 | 45.7 | 115.8 | 39.2 | 37.4 | 71.1 / 17.1 | 60.9 / 20.5 | 2.9 [-2.1, 9.1] | 2.9 [-2.3, 9.1] |
| parquet-1 | 1 | test | 48.4 | 48.7 | 17.3 | 19.4 | 13.1 | 15.0 | 15.5 | 19.7 | 92.0 / 18.8 | 22.0 / 10.4 | 32.8 [11.8, 65.7] | 29.0 [8.2, 59.6] |
| parquet-1 | 1 | ood | 43.8 | 52.9 | 77.8 | 43.3 | 51.2 | 108.5 | 43.3 | 41.8 | 71.0 / 20.2 | 66.8 / 23.0 | 0.4 [-12.9, 9.6] | 0.4 [-12.1, 9.5] |
| parquet-1 | 2 | test | 48.4 | 48.7 | 17.3 | 21.5 | 12.8 | 15.2 | 16.1 | 19.9 | 92.0 / 18.8 | 21.8 / 11.0 | 32.3 [11.5, 63.3] | 26.9 [5.8, 58.5] |
| parquet-1 | 2 | ood | 43.8 | 52.9 | 77.8 | 41.8 | 51.7 | 109.8 | 41.8 | 39.2 | 71.0 / 20.2 | 61.2 / 25.1 | 1.9 [-14.4, 12.9] | 1.9 [-14.0, 13.0] |
| parquet-1 | 3 | test | 48.4 | 48.7 | 17.3 | 22.4 | 12.9 | 14.3 | 15.3 | 20.2 | 92.0 / 18.8 | 22.9 / 9.3 | 33.1 [12.7, 65.1] | 26.0 [5.2, 57.7] |
| parquet-1 | 3 | ood | 43.8 | 52.9 | 77.8 | 39.2 | 45.6 | 108.0 | 39.2 | 39.0 | 71.0 / 20.2 | 60.8 / 20.4 | 4.6 [-2.1, 10.6] | 4.6 [-2.1, 10.7] |
| all-0 | 1 | test | 46.7 | 47.0 | 18.9 | 19.4 | 13.2 | 11.6 | 12.1 | 18.2 | 88.8 / 17.5 | 18.8 / 6.7 | 34.6 [14.8, 66.1] | 27.3 [7.3, 58.0] |
| all-0 | 1 | ood | 46.3 | 50.2 | 80.0 | 41.7 | 47.5 | 51.7 | 41.7 | 39.6 | 79.8 / 17.2 | 65.5 / 21.1 | 4.6 [-7.2, 15.1] | 4.6 [-8.6, 15.5] |
| all-0 | 2 | test | 46.7 | 47.0 | 18.9 | 21.3 | 12.0 | 13.8 | 14.6 | 18.9 | 88.8 / 17.5 | 20.4 / 9.4 | 32.1 [12.3, 62.5] | 25.4 [5.1, 57.7] |
| all-0 | 2 | ood | 46.3 | 50.2 | 80.0 | 40.4 | 48.1 | 88.5 | 40.4 | 37.1 | 79.8 / 17.2 | 59.9 / 23.4 | 5.9 [-9.6, 18.1] | 5.9 [-9.2, 18.1] |
| all-0 | 3 | test | 46.7 | 47.0 | 18.9 | 22.5 | 12.5 | 16.0 | 16.9 | 20.6 | 88.8 / 17.5 | 24.1 / 10.7 | 29.8 [9.9, 58.5] | 24.2 [4.3, 55.7] |
| all-0 | 3 | ood | 46.3 | 50.2 | 80.0 | 38.6 | 42.1 | 107.0 | 38.6 | 37.2 | 79.8 / 17.2 | 60.2 / 19.9 | 7.7 [-1.2, 16.5] | 7.7 [-1.2, 16.2] |

R^2 of log2(need) on log2(input bytes), Flyte CPU-node train rows: none-0 0.152 (unperturbed 0.152), parquet-0 0.069 (unperturbed 0.152), parquet-1 0.0696 (unperturbed 0.152), all-0 0.136 (unperturbed 0.152)

