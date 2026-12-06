# k8s-3: the pre-registered analysis

## Ordered tests (primary)

Population: 27 CPU-node new families, each from the fold that held it out; new-heldout/job, k8s-2, label tree.

| test | contrast | difference [95% family CI], sign-flip p | significant | confirmed |
|---|---|---|---|---|
| Q-A | k8s3:g9-trees - k8s3:rules-sized | -61.1 [-83.8, -39.6], p = 0.0000, 23/27 below 0; pod-weighted -61.1 | True | **yes** |
| Q-B | k8s3:gbt-dist|joint-emp - k8s2:gbt-dist-v3|joint-emp | -27.9 [-41.4, -16.1], p = 0.0000, 24/27 below 0; pod-weighted -27.9 | True | **yes** |
| Q-C | k8s3:jev-pointer|joint-emp - k8s2:jev-pointer|joint-emp | -10.6 [-19.6, -4.0], p = 0.0012, 22/27 below 0; pod-weighted -10.7 | True | **yes** |

Secondary contrasts (same population; never gating):

| contrast | difference |
|---|---|
| k8s3:g9-trees - k8s2:g9-trees-v3 | +0.8 [-3.5, +6.6], p = 0.8650, 14/27 below 0; pod-weighted +0.8 |
| k8s3:g9-trees - k8s2:g9-trees | +1.9 [-2.5, +7.6], p = 0.5879, 14/27 below 0; pod-weighted +1.9 |
| k8s3:gbt-dist-rm|joint-emp - k8s2:gbt-dist-v3|joint-emp | -28.2 [-42.6, -15.8], p = 0.0000, 24/27 below 0; pod-weighted -28.2 |
| k8s3:gbt-dist-rm|joint-emp - k8s3:gbt-dist|joint-emp | -0.3 [-1.8, +1.0], p = 0.6856, 11/27 below 0; pod-weighted -0.3 |
| k8s3:g9-trees-rm - k8s3:rules-sized | -63.8 [-86.5, -42.4], p = 0.0000, 24/27 below 0; pod-weighted -63.8 |
| k8s3:g9-trees-rm - k8s3:g9-trees | -2.7 [-6.5, -0.2], p = 0.0082, 15/27 below 0; pod-weighted -2.7 |
| k8s3:jev-pointer|joint-emp@k2tab - k8s2:jev-pointer|joint-emp | -10.6 [-19.7, -3.8], p = 0.0019, 21/27 below 0; pod-weighted -10.6 |
| k8s3:gbt-dist|joint-emp@k2tab - k8s2:gbt-dist-v3|joint-emp | -27.5 [-41.1, -15.7], p = 0.0000, 24/27 below 0; pod-weighted -27.5 |
| k8s3:rules-sized - k8s2:rules-sized | +0.0 [+0.0, +0.0], p = 1.0000, 0/27 below 0; pod-weighted +0.0 |
| k8s3:gbt-dist - k8s2:gbt-dist-v3 | -84.6 [-114.8, -56.4], p = 0.0000, 27/27 below 0; pod-weighted -84.6 |
| k8s3:jev-pointer - k8s2:jev-pointer | -84.8 [-116.2, -56.4], p = 0.0000, 25/27 below 0; pod-weighted -84.8 |
| k8s3:pool-jev-pointer|joint-emp - k8s2:pool-jev-pointer|joint-emp | -1.1 [-3.9, +1.7], p = 0.4777, 14/27 below 0; pod-weighted -1.1 |
| k8s3:gate-rl-pointer - k8s2:gate-rl-pointer | -91.7 [-128.3, -58.4], p = 0.0000, 24/27 below 0; pod-weighted -91.7 |
| k8s3:rl-pointer-argmax - k8s2:rl-pointer-argmax | -104.8 [-141.9, -71.0], p = 0.0000, 25/27 below 0; pod-weighted -104.8 |
| k8s3:jev-pointer|joint-emp - k8s3:rules-sized | -66.7 [-92.2, -42.5], p = 0.0000, 23/27 below 0; pod-weighted -66.7 |
| k8s3:gbt-dist|joint-emp - k8s3:rules-sized | -63.8 [-88.1, -40.9], p = 0.0000, 23/27 below 0; pod-weighted -63.8 |
| k8s3:pool-jev-pointer|joint-emp - k8s3:rules-sized | -66.8 [-91.6, -43.5], p = 0.0000, 25/27 below 0; pod-weighted -66.8 |
| k8s2:g9-trees - k8s2:rules-sized | -63.0 [-87.0, -40.0], p = 0.0000, 24/27 below 0; pod-weighted -63.0 |
| k8s2:g9-trees-v3 - k8s2:rules-sized | -61.9 [-85.2, -39.5], p = 0.0000, 24/27 below 0; pod-weighted -61.9 |

## Sensitivity and the GPU stratum (ordered tests, reported only)

| stratum, calibration, label, pods | Q-A | Q-B | Q-C |
|---|---|---|---|
| gpu | k8s-2 | tree | job | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -1.8 [-5.5, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -1.9 |
| cpu | k8s-2 | tree | flyte | -61.5 [-86.0, -38.3], p = 0.0000, 23/27 below 0; pod-weighted -61.5 | -25.4 [-39.4, -13.8], p = 0.0000, 23/27 below 0; pod-weighted -25.4 | -12.5 [-22.8, -4.5], p = 0.0024, 21/27 below 0; pod-weighted -12.5 |
| gpu | k8s-2 | tree | flyte | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -0.4 [-1.1, +0.0], p = 0.5000, 2/6 below 0; pod-weighted -0.4 |
| cpu | k8s-2 | tree | all | -61.3 [-84.9, -39.0], p = 0.0000, 23/27 below 0; pod-weighted -61.3 | -26.7 [-40.2, -15.0], p = 0.0000, 24/27 below 0; pod-weighted -26.7 | -11.6 [-21.1, -4.4], p = 0.0016, 22/27 below 0; pod-weighted -11.6 |
| gpu | k8s-2 | tree | all | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -1.1 [-3.3, +0.0], p = 0.5000, 2/6 below 0; pod-weighted -1.2 |
| cpu | k8s-2 | tree | job-first | -69.3 [-98.8, -41.3], p = 0.0000, 23/27 below 0; pod-weighted -69.3 | -37.2 [-59.5, -19.0], p = 0.0000, 24/27 below 0; pod-weighted -37.2 | -12.1 [-23.1, -3.6], p = 0.0094, 20/27 below 0; pod-weighted -12.1 |
| gpu | k8s-2 | tree | job-first | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -3.7 [-11.0, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -3.9 |
| cpu | k8s-2 | ru_maxrss | job | -49.7 [-72.9, -28.8], p = 0.0000, 23/27 below 0; pod-weighted -49.6 | -24.2 [-38.1, -12.1], p = 0.0001, 22/27 below 0; pod-weighted -24.2 | -8.8 [-17.8, -2.6], p = 0.0060, 21/27 below 0; pod-weighted -8.8 |
| gpu | k8s-2 | ru_maxrss | job | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -1.8 [-5.5, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -1.9 |
| cpu | k8s-2 | ru_maxrss | flyte | -49.2 [-74.3, -26.6], p = 0.0001, 23/27 below 0; pod-weighted -49.2 | -22.4 [-36.6, -10.7], p = 0.0001, 21/27 below 0; pod-weighted -22.5 | -9.3 [-19.1, -2.1], p = 0.0143, 20/27 below 0; pod-weighted -9.3 |
| gpu | k8s-2 | ru_maxrss | flyte | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -0.4 [-1.1, +0.0], p = 0.5000, 2/6 below 0; pod-weighted -0.4 |
| cpu | k8s-2 | ru_maxrss | all | -49.4 [-73.6, -27.8], p = 0.0000, 23/27 below 0; pod-weighted -49.4 | -23.3 [-37.2, -11.5], p = 0.0001, 22/27 below 0; pod-weighted -23.3 | -9.1 [-18.4, -2.4], p = 0.0091, 21/27 below 0; pod-weighted -9.1 |
| gpu | k8s-2 | ru_maxrss | all | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -1.1 [-3.3, +0.0], p = 0.5000, 2/6 below 0; pod-weighted -1.2 |
| cpu | k8s-2 | ru_maxrss | job-first | -57.4 [-87.7, -29.5], p = 0.0002, 23/27 below 0; pod-weighted -57.4 | -33.3 [-55.6, -14.7], p = 0.0005, 22/27 below 0; pod-weighted -33.3 | -10.6 [-21.8, -2.2], p = 0.0243, 20/27 below 0; pod-weighted -10.6 |
| gpu | k8s-2 | ru_maxrss | job-first | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -3.7 [-11.0, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -3.9 |
| cpu | rt-k8sval-3 | tree | job | -50.6 [-71.9, -30.6], p = 0.0000, 23/27 below 0; pod-weighted -50.6 | -28.4 [-41.5, -16.6], p = 0.0000, 23/27 below 0; pod-weighted -28.4 | -9.7 [-18.7, -2.9], p = 0.0065, 21/27 below 0; pod-weighted -9.7 |
| gpu | rt-k8sval-3 | tree | job | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -1.8 [-5.5, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -1.9 |
| cpu | rt-k8sval-3 | tree | flyte | -49.8 [-72.9, -27.7], p = 0.0002, 23/27 below 0; pod-weighted -49.8 | -24.2 [-36.3, -13.4], p = 0.0000, 21/27 below 0; pod-weighted -24.2 | -11.2 [-21.7, -3.1], p = 0.0098, 21/27 below 0; pod-weighted -11.2 |
| gpu | rt-k8sval-3 | tree | flyte | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -0.4 [-1.1, +0.0], p = 0.5000, 2/6 below 0; pod-weighted -0.4 |
| cpu | rt-k8sval-3 | tree | all | -50.2 [-72.4, -29.3], p = 0.0001, 23/27 below 0; pod-weighted -50.2 | -26.3 [-38.9, -15.1], p = 0.0000, 23/27 below 0; pod-weighted -26.3 | -10.5 [-20.2, -3.0], p = 0.0072, 22/27 below 0; pod-weighted -10.5 |
| gpu | rt-k8sval-3 | tree | all | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -1.1 [-3.3, +0.0], p = 0.5000, 2/6 below 0; pod-weighted -1.2 |
| cpu | rt-k8sval-3 | tree | job-first | -55.1 [-82.5, -28.4], p = 0.0005, 22/27 below 0; pod-weighted -55.1 | -40.2 [-62.8, -20.8], p = 0.0000, 22/27 below 0; pod-weighted -40.2 | -10.4 [-22.2, -0.9], p = 0.0585, 20/27 below 0; pod-weighted -10.4 |
| gpu | rt-k8sval-3 | tree | job-first | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -3.7 [-11.0, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -3.9 |
| cpu | rt-k8sval-3 | ru_maxrss | job | -40.6 [-62.5, -20.9], p = 0.0003, 23/27 below 0; pod-weighted -40.6 | -25.4 [-38.8, -13.4], p = 0.0001, 21/27 below 0; pod-weighted -25.4 | -8.2 [-17.2, -1.7], p = 0.0197, 20/27 below 0; pod-weighted -8.2 |
| gpu | rt-k8sval-3 | ru_maxrss | job | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -1.8 [-5.5, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -1.9 |
| cpu | rt-k8sval-3 | ru_maxrss | flyte | -39.6 [-63.3, -18.0], p = 0.0017, 23/27 below 0; pod-weighted -39.6 | -21.8 [-34.2, -11.0], p = 0.0002, 20/27 below 0; pod-weighted -21.8 | -8.5 [-18.6, -1.1], p = 0.0400, 20/27 below 0; pod-weighted -8.5 |
| gpu | rt-k8sval-3 | ru_maxrss | flyte | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -0.4 [-1.1, +0.0], p = 0.5000, 2/6 below 0; pod-weighted -0.4 |
| cpu | rt-k8sval-3 | ru_maxrss | all | -40.1 [-62.9, -19.4], p = 0.0008, 23/27 below 0; pod-weighted -40.1 | -23.6 [-36.4, -12.3], p = 0.0001, 21/27 below 0; pod-weighted -23.6 | -8.3 [-17.9, -1.4], p = 0.0266, 21/27 below 0; pod-weighted -8.3 |
| gpu | rt-k8sval-3 | ru_maxrss | all | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -0.1 [-0.3, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -0.1 | -1.1 [-3.3, +0.0], p = 0.5000, 2/6 below 0; pod-weighted -1.2 |
| cpu | rt-k8sval-3 | ru_maxrss | job-first | -44.9 [-73.4, -18.2], p = 0.0039, 21/27 below 0; pod-weighted -44.9 | -37.1 [-59.7, -17.5], p = 0.0002, 21/27 below 0; pod-weighted -37.1 | -9.3 [-21.0, +0.0], p = 0.0941, 20/27 below 0; pod-weighted -9.3 |
| gpu | rt-k8sval-3 | ru_maxrss | job-first | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | +0.0 [+0.0, +0.0], p = 1.0000, 0/6 below 0; pod-weighted +0.0 | -3.7 [-11.0, +0.0], p = 1.0000, 1/6 below 0; pod-weighted -3.9 |

## Leaderboard: k8s-2 | tree | k8s2-test/job (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s2:pool-jev-pointer|joint-emp | 6.6 | 26.3 | 2.7 | 7.6 | 15285 | 26 |
| k8s2:g9-trees | 6.9 | 19.9 | 2.0 | 8.1 | 15285 | 26 |
| k8s2:g9-trees-v3 | 7.1 | 20.0 | 1.9 | 8.3 | 15285 | 26 |
| k8s2:gbt-dist|joint-emp | 7.2 | 19.6 | 2.1 | 8.2 | 15285 | 26 |
| k8s2:gbt-dist-v3|joint-emp | 7.3 | 19.1 | 2.1 | 8.3 | 15285 | 26 |
| k8s3:pool-jev-pointer|joint-emp | 7.8 | 27.4 | 2.9 | 8.9 | 15285 | 26 |
| k8s3:g9-trees | 7.8 | 19.4 | 2.0 | 8.8 | 15285 | 26 |
| k8s3:g9-trees-rm | 7.9 | 19.4 | 1.9 | 9.0 | 15285 | 26 |
| k8s3:gbt-dist|joint-emp@k2tab | 8.3 | 19.8 | 2.3 | 9.3 | 15285 | 26 |
| k8s3:gbt-dist|joint-emp | 8.3 | 19.8 | 2.3 | 9.3 | 15285 | 26 |
| k8s3:gbt-dist-rm|joint-emp | 8.5 | 20.8 | 2.3 | 9.6 | 15285 | 26 |
| k8s2:jev-pointer|joint-emp | 9.2 | 39.7 | 3.3 | 11.1 | 15285 | 26 |
| k8s3:jev-pointer|joint-emp@k2tab | 10.5 | 42.9 | 3.7 | 12.5 | 15285 | 26 |
| k8s3:jev-pointer|joint-emp | 10.5 | 42.9 | 3.7 | 12.6 | 15285 | 26 |
| k8s3:pool-jev-pointer | 13.1 | 32.8 | 4.7 | 14.2 | 15285 | 26 |
| k8s3:rl-pointer|joint-emp | 13.2 | 48.6 | 3.8 | 15.4 | 15285 | 26 |
| k8s2:gate-rl-pointer | 13.4 | 21.9 | 4.6 | 14.5 | 15285 | 26 |
| k8s2:rl-pointer-argmax | 13.5 | 38.0 | 5.2 | 15.4 | 15285 | 26 |
| k8s3:rl-pointer-argmax | 14.9 | 43.0 | 5.6 | 16.9 | 15285 | 26 |
| k8s3:pool-rl-pointer | 15.8 | 36.5 | 4.4 | 16.3 | 15285 | 26 |
| k8s3:gate-rl-pointer | 16.0 | 18.8 | 5.0 | 16.2 | 15285 | 26 |
| k8s3:pool-rl-pointer-argmax | 16.3 | 18.4 | 5.4 | 16.5 | 15285 | 26 |
| k8s2:gbt-dist-v3 | 16.7 | 33.8 | 4.8 | 17.4 | 15285 | 26 |
| k8s2:gbt-dist | 16.8 | 33.2 | 4.6 | 17.4 | 15285 | 26 |
| k8s3:gbt-dist-rm | 17.8 | 34.2 | 4.9 | 18.4 | 15285 | 26 |
| k8s2:jev-pointer | 17.9 | 42.3 | 4.7 | 20.7 | 15285 | 26 |
| k8s3:gbt-dist | 18.3 | 34.3 | 5.0 | 18.8 | 15285 | 26 |
| k8s3:jev-pointer | 19.4 | 47.6 | 6.6 | 21.4 | 15285 | 26 |
| k8s3:rl-pointer | 22.0 | 56.7 | 4.9 | 24.2 | 15285 | 26 |
| k8s3:pool-jev-pointer-argmax | 24.1 | 19.1 | 7.8 | 23.8 | 15285 | 26 |
| k8s3:jev-pointer-argmax | 40.2 | 45.0 | 13.2 | 41.8 | 15285 | 26 |
| k8s2:rules-sized | 44.6 | 62.5 | 7.2 | 47.0 | 15285 | 26 |
| k8s3:rules-sized | 44.6 | 62.5 | 7.2 | 47.0 | 15285 | 26 |
| k8s3:rules | 47.9 | 62.7 | 8.2 | 50.8 | 15285 | 26 |
| k8s2:rules | 49.3 | 63.5 | 9.0 | 51.6 | 15285 | 26 |
| k8s3:static | 91.7 | 192.2 | 26.6 | 101.5 | 15285 | 26 |
| k8s2:static | 98.0 | 194.5 | 28.6 | 106.9 | 15285 | 26 |

## Leaderboard: k8s-2 | tree | k8s2-test/flyte (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s2:pool-jev-pointer|joint-emp | 5.8 | 26.5 | 2.7 | 7.0 | 15285 | 26 |
| k8s2:g9-trees | 6.1 | 18.6 | 1.7 | 7.3 | 15285 | 26 |
| k8s2:g9-trees-v3 | 6.5 | 19.1 | 1.9 | 7.6 | 15285 | 26 |
| k8s2:gbt-dist|joint-emp | 6.5 | 19.5 | 2.0 | 7.7 | 15285 | 26 |
| k8s2:gbt-dist-v3|joint-emp | 6.7 | 19.2 | 2.1 | 7.8 | 15285 | 26 |
| k8s3:g9-trees-rm | 7.0 | 19.2 | 1.7 | 8.1 | 15285 | 26 |
| k8s3:g9-trees | 7.1 | 19.3 | 1.9 | 8.2 | 15285 | 26 |
| k8s3:pool-jev-pointer|joint-emp | 7.1 | 27.4 | 2.9 | 8.3 | 15285 | 26 |
| k8s3:gbt-dist|joint-emp | 7.4 | 19.6 | 2.2 | 8.6 | 15285 | 26 |
| k8s3:gbt-dist|joint-emp@k2tab | 7.5 | 19.6 | 2.2 | 8.6 | 15285 | 26 |
| k8s3:gbt-dist-rm|joint-emp | 7.8 | 20.9 | 2.1 | 9.0 | 15285 | 26 |
| k8s2:jev-pointer|joint-emp | 8.5 | 38.8 | 3.2 | 10.6 | 15285 | 26 |
| k8s3:jev-pointer|joint-emp@k2tab | 9.7 | 43.4 | 3.7 | 11.9 | 15285 | 26 |
| k8s3:jev-pointer|joint-emp | 9.7 | 43.4 | 3.7 | 11.9 | 15285 | 26 |
| k8s3:rl-pointer|joint-emp | 11.8 | 47.4 | 3.8 | 14.1 | 15285 | 26 |
| k8s2:gate-rl-pointer | 12.7 | 20.0 | 4.6 | 13.4 | 15285 | 26 |
| k8s3:pool-jev-pointer | 12.9 | 33.6 | 5.0 | 14.0 | 15285 | 26 |
| k8s2:rl-pointer-argmax | 13.6 | 37.4 | 5.7 | 15.5 | 15285 | 26 |
| k8s3:rl-pointer-argmax | 13.8 | 42.2 | 5.2 | 15.9 | 15285 | 26 |
| k8s3:gate-rl-pointer | 14.7 | 18.0 | 4.8 | 14.9 | 15285 | 26 |
| k8s3:pool-rl-pointer-argmax | 15.1 | 17.8 | 5.3 | 15.2 | 15285 | 26 |
| k8s2:jev-pointer | 16.4 | 41.2 | 4.7 | 19.0 | 15285 | 26 |
| k8s3:jev-pointer | 17.6 | 48.8 | 6.5 | 19.8 | 15285 | 26 |
| k8s2:gbt-dist-v3 | 19.3 | 34.5 | 4.7 | 19.4 | 15285 | 26 |
| k8s3:pool-rl-pointer | 19.6 | 37.7 | 4.6 | 19.5 | 15285 | 26 |
| k8s2:gbt-dist | 19.8 | 34.1 | 4.6 | 19.7 | 15285 | 26 |
| k8s3:gbt-dist-rm | 21.2 | 35.0 | 5.0 | 21.0 | 15285 | 26 |
| k8s3:gbt-dist | 21.6 | 35.2 | 5.1 | 21.4 | 15285 | 26 |
| k8s3:pool-jev-pointer-argmax | 23.3 | 19.6 | 7.8 | 23.1 | 15285 | 26 |
| k8s3:rl-pointer | 25.9 | 57.8 | 4.8 | 27.5 | 15285 | 26 |
| k8s3:jev-pointer-argmax | 39.1 | 44.4 | 13.3 | 40.7 | 15285 | 26 |
| k8s2:rules-sized | 43.8 | 62.2 | 6.9 | 46.6 | 15285 | 26 |
| k8s3:rules-sized | 43.8 | 62.2 | 6.9 | 46.6 | 15285 | 26 |
| k8s3:rules | 47.1 | 62.1 | 7.7 | 50.6 | 15285 | 26 |
| k8s2:rules | 47.8 | 62.7 | 8.3 | 50.9 | 15285 | 26 |
| k8s3:static | 94.3 | 194.5 | 26.2 | 104.1 | 15285 | 26 |
| k8s2:static | 100.2 | 196.7 | 28.1 | 109.1 | 15285 | 26 |

## Leaderboard: k8s-2 | tree | k8s2-test/all (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s2:pool-jev-pointer|joint-emp | 6.2 | 26.4 | 2.7 | 7.3 | 30570 | 26 |
| k8s2:g9-trees | 6.5 | 19.3 | 1.8 | 7.7 | 30570 | 26 |
| k8s2:g9-trees-v3 | 6.8 | 19.6 | 1.9 | 7.9 | 30570 | 26 |
| k8s2:gbt-dist|joint-emp | 6.9 | 19.5 | 2.0 | 8.0 | 30570 | 26 |
| k8s2:gbt-dist-v3|joint-emp | 7.0 | 19.1 | 2.1 | 8.0 | 30570 | 26 |
| k8s3:pool-jev-pointer|joint-emp | 7.4 | 27.4 | 2.9 | 8.6 | 30570 | 26 |
| k8s3:g9-trees | 7.4 | 19.4 | 1.9 | 8.5 | 30570 | 26 |
| k8s3:g9-trees-rm | 7.5 | 19.3 | 1.8 | 8.5 | 30570 | 26 |
| k8s3:gbt-dist|joint-emp | 7.9 | 19.7 | 2.2 | 8.9 | 30570 | 26 |
| k8s3:gbt-dist|joint-emp@k2tab | 7.9 | 19.7 | 2.2 | 8.9 | 30570 | 26 |
| k8s3:gbt-dist-rm|joint-emp | 8.2 | 20.9 | 2.2 | 9.3 | 30570 | 26 |
| k8s2:jev-pointer|joint-emp | 8.8 | 39.2 | 3.3 | 10.9 | 30570 | 26 |
| k8s3:jev-pointer|joint-emp@k2tab | 10.1 | 43.1 | 3.7 | 12.2 | 30570 | 26 |
| k8s3:jev-pointer|joint-emp | 10.1 | 43.1 | 3.7 | 12.2 | 30570 | 26 |
| k8s3:rl-pointer|joint-emp | 12.5 | 48.0 | 3.8 | 14.8 | 30570 | 26 |
| k8s3:pool-jev-pointer | 13.0 | 33.2 | 4.9 | 14.1 | 30570 | 26 |
| k8s2:gate-rl-pointer | 13.0 | 20.9 | 4.6 | 13.9 | 30570 | 26 |
| k8s2:rl-pointer-argmax | 13.5 | 37.7 | 5.5 | 15.4 | 30570 | 26 |
| k8s3:rl-pointer-argmax | 14.4 | 42.6 | 5.4 | 16.4 | 30570 | 26 |
| k8s3:gate-rl-pointer | 15.3 | 18.4 | 4.9 | 15.5 | 30570 | 26 |
| k8s3:pool-rl-pointer-argmax | 15.7 | 18.1 | 5.4 | 15.8 | 30570 | 26 |
| k8s2:jev-pointer | 17.1 | 41.8 | 4.7 | 19.9 | 30570 | 26 |
| k8s3:pool-rl-pointer | 17.7 | 37.1 | 4.5 | 17.9 | 30570 | 26 |
| k8s2:gbt-dist-v3 | 18.0 | 34.1 | 4.8 | 18.4 | 30570 | 26 |
| k8s2:gbt-dist | 18.3 | 33.6 | 4.6 | 18.5 | 30570 | 26 |
| k8s3:jev-pointer | 18.5 | 48.1 | 6.5 | 20.6 | 30570 | 26 |
| k8s3:gbt-dist-rm | 19.5 | 34.6 | 4.9 | 19.7 | 30570 | 26 |
| k8s3:gbt-dist | 19.9 | 34.8 | 5.0 | 20.1 | 30570 | 26 |
| k8s3:pool-jev-pointer-argmax | 23.7 | 19.4 | 7.8 | 23.4 | 30570 | 26 |
| k8s3:rl-pointer | 24.0 | 57.2 | 4.9 | 25.9 | 30570 | 26 |
| k8s3:jev-pointer-argmax | 39.7 | 44.7 | 13.3 | 41.3 | 30570 | 26 |
| k8s2:rules-sized | 44.2 | 62.4 | 7.0 | 46.8 | 30570 | 26 |
| k8s3:rules-sized | 44.2 | 62.4 | 7.0 | 46.8 | 30570 | 26 |
| k8s3:rules | 47.5 | 62.4 | 8.0 | 50.7 | 30570 | 26 |
| k8s2:rules | 48.6 | 63.1 | 8.7 | 51.3 | 30570 | 26 |
| k8s3:static | 93.0 | 193.3 | 26.4 | 102.8 | 30570 | 26 |
| k8s2:static | 99.1 | 195.6 | 28.3 | 108.0 | 30570 | 26 |

## Leaderboard: k8s-2 | tree | k8s2-ood/job (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s2:pool-jev-pointer|joint-emp | 28.8 | 99.0 | 8.4 | 33.2 | 19248 | 7 |
| k8s3:jev-pointer|joint-emp | 29.7 | 113.5 | 10.2 | 33.5 | 19248 | 7 |
| k8s3:jev-pointer|joint-emp@k2tab | 29.8 | 113.6 | 10.2 | 33.6 | 19248 | 7 |
| k8s3:pool-jev-pointer|joint-emp | 31.2 | 80.8 | 7.1 | 36.3 | 19248 | 7 |
| k8s3:rl-pointer|joint-emp | 31.9 | 125.7 | 10.3 | 36.0 | 19248 | 7 |
| k8s2:jev-pointer|joint-emp | 32.1 | 133.7 | 10.1 | 36.7 | 19248 | 7 |
| k8s3:g9-trees-rm | 32.1 | 104.2 | 7.4 | 36.2 | 19248 | 7 |
| k8s2:g9-trees | 32.1 | 107.8 | 7.4 | 35.9 | 19248 | 7 |
| k8s2:g9-trees-v3 | 32.3 | 108.0 | 7.4 | 36.0 | 19248 | 7 |
| k8s3:g9-trees | 32.3 | 104.3 | 7.3 | 36.1 | 19248 | 7 |
| k8s3:gate-rl-pointer | 39.7 | 116.2 | 12.0 | 43.3 | 19248 | 7 |
| k8s3:rl-pointer | 39.7 | 116.2 | 12.0 | 43.3 | 19248 | 7 |
| k8s2:gate-rl-pointer | 43.3 | 142.9 | 15.4 | 47.1 | 19248 | 7 |
| k8s2:rules-sized | 43.5 | 132.9 | 10.3 | 45.6 | 19248 | 7 |
| k8s3:rules-sized | 43.5 | 132.9 | 10.3 | 45.6 | 19248 | 7 |
| k8s3:rl-pointer-argmax | 43.9 | 105.7 | 16.1 | 47.6 | 19248 | 7 |
| k8s3:jev-pointer | 46.9 | 112.0 | 18.6 | 49.7 | 19248 | 7 |
| k8s3:pool-jev-pointer | 49.1 | 77.3 | 12.9 | 53.6 | 19248 | 7 |
| k8s2:rl-pointer-argmax | 50.9 | 114.0 | 20.7 | 53.3 | 19248 | 7 |
| k8s3:rules | 51.6 | 134.9 | 13.2 | 52.3 | 19248 | 7 |
| k8s2:jev-pointer | 52.3 | 127.5 | 20.3 | 56.0 | 19248 | 7 |
| k8s2:rules | 54.1 | 135.3 | 14.0 | 54.4 | 19248 | 7 |
| k8s3:pool-rl-pointer | 54.9 | 86.3 | 9.5 | 63.1 | 19248 | 7 |
| k8s2:gbt-dist|joint-emp | 60.1 | 101.1 | 3.3 | 73.1 | 19248 | 7 |
| k8s2:gbt-dist-v3|joint-emp | 60.1 | 101.1 | 3.4 | 72.9 | 19248 | 7 |
| k8s2:gbt-dist | 73.8 | 86.9 | 16.6 | 81.8 | 19248 | 7 |
| k8s2:gbt-dist-v3 | 75.9 | 87.9 | 17.9 | 84.0 | 19248 | 7 |
| k8s3:pool-rl-pointer-argmax | 76.1 | 92.3 | 13.5 | 86.8 | 19248 | 7 |
| k8s3:jev-pointer-argmax | 76.7 | 96.5 | 23.4 | 80.7 | 19248 | 7 |
| k8s3:pool-jev-pointer-argmax | 79.9 | 88.3 | 18.6 | 86.5 | 19248 | 7 |
| k8s3:gbt-dist-rm | 85.1 | 101.8 | 9.6 | 98.3 | 19248 | 7 |
| k8s3:gbt-dist | 88.1 | 106.7 | 8.9 | 102.3 | 19248 | 7 |
| k8s3:gbt-dist-rm|joint-emp | 95.6 | 149.0 | 3.2 | 118.9 | 19248 | 7 |
| k8s3:static | 115.9 | 278.9 | 42.2 | 128.1 | 19248 | 7 |
| k8s2:static | 121.9 | 279.9 | 44.2 | 132.9 | 19248 | 7 |
| k8s3:gbt-dist|joint-emp | 122.1 | 186.0 | 3.2 | 151.9 | 19248 | 7 |
| k8s3:gbt-dist|joint-emp@k2tab | 122.4 | 186.2 | 3.2 | 152.3 | 19248 | 7 |

## Leaderboard: k8s-2 | tree | k8s2-ood/flyte (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s2:pool-jev-pointer|joint-emp | 28.3 | 91.9 | 8.2 | 32.3 | 19248 | 7 |
| k8s3:jev-pointer|joint-emp | 30.4 | 116.4 | 10.7 | 34.3 | 19248 | 7 |
| k8s3:jev-pointer|joint-emp@k2tab | 30.6 | 116.5 | 10.7 | 34.5 | 19248 | 7 |
| k8s3:pool-jev-pointer|joint-emp | 31.4 | 81.4 | 7.3 | 36.4 | 19248 | 7 |
| k8s3:rl-pointer|joint-emp | 31.8 | 127.5 | 10.7 | 36.1 | 19248 | 7 |
| k8s2:jev-pointer|joint-emp | 31.8 | 120.0 | 10.1 | 35.8 | 19248 | 7 |
| k8s3:g9-trees | 32.7 | 104.8 | 7.3 | 36.4 | 19248 | 7 |
| k8s3:g9-trees-rm | 32.8 | 104.6 | 7.4 | 36.8 | 19248 | 7 |
| k8s2:g9-trees | 33.1 | 108.5 | 7.4 | 36.7 | 19248 | 7 |
| k8s2:g9-trees-v3 | 33.4 | 108.5 | 7.4 | 37.0 | 19248 | 7 |
| k8s3:gate-rl-pointer | 43.0 | 120.1 | 12.8 | 46.2 | 19248 | 7 |
| k8s3:rl-pointer | 43.0 | 120.1 | 12.8 | 46.2 | 19248 | 7 |
| k8s2:gate-rl-pointer | 44.3 | 135.2 | 16.6 | 47.5 | 19248 | 7 |
| k8s3:rl-pointer-argmax | 45.4 | 107.5 | 17.1 | 49.4 | 19248 | 7 |
| k8s2:rules-sized | 45.8 | 133.6 | 10.3 | 47.4 | 19248 | 7 |
| k8s3:rules-sized | 45.8 | 133.6 | 10.3 | 47.4 | 19248 | 7 |
| k8s2:jev-pointer | 47.4 | 117.1 | 19.4 | 50.4 | 19248 | 7 |
| k8s3:jev-pointer | 47.8 | 112.8 | 20.2 | 50.9 | 19248 | 7 |
| k8s3:pool-rl-pointer | 48.1 | 80.9 | 9.9 | 54.7 | 19248 | 7 |
| k8s3:pool-jev-pointer | 49.1 | 77.5 | 13.3 | 54.2 | 19248 | 7 |
| k8s3:rules | 50.5 | 134.9 | 12.1 | 51.4 | 19248 | 7 |
| k8s2:rl-pointer-argmax | 50.7 | 108.1 | 21.0 | 52.9 | 19248 | 7 |
| k8s2:rules | 52.7 | 135.2 | 12.8 | 53.2 | 19248 | 7 |
| k8s2:gbt-dist|joint-emp | 60.5 | 101.6 | 3.4 | 73.3 | 19248 | 7 |
| k8s2:gbt-dist-v3|joint-emp | 60.8 | 101.7 | 3.6 | 73.5 | 19248 | 7 |
| k8s3:pool-rl-pointer-argmax | 71.4 | 90.5 | 13.4 | 81.3 | 19248 | 7 |
| k8s2:gbt-dist | 73.9 | 87.5 | 16.9 | 82.0 | 19248 | 7 |
| k8s2:gbt-dist-v3 | 75.6 | 88.0 | 17.8 | 83.8 | 19248 | 7 |
| k8s3:jev-pointer-argmax | 76.5 | 94.4 | 24.0 | 80.4 | 19248 | 7 |
| k8s3:pool-jev-pointer-argmax | 82.5 | 90.4 | 18.6 | 89.4 | 19248 | 7 |
| k8s3:gbt-dist-rm | 82.8 | 101.8 | 8.8 | 96.2 | 19248 | 7 |
| k8s3:gbt-dist | 86.5 | 106.8 | 8.5 | 100.9 | 19248 | 7 |
| k8s3:gbt-dist-rm|joint-emp | 95.7 | 150.2 | 3.5 | 119.0 | 19248 | 7 |
| k8s3:static | 114.9 | 280.3 | 41.1 | 127.4 | 19248 | 7 |
| k8s2:static | 119.7 | 281.0 | 43.0 | 131.3 | 19248 | 7 |
| k8s3:gbt-dist|joint-emp | 122.3 | 187.5 | 3.5 | 152.1 | 19248 | 7 |
| k8s3:gbt-dist|joint-emp@k2tab | 122.7 | 187.6 | 3.5 | 152.5 | 19248 | 7 |

## Leaderboard: k8s-2 | tree | k8s2-ood/all (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s2:pool-jev-pointer|joint-emp | 28.6 | 95.5 | 8.3 | 32.8 | 38496 | 7 |
| k8s3:jev-pointer|joint-emp | 30.1 | 114.9 | 10.4 | 33.9 | 38496 | 7 |
| k8s3:jev-pointer|joint-emp@k2tab | 30.2 | 115.1 | 10.4 | 34.1 | 38496 | 7 |
| k8s3:pool-jev-pointer|joint-emp | 31.3 | 81.1 | 7.2 | 36.4 | 38496 | 7 |
| k8s3:rl-pointer|joint-emp | 31.8 | 126.6 | 10.5 | 36.1 | 38496 | 7 |
| k8s2:jev-pointer|joint-emp | 32.0 | 126.9 | 10.1 | 36.3 | 38496 | 7 |
| k8s3:g9-trees-rm | 32.4 | 104.4 | 7.4 | 36.5 | 38496 | 7 |
| k8s3:g9-trees | 32.5 | 104.5 | 7.3 | 36.3 | 38496 | 7 |
| k8s2:g9-trees | 32.6 | 108.1 | 7.4 | 36.3 | 38496 | 7 |
| k8s2:g9-trees-v3 | 32.9 | 108.2 | 7.4 | 36.5 | 38496 | 7 |
| k8s3:gate-rl-pointer | 41.3 | 118.1 | 12.4 | 44.8 | 38496 | 7 |
| k8s3:rl-pointer | 41.3 | 118.1 | 12.4 | 44.8 | 38496 | 7 |
| k8s2:gate-rl-pointer | 43.8 | 139.1 | 16.0 | 47.3 | 38496 | 7 |
| k8s2:rules-sized | 44.6 | 133.3 | 10.3 | 46.5 | 38496 | 7 |
| k8s3:rules-sized | 44.6 | 133.3 | 10.3 | 46.5 | 38496 | 7 |
| k8s3:rl-pointer-argmax | 44.6 | 106.6 | 16.6 | 48.5 | 38496 | 7 |
| k8s3:jev-pointer | 47.3 | 112.4 | 19.4 | 50.3 | 38496 | 7 |
| k8s3:pool-jev-pointer | 49.1 | 77.4 | 13.1 | 53.9 | 38496 | 7 |
| k8s2:jev-pointer | 49.9 | 122.3 | 19.9 | 53.2 | 38496 | 7 |
| k8s2:rl-pointer-argmax | 50.8 | 111.1 | 20.8 | 53.1 | 38496 | 7 |
| k8s3:rules | 51.0 | 134.9 | 12.7 | 51.9 | 38496 | 7 |
| k8s3:pool-rl-pointer | 51.5 | 83.6 | 9.7 | 58.9 | 38496 | 7 |
| k8s2:rules | 53.4 | 135.3 | 13.4 | 53.8 | 38496 | 7 |
| k8s2:gbt-dist|joint-emp | 60.3 | 101.3 | 3.4 | 73.2 | 38496 | 7 |
| k8s2:gbt-dist-v3|joint-emp | 60.4 | 101.4 | 3.5 | 73.2 | 38496 | 7 |
| k8s3:pool-rl-pointer-argmax | 73.7 | 91.4 | 13.5 | 84.1 | 38496 | 7 |
| k8s2:gbt-dist | 73.8 | 87.2 | 16.7 | 81.9 | 38496 | 7 |
| k8s2:gbt-dist-v3 | 75.8 | 87.9 | 17.8 | 83.9 | 38496 | 7 |
| k8s3:jev-pointer-argmax | 76.6 | 95.5 | 23.7 | 80.6 | 38496 | 7 |
| k8s3:pool-jev-pointer-argmax | 81.2 | 89.3 | 18.6 | 88.0 | 38496 | 7 |
| k8s3:gbt-dist-rm | 84.0 | 101.8 | 9.2 | 97.2 | 38496 | 7 |
| k8s3:gbt-dist | 87.3 | 106.8 | 8.7 | 101.6 | 38496 | 7 |
| k8s3:gbt-dist-rm|joint-emp | 95.7 | 149.6 | 3.3 | 118.9 | 38496 | 7 |
| k8s3:static | 115.4 | 279.6 | 41.7 | 127.7 | 38496 | 7 |
| k8s2:static | 120.8 | 280.4 | 43.6 | 132.1 | 38496 | 7 |
| k8s3:gbt-dist|joint-emp | 122.2 | 186.7 | 3.3 | 152.0 | 38496 | 7 |
| k8s3:gbt-dist|joint-emp@k2tab | 122.6 | 186.9 | 3.3 | 152.4 | 38496 | 7 |

## Leaderboard: k8s-2 | tree | new-test/job (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 5.2 | 9.3 | 0.9 | 5.3 | 3946 | 33 |
| k8s3:jev-pointer|joint-emp | 5.5 | 9.5 | 0.9 | 5.6 | 3946 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 5.7 | 9.6 | 0.9 | 5.7 | 3946 | 33 |
| k8s3:g9-trees-rm | 6.6 | 9.7 | 0.9 | 6.6 | 3946 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 6.8 | 10.6 | 0.9 | 6.8 | 3946 | 33 |
| k8s3:g9-trees | 6.9 | 9.9 | 0.9 | 7.0 | 3946 | 33 |
| k8s3:gbt-dist|joint-emp | 7.0 | 10.7 | 0.9 | 7.1 | 3946 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 7.2 | 10.9 | 0.9 | 7.2 | 3946 | 33 |
| k8s3:rl-pointer|joint-emp | 7.9 | 11.8 | 0.9 | 7.9 | 3946 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 12.7 | 13.3 | 0.9 | 12.7 | 3946 | 33 |
| k8s3:rl-pointer | 13.0 | 14.1 | 1.5 | 12.9 | 3946 | 33 |
| k8s3:rl-pointer-argmax | 13.4 | 14.1 | 4.9 | 13.3 | 3946 | 33 |
| k8s3:pool-rl-pointer | 14.0 | 15.3 | 5.0 | 13.8 | 3946 | 33 |
| k8s2:g9-trees | 15.3 | 13.5 | 1.0 | 15.3 | 3946 | 33 |
| k8s2:g9-trees-v3 | 16.2 | 13.7 | 1.0 | 16.2 | 3946 | 33 |
| k8s2:jev-pointer|joint-emp | 22.5 | 20.1 | 5.1 | 22.2 | 3946 | 33 |
| k8s3:pool-jev-pointer | 23.3 | 19.5 | 9.3 | 22.9 | 3946 | 33 |
| k8s2:gbt-dist|joint-emp | 23.9 | 18.0 | 1.2 | 23.9 | 3946 | 33 |
| k8s3:jev-pointer | 26.2 | 21.7 | 10.5 | 25.7 | 3946 | 33 |
| k8s3:rules | 27.1 | 16.9 | 1.3 | 26.9 | 3946 | 33 |
| k8s2:rules | 29.3 | 18.7 | 2.6 | 29.1 | 3946 | 33 |
| k8s3:gbt-dist | 29.5 | 21.2 | 9.4 | 28.9 | 3946 | 33 |
| k8s3:gbt-dist-rm | 30.1 | 21.0 | 9.8 | 29.5 | 3946 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 37.7 | 27.8 | 9.2 | 37.4 | 3946 | 33 |
| k8s3:gate-rl-pointer | 40.6 | 26.4 | 14.3 | 39.8 | 3946 | 33 |
| k8s3:pool-rl-pointer-argmax | 43.8 | 28.2 | 15.4 | 43.0 | 3946 | 33 |
| k8s3:pool-jev-pointer-argmax | 65.3 | 40.6 | 23.2 | 64.1 | 3946 | 33 |
| k8s2:rules-sized | 67.3 | 40.5 | 17.4 | 66.3 | 3946 | 33 |
| k8s3:rules-sized | 67.3 | 40.5 | 17.4 | 66.3 | 3946 | 33 |
| k8s3:jev-pointer-argmax | 71.5 | 45.5 | 26.4 | 70.1 | 3946 | 33 |
| k8s3:static | 84.6 | 127.8 | 17.7 | 85.0 | 3946 | 33 |
| k8s2:static | 86.8 | 129.5 | 19.0 | 87.2 | 3946 | 33 |
| k8s2:gate-rl-pointer | 110.0 | 71.2 | 36.3 | 108.2 | 3946 | 33 |
| k8s2:rl-pointer-argmax | 124.7 | 79.4 | 43.0 | 122.7 | 3946 | 33 |
| k8s2:gbt-dist-v3 | 129.6 | 77.9 | 38.8 | 127.5 | 3946 | 33 |
| k8s2:gbt-dist | 129.9 | 78.0 | 38.3 | 127.6 | 3946 | 33 |
| k8s2:jev-pointer | 132.2 | 82.6 | 43.4 | 130.1 | 3946 | 33 |

## Leaderboard: k8s-2 | tree | new-test/flyte (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 5.3 | 9.3 | 0.9 | 5.4 | 3946 | 33 |
| k8s3:jev-pointer|joint-emp | 5.7 | 9.5 | 0.9 | 5.7 | 3946 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 5.7 | 9.6 | 0.9 | 5.8 | 3946 | 33 |
| k8s3:g9-trees-rm | 6.6 | 9.7 | 0.9 | 6.7 | 3946 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 6.7 | 10.3 | 0.9 | 6.7 | 3946 | 33 |
| k8s3:g9-trees | 7.0 | 9.9 | 0.9 | 7.0 | 3946 | 33 |
| k8s3:gbt-dist|joint-emp | 7.1 | 10.4 | 0.9 | 7.1 | 3946 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 7.3 | 10.7 | 0.9 | 7.3 | 3946 | 33 |
| k8s3:rl-pointer|joint-emp | 8.0 | 11.9 | 0.9 | 8.1 | 3946 | 33 |
| k8s3:rl-pointer-argmax | 12.2 | 13.5 | 4.3 | 12.0 | 3946 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 13.1 | 13.4 | 0.9 | 13.1 | 3946 | 33 |
| k8s3:pool-rl-pointer | 13.5 | 15.0 | 4.7 | 13.3 | 3946 | 33 |
| k8s3:rl-pointer | 13.5 | 14.0 | 1.6 | 13.4 | 3946 | 33 |
| k8s2:g9-trees | 15.4 | 13.4 | 0.9 | 15.4 | 3946 | 33 |
| k8s2:g9-trees-v3 | 16.3 | 13.6 | 0.9 | 16.3 | 3946 | 33 |
| k8s3:pool-jev-pointer | 21.9 | 18.5 | 9.0 | 21.5 | 3946 | 33 |
| k8s2:jev-pointer|joint-emp | 23.6 | 21.1 | 5.5 | 23.2 | 3946 | 33 |
| k8s3:jev-pointer | 24.4 | 21.4 | 10.2 | 23.9 | 3946 | 33 |
| k8s2:gbt-dist|joint-emp | 24.8 | 18.2 | 1.3 | 24.8 | 3946 | 33 |
| k8s3:rules | 25.8 | 16.0 | 1.2 | 25.6 | 3946 | 33 |
| k8s2:rules | 27.4 | 17.5 | 2.1 | 27.1 | 3946 | 33 |
| k8s3:gbt-dist-rm | 28.0 | 20.0 | 9.2 | 27.5 | 3946 | 33 |
| k8s3:gbt-dist | 29.1 | 20.5 | 9.6 | 28.5 | 3946 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 36.6 | 26.3 | 8.2 | 36.3 | 3946 | 33 |
| k8s3:gate-rl-pointer | 41.9 | 26.8 | 15.2 | 41.1 | 3946 | 33 |
| k8s3:pool-rl-pointer-argmax | 43.2 | 27.3 | 15.5 | 42.4 | 3946 | 33 |
| k8s3:pool-jev-pointer-argmax | 66.1 | 40.6 | 23.9 | 65.0 | 3946 | 33 |
| k8s2:rules-sized | 68.5 | 41.4 | 18.9 | 67.6 | 3946 | 33 |
| k8s3:rules-sized | 68.5 | 41.4 | 18.9 | 67.6 | 3946 | 33 |
| k8s3:jev-pointer-argmax | 73.7 | 46.7 | 27.6 | 72.3 | 3946 | 33 |
| k8s3:static | 85.9 | 128.8 | 17.6 | 86.3 | 3946 | 33 |
| k8s2:static | 87.5 | 130.2 | 18.5 | 87.9 | 3946 | 33 |
| k8s2:gate-rl-pointer | 119.2 | 73.9 | 39.0 | 117.2 | 3946 | 33 |
| k8s2:gbt-dist | 125.8 | 74.5 | 38.2 | 123.8 | 3946 | 33 |
| k8s2:gbt-dist-v3 | 127.8 | 76.4 | 38.6 | 125.7 | 3946 | 33 |
| k8s2:rl-pointer-argmax | 133.6 | 82.8 | 44.8 | 131.6 | 3946 | 33 |
| k8s2:jev-pointer | 135.2 | 82.3 | 44.7 | 133.1 | 3946 | 33 |

## Leaderboard: k8s-2 | tree | new-test/all (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 5.3 | 9.3 | 0.9 | 5.3 | 7892 | 33 |
| k8s3:jev-pointer|joint-emp | 5.6 | 9.5 | 0.9 | 5.6 | 7892 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 5.7 | 9.6 | 0.9 | 5.8 | 7892 | 33 |
| k8s3:g9-trees-rm | 6.6 | 9.7 | 0.9 | 6.6 | 7892 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 6.7 | 10.5 | 0.9 | 6.7 | 7892 | 33 |
| k8s3:g9-trees | 7.0 | 9.9 | 0.9 | 7.0 | 7892 | 33 |
| k8s3:gbt-dist|joint-emp | 7.1 | 10.6 | 0.9 | 7.1 | 7892 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 7.3 | 10.8 | 0.9 | 7.3 | 7892 | 33 |
| k8s3:rl-pointer|joint-emp | 8.0 | 11.9 | 0.9 | 8.0 | 7892 | 33 |
| k8s3:rl-pointer-argmax | 12.8 | 13.8 | 4.6 | 12.6 | 7892 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 12.9 | 13.3 | 0.9 | 12.9 | 7892 | 33 |
| k8s3:rl-pointer | 13.3 | 14.1 | 1.5 | 13.2 | 7892 | 33 |
| k8s3:pool-rl-pointer | 13.8 | 15.2 | 4.9 | 13.5 | 7892 | 33 |
| k8s2:g9-trees | 15.3 | 13.5 | 0.9 | 15.3 | 7892 | 33 |
| k8s2:g9-trees-v3 | 16.3 | 13.6 | 0.9 | 16.3 | 7892 | 33 |
| k8s3:pool-jev-pointer | 22.6 | 19.0 | 9.2 | 22.2 | 7892 | 33 |
| k8s2:jev-pointer|joint-emp | 23.1 | 20.6 | 5.3 | 22.7 | 7892 | 33 |
| k8s2:gbt-dist|joint-emp | 24.4 | 18.1 | 1.2 | 24.3 | 7892 | 33 |
| k8s3:jev-pointer | 25.3 | 21.6 | 10.3 | 24.8 | 7892 | 33 |
| k8s3:rules | 26.4 | 16.4 | 1.3 | 26.2 | 7892 | 33 |
| k8s2:rules | 28.4 | 18.1 | 2.4 | 28.1 | 7892 | 33 |
| k8s3:gbt-dist-rm | 29.0 | 20.5 | 9.5 | 28.5 | 7892 | 33 |
| k8s3:gbt-dist | 29.3 | 20.9 | 9.5 | 28.7 | 7892 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 37.2 | 27.0 | 8.7 | 36.9 | 7892 | 33 |
| k8s3:gate-rl-pointer | 41.3 | 26.6 | 14.7 | 40.5 | 7892 | 33 |
| k8s3:pool-rl-pointer-argmax | 43.5 | 27.7 | 15.5 | 42.7 | 7892 | 33 |
| k8s3:pool-jev-pointer-argmax | 65.7 | 40.6 | 23.5 | 64.5 | 7892 | 33 |
| k8s2:rules-sized | 67.9 | 41.0 | 18.1 | 66.9 | 7892 | 33 |
| k8s3:rules-sized | 67.9 | 41.0 | 18.1 | 66.9 | 7892 | 33 |
| k8s3:jev-pointer-argmax | 72.6 | 46.1 | 27.0 | 71.2 | 7892 | 33 |
| k8s3:static | 85.2 | 128.3 | 17.6 | 85.6 | 7892 | 33 |
| k8s2:static | 87.1 | 129.8 | 18.7 | 87.5 | 7892 | 33 |
| k8s2:gate-rl-pointer | 114.6 | 72.6 | 37.7 | 112.7 | 7892 | 33 |
| k8s2:gbt-dist | 127.9 | 76.3 | 38.2 | 125.7 | 7892 | 33 |
| k8s2:gbt-dist-v3 | 128.7 | 77.1 | 38.7 | 126.6 | 7892 | 33 |
| k8s2:rl-pointer-argmax | 129.2 | 81.1 | 43.9 | 127.2 | 7892 | 33 |
| k8s2:jev-pointer | 133.7 | 82.4 | 44.0 | 131.6 | 7892 | 33 |

## Leaderboard: k8s-2 | tree | new-heldout/job (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 12.3 | 13.7 | 1.1 | 12.2 | 9757 | 33 |
| k8s3:jev-pointer|joint-emp | 12.4 | 14.7 | 0.9 | 12.3 | 9757 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 12.4 | 14.9 | 0.9 | 12.3 | 9757 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 13.2 | 12.9 | 0.7 | 13.0 | 9757 | 33 |
| k8s3:rl-pointer|joint-emp | 14.4 | 17.9 | 0.7 | 14.3 | 9757 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 14.5 | 14.1 | 1.3 | 14.4 | 9757 | 33 |
| k8s3:gbt-dist|joint-emp | 14.7 | 14.0 | 1.1 | 14.6 | 9757 | 33 |
| k8s3:g9-trees-rm | 14.8 | 13.3 | 0.7 | 14.7 | 9757 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 15.0 | 14.4 | 1.1 | 14.9 | 9757 | 33 |
| k8s2:g9-trees | 15.5 | 13.6 | 0.7 | 15.4 | 9757 | 33 |
| k8s2:g9-trees-v3 | 16.4 | 13.8 | 0.7 | 16.3 | 9757 | 33 |
| k8s3:g9-trees | 17.1 | 13.9 | 0.7 | 16.9 | 9757 | 33 |
| k8s2:jev-pointer|joint-emp | 21.5 | 19.2 | 4.0 | 21.3 | 9757 | 33 |
| k8s2:gbt-dist|joint-emp | 24.8 | 17.4 | 1.0 | 24.5 | 9757 | 33 |
| k8s3:rules | 27.4 | 17.1 | 1.0 | 27.1 | 9757 | 33 |
| k8s3:rl-pointer | 27.7 | 27.8 | 6.2 | 27.4 | 9757 | 33 |
| k8s2:rules | 29.2 | 18.3 | 2.0 | 28.8 | 9757 | 33 |
| k8s3:gate-rl-pointer | 33.1 | 29.1 | 8.4 | 32.7 | 9757 | 33 |
| k8s3:pool-rl-pointer | 37.6 | 30.7 | 12.6 | 37.1 | 9757 | 33 |
| k8s3:rl-pointer-argmax | 37.8 | 34.0 | 13.0 | 37.4 | 9757 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 37.9 | 25.9 | 8.7 | 37.5 | 9757 | 33 |
| k8s3:pool-jev-pointer | 56.9 | 41.8 | 20.0 | 56.2 | 9757 | 33 |
| k8s3:jev-pointer | 60.8 | 46.8 | 21.5 | 60.0 | 9757 | 33 |
| k8s3:gbt-dist | 60.9 | 40.0 | 18.8 | 60.1 | 9757 | 33 |
| k8s3:gbt-dist-rm | 63.5 | 41.0 | 20.0 | 62.7 | 9757 | 33 |
| k8s2:rules-sized | 67.8 | 41.8 | 18.0 | 66.9 | 9757 | 33 |
| k8s3:rules-sized | 67.8 | 41.8 | 18.0 | 66.9 | 9757 | 33 |
| k8s3:pool-rl-pointer-argmax | 80.9 | 53.4 | 26.3 | 79.8 | 9757 | 33 |
| k8s3:static | 85.0 | 127.0 | 17.7 | 85.3 | 9757 | 33 |
| k8s2:static | 86.6 | 128.1 | 18.7 | 86.9 | 9757 | 33 |
| k8s3:pool-jev-pointer-argmax | 104.0 | 67.8 | 33.3 | 102.6 | 9757 | 33 |
| k8s2:gate-rl-pointer | 109.5 | 71.1 | 36.6 | 108.0 | 9757 | 33 |
| k8s3:jev-pointer-argmax | 111.3 | 73.3 | 36.5 | 109.8 | 9757 | 33 |
| k8s2:rl-pointer-argmax | 125.4 | 79.9 | 42.5 | 123.7 | 9757 | 33 |
| k8s2:gbt-dist-v3 | 131.1 | 77.8 | 39.4 | 129.3 | 9757 | 33 |
| k8s2:jev-pointer | 131.5 | 81.7 | 43.0 | 129.8 | 9757 | 33 |
| k8s2:gbt-dist | 131.7 | 78.2 | 39.4 | 129.9 | 9757 | 33 |

## Leaderboard: k8s-2 | tree | new-heldout/flyte (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 12.9 | 13.9 | 1.2 | 12.8 | 9757 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 13.2 | 15.8 | 1.0 | 13.1 | 9757 | 33 |
| k8s3:jev-pointer|joint-emp | 13.2 | 15.7 | 1.0 | 13.1 | 9757 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 13.8 | 13.0 | 0.7 | 13.7 | 9757 | 33 |
| k8s3:rl-pointer|joint-emp | 15.1 | 18.6 | 0.7 | 14.9 | 9757 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 15.1 | 14.1 | 1.4 | 14.9 | 9757 | 33 |
| k8s3:g9-trees-rm | 15.1 | 13.4 | 0.7 | 15.0 | 9757 | 33 |
| k8s3:gbt-dist|joint-emp | 15.6 | 14.1 | 1.2 | 15.4 | 9757 | 33 |
| k8s2:g9-trees | 15.7 | 13.6 | 0.7 | 15.5 | 9757 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 15.9 | 14.4 | 1.2 | 15.8 | 9757 | 33 |
| k8s2:g9-trees-v3 | 16.6 | 13.9 | 0.7 | 16.4 | 9757 | 33 |
| k8s3:g9-trees | 17.7 | 14.0 | 0.7 | 17.6 | 9757 | 33 |
| k8s2:jev-pointer|joint-emp | 23.7 | 20.8 | 5.0 | 23.4 | 9757 | 33 |
| k8s2:gbt-dist|joint-emp | 25.3 | 17.5 | 1.0 | 25.0 | 9757 | 33 |
| k8s3:rules | 26.0 | 16.3 | 0.9 | 25.7 | 9757 | 33 |
| k8s2:rules | 27.4 | 17.3 | 1.8 | 27.1 | 9757 | 33 |
| k8s3:rl-pointer | 28.6 | 28.8 | 6.4 | 28.2 | 9757 | 33 |
| k8s3:gate-rl-pointer | 33.6 | 30.0 | 8.6 | 33.3 | 9757 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 36.7 | 24.6 | 7.5 | 36.2 | 9757 | 33 |
| k8s3:rl-pointer-argmax | 37.5 | 34.5 | 12.9 | 37.0 | 9757 | 33 |
| k8s3:pool-rl-pointer | 37.8 | 31.1 | 12.6 | 37.4 | 9757 | 33 |
| k8s3:pool-jev-pointer | 56.2 | 41.9 | 20.3 | 55.5 | 9757 | 33 |
| k8s3:jev-pointer | 58.7 | 46.7 | 21.3 | 58.0 | 9757 | 33 |
| k8s3:gbt-dist | 62.4 | 41.5 | 19.7 | 61.6 | 9757 | 33 |
| k8s3:gbt-dist-rm | 64.2 | 41.9 | 20.8 | 63.4 | 9757 | 33 |
| k8s2:rules-sized | 68.8 | 42.3 | 19.3 | 67.9 | 9757 | 33 |
| k8s3:rules-sized | 68.8 | 42.3 | 19.3 | 67.9 | 9757 | 33 |
| k8s3:pool-rl-pointer-argmax | 79.2 | 52.8 | 26.5 | 78.2 | 9757 | 33 |
| k8s3:static | 86.1 | 128.0 | 17.6 | 86.4 | 9757 | 33 |
| k8s2:static | 87.5 | 128.9 | 18.4 | 87.7 | 9757 | 33 |
| k8s3:pool-jev-pointer-argmax | 101.5 | 66.4 | 33.2 | 100.1 | 9757 | 33 |
| k8s3:jev-pointer-argmax | 108.7 | 72.2 | 36.2 | 107.3 | 9757 | 33 |
| k8s2:gate-rl-pointer | 121.1 | 75.6 | 39.7 | 119.5 | 9757 | 33 |
| k8s2:gbt-dist | 128.1 | 74.5 | 39.0 | 126.4 | 9757 | 33 |
| k8s2:gbt-dist-v3 | 129.2 | 76.0 | 39.4 | 127.5 | 9757 | 33 |
| k8s2:rl-pointer-argmax | 135.5 | 83.7 | 45.4 | 133.7 | 9757 | 33 |
| k8s2:jev-pointer | 135.9 | 83.3 | 45.0 | 134.1 | 9757 | 33 |

## Leaderboard: k8s-2 | tree | new-heldout/all (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 12.6 | 13.8 | 1.2 | 12.5 | 19514 | 33 |
| k8s3:jev-pointer|joint-emp | 12.8 | 15.2 | 1.0 | 12.7 | 19514 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 12.8 | 15.3 | 1.0 | 12.7 | 19514 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 13.5 | 13.0 | 0.7 | 13.4 | 19514 | 33 |
| k8s3:rl-pointer|joint-emp | 14.7 | 18.3 | 0.7 | 14.6 | 19514 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 14.8 | 14.1 | 1.4 | 14.7 | 19514 | 33 |
| k8s3:g9-trees-rm | 15.0 | 13.3 | 0.7 | 14.8 | 19514 | 33 |
| k8s3:gbt-dist|joint-emp | 15.1 | 14.0 | 1.1 | 15.0 | 19514 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 15.5 | 14.4 | 1.1 | 15.3 | 19514 | 33 |
| k8s2:g9-trees | 15.6 | 13.6 | 0.7 | 15.4 | 19514 | 33 |
| k8s2:g9-trees-v3 | 16.5 | 13.8 | 0.7 | 16.4 | 19514 | 33 |
| k8s3:g9-trees | 17.4 | 14.0 | 0.7 | 17.2 | 19514 | 33 |
| k8s2:jev-pointer|joint-emp | 22.6 | 20.0 | 4.5 | 22.4 | 19514 | 33 |
| k8s2:gbt-dist|joint-emp | 25.0 | 17.4 | 1.0 | 24.7 | 19514 | 33 |
| k8s3:rules | 26.7 | 16.7 | 1.0 | 26.4 | 19514 | 33 |
| k8s3:rl-pointer | 28.1 | 28.3 | 6.3 | 27.8 | 19514 | 33 |
| k8s2:rules | 28.3 | 17.8 | 1.9 | 28.0 | 19514 | 33 |
| k8s3:gate-rl-pointer | 33.3 | 29.6 | 8.5 | 33.0 | 19514 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 37.3 | 25.3 | 8.1 | 36.8 | 19514 | 33 |
| k8s3:rl-pointer-argmax | 37.6 | 34.2 | 12.9 | 37.2 | 19514 | 33 |
| k8s3:pool-rl-pointer | 37.7 | 30.9 | 12.6 | 37.3 | 19514 | 33 |
| k8s3:pool-jev-pointer | 56.5 | 41.8 | 20.2 | 55.8 | 19514 | 33 |
| k8s3:jev-pointer | 59.8 | 46.7 | 21.4 | 59.0 | 19514 | 33 |
| k8s3:gbt-dist | 61.6 | 40.8 | 19.3 | 60.9 | 19514 | 33 |
| k8s3:gbt-dist-rm | 63.9 | 41.4 | 20.4 | 63.0 | 19514 | 33 |
| k8s2:rules-sized | 68.3 | 42.0 | 18.7 | 67.4 | 19514 | 33 |
| k8s3:rules-sized | 68.3 | 42.0 | 18.7 | 67.4 | 19514 | 33 |
| k8s3:pool-rl-pointer-argmax | 80.0 | 53.1 | 26.4 | 79.0 | 19514 | 33 |
| k8s3:static | 85.5 | 127.5 | 17.6 | 85.8 | 19514 | 33 |
| k8s2:static | 87.0 | 128.5 | 18.5 | 87.3 | 19514 | 33 |
| k8s3:pool-jev-pointer-argmax | 102.7 | 67.1 | 33.2 | 101.4 | 19514 | 33 |
| k8s3:jev-pointer-argmax | 110.0 | 72.8 | 36.3 | 108.5 | 19514 | 33 |
| k8s2:gate-rl-pointer | 115.3 | 73.3 | 38.2 | 113.8 | 19514 | 33 |
| k8s2:gbt-dist | 129.9 | 76.3 | 39.2 | 128.2 | 19514 | 33 |
| k8s2:gbt-dist-v3 | 130.1 | 76.9 | 39.4 | 128.4 | 19514 | 33 |
| k8s2:rl-pointer-argmax | 130.4 | 81.8 | 43.9 | 128.7 | 19514 | 33 |
| k8s2:jev-pointer | 133.7 | 82.5 | 44.0 | 131.9 | 19514 | 33 |

## Leaderboard: k8s-2 | ru_maxrss | new-test/job (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 5.2 | 9.3 | 0.9 | 5.3 | 3946 | 33 |
| k8s3:jev-pointer|joint-emp | 5.5 | 9.5 | 0.9 | 5.6 | 3946 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 5.7 | 9.6 | 0.9 | 5.7 | 3946 | 33 |
| k8s3:g9-trees-rm | 6.6 | 9.7 | 0.9 | 6.6 | 3946 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 6.8 | 10.6 | 0.9 | 6.8 | 3946 | 33 |
| k8s3:g9-trees | 6.9 | 9.9 | 0.9 | 7.0 | 3946 | 33 |
| k8s3:gbt-dist|joint-emp | 7.0 | 10.7 | 0.9 | 7.1 | 3946 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 7.2 | 10.9 | 0.9 | 7.2 | 3946 | 33 |
| k8s3:rl-pointer|joint-emp | 7.9 | 11.8 | 0.9 | 7.9 | 3946 | 33 |
| k8s3:rl-pointer-argmax | 12.5 | 12.8 | 4.3 | 12.4 | 3946 | 33 |
| k8s3:pool-rl-pointer | 12.7 | 13.5 | 4.1 | 12.5 | 3946 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 12.7 | 13.3 | 0.9 | 12.7 | 3946 | 33 |
| k8s3:rl-pointer | 12.9 | 13.9 | 1.4 | 12.8 | 3946 | 33 |
| k8s2:g9-trees | 15.3 | 13.5 | 1.0 | 15.3 | 3946 | 33 |
| k8s2:g9-trees-v3 | 16.2 | 13.7 | 1.0 | 16.2 | 3946 | 33 |
| k8s2:jev-pointer|joint-emp | 20.2 | 16.8 | 3.6 | 20.0 | 3946 | 33 |
| k8s3:pool-jev-pointer | 20.6 | 15.6 | 7.5 | 20.2 | 3946 | 33 |
| k8s3:jev-pointer | 22.7 | 17.0 | 8.2 | 22.3 | 3946 | 33 |
| k8s2:gbt-dist|joint-emp | 23.9 | 18.0 | 1.2 | 23.9 | 3946 | 33 |
| k8s3:gbt-dist | 26.9 | 17.4 | 7.7 | 26.4 | 3946 | 33 |
| k8s3:rules | 27.0 | 16.6 | 1.2 | 26.8 | 3946 | 33 |
| k8s3:gbt-dist-rm | 27.5 | 17.4 | 8.1 | 27.0 | 3946 | 33 |
| k8s2:rules | 28.7 | 17.8 | 2.1 | 28.4 | 3946 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 34.1 | 22.3 | 6.7 | 33.9 | 3946 | 33 |
| k8s3:gate-rl-pointer | 36.3 | 21.1 | 11.6 | 35.6 | 3946 | 33 |
| k8s3:pool-rl-pointer-argmax | 38.8 | 21.9 | 12.3 | 38.2 | 3946 | 33 |
| k8s3:pool-jev-pointer-argmax | 57.3 | 30.3 | 18.6 | 56.5 | 3946 | 33 |
| k8s2:rules-sized | 59.2 | 30.3 | 13.7 | 58.6 | 3946 | 33 |
| k8s3:rules-sized | 59.2 | 30.3 | 13.7 | 58.6 | 3946 | 33 |
| k8s3:jev-pointer-argmax | 61.7 | 33.1 | 21.0 | 60.7 | 3946 | 33 |
| k8s3:static | 84.4 | 127.6 | 17.6 | 84.8 | 3946 | 33 |
| k8s2:static | 86.1 | 128.6 | 18.5 | 86.5 | 3946 | 33 |
| k8s2:gate-rl-pointer | 90.6 | 49.0 | 28.5 | 89.4 | 3946 | 33 |
| k8s2:rl-pointer-argmax | 103.1 | 55.3 | 35.4 | 101.8 | 3946 | 33 |
| k8s2:jev-pointer | 110.2 | 57.9 | 35.5 | 108.8 | 3946 | 33 |
| k8s2:gbt-dist-v3 | 110.7 | 55.7 | 31.0 | 109.2 | 3946 | 33 |
| k8s2:gbt-dist | 111.3 | 55.6 | 30.7 | 109.6 | 3946 | 33 |

## Leaderboard: k8s-2 | ru_maxrss | new-test/flyte (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 5.3 | 9.3 | 0.9 | 5.4 | 3946 | 33 |
| k8s3:jev-pointer|joint-emp | 5.7 | 9.5 | 0.9 | 5.7 | 3946 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 5.7 | 9.6 | 0.9 | 5.8 | 3946 | 33 |
| k8s3:g9-trees-rm | 6.6 | 9.7 | 0.9 | 6.7 | 3946 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 6.7 | 10.3 | 0.9 | 6.7 | 3946 | 33 |
| k8s3:g9-trees | 7.0 | 9.9 | 0.9 | 7.0 | 3946 | 33 |
| k8s3:gbt-dist|joint-emp | 7.1 | 10.4 | 0.9 | 7.1 | 3946 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 7.3 | 10.7 | 0.9 | 7.3 | 3946 | 33 |
| k8s3:rl-pointer|joint-emp | 8.0 | 11.9 | 0.9 | 8.1 | 3946 | 33 |
| k8s3:rl-pointer-argmax | 11.3 | 12.0 | 3.7 | 11.1 | 3946 | 33 |
| k8s3:pool-rl-pointer | 12.3 | 13.2 | 3.9 | 12.1 | 3946 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 13.1 | 13.4 | 0.9 | 13.1 | 3946 | 33 |
| k8s3:rl-pointer | 13.4 | 13.9 | 1.5 | 13.3 | 3946 | 33 |
| k8s2:g9-trees | 15.4 | 13.4 | 0.9 | 15.4 | 3946 | 33 |
| k8s2:g9-trees-v3 | 16.3 | 13.6 | 0.9 | 16.3 | 3946 | 33 |
| k8s3:pool-jev-pointer | 19.3 | 15.1 | 7.3 | 19.0 | 3946 | 33 |
| k8s2:jev-pointer|joint-emp | 20.1 | 15.8 | 3.4 | 19.9 | 3946 | 33 |
| k8s3:jev-pointer | 20.9 | 16.7 | 8.0 | 20.6 | 3946 | 33 |
| k8s2:gbt-dist|joint-emp | 24.8 | 18.2 | 1.3 | 24.8 | 3946 | 33 |
| k8s3:rules | 25.7 | 15.8 | 1.1 | 25.5 | 3946 | 33 |
| k8s3:gbt-dist-rm | 25.7 | 16.9 | 7.7 | 25.3 | 3946 | 33 |
| k8s3:gbt-dist | 26.7 | 17.3 | 8.0 | 26.2 | 3946 | 33 |
| k8s2:rules | 26.7 | 16.6 | 1.7 | 26.5 | 3946 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 33.6 | 21.7 | 6.1 | 33.4 | 3946 | 33 |
| k8s3:gate-rl-pointer | 37.9 | 21.6 | 12.6 | 37.3 | 3946 | 33 |
| k8s3:pool-rl-pointer-argmax | 38.9 | 21.9 | 12.8 | 38.3 | 3946 | 33 |
| k8s3:pool-jev-pointer-argmax | 58.3 | 30.7 | 19.2 | 57.4 | 3946 | 33 |
| k8s2:rules-sized | 59.7 | 30.6 | 14.7 | 59.1 | 3946 | 33 |
| k8s3:rules-sized | 59.7 | 30.6 | 14.7 | 59.1 | 3946 | 33 |
| k8s3:jev-pointer-argmax | 63.2 | 33.6 | 21.6 | 62.2 | 3946 | 33 |
| k8s3:static | 85.7 | 128.5 | 17.5 | 86.1 | 3946 | 33 |
| k8s2:static | 86.8 | 129.2 | 18.0 | 87.2 | 3946 | 33 |
| k8s2:gate-rl-pointer | 99.3 | 51.6 | 31.4 | 97.9 | 3946 | 33 |
| k8s2:gbt-dist | 107.7 | 53.4 | 30.2 | 106.3 | 3946 | 33 |
| k8s2:gbt-dist-v3 | 109.6 | 55.4 | 30.9 | 108.1 | 3946 | 33 |
| k8s2:rl-pointer-argmax | 112.4 | 59.1 | 37.6 | 111.0 | 3946 | 33 |
| k8s2:jev-pointer | 113.3 | 58.2 | 37.4 | 111.8 | 3946 | 33 |

## Leaderboard: k8s-2 | ru_maxrss | new-test/all (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 5.3 | 9.3 | 0.9 | 5.3 | 7892 | 33 |
| k8s3:jev-pointer|joint-emp | 5.6 | 9.5 | 0.9 | 5.6 | 7892 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 5.7 | 9.6 | 0.9 | 5.8 | 7892 | 33 |
| k8s3:g9-trees-rm | 6.6 | 9.7 | 0.9 | 6.6 | 7892 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 6.7 | 10.5 | 0.9 | 6.7 | 7892 | 33 |
| k8s3:g9-trees | 7.0 | 9.9 | 0.9 | 7.0 | 7892 | 33 |
| k8s3:gbt-dist|joint-emp | 7.1 | 10.6 | 0.9 | 7.1 | 7892 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 7.3 | 10.8 | 0.9 | 7.3 | 7892 | 33 |
| k8s3:rl-pointer|joint-emp | 8.0 | 11.9 | 0.9 | 8.0 | 7892 | 33 |
| k8s3:rl-pointer-argmax | 11.9 | 12.4 | 4.0 | 11.8 | 7892 | 33 |
| k8s3:pool-rl-pointer | 12.5 | 13.3 | 4.0 | 12.3 | 7892 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 12.9 | 13.3 | 0.9 | 12.9 | 7892 | 33 |
| k8s3:rl-pointer | 13.1 | 13.9 | 1.5 | 13.1 | 7892 | 33 |
| k8s2:g9-trees | 15.3 | 13.5 | 0.9 | 15.3 | 7892 | 33 |
| k8s2:g9-trees-v3 | 16.3 | 13.6 | 0.9 | 16.3 | 7892 | 33 |
| k8s3:pool-jev-pointer | 20.0 | 15.4 | 7.4 | 19.6 | 7892 | 33 |
| k8s2:jev-pointer|joint-emp | 20.1 | 16.3 | 3.5 | 19.9 | 7892 | 33 |
| k8s3:jev-pointer | 21.8 | 16.9 | 8.1 | 21.4 | 7892 | 33 |
| k8s2:gbt-dist|joint-emp | 24.4 | 18.1 | 1.2 | 24.3 | 7892 | 33 |
| k8s3:rules | 26.3 | 16.2 | 1.2 | 26.1 | 7892 | 33 |
| k8s3:gbt-dist-rm | 26.6 | 17.2 | 7.9 | 26.1 | 7892 | 33 |
| k8s3:gbt-dist | 26.8 | 17.4 | 7.8 | 26.3 | 7892 | 33 |
| k8s2:rules | 27.7 | 17.2 | 1.9 | 27.5 | 7892 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 33.8 | 22.0 | 6.4 | 33.7 | 7892 | 33 |
| k8s3:gate-rl-pointer | 37.1 | 21.3 | 12.1 | 36.5 | 7892 | 33 |
| k8s3:pool-rl-pointer-argmax | 38.9 | 21.9 | 12.6 | 38.3 | 7892 | 33 |
| k8s3:pool-jev-pointer-argmax | 57.8 | 30.5 | 18.9 | 57.0 | 7892 | 33 |
| k8s2:rules-sized | 59.5 | 30.4 | 14.2 | 58.9 | 7892 | 33 |
| k8s3:rules-sized | 59.5 | 30.4 | 14.2 | 58.9 | 7892 | 33 |
| k8s3:jev-pointer-argmax | 62.5 | 33.3 | 21.3 | 61.4 | 7892 | 33 |
| k8s3:static | 85.1 | 128.1 | 17.5 | 85.5 | 7892 | 33 |
| k8s2:static | 86.5 | 128.9 | 18.3 | 86.9 | 7892 | 33 |
| k8s2:gate-rl-pointer | 95.0 | 50.3 | 30.0 | 93.6 | 7892 | 33 |
| k8s2:rl-pointer-argmax | 107.8 | 57.2 | 36.5 | 106.4 | 7892 | 33 |
| k8s2:gbt-dist | 109.5 | 54.5 | 30.5 | 108.0 | 7892 | 33 |
| k8s2:gbt-dist-v3 | 110.2 | 55.6 | 30.9 | 108.7 | 7892 | 33 |
| k8s2:jev-pointer | 111.8 | 58.0 | 36.4 | 110.3 | 7892 | 33 |

## Leaderboard: k8s-2 | ru_maxrss | new-heldout/job (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:jev-pointer|joint-emp | 12.2 | 14.5 | 0.8 | 12.1 | 9757 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 12.3 | 14.6 | 0.8 | 12.2 | 9757 | 33 |
| k8s3:pool-jev-pointer|joint-emp | 12.3 | 13.6 | 1.1 | 12.2 | 9757 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 13.2 | 12.9 | 0.7 | 13.0 | 9757 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 14.4 | 14.0 | 1.3 | 14.3 | 9757 | 33 |
| k8s3:rl-pointer|joint-emp | 14.4 | 17.9 | 0.7 | 14.3 | 9757 | 33 |
| k8s3:gbt-dist|joint-emp | 14.7 | 13.9 | 1.1 | 14.5 | 9757 | 33 |
| k8s3:g9-trees-rm | 14.8 | 13.3 | 0.7 | 14.7 | 9757 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 15.0 | 14.3 | 1.1 | 14.9 | 9757 | 33 |
| k8s2:g9-trees | 15.5 | 13.6 | 0.7 | 15.4 | 9757 | 33 |
| k8s2:g9-trees-v3 | 16.4 | 13.8 | 0.7 | 16.3 | 9757 | 33 |
| k8s3:g9-trees | 17.1 | 13.9 | 0.7 | 16.9 | 9757 | 33 |
| k8s2:jev-pointer|joint-emp | 19.9 | 16.8 | 3.0 | 19.7 | 9757 | 33 |
| k8s3:rl-pointer | 23.3 | 20.8 | 3.5 | 23.1 | 9757 | 33 |
| k8s2:gbt-dist|joint-emp | 24.8 | 17.4 | 1.0 | 24.5 | 9757 | 33 |
| k8s3:rules | 27.2 | 16.9 | 0.9 | 26.9 | 9757 | 33 |
| k8s2:rules | 28.7 | 17.7 | 1.7 | 28.3 | 9757 | 33 |
| k8s3:gate-rl-pointer | 28.7 | 22.1 | 5.7 | 28.4 | 9757 | 33 |
| k8s3:rl-pointer-argmax | 29.3 | 21.8 | 8.3 | 29.0 | 9757 | 33 |
| k8s3:pool-rl-pointer | 30.5 | 21.2 | 8.5 | 30.1 | 9757 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 34.8 | 21.8 | 6.6 | 34.3 | 9757 | 33 |
| k8s3:pool-jev-pointer | 46.2 | 27.6 | 14.7 | 45.6 | 9757 | 33 |
| k8s3:jev-pointer | 48.0 | 30.0 | 15.3 | 47.4 | 9757 | 33 |
| k8s3:gbt-dist | 52.0 | 29.0 | 14.5 | 51.4 | 9757 | 33 |
| k8s3:gbt-dist-rm | 54.6 | 30.2 | 15.7 | 53.9 | 9757 | 33 |
| k8s2:rules-sized | 58.3 | 30.6 | 13.2 | 57.5 | 9757 | 33 |
| k8s3:rules-sized | 58.3 | 30.6 | 13.2 | 57.5 | 9757 | 33 |
| k8s3:pool-rl-pointer-argmax | 68.8 | 37.7 | 21.0 | 68.0 | 9757 | 33 |
| k8s3:static | 84.7 | 126.7 | 17.5 | 85.0 | 9757 | 33 |
| k8s2:static | 86.1 | 127.5 | 18.4 | 86.4 | 9757 | 33 |
| k8s3:pool-jev-pointer-argmax | 87.4 | 47.2 | 26.6 | 86.3 | 9757 | 33 |
| k8s2:gate-rl-pointer | 88.6 | 48.7 | 27.9 | 87.5 | 9757 | 33 |
| k8s3:jev-pointer-argmax | 91.5 | 50.5 | 28.4 | 90.3 | 9757 | 33 |
| k8s2:rl-pointer-argmax | 102.2 | 55.4 | 34.2 | 100.9 | 9757 | 33 |
| k8s2:jev-pointer | 107.9 | 56.9 | 34.8 | 106.5 | 9757 | 33 |
| k8s2:gbt-dist-v3 | 110.6 | 55.3 | 31.0 | 109.1 | 9757 | 33 |
| k8s2:gbt-dist | 111.7 | 55.8 | 31.0 | 110.2 | 9757 | 33 |

## Leaderboard: k8s-2 | ru_maxrss | new-heldout/flyte (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 12.8 | 13.8 | 1.1 | 12.7 | 9757 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 13.0 | 15.4 | 0.8 | 12.9 | 9757 | 33 |
| k8s3:jev-pointer|joint-emp | 13.0 | 15.3 | 0.9 | 12.9 | 9757 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 13.8 | 13.0 | 0.7 | 13.7 | 9757 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 15.0 | 13.9 | 1.3 | 14.8 | 9757 | 33 |
| k8s3:rl-pointer|joint-emp | 15.1 | 18.6 | 0.7 | 14.9 | 9757 | 33 |
| k8s3:g9-trees-rm | 15.1 | 13.4 | 0.7 | 15.0 | 9757 | 33 |
| k8s3:gbt-dist|joint-emp | 15.5 | 14.0 | 1.1 | 15.3 | 9757 | 33 |
| k8s2:g9-trees | 15.7 | 13.6 | 0.7 | 15.5 | 9757 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 15.8 | 14.3 | 1.1 | 15.7 | 9757 | 33 |
| k8s2:g9-trees-v3 | 16.6 | 13.9 | 0.7 | 16.4 | 9757 | 33 |
| k8s3:g9-trees | 17.7 | 14.0 | 0.7 | 17.6 | 9757 | 33 |
| k8s2:jev-pointer|joint-emp | 20.8 | 16.5 | 3.2 | 20.6 | 9757 | 33 |
| k8s3:rl-pointer | 23.6 | 21.0 | 3.3 | 23.4 | 9757 | 33 |
| k8s2:gbt-dist|joint-emp | 25.3 | 17.5 | 1.0 | 25.0 | 9757 | 33 |
| k8s3:rules | 25.8 | 16.2 | 0.8 | 25.5 | 9757 | 33 |
| k8s2:rules | 27.0 | 16.8 | 1.5 | 26.7 | 9757 | 33 |
| k8s3:gate-rl-pointer | 28.7 | 22.2 | 5.5 | 28.4 | 9757 | 33 |
| k8s3:rl-pointer-argmax | 28.8 | 21.9 | 8.2 | 28.5 | 9757 | 33 |
| k8s3:pool-rl-pointer | 30.6 | 21.3 | 8.4 | 30.3 | 9757 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 34.1 | 21.2 | 5.8 | 33.7 | 9757 | 33 |
| k8s3:pool-jev-pointer | 45.3 | 27.6 | 14.8 | 44.7 | 9757 | 33 |
| k8s3:jev-pointer | 46.2 | 29.9 | 15.2 | 45.6 | 9757 | 33 |
| k8s3:gbt-dist | 52.8 | 29.4 | 15.1 | 52.1 | 9757 | 33 |
| k8s3:gbt-dist-rm | 54.7 | 30.1 | 16.0 | 54.0 | 9757 | 33 |
| k8s2:rules-sized | 58.6 | 30.7 | 14.0 | 57.8 | 9757 | 33 |
| k8s3:rules-sized | 58.6 | 30.7 | 14.0 | 57.8 | 9757 | 33 |
| k8s3:pool-rl-pointer-argmax | 66.8 | 36.8 | 20.8 | 65.9 | 9757 | 33 |
| k8s3:pool-jev-pointer-argmax | 85.3 | 45.6 | 26.7 | 84.2 | 9757 | 33 |
| k8s3:static | 85.9 | 127.8 | 17.5 | 86.2 | 9757 | 33 |
| k8s2:static | 87.0 | 128.4 | 18.1 | 87.3 | 9757 | 33 |
| k8s3:jev-pointer-argmax | 89.4 | 49.6 | 28.2 | 88.3 | 9757 | 33 |
| k8s2:gate-rl-pointer | 99.3 | 52.5 | 31.3 | 98.0 | 9757 | 33 |
| k8s2:gbt-dist | 109.1 | 53.7 | 30.5 | 107.6 | 9757 | 33 |
| k8s2:gbt-dist-v3 | 110.1 | 55.2 | 31.0 | 108.6 | 9757 | 33 |
| k8s2:rl-pointer-argmax | 112.4 | 59.3 | 37.5 | 110.9 | 9757 | 33 |
| k8s2:jev-pointer | 112.5 | 58.7 | 37.0 | 111.1 | 9757 | 33 |

## Leaderboard: k8s-2 | ru_maxrss | new-heldout/all (pooled over folds)

| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |
|---|---|---|---|---|---|---|
| k8s3:pool-jev-pointer|joint-emp | 12.6 | 13.7 | 1.1 | 12.5 | 19514 | 33 |
| k8s3:jev-pointer|joint-emp | 12.6 | 14.9 | 0.8 | 12.5 | 19514 | 33 |
| k8s3:jev-pointer|joint-emp@k2tab | 12.6 | 15.0 | 0.8 | 12.5 | 19514 | 33 |
| k8s2:pool-jev-pointer|joint-emp | 13.5 | 13.0 | 0.7 | 13.4 | 19514 | 33 |
| k8s3:gbt-dist-rm|joint-emp | 14.7 | 14.0 | 1.3 | 14.6 | 19514 | 33 |
| k8s3:rl-pointer|joint-emp | 14.7 | 18.3 | 0.7 | 14.6 | 19514 | 33 |
| k8s3:g9-trees-rm | 15.0 | 13.3 | 0.7 | 14.8 | 19514 | 33 |
| k8s3:gbt-dist|joint-emp | 15.1 | 13.9 | 1.1 | 14.9 | 19514 | 33 |
| k8s3:gbt-dist|joint-emp@k2tab | 15.4 | 14.3 | 1.1 | 15.3 | 19514 | 33 |
| k8s2:g9-trees | 15.6 | 13.6 | 0.7 | 15.4 | 19514 | 33 |
| k8s2:g9-trees-v3 | 16.5 | 13.8 | 0.7 | 16.4 | 19514 | 33 |
| k8s3:g9-trees | 17.4 | 14.0 | 0.7 | 17.2 | 19514 | 33 |
| k8s2:jev-pointer|joint-emp | 20.3 | 16.7 | 3.1 | 20.1 | 19514 | 33 |
| k8s3:rl-pointer | 23.5 | 20.9 | 3.4 | 23.2 | 19514 | 33 |
| k8s2:gbt-dist|joint-emp | 25.0 | 17.4 | 1.0 | 24.7 | 19514 | 33 |
| k8s3:rules | 26.5 | 16.5 | 0.9 | 26.2 | 19514 | 33 |
| k8s2:rules | 27.8 | 17.3 | 1.6 | 27.5 | 19514 | 33 |
| k8s3:gate-rl-pointer | 28.7 | 22.2 | 5.6 | 28.4 | 19514 | 33 |
| k8s3:rl-pointer-argmax | 29.1 | 21.9 | 8.3 | 28.7 | 19514 | 33 |
| k8s3:pool-rl-pointer | 30.6 | 21.2 | 8.5 | 30.2 | 19514 | 33 |
| k8s2:gbt-dist-v3|joint-emp | 34.4 | 21.5 | 6.2 | 34.0 | 19514 | 33 |
| k8s3:pool-jev-pointer | 45.7 | 27.6 | 14.8 | 45.2 | 19514 | 33 |
| k8s3:jev-pointer | 47.1 | 29.9 | 15.2 | 46.5 | 19514 | 33 |
| k8s3:gbt-dist | 52.4 | 29.2 | 14.8 | 51.7 | 19514 | 33 |
| k8s3:gbt-dist-rm | 54.6 | 30.2 | 15.9 | 54.0 | 19514 | 33 |
| k8s2:rules-sized | 58.4 | 30.7 | 13.6 | 57.7 | 19514 | 33 |
| k8s3:rules-sized | 58.4 | 30.7 | 13.6 | 57.7 | 19514 | 33 |
| k8s3:pool-rl-pointer-argmax | 67.8 | 37.2 | 20.9 | 66.9 | 19514 | 33 |
| k8s3:static | 85.3 | 127.3 | 17.5 | 85.6 | 19514 | 33 |
| k8s3:pool-jev-pointer-argmax | 86.4 | 46.4 | 26.7 | 85.3 | 19514 | 33 |
| k8s2:static | 86.6 | 127.9 | 18.2 | 86.8 | 19514 | 33 |
| k8s3:jev-pointer-argmax | 90.5 | 50.1 | 28.3 | 89.3 | 19514 | 33 |
| k8s2:gate-rl-pointer | 93.9 | 50.6 | 29.6 | 92.7 | 19514 | 33 |
| k8s2:rl-pointer-argmax | 107.3 | 57.3 | 35.8 | 105.9 | 19514 | 33 |
| k8s2:jev-pointer | 110.2 | 57.8 | 35.9 | 108.8 | 19514 | 33 |
| k8s2:gbt-dist-v3 | 110.3 | 55.2 | 31.0 | 108.9 | 19514 | 33 |
| k8s2:gbt-dist | 110.4 | 54.7 | 30.7 | 108.9 | 19514 | 33 |

## Trees: regret on held-out families by number of addendum training families

| approach | stratum | regret by k | slope per family [95% CI], p |
|---|---|---|---|
| gbt-dist | cpu (27) | 0: 167.3, 6: 98.4, 12: 88.0, 22: 72.6 | -3.86 [-5.42, -2.47], p = 0.0000 |
| gbt-dist | gpu (6) | 0: 3.8, 6: 3.9, 12: 3.9, 22: 4.0 | +0.01 [-0.01, +0.03], p = 0.8750 |
| gbt-dist|joint-emp | cpu (27) | 0: 29.2, 6: 21.2, 12: 17.9, 22: 15.7 | -0.58 [-1.11, -0.19], p = 0.0024 |
| gbt-dist|joint-emp | gpu (6) | 0: 3.6, 6: 3.7, 12: 3.7, 22: 3.5 | -0.01 [-0.02, +0.00], p = 0.6250 |

## Counts

```
{
 "0": {
  "pods": {
   "k8s2-test/job": 5095,
   "k8s2-test/flyte": 5095,
   "k8s2-test/all": 10190,
   "k8s2-test/job-first": 2154,
   "k8s2-ood/job": 6416,
   "k8s2-ood/flyte": 6416,
   "k8s2-ood/all": 12832,
   "k8s2-ood/job-first": 2811,
   "new-test/job": 1310,
   "new-test/flyte": 1310,
   "new-test/all": 2620,
   "new-test/job-first": 655,
   "new-heldout/job": 3235,
   "new-heldout/flyte": 3235,
   "new-heldout/all": 6470,
   "new-heldout/job-first": 1619
  },
  "missing_approaches": []
 },
 "1": {
  "pods": {
   "k8s2-test/job": 5095,
   "k8s2-test/flyte": 5095,
   "k8s2-test/all": 10190,
   "k8s2-test/job-first": 2154,
   "k8s2-ood/job": 6416,
   "k8s2-ood/flyte": 6416,
   "k8s2-ood/all": 12832,
   "k8s2-ood/job-first": 2811,
   "new-test/job": 1318,
   "new-test/flyte": 1318,
   "new-test/all": 2636,
   "new-test/job-first": 659,
   "new-heldout/job": 3265,
   "new-heldout/flyte": 3265,
   "new-heldout/all": 6530,
   "new-heldout/job-first": 1633
  },
  "missing_approaches": []
 },
 "2": {
  "pods": {
   "k8s2-test/job": 5095,
   "k8s2-test/flyte": 5095,
   "k8s2-test/all": 10190,
   "k8s2-test/job-first": 2154,
   "k8s2-ood/job": 6416,
   "k8s2-ood/flyte": 6416,
   "k8s2-ood/all": 12832,
   "k8s2-ood/job-first": 2811,
   "new-test/job": 1318,
   "new-test/flyte": 1318,
   "new-test/all": 2636,
   "new-test/job-first": 660,
   "new-heldout/job": 3257,
   "new-heldout/flyte": 3257,
   "new-heldout/all": 6514,
   "new-heldout/job-first": 1628
  },
  "missing_approaches": []
 }
}
```
