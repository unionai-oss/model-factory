## Primary comparison

- g9-trees - rules-sized, Job pods, k8s-2: **-11.9 [-15.6, -8.1], p = 0.016** (3462 pods, 7 families, 7 below zero)
- decision: **rule 1: the residual beats the rule on new code**
- rt-k8sval-3: -6.6 [-11.1, -1.6], p = 0.047; rule 4 (sign flips): False

## Job pods

| approach | regret k8s-2 | dollar k8s-2 | 1st-attempt fail k8s-2 | regret rt-k8sval-3 | dollar rt-k8sval-3 | 1st-attempt fail rt-k8sval-3 |
|---|---|---|---|---|---|---|
| g9-trees | 12.6 | 13.4 | 0.0 | 16.8 | 19.9 | 0.0 |
| rules-sized | 24.6 | 21.8 | 1.3 | 23.4 | 21.0 | 0.9 |
| jev-pointer|joint-emp | 24.5 | 20.4 | 0.2 | 28.6 | 24.8 | 0.1 |
| pool-jev-pointer|joint-emp | 14.3 | 14.5 | 0.0 | 18.4 | 19.4 | 0.0 |
| gate-rl-pointer | 68.4 | 52.1 | 22.5 | 71.9 | 62.2 | 20.4 |
| rl-pointer-argmax | 82.6 | 59.0 | 27.3 | 78.6 | 59.2 | 25.1 |
| gbt-dist | 79.3 | 62.8 | 26.8 | 76.2 | 65.2 | 24.3 |
| gbt-dist|joint-emp | 12.9 | 14.9 | 0.0 | 16.3 | 20.7 | 0.0 |
| rules | 22.9 | 21.0 | 0.8 | 22.2 | 20.5 | 0.6 |
| static | 77.7 | 128.3 | 0.8 | 127.6 | 217.2 | 0.6 |

Paired differences vs rules-sized, Job pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| g9-trees | -11.9 [-15.6, -8.1], p = 0.016 | -6.6 [-11.1, -1.6], p = 0.047 |
| jev-pointer|joint-emp | -0.0 [-13.6, +22.7], p = 1.000 | +5.2 [-9.2, +29.5], p = 1.000 |
| pool-jev-pointer|joint-emp | -10.3 [-16.1, -3.0], p = 0.062 | -5.0 [-11.6, +3.8], p = 0.281 |
| gate-rl-pointer | +43.9 [+6.7, +101.7], p = 0.125 | +48.5 [+17.3, +97.3], p = 0.016 |
| rl-pointer-argmax | +58.0 [+8.8, +131.8], p = 0.125 | +55.2 [+10.2, +122.5], p = 0.125 |
| gbt-dist | +54.8 [+16.9, +101.1], p = 0.031 | +52.8 [+19.5, +93.8], p = 0.031 |
| gbt-dist|joint-emp | -11.7 [-16.3, -5.9], p = 0.031 | -7.1 [-12.0, -0.2], p = 0.094 |
| rules | -1.7 [-4.6, +0.6], p = 0.344 | -1.2 [-3.8, +0.7], p = 0.438 |
| static | +53.1 [+25.0, +82.3], p = 0.016 | +104.2 [+49.2, +158.6], p = 0.016 |

Paired differences vs g9-trees, Job pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| rules-sized | +11.9 [+8.1, +15.6], p = 0.016 | +6.6 [+1.6, +11.1], p = 0.047 |
| jev-pointer|joint-emp | +11.9 [-1.0, +34.0], p = 0.391 | +11.8 [-2.7, +36.6], p = 0.562 |
| pool-jev-pointer|joint-emp | +1.7 [-2.0, +7.7], p = 0.938 | +1.7 [-3.9, +10.6], p = 1.000 |
| gate-rl-pointer | +55.8 [+16.6, +113.9], p = 0.016 | +55.1 [+20.8, +105.9], p = 0.016 |
| rl-pointer-argmax | +70.0 [+18.6, +144.5], p = 0.047 | +61.8 [+13.5, +130.7], p = 0.094 |
| gbt-dist | +66.7 [+26.9, +114.4], p = 0.031 | +59.4 [+23.7, +102.3], p = 0.031 |
| gbt-dist|joint-emp | +0.2 [-2.5, +3.0], p = 0.719 | -0.4 [-2.6, +2.0], p = 0.812 |
| rules | +10.2 [+6.5, +14.5], p = 0.016 | +5.4 [+0.7, +9.2], p = 0.078 |
| static | +65.1 [+39.2, +91.5], p = 0.016 | +110.8 [+59.4, +163.1], p = 0.016 |

## Flyte pods

| approach | regret k8s-2 | dollar k8s-2 | 1st-attempt fail k8s-2 | regret rt-k8sval-3 | dollar rt-k8sval-3 | 1st-attempt fail rt-k8sval-3 |
|---|---|---|---|---|---|---|
| g9-trees | 12.7 | 13.6 | 0.0 | 16.8 | 19.9 | 0.0 |
| rules-sized | 22.2 | 20.3 | 1.3 | 21.1 | 19.7 | 0.8 |
| jev-pointer|joint-emp | 20.0 | 17.8 | 0.1 | 23.6 | 21.2 | 0.1 |
| pool-jev-pointer|joint-emp | 12.9 | 13.8 | 0.0 | 16.5 | 17.9 | 0.0 |
| gate-rl-pointer | 72.0 | 55.4 | 26.6 | 75.8 | 65.4 | 24.4 |
| rl-pointer-argmax | 85.2 | 63.5 | 31.6 | 81.5 | 62.8 | 29.1 |
| gbt-dist | 81.3 | 63.5 | 27.2 | 78.3 | 65.5 | 24.6 |
| gbt-dist|joint-emp | 12.9 | 15.1 | 0.0 | 16.4 | 20.5 | 0.0 |
| rules | 19.9 | 19.0 | 0.3 | 19.5 | 18.8 | 0.2 |
| static | 78.8 | 130.8 | 0.3 | 129.6 | 222.2 | 0.2 |

Paired differences vs rules-sized, Flyte pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| g9-trees | -9.5 [-12.9, -5.9], p = 0.016 | -4.3 [-7.7, +0.1], p = 0.109 |
| jev-pointer|joint-emp | -2.2 [-11.0, +12.4], p = 0.828 | +2.6 [-7.2, +19.0], p = 1.000 |
| pool-jev-pointer|joint-emp | -9.2 [-13.1, -4.4], p = 0.031 | -4.6 [-8.8, +1.0], p = 0.172 |
| gate-rl-pointer | +49.8 [+12.5, +104.0], p = 0.094 | +54.7 [+21.9, +102.8], p = 0.016 |
| rl-pointer-argmax | +63.1 [+15.2, +127.4], p = 0.094 | +60.4 [+15.8, +122.9], p = 0.094 |
| gbt-dist | +59.2 [+19.3, +106.2], p = 0.047 | +57.3 [+21.4, +100.5], p = 0.031 |
| gbt-dist|joint-emp | -9.2 [-13.5, -4.6], p = 0.031 | -4.6 [-8.9, +1.2], p = 0.188 |
| rules | -2.3 [-5.4, -0.0], p = 0.125 | -1.6 [-4.1, +0.1], p = 0.188 |
| static | +56.6 [+29.5, +85.0], p = 0.016 | +108.6 [+54.9, +162.4], p = 0.016 |

Paired differences vs g9-trees, Flyte pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| rules-sized | +9.5 [+5.9, +12.9], p = 0.016 | +4.3 [-0.1, +7.7], p = 0.109 |
| jev-pointer|joint-emp | +7.3 [-1.2, +20.2], p = 0.438 | +6.8 [-3.3, +22.8], p = 0.609 |
| pool-jev-pointer|joint-emp | +0.3 [-2.4, +3.4], p = 0.906 | -0.3 [-4.2, +4.7], p = 0.844 |
| gate-rl-pointer | +59.3 [+21.0, +112.6], p = 0.016 | +59.0 [+24.0, +107.2], p = 0.016 |
| rl-pointer-argmax | +72.5 [+24.1, +136.3], p = 0.031 | +64.7 [+19.2, +127.3], p = 0.062 |
| gbt-dist | +68.6 [+27.9, +115.8], p = 0.016 | +61.5 [+25.0, +105.3], p = 0.016 |
| gbt-dist|joint-emp | +0.3 [-2.1, +2.2], p = 0.750 | -0.4 [-2.2, +1.5], p = 0.781 |
| rules | +7.2 [+3.1, +11.7], p = 0.031 | +2.7 [-1.8, +6.3], p = 0.312 |
| static | +66.1 [+39.8, +93.2], p = 0.016 | +112.8 [+60.7, +166.3], p = 0.016 |

## all pods

| approach | regret k8s-2 | dollar k8s-2 | 1st-attempt fail k8s-2 | regret rt-k8sval-3 | dollar rt-k8sval-3 | 1st-attempt fail rt-k8sval-3 |
|---|---|---|---|---|---|---|
| g9-trees | 12.7 | 13.5 | 0.0 | 16.8 | 19.9 | 0.0 |
| rules-sized | 23.4 | 21.0 | 1.3 | 22.2 | 20.4 | 0.8 |
| jev-pointer|joint-emp | 22.3 | 19.1 | 0.1 | 26.1 | 23.0 | 0.1 |
| pool-jev-pointer|joint-emp | 13.6 | 14.2 | 0.0 | 17.5 | 18.7 | 0.0 |
| gate-rl-pointer | 70.2 | 53.7 | 24.6 | 73.8 | 63.8 | 22.4 |
| rl-pointer-argmax | 83.9 | 61.3 | 29.4 | 80.0 | 61.0 | 27.1 |
| gbt-dist | 80.3 | 63.2 | 27.0 | 77.2 | 65.3 | 24.5 |
| gbt-dist|joint-emp | 12.9 | 15.0 | 0.0 | 16.4 | 20.6 | 0.0 |
| rules | 21.4 | 20.0 | 0.6 | 20.8 | 19.6 | 0.4 |
| static | 78.2 | 129.6 | 0.6 | 128.6 | 219.7 | 0.4 |

Paired differences vs rules-sized, all pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| g9-trees | -10.7 [-14.2, -7.2], p = 0.016 | -5.4 [-9.3, -0.8], p = 0.078 |
| jev-pointer|joint-emp | -1.1 [-12.3, +17.4], p = 0.953 | +3.9 [-8.1, +24.2], p = 1.000 |
| pool-jev-pointer|joint-emp | -9.7 [-14.5, -3.8], p = 0.031 | -4.8 [-10.1, +2.4], p = 0.203 |
| gate-rl-pointer | +46.9 [+9.8, +103.0], p = 0.125 | +51.6 [+19.9, +100.4], p = 0.016 |
| rl-pointer-argmax | +60.6 [+12.2, +129.6], p = 0.109 | +57.8 [+12.9, +122.7], p = 0.094 |
| gbt-dist | +57.0 [+17.8, +103.9], p = 0.047 | +55.0 [+20.4, +97.5], p = 0.031 |
| gbt-dist|joint-emp | -10.5 [-14.9, -5.3], p = 0.031 | -5.8 [-10.1, +0.5], p = 0.141 |
| rules | -2.0 [-5.0, +0.3], p = 0.250 | -1.4 [-4.0, +0.4], p = 0.344 |
| static | +54.9 [+27.3, +83.5], p = 0.016 | +106.4 [+52.0, +160.5], p = 0.016 |

Paired differences vs g9-trees, all pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| rules-sized | +10.7 [+7.2, +14.2], p = 0.016 | +5.4 [+0.8, +9.3], p = 0.078 |
| jev-pointer|joint-emp | +9.6 [-1.1, +27.1], p = 0.438 | +9.3 [-3.0, +29.8], p = 0.594 |
| pool-jev-pointer|joint-emp | +1.0 [-2.2, +5.5], p = 0.875 | +0.7 [-4.0, +7.7], p = 1.000 |
| gate-rl-pointer | +57.6 [+18.8, +113.2], p = 0.016 | +57.1 [+22.6, +106.7], p = 0.016 |
| rl-pointer-argmax | +71.3 [+21.3, +140.4], p = 0.031 | +63.3 [+16.5, +129.0], p = 0.078 |
| gbt-dist | +67.7 [+27.3, +115.1], p = 0.031 | +60.5 [+24.2, +103.3], p = 0.016 |
| gbt-dist|joint-emp | +0.2 [-2.3, +2.5], p = 0.719 | -0.4 [-2.4, +1.7], p = 0.844 |
| rules | +8.7 [+4.9, +13.0], p = 0.016 | +4.0 [-0.5, +7.6], p = 0.141 |
| static | +65.6 [+39.3, +92.5], p = 0.016 | +111.8 [+60.1, +164.7], p = 0.016 |

## Job pods, first runs

| approach | regret k8s-2 | dollar k8s-2 | 1st-attempt fail k8s-2 | regret rt-k8sval-3 | dollar rt-k8sval-3 | 1st-attempt fail rt-k8sval-3 |
|---|---|---|---|---|---|---|
| g9-trees | 20.3 | 20.2 | 0.0 | 25.5 | 28.5 | 0.0 |
| rules-sized | 35.7 | 31.8 | 1.4 | 34.0 | 30.2 | 1.0 |
| jev-pointer|joint-emp | 44.4 | 34.7 | 0.0 | 50.4 | 40.4 | 0.1 |
| pool-jev-pointer|joint-emp | 24.9 | 23.8 | 0.0 | 31.3 | 30.9 | 0.0 |
| gate-rl-pointer | 85.5 | 63.9 | 21.5 | 89.2 | 76.1 | 19.4 |
| rl-pointer-argmax | 106.4 | 74.9 | 25.9 | 102.8 | 76.8 | 23.9 |
| gbt-dist | 84.2 | 69.5 | 26.1 | 82.8 | 76.9 | 23.3 |
| gbt-dist|joint-emp | 19.1 | 23.2 | 0.0 | 24.1 | 32.0 | 0.0 |
| rules | 33.6 | 30.7 | 0.7 | 32.5 | 29.5 | 0.6 |
| static | 77.6 | 128.2 | 0.7 | 127.6 | 217.2 | 0.6 |

Paired differences vs rules-sized, Job pods, first runs (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| g9-trees | -15.3 [-22.4, -8.9], p = 0.016 | -8.5 [-15.1, -0.7], p = 0.078 |
| jev-pointer|joint-emp | +8.8 [-17.0, +54.3], p = 1.000 | +16.4 [-10.1, +65.3], p = 1.000 |
| pool-jev-pointer|joint-emp | -10.7 [-22.5, +4.7], p = 0.219 | -2.7 [-15.5, +16.0], p = 0.828 |
| gate-rl-pointer | +49.8 [+1.5, +129.0], p = 0.109 | +55.1 [+14.3, +122.5], p = 0.016 |
| rl-pointer-argmax | +70.8 [+4.3, +172.9], p = 0.125 | +68.8 [+7.8, +162.4], p = 0.109 |
| gbt-dist | +48.5 [+10.5, +98.4], p = 0.109 | +48.8 [+15.9, +90.5], p = 0.062 |
| gbt-dist|joint-emp | -16.5 [-26.5, -6.9], p = 0.031 | -9.9 [-19.7, +1.4], p = 0.125 |
| rules | -2.1 [-5.2, +0.4], p = 0.250 | -1.5 [-4.4, +0.6], p = 0.375 |
| static | +41.9 [+15.1, +72.2], p = 0.031 | +93.5 [+42.0, +147.5], p = 0.016 |

Paired differences vs g9-trees, Job pods, first runs (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| rules-sized | +15.3 [+8.9, +22.4], p = 0.016 | +8.5 [+0.7, +15.1], p = 0.078 |
| jev-pointer|joint-emp | +24.1 [-0.9, +67.1], p = 0.344 | +24.9 [-3.0, +73.0], p = 0.328 |
| pool-jev-pointer|joint-emp | +4.6 [-2.7, +16.2], p = 0.750 | +5.8 [-4.0, +22.5], p = 0.922 |
| gate-rl-pointer | +65.2 [+16.4, +141.8], p = 0.031 | +63.7 [+20.4, +131.2], p = 0.031 |
| rl-pointer-argmax | +86.1 [+19.3, +186.4], p = 0.047 | +77.3 [+13.8, +170.4], p = 0.094 |
| gbt-dist | +63.9 [+24.5, +112.2], p = 0.031 | +57.3 [+23.9, +98.7], p = 0.016 |
| gbt-dist|joint-emp | -1.2 [-5.5, +2.8], p = 0.656 | -1.4 [-4.9, +2.2], p = 0.531 |
| rules | +13.3 [+5.7, +21.8], p = 0.016 | +7.0 [-1.2, +14.5], p = 0.141 |
| static | +57.2 [+32.2, +84.4], p = 0.016 | +102.1 [+52.5, +153.9], p = 0.016 |

## Per-family regret, Job pods, k8s-2 (%)

| approach | cpu:arrow_scan | cpu:fft_filter | cpu:polars_join | cpu:shm_reduce | cpu:sparse_cooccur | cpu:sqlite_query | cpu:stream_compress |
|---|---|---|---|---|---|---|---|
| g9-trees | 22.9 | 0.0 | 9.4 | 16.3 | 3.4 | 13.3 | 23.1 |
| rules-sized | 40.3 | 10.2 | 16.1 | 27.8 | 21.1 | 30.0 | 26.9 |
| jev-pointer|joint-emp | 33.4 | 75.4 | 8.2 | 16.8 | 3.5 | 13.5 | 20.1 |
| pool-jev-pointer|joint-emp | 24.9 | 18.6 | 8.2 | 13.5 | 3.1 | 11.0 | 20.7 |
| gate-rl-pointer | 75.1 | 209.8 | 15.5 | 27.5 | 43.0 | 85.8 | 23.7 |
| rl-pointer-argmax | 108.6 | 262.0 | 7.8 | 23.4 | 51.0 | 102.9 | 24.2 |
| gbt-dist | 115.5 | 176.2 | 9.3 | 35.8 | 63.1 | 125.2 | 33.8 |
| gbt-dist|joint-emp | 23.6 | 0.0 | 9.4 | 10.3 | 4.2 | 12.5 | 29.9 |
| rules | 42.4 | 6.3 | 16.1 | 29.4 | 12.0 | 28.4 | 25.9 |
| static | 82.2 | 23.7 | 133.9 | 104.3 | 42.0 | 36.7 | 118.0 |
| pods | 500 | 500 | 500 | 500 | 500 | 462 | 500 |

## Per-family regret, Job pods, rt-k8sval-3 (%)

| approach | cpu:arrow_scan | cpu:fft_filter | cpu:polars_join | cpu:shm_reduce | cpu:sparse_cooccur | cpu:sqlite_query | cpu:stream_compress |
|---|---|---|---|---|---|---|---|
| g9-trees | 32.0 | 0.0 | 13.6 | 19.9 | 4.2 | 14.9 | 32.5 |
| rules-sized | 40.3 | 7.6 | 16.6 | 26.3 | 18.6 | 28.4 | 26.3 |
