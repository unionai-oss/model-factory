## Primary comparison

- g9-trees - rules-sized, Job pods, k8s-2: **-68.9 [-178.4, -6.9], p = 0.004** (200 pods, 9 families, 9 below zero)
- decision: **rule 1: the residual beats the rule on new code**
- rt-k8sval-3: -61.9 [-162.6, -5.0], p = 0.004; rule 4 (sign flips): False

## Job pods

| approach | regret k8s-2 | dollar k8s-2 | 1st-attempt fail k8s-2 | regret rt-k8sval-3 | dollar rt-k8sval-3 | 1st-attempt fail rt-k8sval-3 |
|---|---|---|---|---|---|---|
| g9-trees | 5.8 | 3.5 | 0.0 | 8.1 | 5.1 | 0.0 |
| rules-sized | 74.7 | 25.2 | 0.0 | 70.0 | 24.1 | 0.0 |
| jev-pointer|joint-emp | 2.0 | 2.4 | 0.0 | 2.5 | 2.9 | 0.0 |
| pool-jev-pointer|joint-emp | 2.0 | 2.2 | 0.0 | 3.3 | 3.7 | 0.0 |
| gate-rl-pointer | 9.9 | 8.0 | 1.5 | 8.0 | 5.8 | 0.0 |
| rl-pointer-argmax | 6.3 | 5.3 | 1.5 | 5.9 | 4.7 | 0.0 |
| gbt-dist | 14.7 | 9.9 | 1.0 | 19.4 | 13.0 | 0.0 |
| gbt-dist|joint-emp | 6.5 | 5.5 | 0.0 | 7.4 | 7.0 | 0.0 |
| rules | 80.7 | 25.9 | 0.0 | 75.8 | 24.8 | 0.0 |
| static | 126.8 | 171.9 | 0.0 | 194.6 | 289.3 | 0.0 |

Paired differences vs rules-sized, Job pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| g9-trees | -68.9 [-178.4, -6.9], p = 0.004 | -61.9 [-162.6, -5.0], p = 0.004 |
| jev-pointer|joint-emp | -72.7 [-188.8, -7.0], p = 0.008 | -67.5 [-176.4, -6.1], p = 0.004 |
| pool-jev-pointer|joint-emp | -72.7 [-188.9, -7.0], p = 0.004 | -66.8 [-174.7, -5.8], p = 0.004 |
| gate-rl-pointer | -64.8 [-180.4, +0.8], p = 0.156 | -62.1 [-167.1, -2.0], p = 0.086 |
| rl-pointer-argmax | -68.4 [-182.5, -3.6], p = 0.055 | -64.2 [-168.0, -4.8], p = 0.016 |
| gbt-dist | -59.9 [-166.3, +0.6], p = 0.156 | -50.7 [-140.3, +1.4], p = 0.227 |
| gbt-dist|joint-emp | -68.2 [-177.4, -5.9], p = 0.012 | -62.6 [-164.8, -3.8], p = 0.039 |
| rules | +6.0 [+0.0, +18.2], p = 1.000 | +5.7 [+0.0, +17.6], p = 1.000 |
| static | +52.1 [-41.7, +121.1], p = 0.242 | +124.6 [+7.5, +218.8], p = 0.059 |

Paired differences vs g9-trees, Job pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| rules-sized | +68.9 [+6.9, +178.4], p = 0.004 | +61.9 [+5.0, +162.6], p = 0.004 |
| jev-pointer|joint-emp | -3.9 [-10.5, +0.2], p = 0.234 | -5.6 [-13.8, -0.9], p = 0.031 |
| pool-jev-pointer|joint-emp | -3.8 [-10.4, -0.0], p = 0.203 | -4.8 [-12.1, -0.7], p = 0.031 |
| gate-rl-pointer | +4.0 [-2.2, +8.9], p = 0.246 | -0.2 [-5.1, +4.1], p = 0.996 |
| rl-pointer-argmax | +0.4 [-4.8, +5.4], p = 0.922 | -2.2 [-5.7, +0.6], p = 0.391 |
| gbt-dist | +8.9 [+5.2, +13.0], p = 0.004 | +11.3 [+3.6, +22.6], p = 0.012 |
| gbt-dist|joint-emp | +0.7 [-0.6, +1.8], p = 0.266 | -0.7 [-2.9, +1.9], p = 0.695 |
| rules | +74.8 [+6.9, +196.5], p = 0.004 | +67.7 [+5.0, +180.1], p = 0.004 |
| static | +121.0 [+83.3, +155.3], p = 0.004 | +186.5 [+128.6, +237.0], p = 0.004 |

## Flyte pods

| approach | regret k8s-2 | dollar k8s-2 | 1st-attempt fail k8s-2 | regret rt-k8sval-3 | dollar rt-k8sval-3 | 1st-attempt fail rt-k8sval-3 |
|---|---|---|---|---|---|---|
| g9-trees | 6.7 | 3.7 | 0.0 | 8.0 | 4.4 | 0.0 |
| rules-sized | 78.0 | 24.3 | 0.0 | 74.8 | 23.4 | 0.0 |
| jev-pointer|joint-emp | 2.0 | 1.7 | 0.0 | 2.8 | 2.8 | 0.0 |
| pool-jev-pointer|joint-emp | 2.0 | 2.6 | 0.0 | 3.3 | 2.9 | 0.0 |
| gate-rl-pointer | 10.3 | 10.4 | 2.0 | 9.6 | 8.6 | 0.5 |
| rl-pointer-argmax | 7.3 | 6.5 | 2.5 | 5.9 | 4.8 | 0.5 |
| gbt-dist | 15.0 | 10.9 | 0.5 | 23.4 | 17.9 | 0.5 |
| gbt-dist|joint-emp | 6.9 | 5.7 | 0.0 | 10.5 | 7.8 | 0.0 |
| rules | 84.2 | 25.0 | 0.0 | 80.9 | 24.1 | 0.0 |
| static | 132.3 | 175.4 | 0.0 | 202.0 | 295.4 | 0.0 |

Paired differences vs rules-sized, Flyte pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| g9-trees | -71.3 [-188.0, -5.2], p = 0.016 | -66.8 [-178.0, -4.1], p = 0.016 |
| jev-pointer|joint-emp | -76.0 [-200.0, -5.9], p = 0.016 | -72.0 [-191.0, -4.9], p = 0.016 |
| pool-jev-pointer|joint-emp | -76.0 [-201.1, -5.3], p = 0.016 | -71.4 [-189.4, -5.0], p = 0.016 |
| gate-rl-pointer | -67.7 [-189.7, +1.9], p = 0.184 | -65.1 [-178.2, -0.2], p = 0.129 |
| rl-pointer-argmax | -70.7 [-191.5, -2.0], p = 0.066 | -68.8 [-184.3, -3.1], p = 0.062 |
| gbt-dist | -63.1 [-173.7, -0.2], p = 0.125 | -51.4 [-146.0, +3.5], p = 0.348 |
| gbt-dist|joint-emp | -71.1 [-188.9, -4.1], p = 0.055 | -64.3 [-171.8, -2.7], p = 0.078 |
| rules | +6.2 [+0.0, +19.0], p = 1.000 | +6.1 [+0.0, +18.7], p = 1.000 |
| static | +54.2 [-41.1, +124.3], p = 0.223 | +127.3 [+8.0, +223.0], p = 0.059 |

Paired differences vs g9-trees, Flyte pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| rules-sized | +71.3 [+5.2, +188.0], p = 0.016 | +66.8 [+4.1, +178.0], p = 0.016 |
| jev-pointer|joint-emp | -4.7 [-12.2, -0.2], p = 0.125 | -5.2 [-13.1, -0.7], p = 0.031 |
| pool-jev-pointer|joint-emp | -4.8 [-13.0, -0.0], p = 0.172 | -4.6 [-11.5, -0.7], p = 0.031 |
| gate-rl-pointer | +3.6 [-2.1, +8.2], p = 0.254 | +1.7 [-1.4, +5.2], p = 0.324 |
| rl-pointer-argmax | +0.5 [-4.6, +5.0], p = 0.984 | -2.0 [-6.4, +1.8], p = 0.500 |
| gbt-dist | +8.2 [+4.1, +14.6], p = 0.004 | +15.4 [+6.2, +32.0], p = 0.004 |
| gbt-dist|joint-emp | +0.1 [-1.2, +1.6], p = 0.703 | +2.5 [-0.8, +6.8], p = 0.344 |
| rules | +77.5 [+5.2, +206.8], p = 0.016 | +72.9 [+4.1, +196.8], p = 0.016 |
| static | +125.5 [+85.5, +163.7], p = 0.004 | +194.1 [+134.8, +244.2], p = 0.004 |

## all pods

| approach | regret k8s-2 | dollar k8s-2 | 1st-attempt fail k8s-2 | regret rt-k8sval-3 | dollar rt-k8sval-3 | 1st-attempt fail rt-k8sval-3 |
|---|---|---|---|---|---|---|
| g9-trees | 6.3 | 3.6 | 0.0 | 8.0 | 4.8 | 0.0 |
| rules-sized | 76.4 | 24.8 | 0.0 | 72.4 | 23.7 | 0.0 |
| jev-pointer|joint-emp | 2.0 | 2.1 | 0.0 | 2.7 | 2.8 | 0.0 |
| pool-jev-pointer|joint-emp | 2.0 | 2.4 | 0.0 | 3.3 | 3.3 | 0.0 |
| gate-rl-pointer | 10.1 | 9.2 | 1.7 | 8.8 | 7.2 | 0.2 |
| rl-pointer-argmax | 6.8 | 5.9 | 2.0 | 5.9 | 4.7 | 0.2 |
| gbt-dist | 14.9 | 10.4 | 0.7 | 21.4 | 15.4 | 0.2 |
| gbt-dist|joint-emp | 6.7 | 5.6 | 0.0 | 8.9 | 7.4 | 0.0 |
| rules | 82.4 | 25.5 | 0.0 | 78.3 | 24.4 | 0.0 |
| static | 129.6 | 173.6 | 0.0 | 198.3 | 292.4 | 0.0 |

Paired differences vs rules-sized, all pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| g9-trees | -70.1 [-183.2, -6.1], p = 0.004 | -64.4 [-170.3, -4.5], p = 0.004 |
| jev-pointer|joint-emp | -74.4 [-194.5, -6.5], p = 0.012 | -69.7 [-183.7, -5.5], p = 0.004 |
| pool-jev-pointer|joint-emp | -74.4 [-195.0, -6.2], p = 0.008 | -69.1 [-182.1, -5.4], p = 0.004 |
| gate-rl-pointer | -66.3 [-184.9, +1.2], p = 0.172 | -63.6 [-172.9, -1.1], p = 0.113 |
| rl-pointer-argmax | -69.6 [-187.1, -2.7], p = 0.062 | -66.5 [-176.1, -3.9], p = 0.031 |
| gbt-dist | -61.5 [-170.1, +0.1], p = 0.133 | -51.0 [-143.2, +2.4], p = 0.297 |
| gbt-dist|joint-emp | -69.7 [-183.1, -5.0], p = 0.020 | -63.5 [-168.3, -3.2], p = 0.055 |
| rules | +6.1 [+0.0, +18.6], p = 1.000 | +5.9 [+0.0, +18.1], p = 1.000 |
| static | +53.2 [-41.4, +122.8], p = 0.234 | +125.9 [+7.7, +220.9], p = 0.059 |

Paired differences vs g9-trees, all pods (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| rules-sized | +70.1 [+6.1, +183.2], p = 0.004 | +64.4 [+4.5, +170.3], p = 0.004 |
| jev-pointer|joint-emp | -4.3 [-11.3, -0.0], p = 0.188 | -5.4 [-13.5, -0.8], p = 0.031 |
| pool-jev-pointer|joint-emp | -4.3 [-11.7, -0.0], p = 0.172 | -4.7 [-11.8, -0.7], p = 0.031 |
| gate-rl-pointer | +3.8 [-2.1, +8.5], p = 0.238 | +0.8 [-2.9, +3.9], p = 0.641 |
| rl-pointer-argmax | +0.5 [-4.6, +4.8], p = 0.977 | -2.1 [-6.0, +1.0], p = 0.453 |
| gbt-dist | +8.6 [+4.9, +13.6], p = 0.004 | +13.3 [+6.0, +27.0], p = 0.004 |
| gbt-dist|joint-emp | +0.4 [-0.8, +1.6], p = 0.453 | +0.9 [-1.2, +3.3], p = 0.430 |
| rules | +76.2 [+6.1, +201.7], p = 0.004 | +70.3 [+4.5, +188.4], p = 0.004 |
| static | +123.3 [+84.5, +159.3], p = 0.004 | +190.3 [+132.1, +240.3], p = 0.004 |

## Job pods, first runs

| approach | regret k8s-2 | dollar k8s-2 | 1st-attempt fail k8s-2 | regret rt-k8sval-3 | dollar rt-k8sval-3 | 1st-attempt fail rt-k8sval-3 |
|---|---|---|---|---|---|---|
| g9-trees | 9.8 | 5.0 | 0.0 | 13.0 | 6.7 | 0.0 |
| rules-sized | 141.1 | 43.1 | 0.0 | 132.6 | 41.2 | 0.0 |
| jev-pointer|joint-emp | 2.3 | 3.2 | 0.0 | 2.1 | 2.6 | 0.0 |
| pool-jev-pointer|joint-emp | 2.3 | 2.7 | 0.0 | 3.9 | 4.5 | 0.0 |
| gate-rl-pointer | 11.4 | 8.3 | 1.0 | 11.6 | 6.9 | 0.0 |
| rl-pointer-argmax | 7.1 | 5.8 | 1.0 | 8.8 | 6.3 | 0.0 |
| gbt-dist | 21.5 | 13.4 | 1.0 | 31.1 | 19.1 | 0.0 |
| gbt-dist|joint-emp | 11.1 | 9.0 | 0.0 | 12.3 | 10.9 | 0.0 |
| rules | 141.1 | 43.1 | 0.0 | 132.6 | 41.2 | 0.0 |
| static | 135.5 | 183.8 | 0.0 | 205.5 | 307.8 | 0.0 |

Paired differences vs rules-sized, Job pods, first runs (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| g9-trees | -131.3 [-317.7, -8.4], p = 0.031 | -119.6 [-291.8, -5.9], p = 0.062 |
| jev-pointer|joint-emp | -138.8 [-336.7, -8.2], p = 0.047 | -130.5 [-316.6, -7.8], p = 0.031 |
| pool-jev-pointer|joint-emp | -138.8 [-336.6, -8.4], p = 0.047 | -128.6 [-313.2, -6.9], p = 0.062 |
| gate-rl-pointer | -129.6 [-325.3, -0.8], p = 0.121 | -120.9 [-299.7, -2.2], p = 0.109 |
| rl-pointer-argmax | -134.0 [-328.5, -5.7], p = 0.078 | -123.8 [-302.1, -5.5], p = 0.078 |
| gbt-dist | -119.6 [-299.2, +0.5], p = 0.121 | -101.5 [-253.9, +1.7], p = 0.141 |
| gbt-dist|joint-emp | -129.9 [-317.0, -5.9], p = 0.078 | -120.2 [-295.3, -3.0], p = 0.094 |
| rules | +0.0 [+0.0, +0.0], p = 1.000 | +0.0 [+0.0, +0.0], p = 1.000 |
| static | -5.6 [-189.3, +127.2], p = 0.848 | +73.0 [-132.6, +230.6], p = 0.258 |

Paired differences vs g9-trees, Job pods, first runs (points, family-clustered 95% CI, sign-flip p):

| approach | k8s-2 | rt-k8sval-3 |
|---|---|---|
| rules-sized | +131.3 [+8.4, +317.7], p = 0.031 | +119.6 [+5.9, +291.8], p = 0.062 |
| jev-pointer|joint-emp | -7.5 [-18.9, +0.5], p = 0.234 | -10.9 [-24.7, -1.6], p = 0.031 |
| pool-jev-pointer|joint-emp | -7.5 [-18.7, +0.1], p = 0.203 | -9.0 [-21.4, -0.9], p = 0.031 |
| gate-rl-pointer | +1.6 [-7.5, +8.5], p = 0.500 | -1.3 [-8.4, +5.2], p = 0.926 |
| rl-pointer-argmax | -2.7 [-10.9, +3.9], p = 0.578 | -4.2 [-10.2, +1.4], p = 0.391 |
| gbt-dist | +11.7 [+5.3, +19.3], p = 0.012 | +18.1 [+4.1, +39.1], p = 0.008 |
| gbt-dist|joint-emp | +1.3 [-1.2, +3.7], p = 0.297 | -0.6 [-4.2, +3.8], p = 1.000 |
| rules | +131.3 [+8.4, +317.7], p = 0.031 | +119.6 [+5.9, +291.8], p = 0.062 |
| static | +125.7 [+92.8, +152.2], p = 0.004 | +192.6 [+137.1, +246.6], p = 0.004 |

## Per-family regret, Job pods, k8s-2 (%)

| approach | cpu:io_bound | cpu:mixed_phases | cpu:numpy_blas | cpu:pandas_serial | cpu:polars_groupby | cpu:process_pool | cpu:python_threadpool | cpu:sklearn_ensemble | cpu:torch_cpu |
|---|---|---|---|---|---|---|---|---|---|
| g9-trees | 29.9 | 8.1 | 1.6 | 0.0 | 5.9 | 1.1 | 4.3 | 1.7 | 0.0 |
| rules-sized | 486.5 | 27.4 | 3.4 | 6.1 | 10.3 | 23.0 | 64.9 | 8.4 | 2.4 |
| jev-pointer|joint-emp | 2.7 | 3.3 | 4.3 | 0.0 | 5.1 | 1.2 | 0.6 | 2.7 | 0.0 |
| pool-jev-pointer|joint-emp | 3.0 | 4.6 | 2.7 | 0.0 | 5.5 | 1.0 | 0.6 | 2.4 | 0.0 |
| gate-rl-pointer | 14.1 | 8.3 | 6.2 | 9.3 | 21.4 | 10.5 | 5.7 | 4.5 | 6.0 |
| rl-pointer-argmax | 14.6 | 2.3 | 4.2 | 0.0 | 20.6 | 6.6 | 2.8 | 3.3 | 0.0 |
| gbt-dist | 51.5 | 8.7 | 9.6 | 14.2 | 12.4 | 12.3 | 9.1 | 5.4 | 5.0 |
| gbt-dist|joint-emp | 31.6 | 7.8 | 5.2 | 0.0 | 8.8 | 2.6 | 1.1 | 2.5 | 0.0 |
| rules | 536.1 | 27.4 | 3.4 | 6.1 | 10.3 | 23.0 | 64.9 | 8.4 | 2.4 |
| static | 226.1 | 50.9 | 175.3 | 23.0 | 137.3 | 112.6 | 133.5 | 93.0 | 170.7 |
| pods | 24 | 14 | 14 | 25 | 24 | 28 | 24 | 19 | 28 |

## Per-family regret, Job pods, rt-k8sval-3 (%)

| approach | cpu:io_bound | cpu:mixed_phases | cpu:numpy_blas | cpu:pandas_serial | cpu:polars_groupby | cpu:process_pool | cpu:python_threadpool | cpu:sklearn_ensemble | cpu:torch_cpu |
|---|---|---|---|---|---|---|---|---|---|
| g9-trees | 37.0 | 3.4 | 0.0 | 0.0 | 12.0 | 5.2 | 6.7 | 5.0 | 0.0 |
| rules-sized | 455.3 | 20.7 | 3.3 | 5.7 | 12.6 | 20.8 | 63.0 | 7.4 | 2.4 |
