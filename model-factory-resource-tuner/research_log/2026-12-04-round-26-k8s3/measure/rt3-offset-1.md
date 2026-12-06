# k8s-3 offset

## Campaign offset (new harness vs stored k8s-2 label)

| family | ok/n | median log2 ru_maxrss | median log2 label | same cell (raw) | same cell (label) | cores ratio |
|---|---|---|---|---|---|---|
| ALL | 550/550 | 0.0054 | 0.008 | 98.4% | 91.6% | 1.0 |
| duckdb_sql | 50/50 | 0.0192 | 0.0192 | 98.0% | 98.0% | 1.0003 |
| io_bound | 50/50 | 0.0203 | 0.0212 | 98.0% | 98.0% | 0.9884 |
| mixed_phases | 50/50 | 0.0001 | 0.0015 | 100.0% | 100.0% | 1.0001 |
| numpy_blas | 50/50 | 0.0177 | 0.0177 | 100.0% | 100.0% | 1.0 |
| pandas_serial | 50/50 | 0.0012 | 0.0036 | 100.0% | 100.0% | 0.9999 |
| polars_groupby | 50/50 | 0.0018 | 0.0048 | 94.0% | 94.0% | 1.0003 |
| process_pool | 50/50 | 0.0148 | 0.8105 | 96.0% | 22.0% | 0.9944 |
| pyarrow_csv | 50/50 | 0.0007 | 0.0024 | 98.0% | 98.0% | 1.0 |
| python_threadpool | 50/50 | 0.0201 | 0.0201 | 100.0% | 100.0% | 0.9998 |
| sklearn_ensemble | 50/50 | -0.0022 | 0.0 | 100.0% | 100.0% | 0.9972 |
| torch_cpu | 50/50 | 0.0004 | 0.0022 | 98.0% | 98.0% | 1.0002 |

## Measurement

```
{
 "cpu_runs": 550,
 "gpu_runs": 0,
 "pair_shards_lost": 0,
 "t4_lost": 0,
 "climbed": 0,
 "l40s_lost": 0,
 "minutes": 113.7
}
```
