import tempfile, os, numpy as np
from pathlib import Path
from resource_tuner.bench.measure import write_input
from resource_tuner.bench.workloads import table, col, _floats, _strs
import pyarrow.parquet as pq
d = Path(tempfile.mkdtemp())
specs = {
 "8xf64": table("t","parquet",500_000,_floats("f",8)),
 "f64+cat+str16": table("t2","parquet",500_000,_floats("f",4)+[col("c","cat",distinct=16)]+_strs("s",2,16)),
 "i64 distinct 1e6": table("t3","parquet",500_000,[col("k","i64",distinct=1_000_000)]+_floats("f",2)),
}
for k,s in specs.items():
    p = write_input(s, d, 0)
    t = pq.read_table(p)
    print(f"{k:20s} file={os.path.getsize(p)/2**20:7.1f}MiB arrow={t.nbytes/2**20:7.1f}MiB ratio={t.nbytes/os.path.getsize(p):.2f}")
    try:
        import pandas as pd
        df = t.to_pandas()
        print("   pandas deep mem", round(df.memory_usage(deep=True).sum()/2**20,1))
    except Exception as e: print(e)
