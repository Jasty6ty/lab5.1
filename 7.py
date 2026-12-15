from pathlib import Path
import shutil
import time
import dask.dataframe as dd
import numpy as np
import pandas as pd


n_rows = 5_000_000
rng = np.random.default_rng(42)

df_large = pd.DataFrame({
    "user_id": rng.integers(1, 200_000, size=n_rows),
    "segment": rng.choice(["vip", "standard", "new", "churned"], size=n_rows),
    "amount": rng.uniform(5.0, 1000.0, size=n_rows),
    "is_paid": rng.choice([True, False], size=n_rows),
})

parquet_dir = Path("task7.parquet")
if parquet_dir.exists():
    shutil.rmtree(parquet_dir)

df_large.to_parquet(parquet_dir, index=False)

ddf = dd.read_parquet(parquet_dir).repartition(npartitions=8)
print("Dask DataFrame")
print("Число партиций:", ddf.npartitions)

lazy_query = (
    ddf[ddf["amount"] > 200]
    .groupby("segment")["amount"]
    .mean()
)
print("Ленивый план вычислений")
print(type(lazy_query))

start = time.perf_counter()
res_pd = (
    df_large[df_large["amount"] > 200]
    .groupby("segment")["amount"]
    .mean()
)
time_pd = time.perf_counter() - start

start = time.perf_counter()
res_dd = lazy_query.compute()
time_dd = time.perf_counter() - start

print("\nСравнение времени: pandas vs Dask")
print(f"pandas:{time_pd:.4f} сек")
print(f"Dask:{time_dd:.4f} сек")
print("\nРезультат Dask:")
print(res_dd)