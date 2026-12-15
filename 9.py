from pathlib import Path
import shutil
import time
import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


n_rows = 2_000_000
rand_cols = np.random.default_rng(42)

df_arrow_init = pd.DataFrame({
    "order_id": pd.Series(np.arange(1, n_rows + 1), dtype="int64[pyarrow]"),
    "region": pd.Series(rand_cols.choice(["North", "South", "West", "East"], size=n_rows), dtype="string[pyarrow]"),
    "amount": pd.Series(rand_cols.uniform(10.0, 2000.0, size=n_rows), dtype="double[pyarrow]"),
    "quantity": pd.Series(rand_cols.integers(1, 20, size=n_rows), dtype="int64[pyarrow]"),
})

parquet_path = Path("task9_arrow.parquet")
if parquet_path.exists():
    shutil.rmtree(parquet_path)

table_arrow = pa.Table.from_pandas(df_arrow_init, preserve_index=False)
pq.write_table(table_arrow, parquet_path)

start = time.perf_counter()
df_num = pd.read_parquet(parquet_path)
for col in df_num.select_dtypes(include=["string", "object"]).columns:
    df_num[col] = df_num[col].astype("object")
res_num = df_num[df_num["amount"] > 500].groupby("region", observed=False)["amount"].mean()
time_num = time.perf_counter() - start
num_mb = df_num.memory_usage(deep=True).sum() / (1024 ** 2)

start = time.perf_counter()
df_ar = pd.read_parquet(parquet_path, dtype_backend="pyarrow")
res_ar = df_ar[df_ar["amount"] > 500].groupby("region")["amount"].mean()
time_ar = time.perf_counter() - start
ar_mb = df_ar.memory_usage(deep=True).sum() / (1024 ** 2)

# Вариант В: Dask с Arrow-типами
start = time.perf_counter()
with dask.config.set({"dataframe.dtype_backend": "pyarrow"}):
    ddf_ar = dd.read_parquet(parquet_path, dtype_backend="pyarrow").repartition(npartitions=4)
    res_dd = (
        ddf_ar[ddf_ar["amount"] > 500]
        .groupby("region")["amount"]
        .mean()
        .compute()
    )
time_dd = time.perf_counter() - start

print("Сравнение трёх вариантов")
print(f"Классический pandas (NumPy):{time_num:.4f} сек | память: {num_mb:.2f} МБ")
print(f"pandas с Arrow-типами: {time_ar:.4f} сек | память: {ar_mb:.2f} МБ")
print(f"Dask с Arrow-типами: {time_dd:.4f} сек")
print("\nИтоговые средние amount (> 500) по регионам:")
print(res_ar)