from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

n_rows = 300_000
rand_cols = np.random.default_rng(42)

start_ts = pd.Timestamp("2023-01-01").value // 10**9
end_ts = pd.Timestamp("2024-12-31").value // 10**9
random_secs = rand_cols.integers(start_ts, end_ts + 1, size=n_rows)
order_dates = pd.to_datetime(random_secs, unit="s").normalize()

customer_nums = rand_cols.integers(1, 50_001, size=n_rows)

df_orders = pd.DataFrame({
    "order_id": np.arange(1, n_rows + 1, dtype="int64"),
    "region": rand_cols.choice(["North", "South", "West", "East"], size=n_rows),
    "order_date": order_dates,
    "amount": rand_cols.uniform(10.0, 2000.0, size=n_rows),
    "customer": [f"cust_{num}" for num in customer_nums],
})

df_orders["year"] = df_orders["order_date"].dt.year.astype("int32")

dataset_dir = Path("sales_parquet")
if dataset_dir.exists():
    shutil.rmtree(dataset_dir)

arrow_table = pa.Table.from_pandas(df_orders, preserve_index=False)
pq.write_to_dataset(
    arrow_table,
    root_path=str(dataset_dir),
    partition_cols=["region", "year"],
)

#чтение двумя способами
df_pd_filtered = pd.read_parquet(
    dataset_dir,
    filters=[("region", "==", "North"), ("amount", ">", 500)],
)
arrow_ds = ds.dataset(dataset_dir, format="parquet", partitioning="hive")
fragments_before = len(list(arrow_ds.get_fragments()))

#Фильтр по region для проверки числа фрагментов
region_filter = ds.field("region") == "North"
fragments_after_region = len(list(arrow_ds.get_fragments(filter=region_filter)))

full_filter = (ds.field("region") == "North") & (ds.field("amount") > 500)
filtered_arrow_table = arrow_ds.to_table(filter=full_filter)

print("Фрагменты Arrow Dataset")
print("Фрагментов до фильтрации по region: ", fragments_before)
print("Фрагментов после фильтрации по region:", fragments_after_region)

df_ds_filtered = filtered_arrow_table.to_pandas(types_mapper=pd.ArrowDtype)
print("\nТипы df_ds_filtered:")
print(df_ds_filtered.dtypes, "\n")


print("Сравнение результатов двух способов\n")
print("Строк через pd.read_parquet: ", len(df_pd_filtered))
print("Строк через pyarrow.dataset: ", len(df_ds_filtered))
print("Количество строк совпадает? ", len(df_pd_filtered) == len(df_ds_filtered))

s_pd = df_pd_filtered.sort_values("order_id").reset_index(drop=True)
s_ds = df_ds_filtered.sort_values("order_id").reset_index(drop=True)
print("order_id полностью совпадают? ", (s_pd["order_id"].to_numpy() == s_ds["order_id"].to_numpy()).all())
print("amount полностью совпадают? ", np.allclose(s_pd["amount"].to_numpy(), s_ds["amount"].to_numpy()))