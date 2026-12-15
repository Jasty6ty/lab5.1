import numpy as np
import pandas as pd

n_rows = 200_000
rng = np.random.default_rng(42)

letters = np.array(list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"))
lengths = rng.integers(20, 51, size=n_rows)

descriptions = [
    "".join(rng.choice(letters, size=int(length)))
    for length in lengths
]

mask_none = rng.random(n_rows) < 0.15
descriptions_with_none = [
    None if is_null else desc
    for desc, is_null in zip(descriptions, mask_none)
]

df = pd.DataFrame({
    "id": np.arange(1, n_rows + 1, dtype="int64"),
    "category": rng.choice(["A", "B", "C", "D"], size=n_rows),
    "description": pd.Series(descriptions_with_none, dtype="object"),
    "value": rng.uniform(-100.0, 100.0, size=n_rows),
})

csv_path = "lab_data.csv"
df.to_csv(csv_path, index=False)

#Чтение файла двумя способами
df_std = pd.read_csv(csv_path)
df_arrow = pd.read_csv(csv_path, dtype_backend="pyarrow")

std_mb = df_std.memory_usage(deep=True).sum() / (1024 ** 2)
arrow_mb = df_arrow.memory_usage(deep=True).sum() / (1024 ** 2)

print("Стандартное чтение: ")
print(df_std.dtypes)
print(f"Суммарная глубокая память: {std_mb:.2f} МБ\n")

print("PyArrow-бэкенд: ")
print(df_arrow.dtypes)
print(f"Суммарная глубокая память: {arrow_mb:.2f} МБ")