import numpy as np
import pandas as pd
import time

n_rows = 1_000_000
rand_cols = np.random.default_rng(42)

df_numpy = pd.DataFrame({
    "city": pd.Series(rand_cols.choice(["Москва", "Санкт-Петербург", "Тула", "Казань", "Новосибирск"], size=n_rows), dtype="object"),
    "category": pd.Series(rand_cols.choice(["Умные часы", "Наушники", "Смартфоны", "Умные колонки", "Ноутбуку"], size=n_rows), dtype="object"),
    "status": pd.Series(rand_cols.choice(["доставлен", "в пути", "отменён", "оформлен"], size=n_rows), dtype="object"),
})

numpy_bytes = df_numpy.memory_usage(deep=True).sum()
numpy_mb = numpy_bytes / (1024 ** 2)

df_arrow = df_numpy.convert_dtypes(dtype_backend="pyarrow")

arrow_bytes = df_arrow.memory_usage(deep=True).sum()
arrow_mb = arrow_bytes / (1024 ** 2)

print("Сравнение памяти")
print(f"Типы NumPy:\n{df_numpy.dtypes}\n")
print(f"Типы Arrow:\n{df_arrow.dtypes}\n")
print(f"Память (NumPy object):{numpy_mb:.2f} МБ")
print(f"Память (PyArrow):{arrow_mb:.2f} МБ")


start = time.perf_counter()
df_numpy.groupby(["city", "category"])["status"].count()
time_np = time.perf_counter() - start

start = time.perf_counter()
df_arrow.groupby(["city", "category"])["status"].count()
time_ar = time.perf_counter() - start

print("1.4 Скорость groupby")
print(f"NumPy object:{time_np:.4f} сек")
print(f"PyArrow: {time_ar:.4f} сек")
print(f"PyArrow быстрее в {time_np / time_ar:.2f} раза")