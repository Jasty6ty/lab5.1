import pandas as pd
import pyarrow as pa

s_int = pd.Series([10, None, 30, pd.NA, 50], dtype="int64[pyarrow]")
print("2.1 Series int64[pyarrow] с пропусками")
print(s_int)
print("dtype:", s_int.dtype, "\n")


s_arrow_dtype = pd.Series(["Москва", None, "Тула", "Казань"], dtype=pd.ArrowDtype(pa.string()))
s_string_pyarrow = pd.Series(["Москва", None, "Тула", "Казань"], dtype="string[pyarrow]")

print("2.2 Сравнение pd.ArrowDtype(pa.string()) и 'string[pyarrow]'")
print("dtype s_arrow_dtype: ", s_arrow_dtype.dtype)
print("dtype s_string_pyarrow:", s_string_pyarrow.dtype)
print("dtypes равны (==)? ", s_arrow_dtype.dtype == s_string_pyarrow.dtype)
print("Series полностью равны?", s_arrow_dtype.equals(s_string_pyarrow), "\n")


df_sample = pd.DataFrame({
    "city": ["Москва", "Тула", "Казань", None],
    "orders": [120, 85, None, 40],
    "active": [True, False, True, None],
})
parquet_path = "task2.parquet"
df_sample.to_parquet(parquet_path, index=False)

df_from_parquet = pd.read_parquet(parquet_path, dtype_backend="pyarrow")
print("2.3 Чтение Parquet с dtype_backend='pyarrow'")
print(df_from_parquet.dtypes, "\n")

df_arrow_src = pd.DataFrame({
    "city": pd.Series(["Москва", "Тула", "Казань", None], dtype="string[pyarrow]"),
    "orders": pd.Series([120, 85, None, 40], dtype="int64[pyarrow]"),
    "rating": pd.Series([4.8, None, 4.5, 5.0], dtype="double[pyarrow]"),
})

round_trip = "round_trip.parquet"
df_arrow_src.to_parquet(round_trip, index=False)

df_restored = pd.read_parquet(round_trip, dtype_backend="pyarrow")
print("2.4 Round-trip: исходные и восстановленные типы")
print("Исходные:\n", df_arrow_src.dtypes)
print("После round-trip:\n", df_restored.dtypes)
print("Данные совпали?", df_arrow_src.equals(df_restored))