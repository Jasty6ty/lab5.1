import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

df_arrow = pd.read_csv("lab_data.csv", dtype_backend="pyarrow")

#Преобразование DataFrame в Arrow Table
table = pa.Table.from_pandas(df_arrow)

print("Схема таблицы и количество строк\n")
print(table.schema)
print("Количество строк:", table.num_rows, "\n")

#фильтрация
mask = pc.and_(
    pc.greater(table["value"], 0),
    pc.not_equal(table["category"], "D"),
)
filtered_table = table.filter(mask)
print("После фильтрации: ")
print("Количество строк:", filtered_table.num_rows, "\n")


grouped_table = filtered_table.group_by("category").aggregate([
    ("value", "mean"),
])
print("Среднее value по категориям: ")
print(grouped_table, "\n")

result_df = grouped_table.to_pandas(types_mapper=pd.ArrowDtype)
print("Итоговый pandas DataFrame: ")
print(result_df, "\n")

print("Проверка типов столбцов: ")
for col_name, dtype in result_df.dtypes.items():
    print(f"{col_name}: {dtype} | is ArrowDtype? {isinstance(dtype, pd.ArrowDtype)}")