from datetime import datetime
import io
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

pa_table = pa.table({
    "id": pa.array([1, 2, 3, None], type=pa.int64()),
    "name": pa.array(["Анна", "Борис", None, "Вера"], type=pa.string()),
    "created_at": pa.array([
        datetime(2026, 12, 1, 10, 0, 0),
        datetime(2026, 12, 2, 12, 30, 0),
        None,
        datetime(2026, 12, 4, 15, 45, 0),
    ], type=pa.timestamp("us")),
    "is_active": pa.array([True, False, True, None], type=pa.bool_()),
})

print("3.1 Исходная PyArrow Table")
print(pa_table.schema, "\n")

df_with_mapper = pa_table.to_pandas(types_mapper=pd.ArrowDtype)
print("3.2 to_pandas(types_mapper=pd.ArrowDtype)")
print(df_with_mapper.dtypes)
print("Память (deep=True):", df_with_mapper.memory_usage(deep=True).sum(), "байт\n")

df_default = pa_table.to_pandas()
print("3.3 Обычная to_pandas()")
print(df_default.dtypes)
print("Память (deep=True):", df_default.memory_usage(deep=True).sum(), "байт\n")


buffer = io.BytesIO()
with ipc.new_stream(buffer, pa_table.schema) as writer:
    writer.write_table(pa_table)

buffer.seek(0)
with ipc.open_stream(buffer) as reader:
    incoming_table = reader.read_all()

df_stream = incoming_table.to_pandas(types_mapper=pd.ArrowDtype)
print("3.4 DataFrame из внешнего Arrow-потока")
print(df_stream)
print(df_stream.dtypes)