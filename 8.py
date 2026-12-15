import multiprocessing as mp
import os
import time
import numpy as np
import pandas as pd


def run_out_of_core(csv_file: str):
    chunk_sums = {}
    chunk_counts = {}

    for chunk in pd.read_csv(csv_file, chunksize=300_000):
        filtered = chunk[chunk["score"] > 50]
        grp = filtered.groupby("dept")["bonus"].agg(["sum", "count"])
        for dept, row in grp.iterrows():
            chunk_sums[dept] = chunk_sums.get(dept, 0.0) + float(row["sum"])
            chunk_counts[dept] = chunk_counts.get(dept, 0) + int(row["count"])

    return {dept: chunk_sums[dept] / chunk_counts[dept] for dept in sorted(chunk_sums)}


def main():
    csv_file = "task8_data.csv"
    if not os.path.exists(csv_file):
        n_rows = 1_500_000
        rng = np.random.default_rng(42)
        pd.DataFrame({
            "dept": rng.choice(["IT", "Sales", "HR", "Finance", "Ops"], size=n_rows),
            "score": rng.uniform(0, 100, size=n_rows),
            "bonus": rng.integers(100, 5000, size=n_rows),
        }).to_csv(csv_file, index=False)

    start = time.perf_counter()
    df_pd = pd.read_csv(csv_file)
    out_pd = df_pd[df_pd["score"] > 50].groupby("dept")["bonus"].mean()
    time_pd = time.perf_counter() - start

    print("=== 8.1 & 8.2 Сравнение pandas и Modin ===")
    print(f"pandas время: {time_pd:.4f} сек")

    try:
        os.environ["MODIN_ENGINE"] = "dask"
        os.environ["MODIN_CPUS"] = "1"
        import modin.pandas as mpd

        start = time.perf_counter()
        df_modin = mpd.read_csv(csv_file)
        out_modin = df_modin[df_modin["score"] > 50].groupby("dept")["bonus"].mean()
        time_modin = time.perf_counter() - start

        print(f"Modin время:  {time_modin:.4f} сек")
        print(
            "Результаты совпадают:",
            np.allclose(out_pd.sort_index().to_numpy(), out_modin.sort_index().to_numpy()),
        )
    except Exception as e:
        print(f"Modin не удалось запустить в этом окружении ({type(e).__name__}): {e}")

    out_of_core_mean = run_out_of_core(csv_file)
    print("\nOut-of-core агрегация по чанкам")
    print(out_of_core_mean)


if __name__ == "__main__":
    try:
        mp.set_start_method("fork")
    except RuntimeError:
        pass
    main()