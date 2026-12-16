import time

import numpy as np


def bootstrap(values, repeats=1000, statistic=np.mean, seed=42):
    """Метод для построения бутстреп-выборки оценок заданной статистики.

    Args:
        values: numpy.ndarray. Одномерный массив наблюдений.
        repeats: int. Количество повторных выборок с возвращением.
        statistic: callable. Функция расчёта статистики (например, np.mean или np.median).
        seed: int. Начальное значение генератора случайных чисел.

    Returns:
        numpy.ndarray: Массив значений статистики по всем повторам.
    """
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    results = []

    for _ in range(repeats):
        sample = rng.choice(arr, size=len(arr), replace=True)
        results.append(statistic(sample))

    return np.array(results, dtype=float)


def _prepare_bootstrap_series(df, target, sample_cap=10000, seed=42):
    """Метод для извлечения массива наблюдений по выбранной цели анализа.

    Args:
        df: pandas.DataFrame. Таблица с поездками.
        target: str. Цель анализа ('taxi_revenue', 'area_revenue', 'company_revenue', 'trip_fare', 'trip_miles').
        sample_cap: int. Максимальный размер выборки для по-поездочных целей.
        seed: int. Начальное значение генератора случайных чисел.

    Returns:
        tuple: Массив наблюдений (numpy.ndarray) и текстовое описание единицы анализа.
    """
    if target == "taxi_revenue":
        if "taxi_id" not in df.columns:
            raise ValueError("Столбец 'taxi_id' отсутствует в датасете")
        sub = df.dropna(subset=["taxi_id", "fare"])
        values = sub.groupby("taxi_id")["fare"].sum().to_numpy(dtype=float)
        unit_label = "Выручка по такси (taxi_id, $)"
    elif target == "area_revenue":
        sub = df.dropna(subset=["pickup_community_area", "fare"])
        sub = sub[sub["fare"] > 0]
        values = sub.groupby("pickup_community_area")["fare"].sum().to_numpy(dtype=float)
        unit_label = "Выручка по району посадки ($)"
    elif target == "company_revenue":
        sub = df.dropna(subset=["company", "fare"])
        sub = sub[sub["fare"] > 0]
        values = sub.groupby("company")["fare"].sum().to_numpy(dtype=float)
        unit_label = "Выручка по компании ($)"
    elif target == "trip_fare":
        sub = df.loc[df["fare"] > 0, "fare"].dropna().to_numpy(dtype=float)
        if len(sub) > sample_cap:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(sub), size=sample_cap, replace=False)
            values = sub[idx]
        else:
            values = sub
        unit_label = "Тариф одной поездки ($)"
    elif target == "trip_miles":
        sub = df.loc[df["trip_miles"] >= 0, "trip_miles"].dropna().to_numpy(dtype=float)
        sub = np.clip(sub, 0.0, 200.0)
        if len(sub) > sample_cap:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(sub), size=sample_cap, replace=False)
            values = sub[idx]
        else:
            values = sub
        unit_label = "Пробег одной поездки (mi)"
    else:
        raise ValueError(
            "Параметр target должен быть одним из: taxi_revenue, area_revenue, company_revenue, trip_fare, trip_miles"
        )

    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError("Недостаточно наблюдений для построения Bootstrap-интервала")
    return values, unit_label


def run_bootstrap_analysis(df, target="taxi_revenue", statistic_name="mean", repeats=1000, sample_cap=10000, seed=42):
    """Метод для расчёта точечной оценки и 95% бутстреп-доверительного интервала.

    Args:
        df: pandas.DataFrame. Таблица с поездками.
        target: str. Цель анализа ('taxi_revenue', 'area_revenue', 'company_revenue', 'trip_fare', 'trip_miles').
        statistic_name: str. Название статистики ('mean' или 'median').
        repeats: int. Количество повторов бутстрепа (от 50 до 5000).
        sample_cap: int. Максимальный размер выборки для по-поездочных целей.
        seed: int. Начальное значение генератора случайных чисел.

    Returns:
        dict: Наблюдаемая оценка, границы 95% интервала, гистограмма и время расчёта.
    """
    if statistic_name == "mean":
        stat_fn = np.mean
    elif statistic_name == "median":
        stat_fn = np.median
    else:
        raise ValueError("Параметр statistic должен быть 'mean' или 'median'")

    if not (50 <= repeats <= 5000):
        raise ValueError("Параметр repeats должен быть в диапазоне от 50 до 5000")

    start = time.perf_counter()
    values, unit_label = _prepare_bootstrap_series(df, target=target, sample_cap=sample_cap, seed=seed)
    boot = bootstrap(values, repeats=repeats, statistic=stat_fn, seed=seed)
    observed = float(stat_fn(values))
    low, high = np.percentile(boot, [2.5, 97.5])
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    counts, edges = np.histogram(boot, bins=16)
    labels = [f"{edges[i]:.2f}..{edges[i + 1]:.2f}" for i in range(len(counts))]

    return {
        "target": target,
        "unit_label": unit_label,
        "statistic": statistic_name,
        "repeats": int(repeats),
        "units_count": int(len(values)),
        "observed": round(observed, 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "ci_width": round(float(high - low), 4),
        "boot_std": round(float(np.std(boot)), 4),
        "time_ms": round(elapsed_ms, 4),
        "histogram": {
            "labels": labels,
            "values": [int(c) for c in counts.tolist()],
        },
    }
