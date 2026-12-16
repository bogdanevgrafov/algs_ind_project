import numpy as np


def prepare_fare_cents(df):
    """Метод для извлечения тарифов из DataFrame в целых центах.

    Args:
        df: pandas.DataFrame. Таблица с поездками.

    Returns:
        numpy.ndarray: Массив тарифов в центах (int64).
    """
    if "fare" not in df.columns:
        raise ValueError("Столбец 'fare' отсутствует в данных")
    fares = df["fare"].dropna().to_numpy(dtype=float)
    return np.round(fares * 100).astype(np.int64)


def check_ceiling(x, data, loss_percent=1.0):
    """Метод для проверки, укладываются ли потери от потолка тарифа x в допустимый процент.

    Args:
        x: int. Порог максимального тарифа в центах.
        data: numpy.ndarray. Массив тарифов в центах.
        loss_percent: float. Допустимая доля потерь выручки в процентах.

    Returns:
        bool: True, если потери не превышают допустимый процент.
    """
    gross = int(data[data > 0].sum())
    if gross == 0:
        return True
    loss = int(np.maximum(data - x, 0).sum())
    return bool(loss * 100 <= loss_percent * gross)


def solve_ceiling(data, loss_percent=1.0):
    """Метод для поиска минимального потолка тарифа методом бинарного поиска по ответу.

    Args:
        data: numpy.ndarray. Массив тарифов в центах.
        loss_percent: float. Допустимая доля потерь выручки в процентах (от 0 до 100).

    Returns:
        dict: Ответ в центах и долларах, число итераций и проверка границ.
    """
    if not (0.0 <= loss_percent <= 100.0):
        raise ValueError("Параметр percent должен быть в диапазоне от 0 до 100")
    if len(data) == 0:
        raise ValueError("Нет данных о тарифах для расчёта")

    gross = int(data[data > 0].sum())
    if gross == 0:
        return {
            "answer_cents": 0,
            "answer_dollars": 0.0,
            "percent": float(loss_percent),
            "iterations": 0,
            "boundary_check": {
                "check_answer": True,
                "check_answer_minus_1": False,
            },
            "gross_cents": 0,
            "loss_cents": 0,
            "actual_loss_percent": 0.0,
        }

    left = 0
    right = int(data.max())
    if right < 0:
        right = 0

    iterations = 0
    while left < right:
        iterations += 1
        mid = (left + right) // 2
        loss = int(np.maximum(data - mid, 0).sum())
        if loss * 100 <= loss_percent * gross:
            right = mid
        else:
            left = mid + 1

    answer = int(left)
    check_ans = check_ceiling(answer, data, loss_percent)
    check_prev = check_ceiling(answer - 1, data, loss_percent) if answer > 0 else False
    loss_cents = int(np.maximum(data - answer, 0).sum())

    return {
        "answer_cents": answer,
        "answer_dollars": round(answer / 100.0, 2),
        "percent": float(loss_percent),
        "iterations": iterations,
        "boundary_check": {
            "check_answer": bool(check_ans),
            "check_answer_minus_1": bool(check_prev),
        },
        "gross_cents": gross,
        "loss_cents": loss_cents,
        "actual_loss_percent": round(loss_cents / gross * 100.0, 4),
    }


def prepare_batch_prefixes(df, max_miles=200.0):
    """Метод для подготовки префиксных сумм пробега поездок, упорядоченных по времени.

    Args:
        df: pandas.DataFrame. Таблица с поездками.
        max_miles: float. Верхний порог обрезки пробега одной поездки в милях.

    Returns:
        tuple: Массив весов (сотые доли мили) и массив префиксных сумм (int64).
    """
    if "trip_start_timestamp" not in df.columns or "trip_miles" not in df.columns:
        raise ValueError("В данных отсутствуют столбцы trip_start_timestamp или trip_miles")
    if df.empty:
        raise ValueError("Нет поездок для расчёта батчей")

    timestamps = df["trip_start_timestamp"].to_numpy()
    order = np.argsort(timestamps, kind="stable")
    miles = df["trip_miles"].to_numpy(dtype=float)[order]
    miles = np.clip(np.nan_to_num(miles, nan=0.0), 0.0, float(max_miles))
    weights = np.round(miles * 100).astype(np.int64)
    prefix_sums = np.concatenate(([0], np.cumsum(weights)))
    return weights, prefix_sums


def check_batches(x, prefix_sums, k_batches=24):
    """Метод для проверки возможности разбить поездки на не более чем k батчей с нагрузкой <= x.

    Args:
        x: int. Максимальная нагрузка одного батча в сотых долях мили.
        prefix_sums: numpy.ndarray. Массив префиксных сумм пробега.
        k_batches: int. Максимальное допустимое число батчей.

    Returns:
        bool: True, если разбиение на <= k_batches батчей возможно.
    """
    n = len(prefix_sums) - 1
    pos = 0
    batches = 0

    while pos < n:
        if batches == k_batches:
            return False

        j = int(np.searchsorted(prefix_sums, int(prefix_sums[pos]) + x, side="right")) - 1
        if j == pos:
            return False
        pos = j
        batches += 1

    return True


def solve_batches(prefix_sums, k_batches=24):
    """Метод для поиска минимальной максимальной нагрузки батча бинарным поиском по ответу.

    Args:
        prefix_sums: numpy.ndarray. Массив префиксных сумм весов поездок.
        k_batches: int. Число батчей, на которое разрезаются поездки.

    Returns:
        dict: Минимальная нагрузка в сотых мили и милях, число итераций и проверка границ.
    """
    if k_batches < 1:
        raise ValueError("Параметр k должен быть целым числом >= 1")
    if len(prefix_sums) < 2:
        raise ValueError("Недостаточно данных для расчёта батчей")

    left = int(np.diff(prefix_sums).max())
    right = int(prefix_sums[-1])
    iterations = 0

    while left < right:
        iterations += 1
        mid = (left + right) // 2
        if check_batches(mid, prefix_sums, k_batches=k_batches):
            right = mid
        else:
            left = mid + 1

    answer = int(left)
    check_ans = check_batches(answer, prefix_sums, k_batches=k_batches)
    check_prev = check_batches(answer - 1, prefix_sums, k_batches=k_batches) if answer > 0 else False
    total_hundredths = int(prefix_sums[-1])

    return {
        "answer_hundredths": answer,
        "answer_miles": round(answer / 100.0, 2),
        "k_batches": int(k_batches),
        "iterations": iterations,
        "boundary_check": {
            "check_answer": bool(check_ans),
            "check_answer_minus_1": bool(check_prev),
        },
        "total_miles": round(total_hundredths / 100.0, 2),
    }
