import math
import time

import numpy as np
import pandas as pd


def iqr_mask(values):
    """Метод для выявления выбросов одномерного ряда по правилу 1.5 * IQR.

    Args:
        values: pandas.Series. Числовой столбец данных.

    Returns:
        pandas.Series: Булева маска выбросов.
    """
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    return (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)


def average_path_length(n):
    """Метод для вычисления ожидаемой средней длины пути c(n) в неудачном поиске BST.

    Args:
        n: int. Количество объектов в поддереве или листе.

    Returns:
        float: Нормировочная средняя длина пути c(n).
    """
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


class IsolationTree:
    def __init__(self, max_depth, rng):
        """Метод для создания одного изолирующего дерева с ограничением глубины.

        Args:
            max_depth: int. Максимальная глубина дерева.
            rng: numpy.random.Generator. Генератор случайных чисел для разбиений.
        """
        self.max_depth = int(max_depth)
        self.rng = rng
        self.root = None

    def _build(self, X, depth):
        """Метод для рекурсивного построения узла изолирующего дерева.

        Args:
            X: numpy.ndarray. Матрица признаков подвыборки в текущем узле.
            depth: int. Текущая глубина узла.

        Returns:
            dict: Словарь с описанием листа или внутреннего разбиения.
        """
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples <= 1:
            return {"leaf": True, "size": int(n_samples)}

        col_mins = X.min(axis=0)
        col_maxs = X.max(axis=0)
        valid_features = np.where(col_mins < col_maxs)[0]
        if len(valid_features) == 0:
            return {"leaf": True, "size": int(n_samples)}

        feature = int(self.rng.choice(valid_features))
        low = float(col_mins[feature])
        high = float(col_maxs[feature])
        threshold = float(self.rng.uniform(low, high))

        left_mask = X[:, feature] < threshold
        if not left_mask.any() or left_mask.all():
            return {"leaf": True, "size": int(n_samples)}

        return {
            "leaf": False,
            "feature": feature,
            "threshold": threshold,
            "left": self._build(X[left_mask], depth + 1),
            "right": self._build(X[~left_mask], depth + 1),
        }

    def fit(self, X):
        """Метод для обучения изолирующего дерева на переданной матрице признаков.

        Args:
            X: numpy.ndarray. Обучающая подвыборка объектов.
        """
        self.root = self._build(X, 0)

    def _traverse(self, node, X, indices, depth, out):
        """Метод для пакетного вычисления глубин объектов при проходе по дереву.

        Args:
            node: dict. Текущий узел дерева.
            X: numpy.ndarray. Матрица признаков оцениваемых объектов.
            indices: numpy.ndarray. Индексы объектов, попавших в текущий узел.
            depth: int. Текущая глубина.
            out: numpy.ndarray. Выходной массив длин путей.
        """
        if len(indices) == 0:
            return
        if node["leaf"]:
            out[indices] = float(depth) + average_path_length(node["size"])
            return

        go_left = X[indices, node["feature"]] < node["threshold"]
        if go_left.any():
            self._traverse(node["left"], X, indices[go_left], depth + 1, out)
        if (~go_left).any():
            self._traverse(node["right"], X, indices[~go_left], depth + 1, out)

    def path_lengths(self, X):
        """Метод для вычисления длин путей для всех строк матрицы X.

        Args:
            X: numpy.ndarray. Матрица признаков.

        Returns:
            numpy.ndarray: Массив длин путей h(x) для каждой строки.
        """
        out = np.zeros(len(X), dtype=float)
        if self.root is not None and len(X) > 0:
            self._traverse(self.root, X, np.arange(len(X)), 0, out)
        return out


class ManualIsolationForest:
    def __init__(self, n_estimators=100, max_samples=256, random_state=42):
        """Метод для инициализации ансамбля изолирующих деревьев (Isolation Forest).

        Args:
            n_estimators: int. Число деревьев в лесу.
            max_samples: int. Максимальный размер случайной подвыборки на одно дерево.
            random_state: int. Начальное значение генератора случайных чисел.
        """
        self.n_estimators = int(n_estimators)
        self.max_samples = int(max_samples)
        self.random_state = int(random_state)
        self.trees = []
        self.subsample_size = 0

    def fit(self, X):
        """Метод для построения ансамбля изолирующих деревьев по матрице признаков.

        Args:
            X: numpy.ndarray. Двумерный массив признаков (n_samples, n_features).
        """
        arr = np.asarray(X, dtype=float)
        n_rows = len(arr)
        if n_rows == 0:
            raise ValueError("Пустая выборка для обучения Isolation Forest")

        rng = np.random.default_rng(self.random_state)
        self.subsample_size = min(self.max_samples, n_rows)
        max_depth = max(1, math.ceil(math.log2(max(2, self.subsample_size))))

        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n_rows, size=self.subsample_size, replace=False)
            tree = IsolationTree(max_depth=max_depth, rng=rng)
            tree.fit(arr[idx])
            self.trees.append(tree)

    def anomaly_scores(self, X):
        """Метод для расчёта оценок аномальности s(x) в диапазоне (0, 1].

        Args:
            X: numpy.ndarray. Матрица признаков оцениваемых объектов.

        Returns:
            numpy.ndarray: Массив оценок аномальности (чем ближе к 1, тем аномальнее).
        """
        if not self.trees:
            raise ValueError("Модель Isolation Forest ещё не обучена")

        arr = np.asarray(X, dtype=float)
        c_norm = average_path_length(self.subsample_size)
        if c_norm <= 0:
            return np.full(len(arr), 0.5, dtype=float)

        total_paths = np.zeros(len(arr), dtype=float)
        for tree in self.trees:
            total_paths += tree.path_lengths(arr)
        mean_paths = total_paths / len(self.trees)
        return np.power(2.0, -mean_paths / c_norm)


def detect_trip_anomalies(df, sample_size=10000, n_estimators=100, max_samples=256, top_k=10, seed=42):
    """Метод для поиска аномальных поездок с помощью Isolation Forest и сравнения с IQR.

    Args:
        df: pandas.DataFrame. Таблица с поездками.
        sample_size: int. Размер анализируемой выборки (от 100 до 50000).
        n_estimators: int. Количество деревьев (от 10 до 200).
        max_samples: int. Размер подвыборки на дерево (от 32 до 512).
        top_k: int. Количество самых аномальных поездок в результате (от 1 до 50).
        seed: int. Начальное значение генератора случайных чисел.

    Returns:
        dict: Медианы признаков, сводка по IQR, время работы и топ-K аномалий.
    """
    if not (100 <= sample_size <= 50000):
        raise ValueError("Параметр sample_size должен быть в диапазоне от 100 до 50000")
    if not (10 <= n_estimators <= 200):
        raise ValueError("Параметр n_estimators должен быть в диапазоне от 10 до 200")
    if not (32 <= max_samples <= 512):
        raise ValueError("Параметр max_samples должен быть в диапазоне от 32 до 512")
    if not (1 <= top_k <= 50):
        raise ValueError("Параметр top_k должен быть в диапазоне от 1 до 50")

    features = ["trip_miles", "trip_seconds", "fare"]
    clean = df.dropna(subset=features).reset_index(drop=True)
    if clean.empty:
        raise ValueError("Нет строк с заполненными trip_miles, trip_seconds и fare")

    if len(clean) > sample_size:
        sampled = clean.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    else:
        sampled = clean

    iqr_flags = pd.Series(False, index=sampled.index)
    for col in features:
        iqr_flags = iqr_flags | iqr_mask(sampled[col])

    X = sampled[features].to_numpy(dtype=float)

    t0 = time.perf_counter()
    forest = ManualIsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=seed,
    )
    forest.fit(X)
    fit_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    scores = forest.anomaly_scores(X)
    score_ms = (time.perf_counter() - t1) * 1000.0

    order = np.argsort(-scores, kind="stable")[:top_k]
    anomalies = []
    for rank, idx in enumerate(order, start=1):
        row = sampled.iloc[int(idx)]
        company_val = row["company"] if "company" in sampled.columns and pd.notna(row["company"]) else ""
        anomalies.append({
            "rank": rank,
            "trip_id": str(row["trip_id"]),
            "trip_miles": round(float(row["trip_miles"]), 2),
            "trip_seconds": int(round(float(row["trip_seconds"]))),
            "fare": round(float(row["fare"]), 2),
            "company": str(company_val),
            "anomaly_score": round(float(scores[int(idx)]), 4),
            "iqr_flag": bool(iqr_flags.iloc[int(idx)]),
        })

    return {
        "sample_size": int(len(sampled)),
        "n_estimators": int(n_estimators),
        "max_samples": int(forest.subsample_size),
        "iqr_flagged_count": int(iqr_flags.sum()),
        "medians": {
            "trip_miles": round(float(sampled["trip_miles"].median()), 2),
            "trip_seconds": round(float(sampled["trip_seconds"].median()), 1),
            "fare": round(float(sampled["fare"].median()), 2),
        },
        "time_ms": {
            "fit": round(fit_ms, 4),
            "score": round(score_ms, 4),
        },
        "anomalies": anomalies,
    }
