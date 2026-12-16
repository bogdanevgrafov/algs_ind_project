import time
from pathlib import Path

import pandas as pd

from app.anomaly import detect_trip_anomalies
from app.binsearch import (
    prepare_batch_prefixes,
    prepare_fare_cents,
    solve_batches,
    solve_ceiling,
)
from app.bootstrap import run_bootstrap_analysis
from app.hashmap import MyHashMap
from app.heap import heapsort
from app.minhash_lsh import MinHashLSH, build_profiles
from app.pagerank import rank_community_areas
from app.segtree import SegmentTree

REQUIRED_COLUMNS = [
    "trip_id",
    "trip_start_timestamp",
    "trip_seconds",
    "trip_miles",
    "fare",
    "payment_type",
    "company",
    "pickup_community_area",
    "dropoff_community_area",
]
OPTIONAL_COLUMNS = [
    "taxi_id",
    "tips",
    "trip_total",
]


class TripStore:
    def __init__(self):
        """Метод для инициализации хранилища поездок и основного индекса данных.

        """
        self.root = Path(__file__).resolve().parents[1]
        self.data_dir = self.root / "data"
        self.data_dir.mkdir(exist_ok=True)
        self.data_path = self._resolve_data_path()
        self.df = self._load_data()
        self.trip_index = self._build_trip_index()
        self.slot_start, self.slot_end, self.segment_tree = self._build_segment_tree()
        self._fare_cents = None
        self._batch_prefixes = None
        self._minhash_profiles = {}
        self._minhash_models = {}

    def _resolve_data_path(self):
        """Метод для выбора локального CSV файла из папки data.


        Returns:
            Path: Путь к CSV-файлу с нужными колонками.
        """
        preferred_names = [
            "test_dataset.csv",
        ]
        for name in preferred_names:
            path = self.data_dir / name
            if path.exists():
                try:
                    sample = pd.read_csv(path, nrows=5)
                    missing = [column for column in REQUIRED_COLUMNS if column not in sample.columns]
                    if not missing:
                        return path
                except Exception:
                    continue

        csv_files = sorted(self.data_dir.glob("*.csv"))
        for path in csv_files:
            try:
                sample = pd.read_csv(path, nrows=5)
                missing = [column for column in REQUIRED_COLUMNS if column not in sample.columns]
                if not missing:
                    return path
            except Exception:
                continue

        raise FileNotFoundError(
            "Локальный CSV не найден. Поместите файл в data/ с колонками: "
            + ", ".join(REQUIRED_COLUMNS)
        )

    def _load_data(self):
        """Метод для загрузки локального CSV и подготовки DataFrame.


        Returns:
            pandas.DataFrame: Подготовленный набор данных.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Локальный CSV не найден: {self.data_path}")

        header_cols = pd.read_csv(self.data_path, nrows=0).columns.tolist()
        missing = [column for column in REQUIRED_COLUMNS if column not in header_cols]
        if missing:
            raise ValueError(f"CSV does not contain required columns: {missing}")

        selected_cols = REQUIRED_COLUMNS + [col for col in OPTIONAL_COLUMNS if col in header_cols]
        df = pd.read_csv(self.data_path, usecols=selected_cols, low_memory=False)
        if df.empty:
            raise ValueError(f"Локальный CSV пустой: {self.data_path}")

        df = df.loc[:, selected_cols].copy()
        df["trip_id"] = df["trip_id"].astype(str)
        if "taxi_id" in df.columns:
            df["taxi_id"] = df["taxi_id"].where(df["taxi_id"].isna(), df["taxi_id"].astype(str))
        df["trip_start_timestamp"] = pd.to_datetime(df["trip_start_timestamp"], errors="coerce")
        df["trip_seconds"] = pd.to_numeric(df["trip_seconds"], errors="coerce")
        df["trip_miles"] = pd.to_numeric(df["trip_miles"], errors="coerce")
        df["fare"] = pd.to_numeric(df["fare"], errors="coerce")
        if "tips" in df.columns:
            df["tips"] = pd.to_numeric(df["tips"], errors="coerce")
        if "trip_total" in df.columns:
            df["trip_total"] = pd.to_numeric(df["trip_total"], errors="coerce")
        df["pickup_community_area"] = pd.to_numeric(df["pickup_community_area"], errors="coerce")
        df["dropoff_community_area"] = pd.to_numeric(df["dropoff_community_area"], errors="coerce")
        return df.dropna(subset=["trip_id"]).copy()

    def _build_trip_index(self):
        """Метод для построения индекса trip_id -> row_id через MyHashMap.


        Returns:
            MyHashMap: Индекс поездок.
        """
        index = MyHashMap()
        for row_id, trip_id in enumerate(self.df["trip_id"].tolist()):
            index.put(str(trip_id), row_id)
        return index

    def _build_segment_tree(self):
        """Метод для построения дерева отрезков по 15-минутным слотам времени.


        Returns:
            tuple: Начало периода, конец периода и объект SegmentTree.
        """
        valid = self.df["trip_start_timestamp"].notna()
        if not valid.any():
            return pd.Timestamp("2025-01-01T00:00:00"), pd.Timestamp("2025-01-01T00:00:00"), SegmentTree([(0, 0, 0)])

        timestamps = self.df.loc[valid, "trip_start_timestamp"]
        start = timestamps.min().floor("15min")
        end = timestamps.max().floor("15min")
        slots = int((end - start).total_seconds() // 900) + 1
        values = [(0, 0, 0) for _ in range(slots)]

        for row in self.df.loc[valid].itertuples(index=False):
            ts = row.trip_start_timestamp.floor("15min")
            slot_index = int((ts - start).total_seconds() // 900)
            if slot_index < 0 or slot_index >= slots:
                continue
            trip_count, total_fare, max_fare = values[slot_index]
            fare_value = row.fare if pd.notna(row.fare) else 0
            values[slot_index] = (
                trip_count + 1,
                total_fare + (fare_value if fare_value > 0 else 0),
                max(max_fare, fare_value),
            )

        tree = SegmentTree(values)
        return start, end, tree

    def get_trip_by_id(self, trip_id):
        """Метод для получения поездки по trip_id через индекс.

        Args:
            trip_id: str | int. Идентификатор поездки.

        Returns:
            dict | None: Словарь с данными поездки или None, если поездка не найдена.
        """
        row_id = self.trip_index.get(str(trip_id))
        if row_id is None:
            return None
        row = self.df.iloc[int(row_id)].to_dict()
        if pd.notna(row["trip_start_timestamp"]):
            row["trip_start_timestamp"] = row["trip_start_timestamp"].isoformat()
        return {k: (None if pd.isna(v) else v) for k, v in row.items()}

    def get_trip_by_id_linear(self, trip_id):
        """Метод для линейного поиска поездки по trip_id.

        Args:
            trip_id: str | int. Идентификатор поездки.

        Returns:
            dict | None: Словарь с данными поездки или None, если поездка не найдена.
        """
        matches = self.df[self.df["trip_id"].astype(str) == str(trip_id)]
        if matches.empty:
            return None
        row = matches.iloc[0].to_dict()
        if pd.notna(row["trip_start_timestamp"]):
            row["trip_start_timestamp"] = row["trip_start_timestamp"].isoformat()
        return {k: (None if pd.isna(v) else v) for k, v in row.items()}

    def get_summary(self):
        """Метод для расчёта общей статистики по датасету.


        Returns:
            dict: Карточки с метриками и распределение поездок по часам.
        """
        if self.df.empty:
            return {
                "cards": {
                    "trips": 0,
                    "revenue": 0.0,
                    "avg_fare": 0.0,
                    "avg_miles": 0.0,
                },
                "hours": {"labels": [str(i) for i in range(24)], "values": [0 for _ in range(24)]},
            }

        positive_fares = self.df.loc[self.df["fare"] > 0, "fare"]
        positive_miles = self.df.loc[self.df["trip_miles"] >= 0, "trip_miles"]
        hours = self.df["trip_start_timestamp"].dt.hour.value_counts().sort_index().reindex(range(24), fill_value=0)
        return {
            "cards": {
                "trips": int(len(self.df)),
                "revenue": float(positive_fares.sum()) if not positive_fares.empty else 0.0,
                "avg_fare": float(positive_fares.mean()) if not positive_fares.empty else 0.0,
                "avg_miles": float(positive_miles.mean()) if not positive_miles.empty else 0.0,
            },
            "hours": {
                "labels": [str(index) for index in range(24)],
                "values": [int(value) for value in hours.tolist()],
            },
        }

    def _parse_datetime(self, value):
        """Метод для преобразования строки времени в pandas.Timestamp.

        Args:
            value: str. Строковое значение даты и времени.

        Returns:
            pandas.Timestamp: Приведённое время.
        """
        if value is None:
            raise ValueError("Параметр времени не передан")
        try:
            return pd.Timestamp(value)
        except Exception as exc:  # pragma: no cover - simple validation
            raise ValueError(f"Некорректное значение времени: {value}") from exc

    def get_range_stats(self, from_value, to_value):
        """Метод для расчёта статистики по периоду через SegmentTree.

        Args:
            from_value: str. Начало периода.
            to_value: str. Конец периода.

        Returns:
            dict: Количество поездок, выручка и максимум тарифа за период.
        """
        start = self._parse_datetime(from_value).floor("15min")
        end = self._parse_datetime(to_value).floor("15min")
        if start > end:
            raise ValueError("Значение 'from' должно быть меньше или равно 'to'")

        start_index = int((start - self.slot_start).total_seconds() // 900)
        end_index = int((end - self.slot_start).total_seconds() // 900)

        if start_index < 0:
            start_index = 0
        if end_index >= self.segment_tree.n:
            end_index = self.segment_tree.n - 1
        if start_index > end_index:
            return {"count": 0, "revenue": 0.0, "max_fare": 0.0}

        count, revenue, max_fare = self.segment_tree.query(start_index, end_index)
        return {
            "count": int(count),
            "revenue": float(revenue),
            "max_fare": float(max_fare),
        }

    def get_range_stats_naive(self, from_value, to_value):
        """Метод для наивного расчёта статистики по периоду через pandas.

        Args:
            from_value: str. Начало периода.
            to_value: str. Конец периода.

        Returns:
            dict: Количество поездок, выручка и максимум тарифа за период.
        """
        start = self._parse_datetime(from_value)
        end = self._parse_datetime(to_value)
        if start > end:
            raise ValueError("Значение 'from' должно быть меньше или равно 'to'")

        mask = (self.df["trip_start_timestamp"] >= start) & (self.df["trip_start_timestamp"] <= end)
        valid_fares = self.df.loc[mask & (self.df["fare"] > 0), "fare"]
        return {
            "count": int(mask.sum()),
            "revenue": float(valid_fares.sum()) if not valid_fares.empty else 0.0,
            "max_fare": float(self.df.loc[mask, "fare"].max()) if mask.any() else 0.0,
        }

    def get_bs_ceiling(self, percent=1.0):
        """Метод для расчёта минимального потолка тарифа через Binary Search on Answer.

        Args:
            percent: float. Допустимая доля потерь выручки в процентах.

        Returns:
            dict: Ответ в центах и долларах, число итераций и проверка границ.
        """
        if self._fare_cents is None:
            self._fare_cents = prepare_fare_cents(self.df)
        return solve_ceiling(self._fare_cents, loss_percent=percent)

    def get_bs_batches(self, k=24):
        """Метод для разбиения поездок на k батчей через Binary Search on Answer.

        Args:
            k: int. Целевое число подряд идущих батчей.

        Returns:
            dict: Минимальная максимальная нагрузка батча, итерации и проверка границ.
        """
        if self._batch_prefixes is None:
            _, self._batch_prefixes = prepare_batch_prefixes(self.df)
        return solve_batches(self._batch_prefixes, k_batches=k)

    def get_heapsort(self, field="fare", order="desc", limit=10000, top_k=10):
        """Метод для сортировки среза поездок с помощью собственной бинарной кучи (Heapsort).

        Args:
            field: str. Поле сортировки ('fare', 'trip_miles', 'trip_seconds', 'tips' или 'trip_total').
            order: str. Порядок сортировки ('asc' или 'desc').
            limit: int. Число поездок в сортируемом срезе (от 10 до 50000).
            top_k: int. Число возвращаемых верхних записей (от 1 до 50).

        Returns:
            dict: Время работы heapsort и sorted(), флаг совпадения и топ-K записей.
        """
        allowed_fields = ("fare", "trip_miles", "trip_seconds", "tips", "trip_total")
        if field not in allowed_fields:
            raise ValueError(
                "Параметр field должен быть одним из: " + ", ".join(allowed_fields)
            )
        if field not in self.df.columns:
            raise ValueError(f"Столбец '{field}' отсутствует в текущем датасете")
        if order not in ("asc", "desc"):
            raise ValueError("Параметр order должен быть 'asc' или 'desc'")
        if not (10 <= limit <= 50000):
            raise ValueError("Параметр limit должен быть в диапазоне от 10 до 50000")
        if not (1 <= top_k <= 50):
            raise ValueError("Параметр top_k должен быть в диапазоне от 1 до 50")

        sub = self.df.dropna(subset=[field]).head(limit)
        if sub.empty:
            raise ValueError("Нет записей для сортировки")

        has_taxi = "taxi_id" in sub.columns
        has_tips = "tips" in sub.columns
        has_total = "trip_total" in sub.columns

        taxi_col = sub["taxi_id"] if has_taxi else [None] * len(sub)
        tips_col = sub["tips"] if has_tips else [None] * len(sub)
        total_col = sub["trip_total"] if has_total else [None] * len(sub)

        records = [
            {
                "trip_id": str(tid),
                "taxi_id": str(tx)[:8] if pd.notna(tx) else "",
                "company": str(comp) if pd.notna(comp) else "",
                "fare": round(float(f), 2) if pd.notna(f) else None,
                "tips": round(float(tp), 2) if pd.notna(tp) else None,
                "trip_total": round(float(tt), 2) if pd.notna(tt) else None,
                "trip_miles": round(float(m), 2) if pd.notna(m) else None,
                "trip_seconds": int(round(float(s))) if pd.notna(s) else None,
            }
            for tid, tx, comp, f, tp, tt, m, s in zip(
                sub["trip_id"],
                taxi_col,
                sub["company"],
                sub["fare"],
                tips_col,
                total_col,
                sub["trip_miles"],
                sub["trip_seconds"],
            )
        ]

        reverse = order == "desc"

        t0 = time.perf_counter()
        heap_sorted = heapsort(records, key=lambda row: row[field], reverse=reverse)
        heapsort_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        builtin_sorted = sorted(records, key=lambda row: row[field], reverse=reverse)
        builtin_ms = (time.perf_counter() - t1) * 1000.0

        matches = [row[field] for row in heap_sorted] == [row[field] for row in builtin_sorted]

        return {
            "field": field,
            "order": order,
            "limit": int(len(records)),
            "top_k": int(top_k),
            "matches_builtin": bool(matches),
            "time_ms": {
                "heapsort": round(heapsort_ms, 4),
                "builtin_sorted": round(builtin_ms, 4),
            },
            "items": heap_sorted[:top_k],
        }

    def get_pagerank(self, damping=0.85, weight="trips", top_k=15):
        """Метод для ранжирования районов Чикаго алгоритмом PageRank.

        Args:
            damping: float. Коэффициент затухания PageRank.
            weight: str. Тип весов рёбер ('trips' или 'revenue').
            top_k: int. Количество верхних районов в результате.

        Returns:
            dict: Параметры графа, время расчёта и топ-K районов.
        """
        return rank_community_areas(self.df, damping=damping, weight_mode=weight, top_k=top_k)

    def get_bootstrap(self, target="taxi_revenue", statistic="mean", repeats=1000):
        """Метод для расчёта 95% бутстреп-интервала по выбранному показателю.

        Args:
            target: str. Цель анализа ('taxi_revenue', 'area_revenue', 'company_revenue', 'trip_fare', 'trip_miles').
            statistic: str. Оцениваемая статистика ('mean' или 'median').
            repeats: int. Число повторных выборок бутстрепа.

        Returns:
            dict: Точечная оценка, границы интервала и гистограмма бутстреп-оценок.
        """
        return run_bootstrap_analysis(self.df, target=target, statistic_name=statistic, repeats=repeats)

    def _get_minhash_profiles(self, mode):
        """Метод для получения и кеширования профилей объектов для MinHash + LSH.

        Args:
            mode: str. Режим построения профилей ('taxi', 'company' или 'area').

        Returns:
            dict: Словарь {entity_id: set_of_items}.
        """
        if mode not in self._minhash_profiles:
            self._minhash_profiles[mode] = build_profiles(self.df, mode=mode)
        return self._minhash_profiles[mode]

    def get_minhash_entities(self, mode="taxi"):
        """Метод для получения списка доступных объектов для поиска схожести через MinHash + LSH.

        Args:
            mode: str. Режим профилей ('taxi', 'company' или 'area').

        Returns:
            dict: Режим, количество и отсортированный список идентификаторов объектов.
        """
        profiles = self._get_minhash_profiles(mode)
        if mode == "area":
            entities = sorted(profiles.keys(), key=lambda x: int(x))
        else:
            entities = sorted(profiles.keys())
        return {
            "mode": mode,
            "count": len(entities),
            "entities": entities,
        }

    def get_minhash_similar(self, mode="taxi", entity=None, num_hashes=128, band_width=4, top_k=15):
        """Метод для поиска похожих такси, компаний или районов через ручной MinHash + LSH.

        Args:
            mode: str. Режим профилей ('taxi', 'company' или 'area').
            entity: str | None. Целевой объект (по умолчанию берётся первый из списка).
            num_hashes: int. Длина MinHash-подписи (32, 64, 128 или 256).
            band_width: int. Ширина одной полосы LSH.
            top_k: int. Количество возвращаемых кандидатов.

        Returns:
            dict: Сравнение LSH и точного Жаккара, полнота (recall) и список кандидатов.
        """
        if num_hashes not in (32, 64, 128, 256):
            raise ValueError("Параметр num_hashes должен быть равен 32, 64, 128 или 256")

        profiles = self._get_minhash_profiles(mode)
        if not profiles:
            raise ValueError("Нет подходящих профилей для MinHash + LSH")

        cache_key = (mode, int(num_hashes))
        if cache_key not in self._minhash_models:
            self._minhash_models[cache_key] = MinHashLSH(profiles, num_hashes=num_hashes)

        model = self._minhash_models[cache_key]
        target_entity = entity
        if target_entity is None or target_entity == "":
            target_entity = self.get_minhash_entities(mode)["entities"][0]

        result = model.query_similar(target_entity, band_width=band_width, top_k=top_k)
        result["mode"] = mode
        return result

    def get_anomalies(self, sample_size=10000, n_estimators=100, max_samples=256, top_k=10):
        """Метод для обнаружения аномальных поездок с помощью Isolation Forest и IQR.

        Args:
            sample_size: int. Размер выборки поездок.
            n_estimators: int. Количество деревьев в лесу.
            max_samples: int. Размер подвыборки для одного дерева.
            top_k: int. Количество выводимых топ-аномалий.

        Returns:
            dict: Сводка по выборке, медианам, IQR и топ-K аномальных поездок.
        """
        return detect_trip_anomalies(
            self.df,
            sample_size=sample_size,
            n_estimators=n_estimators,
            max_samples=max_samples,
            top_k=top_k,
        )
