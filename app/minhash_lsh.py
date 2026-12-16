import random
import time

import numpy as np


def jaccard(a, b):
    """Метод для расчёта точного коэффициента сходства Жаккара между двумя множествами.

    Args:
        a: set. Первое множество элементов.
        b: set. Второе множество элементов.

    Returns:
        float: Значение сходства Жаккара в диапазоне [0, 1].
    """
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def is_prime(n):
    """Метод для проверки, является ли число простым.

    Args:
        n: int. Проверяемое целое число.

    Returns:
        bool: True, если число простое.
    """
    if n < 2:
        return False
    divisor = 2
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 1
    return True


def bands_of(sig, width):
    """Метод для разбиения MinHash-подписи на полосы фиксированной ширины.

    Args:
        sig: tuple. Подпись объекта из целых хеш-значений.
        width: int. Количество чисел в одной полосе.

    Returns:
        list: Список кортежей-полос.
    """
    return [tuple(sig[i:i + width]) for i in range(0, len(sig), width)]


def build_index(signatures, width):
    """Метод для построения LSH-индекса бакетов по полосам подписей.

    Args:
        signatures: dict. Словарь {entity_id: signature_tuple}.
        width: int. Ширина одной полосы.

    Returns:
        dict: Индекс {(band_number, band_tuple): set_of_entities}.
    """
    index = {}
    for user, sig in signatures.items():
        for band_number, part in enumerate(bands_of(sig, width)):
            key = (band_number, part)
            bucket = index.get(key)
            if bucket is None:
                index[key] = {user}
            else:
                bucket.add(user)
    return index


def find_candidates(user, signatures, index, width):
    """Метод для поиска кандидатов, совпавших с объектом хотя бы по одной LSH-полосе.

    Args:
        user: str. Идентификатор целевого объекта.
        signatures: dict. Словарь подписей всех объектов.
        index: dict. LSH-индекс, построенный функцией build_index.
        width: int. Ширина одной полосы.

    Returns:
        set: Множество идентификаторов объектов-кандидатов без самого user.
    """
    candidates = set()
    for band_number, part in enumerate(bands_of(signatures[user], width)):
        bucket = index.get((band_number, part))
        if bucket:
            candidates.update(bucket)
    candidates.discard(user)
    return candidates


def estimate(sig_a, sig_b, k=None):
    """Метод для оценки сходства Жаккара по первым k компонентам двух MinHash-подписей.

    Args:
        sig_a: tuple. Первая MinHash-подпись.
        sig_b: tuple. Вторая MinHash-подпись.
        k: int | None. Число сравниваемых хешей (если None — вся длина подписи).

    Returns:
        float: Приближённая оценка сходства Жаккара.
    """
    limit = len(sig_a) if k is None else k
    if limit == 0:
        return 0.0
    return sum(x == y for x, y in zip(sig_a[:limit], sig_b[:limit])) / limit


def build_profiles(df, mode="taxi", max_profiles=800, seed=42):
    """Метод для построения профилей множеств объектов на основе датасета поездок.

    Args:
        df: pandas.DataFrame. Таблица с поездками.
        mode: str. Режим профилей ('taxi', 'company' или 'area').
        max_profiles: int | None. Ограничение на число профилей (случайная выборка с seed).
        seed: int. Начальное значение генератора для детерминированного отбора профилей.

    Returns:
        dict: Словарь {entity_str: set_of_item_str} с минимум 2 элементами в профиле.
    """
    if mode == "taxi":
        if "taxi_id" not in df.columns:
            raise ValueError("Столбец 'taxi_id' отсутствует в датасете")
        sub = df[["taxi_id", "pickup_community_area"]].dropna()
        sub = sub.assign(
            left=sub["taxi_id"].astype(str).str[:8],
            right=sub["pickup_community_area"].astype(int).astype(str),
        )
        sub = sub[sub["left"] != ""]
    elif mode == "company":
        sub = df[["company", "pickup_community_area"]].dropna()
        sub = sub.assign(
            left=sub["company"].astype(str).str.strip(),
            right=sub["pickup_community_area"].astype(int).astype(str),
        )
        sub = sub[sub["left"] != ""]
    elif mode == "area":
        sub = df[["pickup_community_area", "dropoff_community_area"]].dropna()
        sub = sub.assign(
            left=sub["pickup_community_area"].astype(int).astype(str),
            right=sub["dropoff_community_area"].astype(int).astype(str),
        )
    else:
        raise ValueError("Параметр mode должен быть 'taxi', 'company' или 'area'")

    pairs = sub[["left", "right"]].drop_duplicates()
    profiles = {}
    for left_val, right_val in zip(pairs["left"], pairs["right"]):
        items = profiles.get(left_val)
        if items is None:
            profiles[left_val] = {right_val}
        else:
            items.add(right_val)

    profiles = {entity: items for entity, items in profiles.items() if len(items) >= 2}
    if max_profiles is not None and len(profiles) > max_profiles:
        chosen = random.Random(seed).sample(sorted(profiles), max_profiles)
        profiles = {entity: profiles[entity] for entity in chosen}
    return profiles


class MinHashLSH:
    def __init__(self, profiles, num_hashes=128, seed=42):
        """Метод для инициализации ручной MinHash-модели и генерации хеш-подписей.

        Args:
            profiles: dict. Словарь {entity_id: set_of_items}.
            num_hashes: int. Количество хеш-функций в подписи.
            seed: int. Начальное значение генератора случайных коэффициентов (a, b).
        """
        if not profiles:
            raise ValueError("Словарь профилей пуст")
        if num_hashes < 4:
            raise ValueError("Количество хеш-функций должно быть >= 4")

        self.profiles = profiles
        self.num_hashes = int(num_hashes)

        all_items = sorted({item for items in profiles.values() for item in items})
        self.item_id = {item: idx for idx, item in enumerate(all_items, start=1)}

        p = max(1_000_003, max(self.item_id.values()) + 1)
        while not is_prime(p):
            p += 1
        self.p = p

        rnd = random.Random(seed)
        pairs_ab = []
        seen = set()
        while len(pairs_ab) < self.num_hashes:
            pair = (rnd.randint(1, p - 1), rnd.randint(0, p - 1))
            if pair not in seen:
                seen.add(pair)
                pairs_ab.append(pair)

        self.A = np.array([a for a, _ in pairs_ab], dtype=np.int64).reshape(-1, 1)
        self.B = np.array([b for _, b in pairs_ab], dtype=np.int64).reshape(-1, 1)
        self.signatures = {
            entity: self.my_signature(items) for entity, items in profiles.items()
        }

    def my_signature(self, items, num_hashes=None):
        """Метод для вычисления MinHash-подписи множества по семейству линейных хешей.

        Args:
            items: iterable. Множество элементов профиля.
            num_hashes: int | None. Длина формируемой подписи.

        Returns:
            tuple: Кортеж минимальных хеш-значений по каждой хеш-функции.
        """
        limit = self.num_hashes if num_hashes is None else int(num_hashes)
        ids = np.array([self.item_id[item] for item in items], dtype=np.int64)
        values = (self.A[:limit] * ids + self.B[:limit]) % self.p
        return tuple(int(x) for x in values.min(axis=1))

    def query_similar(self, entity, band_width=4, threshold=0.5, top_k=15):
        """Метод для поиска похожих объектов через LSH и сравнения с точным Жаккаром.

        Args:
            entity: str. Идентификатор целевого объекта.
            band_width: int. Ширина полосы LSH.
            threshold: float. Порог точного Жаккара для расчёта полноты (recall).
            top_k: int. Максимальное число кандидатов в ответе.

        Returns:
            dict: Метрики LSH (время, число кандидатов, recall) и список похожих объектов.
        """
        if entity not in self.profiles:
            raise ValueError(f"Объект '{entity}' не найден в профилях")
        if band_width < 1 or self.num_hashes % band_width != 0:
            raise ValueError(
                f"band_width ({band_width}) должен делить num_hashes ({self.num_hashes}) без остатка"
            )
        if not (1 <= top_k <= 100):
            raise ValueError("Параметр top_k должен быть в диапазоне от 1 до 100")

        t0 = time.perf_counter()
        index = build_index(self.signatures, band_width)
        candidates = find_candidates(entity, self.signatures, index, band_width)
        lsh_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        target_set = self.profiles[entity]
        exact_all = {
            other: jaccard(target_set, other_set)
            for other, other_set in self.profiles.items()
            if other != entity
        }
        exact_ms = (time.perf_counter() - t1) * 1000.0

        true_matches = {other for other, score in exact_all.items() if score >= threshold}
        hits = len(candidates & true_matches)
        recall = round(hits / len(true_matches), 4) if true_matches else None

        rows = []
        for other in candidates:
            exact_j = exact_all[other]
            est_j = estimate(self.signatures[entity], self.signatures[other], self.num_hashes)
            rows.append({
                "entity": other,
                "exact_jaccard": round(float(exact_j), 4),
                "minhash_estimate": round(float(est_j), 4),
                "abs_error": round(abs(float(est_j) - float(exact_j)), 4),
                "shared_items_count": int(len(target_set & self.profiles[other])),
                "profile_size": int(len(self.profiles[other])),
            })

        rows.sort(key=lambda row: (-row["exact_jaccard"], -row["minhash_estimate"], row["entity"]))

        return {
            "entity": entity,
            "entity_profile_size": int(len(target_set)),
            "total_entities": int(len(self.profiles)),
            "num_hashes": int(self.num_hashes),
            "band_width": int(band_width),
            "num_bands": int(self.num_hashes // band_width),
            "candidates_count": int(len(candidates)),
            "true_matches_count": int(len(true_matches)),
            "threshold": float(threshold),
            "recall": recall,
            "time_ms": {
                "lsh": round(lsh_ms, 4),
                "exact": round(exact_ms, 4),
            },
            "candidates": rows[:top_k],
        }
