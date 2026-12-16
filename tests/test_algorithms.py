import json
import random

import numpy as np
import pandas as pd
import pytest

from app.anomaly import ManualIsolationForest, detect_trip_anomalies, iqr_mask
from app.binsearch import (
    check_batches,
    check_ceiling,
    prepare_batch_prefixes,
    prepare_fare_cents,
    solve_batches,
    solve_ceiling,
)
from app.bootstrap import bootstrap, run_bootstrap_analysis
from app.data import TripStore
from app.hashmap import MyHashMap
from app.heap import BinaryHeap, heap_top_k, heapsort
from app.minhash_lsh import (
    MinHashLSH,
    bands_of,
    build_index,
    build_profiles,
    estimate,
    find_candidates,
    jaccard,
)
from app.pagerank import build_area_graph, compute_pagerank, rank_community_areas
from app.segtree import SegmentTree


def test_hashmap_crud_collisions_and_resize():
    """Метод для проверки MyHashMap: вставка, обновление, удаление, коллизии и resize/rehash."""
    hm = MyHashMap(capacity=4)
    hm.put("a", 10)
    assert hm.get("a") == 10
    assert hm.contains("a") is True
    assert hm.contains("missing") is False

    hm.put("a", 20)
    assert hm.get("a") == 20
    assert len(hm) == 1

    hm.put("b", 2)
    hm.put("c", 3)
    assert hm.capacity == 4
    assert hm.load_factor() == pytest.approx(0.75)

    # Обновление существующего ключа не должно вызывать resize
    hm.put("a", 100)
    assert hm.capacity == 4
    assert hm.get("a") == 100

    # Четвёртый уникальный ключ превышает MAX_LOAD_FACTOR и вызывает resize
    hm.put("d", 4)
    assert hm.capacity == 8
    assert hm.load_factor() <= MyHashMap.MAX_LOAD_FACTOR
    assert hm.get("b") == 2 and hm.get("c") == 3 and hm.get("d") == 4

    assert hm.remove("b") is True
    assert hm.remove("b") is False
    assert hm.get("b") is None

    # Коллизии при capacity = 8 (1, 9, 17, 25 % 8 == 1)
    col_map = MyHashMap(capacity=8)
    for k in [1, 9, 17, 25]:
        col_map.put(k, k * 10)
    assert col_map.capacity == 8
    assert col_map.stats()["max_bucket_len"] == 4
    assert col_map.remove(9) is True
    assert col_map.get(9) is None
    assert col_map.get(1) == 10 and col_map.get(17) == 170 and col_map.get(25) == 250


def test_segtree_tuples_random_ranges_and_update():
    """Метод для проверки SegmentTree с кортежами (count, sum_fare, max_fare) против наивного цикла."""
    rng = random.Random(42)
    arr = [(rng.randint(0, 5), rng.randint(0, 5000), rng.randint(0, 3000)) for _ in range(40)]
    st = SegmentTree(arr)

    def naive_query(data, left, right):
        """Метод для наивного подсчёта агрегатов по срезу списка."""
        cnt = sum(x[0] for x in data[left:right + 1])
        total = sum(x[1] for x in data[left:right + 1])
        mx = max(x[2] for x in data[left:right + 1])
        return (cnt, total, mx)

    for _ in range(50):
        l = rng.randrange(len(arr))
        r = rng.randrange(l, len(arr))
        assert st.query(l, r) == naive_query(arr, l, r)

    new_val = (10, 9999, 8888)
    arr[15] = new_val
    st.point_update(15, new_val)
    assert st.query(10, 20) == naive_query(arr, 10, 20)
    assert st.query(0, 39) == naive_query(arr, 0, 39)


def test_binary_search_ceiling_and_batches():
    """Метод для проверки обоих алгоритмов Binary Search on Answer."""
    fares = np.array([-500, 0, 1000, 1500, 2000, 5000, 10000], dtype=np.int64)
    res = solve_ceiling(fares, loss_percent=5.0)
    ans = res["answer_cents"]

    # Сравнение с полным перебором
    brute = next(c for c in range(int(fares.max()) + 1) if check_ceiling(c, fares, loss_percent=5.0))
    assert ans == brute
    assert res["boundary_check"]["check_answer"] is True
    assert res["boundary_check"]["check_answer_minus_1"] is False

    # Батчи: [100, 200, 300, 400] (сотых мили), K=2 -> оптимальный разрез [100, 200, 300] | [400] => 600
    prefix_sums = np.array([0, 100, 300, 600, 1000], dtype=np.int64)
    batch_res = solve_batches(prefix_sums, k_batches=2)
    assert batch_res["answer_hundredths"] == 600
    assert batch_res["boundary_check"]["check_answer"] is True
    assert batch_res["boundary_check"]["check_answer_minus_1"] is False
    assert check_batches(599, prefix_sums, k_batches=2) is False


def test_binary_heap_heapsort_and_top_k():
    """Метод для проверки BinaryHeap, heapsort и heap_top_k."""
    min_h = BinaryHeap([5, 1, 8, 3, 2])
    assert min_h.peek() == 1
    assert [min_h.pop() for _ in range(5)] == [1, 2, 3, 5, 8]

    max_h = BinaryHeap([5, 1, 8, 3, 2], is_max=True)
    assert max_h.peek() == 8
    assert [max_h.pop() for _ in range(5)] == [8, 5, 3, 2, 1]

    records = [{"id": "a", "fare": 15.5}, {"id": "b", "fare": 7.0}, {"id": "c", "fare": 42.0}]
    assert [r["id"] for r in heapsort(records, key=lambda x: x["fare"], reverse=True)] == ["c", "a", "b"]
    assert [r["id"] for r in heapsort(records, key=lambda x: x["fare"], reverse=False)] == ["b", "a", "c"]
    assert heapsort([]) == []

    nums = [12, 3, 99, 45, 7, 64, 21]
    assert heap_top_k(nums, 3, reverse=True) == [99, 64, 45]
    assert heap_top_k(nums, 3, reverse=False) == [3, 7, 12]
    assert heap_top_k(nums, 0) == []


def test_pagerank_convergence_and_dangling_nodes():
    """Метод для проверки PageRank на графе со звездообразным хабом и висячей вершиной."""
    nodes = [1, 2, 3, 4]
    edges = {
        (1, 3): 10.0,
        (2, 3): 10.0,
        (4, 3): 10.0,
        # Вершина 3 — висячая (нет исходящих рёбер)
    }
    res = compute_pagerank(nodes, edges, damping=0.85)
    assert res["converged"] is True
    assert res["rank_sum"] == pytest.approx(1.0, abs=1e-5)
    ranks = res["ranks"]
    assert ranks[3] > ranks[1] and ranks[3] > ranks[2] and ranks[3] > ranks[4]


def test_bootstrap_determinism_and_ci():
    """Метод для проверки функции bootstrap и границ доверительного интервала."""
    const_boot = bootstrap(np.array([5.0, 5.0, 5.0]), repeats=50, seed=42)
    assert len(const_boot) == 50
    assert np.allclose(const_boot, 5.0)

    sample = np.array([10.0, 12.0, 15.0, 20.0, 25.0, 30.0])
    boot = bootstrap(sample, repeats=300, statistic=np.mean, seed=42)
    low, high = np.percentile(boot, [2.5, 97.5])
    assert low <= float(np.mean(sample)) <= high


def test_minhash_lsh_matches_notebook_logic():
    """Метод для проверки MinHash, разбиения на полосы и LSH-поиска кандидатов."""
    tiny = {"a": (1, 1, 2, 2), "b": (1, 1, 9, 9), "c": (7, 7, 2, 2), "d": (8, 8, 8, 8)}
    assert bands_of((1, 2, 3, 4), 2) == [(1, 2), (3, 4)]
    idx = build_index(tiny, 2)
    assert find_candidates("a", tiny, idx, 2) == {"b", "c"}
    assert find_candidates("d", tiny, idx, 2) == set()

    profiles = {
        "comp_a": {"1", "2", "3", "4", "5"},
        "comp_b": {"1", "2", "3", "4", "6"},
        "comp_c": {"20", "21", "22"},
    }
    assert jaccard(profiles["comp_a"], profiles["comp_b"]) == pytest.approx(4 / 6)

    model = MinHashLSH(profiles, num_hashes=128, seed=42)
    assert len(model.signatures["comp_a"]) == 128
    est = estimate(model.signatures["comp_a"], model.signatures["comp_b"])
    assert 0.4 <= est <= 0.95

    res = model.query_similar("comp_a", band_width=2, threshold=0.5, top_k=5)
    candidate_names = [c["entity"] for c in res["candidates"]]
    assert "comp_b" in candidate_names


def test_isolation_forest_and_iqr_outlier():
    """Метод для проверки ManualIsolationForest и iqr_mask на явной аномалии."""
    rng = np.random.default_rng(7)
    normal = rng.normal(loc=[5.0, 600.0, 15.0], scale=[1.0, 60.0, 3.0], size=(120, 3))
    outlier = np.array([[180.0, 12000.0, 450.0]])
    X = np.vstack([normal, outlier])

    forest = ManualIsolationForest(n_estimators=50, max_samples=64, random_state=42)
    forest.fit(X)
    scores = forest.anomaly_scores(X)
    assert len(scores) == 121
    assert np.all((scores > 0.0) & (scores <= 1.0))
    assert int(np.argmax(scores)) == 120

    s = pd.Series([10, 11, 12, 13, 14, 15, 200])
    mask = iqr_mask(s)
    assert bool(mask.iloc[-1]) is True
    assert bool(mask.iloc[0]) is False


def test_tripstore_integration_on_synthetic_df():
    """Метод для интеграционной проверки всех алгоритмов через TripStore на мини-таблице."""
    rows = []
    base = pd.Timestamp("2025-01-01T08:00:00")
    for i in range(120):
        fare_val = 8.0 + (i % 10) * 2.5 + (400.0 if i == 119 else 0.0)
        tips_val = 2.0 + (i % 5)
        rows.append({
            "trip_id": f"id_{i:04d}",
            "taxi_id": f"taxi_{i % 6:02d}_abcdef123456",
            "trip_start_timestamp": base + pd.Timedelta(minutes=15 * (i % 16)),
            "trip_seconds": 300 + (i % 10) * 60 + (5000 if i == 119 else 0),
            "trip_miles": 1.5 + (i % 8) * 0.8 + (150.0 if i == 119 else 0.0),
            "fare": fare_val,
            "tips": tips_val,
            "trip_total": fare_val + tips_val,
            "payment_type": "Credit Card",
            "company": f"Comp_{i % 4}",
            "pickup_community_area": float((i % 5) + 1),
            "dropoff_community_area": float("nan") if i == 0 else float(((i + (i // 5)) % 5) + 1),
        })

    store = TripStore.__new__(TripStore)
    store.df = pd.DataFrame(rows)
    store.trip_index = store._build_trip_index()
    store.slot_start, store.slot_end, store.segment_tree = store._build_segment_tree()
    store._fare_cents = None
    store._batch_prefixes = None
    store._minhash_profiles = {}
    store._minhash_models = {}

    trip_with_nan = store.get_trip_by_id("id_0000")
    assert trip_with_nan["dropoff_community_area"] is None
    json.dumps(trip_with_nan, allow_nan=False)

    assert store.get_trip_by_id("id_0005")["trip_id"] == "id_0005"
    assert store.get_bs_ceiling(percent=1.0)["boundary_check"]["check_answer"] is True
    assert store.get_bs_batches(k=6)["boundary_check"]["check_answer"] is True
    assert store.get_heapsort(field="fare", order="desc", limit=120, top_k=5)["matches_builtin"] is True
    assert store.get_heapsort(field="tips", order="desc", limit=120, top_k=5)["matches_builtin"] is True
    assert store.get_pagerank(damping=0.85, weight="trips", top_k=5)["nodes_count"] == 5
    assert store.get_bootstrap(target="taxi_revenue", statistic="mean", repeats=100)["units_count"] == 6
    assert store.get_bootstrap(target="area_revenue", statistic="mean", repeats=100)["units_count"] == 5
    assert store.get_minhash_entities(mode="taxi")["count"] == 6
    assert store.get_minhash_similar(mode="taxi", entity="taxi_00_", num_hashes=64, band_width=2)["total_entities"] == 6
    assert store.get_minhash_entities(mode="company")["count"] == 4
    assert store.get_minhash_similar(mode="company", entity="Comp_0", num_hashes=64, band_width=2)["total_entities"] == 4
    assert store.get_anomalies(sample_size=120, n_estimators=20, max_samples=64, top_k=3)["anomalies"][0]["trip_id"] == "id_0119"

    # Проверка прямых функций подготовки данных и ограничения max_profiles
    assert len(prepare_fare_cents(store.df)) == 120
    _, prefixes = prepare_batch_prefixes(store.df)
    assert len(prefixes) == 121
    taxi_profiles = build_profiles(store.df, mode="taxi", max_profiles=3)
    assert len(taxi_profiles) == 3
    assert all(len(k) == 8 for k in taxi_profiles)
    assert len(build_profiles(store.df, mode="area")) == 5
    nodes, edges, _, _ = build_area_graph(store.df, weight_mode="revenue")
    assert len(nodes) == 5 and len(edges) > 0
    assert rank_community_areas(store.df, top_k=3)["nodes_count"] == 5
    assert run_bootstrap_analysis(store.df, repeats=100)["repeats"] == 100
    assert detect_trip_anomalies(store.df, sample_size=120, n_estimators=20, max_samples=64)["sample_size"] == 120
