import time

import numpy as np


def build_area_graph(df, weight_mode="trips"):
    """Метод для построения направленного взвешенного графа переходов между районами.

    Args:
        df: pandas.DataFrame. Таблица с поездками.
        weight_mode: str. Способ взвешивания рёбер ('trips' или 'revenue').

    Returns:
        tuple: Список вершин, словарь рёбер, входящие веса и исходящие веса вершин.
    """
    if weight_mode not in ("trips", "revenue"):
        raise ValueError("Параметр weight должен быть 'trips' или 'revenue'")

    required = ["pickup_community_area", "dropoff_community_area"]
    if weight_mode == "revenue":
        required.append("fare")

    sub = df.dropna(subset=["pickup_community_area", "dropoff_community_area"]).copy()
    if weight_mode == "revenue":
        sub = sub[sub["fare"] > 0]

    if sub.empty:
        return [], {}, {}, {}

    sub["u"] = sub["pickup_community_area"].astype(int)
    sub["v"] = sub["dropoff_community_area"].astype(int)

    if weight_mode == "trips":
        grouped = sub.groupby(["u", "v"]).size()
    else:
        grouped = sub.groupby(["u", "v"])["fare"].sum()

    edges = {}
    nodes_set = set()
    in_weight = {}
    out_weight = {}

    for (u, v), w in grouped.items():
        u_int = int(u)
        v_int = int(v)
        w_float = float(w)
        if w_float <= 0:
            continue
        edges[(u_int, v_int)] = w_float
        nodes_set.add(u_int)
        nodes_set.add(v_int)
        out_weight[u_int] = out_weight.get(u_int, 0.0) + w_float
        in_weight[v_int] = in_weight.get(v_int, 0.0) + w_float

    nodes = sorted(nodes_set)
    for node in nodes:
        in_weight.setdefault(node, 0.0)
        out_weight.setdefault(node, 0.0)

    return nodes, edges, in_weight, out_weight


def compute_pagerank(nodes, edges, damping=0.85, max_iter=100, tol=1e-8):
    """Метод для вычисления PageRank вершин графа методом степенных итераций.

    Args:
        nodes: list. Отсортированный список идентификаторов вершин.
        edges: dict. Словарь рёбер {(u, v): weight}.
        damping: float. Коэффициент затухания (обычно 0.85).
        max_iter: int. Максимальное число итераций.
        tol: float. Порог сходимости по L1-норме.

    Returns:
        dict: Итоговые оценки PageRank, число итераций, флаг сходимости и сумма рангов.
    """
    if not (0.0 < damping < 1.0):
        raise ValueError("Параметр damping должен быть строго между 0 и 1")
    if max_iter < 1:
        raise ValueError("Параметр max_iter должен быть >= 1")
    if not nodes:
        raise ValueError("Граф не содержит вершин")

    n = len(nodes)
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    matrix = np.zeros((n, n), dtype=float)

    for (u, v), weight in edges.items():
        if u in node_to_idx and v in node_to_idx and weight > 0:
            matrix[node_to_idx[u], node_to_idx[v]] = float(weight)

    out_sum = matrix.sum(axis=1)
    nz = out_sum > 0
    ranks = np.ones(n, dtype=float) / n
    converged = False
    iterations = 0

    for step in range(1, max_iter + 1):
        iterations = step
        dangling_mass = float(ranks[~nz].sum())
        contrib = np.zeros(n, dtype=float)
        if nz.any():
            contrib = (ranks[nz] / out_sum[nz]) @ matrix[nz]

        new_ranks = (1.0 - damping) / n + damping * (contrib + dangling_mass / n)
        if float(np.abs(new_ranks - ranks).sum()) < tol:
            ranks = new_ranks
            converged = True
            break
        ranks = new_ranks

    rank_sum = float(ranks.sum())
    if rank_sum > 0:
        ranks = ranks / rank_sum
        rank_sum = float(ranks.sum())

    return {
        "ranks": {node: float(ranks[idx]) for idx, node in enumerate(nodes)},
        "iterations": int(iterations),
        "converged": bool(converged),
        "rank_sum": round(rank_sum, 6),
    }


def rank_community_areas(df, damping=0.85, weight_mode="trips", top_k=15):
    """Метод для расчёта рейтинга районов Чикаго по PageRank и сравнения со входящим потоком.

    Args:
        df: pandas.DataFrame. Таблица с поездками.
        damping: float. Коэффициент затухания PageRank.
        weight_mode: str. Вес рёбер ('trips' или 'revenue').
        top_k: int. Количество верхних районов в ответе.

    Returns:
        dict: Сводка графа и топ-K районов с оценками PageRank и входящего потока.
    """
    if not (1 <= top_k <= 77):
        raise ValueError("Параметр top_k должен быть в диапазоне от 1 до 77")

    start = time.perf_counter()
    nodes, edges, in_weight, out_weight = build_area_graph(df, weight_mode=weight_mode)
    if not nodes:
        raise ValueError("В датасете нет поездок с указанными районами отправления и прибытия")

    pr_result = compute_pagerank(nodes, edges, damping=damping)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    ranks_map = pr_result["ranks"]
    by_pagerank = sorted(nodes, key=lambda node: (-ranks_map[node], node))
    by_in_weight = sorted(nodes, key=lambda node: (-in_weight[node], node))

    pr_position = {node: pos for pos, node in enumerate(by_pagerank, start=1)}
    in_position = {node: pos for pos, node in enumerate(by_in_weight, start=1)}

    top_areas = []
    for node in by_pagerank[:top_k]:
        top_areas.append({
            "area_id": int(node),
            "pagerank": round(float(ranks_map[node]), 6),
            "pagerank_rank": int(pr_position[node]),
            "in_weight": round(float(in_weight[node]), 2),
            "in_rank": int(in_position[node]),
            "out_weight": round(float(out_weight[node]), 2),
        })

    return {
        "nodes_count": len(nodes),
        "edges_count": len(edges),
        "damping": float(damping),
        "weight_mode": weight_mode,
        "iterations": pr_result["iterations"],
        "converged": pr_result["converged"],
        "rank_sum": pr_result["rank_sum"],
        "time_ms": round(elapsed_ms, 4),
        "top_areas": top_areas,
    }
