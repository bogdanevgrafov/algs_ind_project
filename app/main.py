import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.data import TripStore

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Taxi Trips Explorer")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
store = TripStore()


@app.get("/")
def serve_index():
    """Метод для отдачи главной HTML-страницы проекта.


    Returns:
        FileResponse: HTML-страница интерфейса.
    """
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/summary")
def get_summary():
    """Метод для расчёта общей аналитики по поездкам.


    Returns:
        dict: Карточки с итогами и распределение поездок по часам.
    """
    return store.get_summary()


@app.get("/api/trip/{trip_id}")
def get_trip(trip_id: str):
    """Метод для поиска поездки по trip_id с замером времени хеш-индекса и линейного поиска.

    Args:
        trip_id: str. Идентификатор поездки.

    Returns:
        dict: Данные поездки и время поиска двумя способами.
    """
    start = time.perf_counter()
    trip = store.get_trip_by_id(trip_id)
    if trip is None:
        raise HTTPException(status_code=404, detail="Поездка не найдена")
    hash_time_ms = (time.perf_counter() - start) * 1000.0

    linear_start = time.perf_counter()
    linear_trip = store.get_trip_by_id_linear(trip_id)
    if linear_trip is None:
        raise HTTPException(status_code=404, detail="Поездка не найдена")
    linear_time_ms = (time.perf_counter() - linear_start) * 1000.0

    return {
        "trip": trip,
        "time_ms": {
            "hashmap": round(hash_time_ms, 4),
            "linear": round(linear_time_ms, 4),
        },
    }


@app.get("/api/index-stats")
def get_index_stats():
    """Метод для получения статистики хеш-таблицы.


    Returns:
        dict: Размер, вместимость, load factor и длины бакетов.
    """
    return store.trip_index.stats()


@app.get("/api/range")
def get_range_stats(from_value: str = Query(..., alias="from"), to: str = Query(..., alias="to")):
    """Метод для расчёта статистики периода через SegmentTree и сравнения с наивным вариантом.

    Args:
        from_value: str. Начало периода.
        to: str. Конец периода.

    Returns:
        dict: Результаты дерева и наивного расчёта.
    """
    try:
        start_tree = time.perf_counter()
        tree_stats = store.get_range_stats(from_value, to)
        tree_time_ms = (time.perf_counter() - start_tree) * 1000.0

        start_common = time.perf_counter()
        common_stats = store.get_range_stats_naive(from_value, to)
        common_time_ms = (time.perf_counter() - start_common) * 1000.0
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "from": from_value,
        "to": to,
        "tree": tree_stats,
        "common": common_stats,
        "matches": tree_stats == common_stats,
        "time_ms": {
            "tree": round(tree_time_ms, 4),
            "common": round(common_time_ms, 4),
        },
    }


@app.get("/api/bs/ceiling")
def get_bs_ceiling(percent: float = Query(1.0)):
    """Метод для расчёта минимального потолка тарифа через Binary Search on Answer.

    Args:
        percent: float. Допустимые потери выручки в процентах.

    Returns:
        dict: Ответ, число итераций и проверка границ.
    """
    try:
        return store.get_bs_ceiling(percent=percent)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/bs/batches")
def get_bs_batches(k: int = Query(24)):
    """Метод для расчёта минимальной нагрузки при разбиении поездок на k батчей.

    Args:
        k: int. Количество подряд идущих батчей.

    Returns:
        dict: Максимальная нагрузка батча, число итераций и проверка границ.
    """
    try:
        return store.get_bs_batches(k=k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/heapsort")
def get_heapsort(
    field: str = Query("fare"),
    order: str = Query("desc"),
    limit: int = Query(10000),
    top_k: int = Query(10),
):
    """Метод для сортировки выборки поездок бинарной кучей (Heapsort).

    Args:
        field: str. Поле сортировки ('fare', 'trip_miles', 'trip_seconds', 'tips' или 'trip_total').
        order: str. Порядок сортировки ('asc' или 'desc').
        limit: int. Число поездок в выборке.
        top_k: int. Количество верхних записей в ответе.

    Returns:
        dict: Время работы Heapsort и встроенной сортировки, а также топ-K записей.
    """
    try:
        return store.get_heapsort(field=field, order=order, limit=limit, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/graph/pagerank")
def get_pagerank(
    damping: float = Query(0.85),
    weight: str = Query("trips"),
    top_k: int = Query(15),
):
    """Метод для расчёта PageRank по направленному графу районов Чикаго.

    Args:
        damping: float. Коэффициент затухания PageRank.
        weight: str. Вес рёбер ('trips' или 'revenue').
        top_k: int. Количество верхних районов в рейтинге.

    Returns:
        dict: Характеристики графа, время расчёта и рейтинг районов.
    """
    try:
        return store.get_pagerank(damping=damping, weight=weight, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/bootstrap")
def get_bootstrap(
    target: str = Query("taxi_revenue"),
    statistic: str = Query("mean"),
    repeats: int = Query(1000),
):
    """Метод для построения 95% доверительного интервала методом Bootstrap.

    Args:
        target: str. Показатель анализа ('taxi_revenue', 'area_revenue', 'company_revenue', 'trip_fare', 'trip_miles').
        statistic: str. Оцениваемая статистика ('mean' или 'median').
        repeats: int. Число бутстреп-выборок.

    Returns:
        dict: Наблюдаемое значение, границы 95% интервала и данные гистограммы.
    """
    try:
        return store.get_bootstrap(target=target, statistic=statistic, repeats=repeats)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/minhash/entities")
def get_minhash_entities(mode: str = Query("taxi")):
    """Метод для получения списка объектов для анализа похожести через MinHash + LSH.

    Args:
        mode: str. Режим профилей ('taxi', 'company' или 'area').

    Returns:
        dict: Список доступных такси, компаний или районов.
    """
    try:
        return store.get_minhash_entities(mode=mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/minhash/similar")
def get_minhash_similar(
    mode: str = Query("taxi"),
    entity: str | None = Query(None),
    num_hashes: int = Query(128),
    band_width: int = Query(4),
    top_k: int = Query(15),
):
    """Метод для поиска похожих такси, компаний или районов через ручной MinHash + LSH.

    Args:
        mode: str. Режим профилей ('taxi', 'company' или 'area').
        entity: str | None. Выбранный объект для сравнения.
        num_hashes: int. Число хеш-функций в подписи.
        band_width: int. Ширина полосы LSH.
        top_k: int. Максимальное число кандидатов в ответе.

    Returns:
        dict: Оценки MinHash, точный Жаккар, recall и время поиска.
    """
    try:
        return store.get_minhash_similar(
            mode=mode,
            entity=entity,
            num_hashes=num_hashes,
            band_width=band_width,
            top_k=top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/anomalies")
def get_anomalies(
    sample_size: int = Query(10000),
    n_estimators: int = Query(100),
    max_samples: int = Query(256),
    top_k: int = Query(10),
):
    """Метод для поиска аномальных поездок алгоритмом Isolation Forest и сравнения с IQR.

    Args:
        sample_size: int. Размер анализируемой выборки поездок.
        n_estimators: int. Число деревьев в ансамбле.
        max_samples: int. Размер подвыборки на каждое дерево.
        top_k: int. Количество верхних аномалий в ответе.

    Returns:
        dict: Медианы выборки, статистика IQR, время работы и список аномальных поездок.
    """
    try:
        return store.get_anomalies(
            sample_size=sample_size,
            n_estimators=n_estimators,
            max_samples=max_samples,
            top_k=top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/health")
def health():
    """Метод для проверки статуса сервера.


    Returns:
        dict: Рабочий статус сервиса.
    """
    return {"status": "ok"}
