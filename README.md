# Taxi Trips Explorer

Учебный веб-проект для демонстрации классических и прикладных алгоритмов на реальных данных поездок такси Чикаго (`data/chicago_taxi_2024_200k.csv`, 400 000 строк, 23 столбца, включая `taxi_id`, `tips`, `trip_total`).

## Стек

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pandas, NumPy
- **Frontend:** одна страница `static/index.html` (Vanilla JS + Chart.js через CDN)
- **Тесты:** pytest

Все алгоритмы и структуры данных реализованы вручную (без `heapq`, `bisect`, `sklearn`, `datasketch`).

## Быстрый запуск

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

После старта открыть в браузере: `http://127.0.0.1:8000`

### Запуск тестов

```bash
pytest -v
```

## Реализованные алгоритмы и модули

- `app/hashmap.py` — `MyHashMap` (separate chaining, `MAX_LOAD_FACTOR = 0.75`, `resize` и `rehash`, статистика бакетов) для индекса `trip_id -> row_id`.
- `app/segtree.py` — `SegmentTree` с агрегатами `(count, sum_fare, max_fare)` по 15-минутным слотам времени.
- `app/binsearch.py` — **Binary Search on Answer**:
  1. Поиск минимального потолка тарифа $C$ в центах при ограничении потерь выручки $\le P\%$.
  2. Разбиение потока поездок на $K$ подряд идущих батчей с минимизацией максимальной нагрузки.
- `app/heap.py` — `BinaryHeap` (min-heap и max-heap, построение по Флойду за $O(n)$), `heapsort` за $O(n \log n)$ и `heap_top_k` за $O(n \log k)$.
- `app/pagerank.py` — **PageRank** на направленном взвешенном графе переходов между 77 районами Чикаго (степенные итерации с обработкой висячих вершин).
- `app/bootstrap.py` — **Bootstrap** (непараметрическая оценка 95% доверительных интервалов среднего и медианы по выручке такси `taxi_id`, районам, компаниям, тарифам и пробегу).
- `app/minhash_lsh.py` — ручной **MinHash + LSH** (линейные хеши $(a x + b) \bmod p$, полосы LSH, поиск похожих `taxi_id[:8]`, компаний или районов и сравнение с точным коэффициентом Жаккара).
- `app/anomaly.py` — ручной **Isolation Forest** и одномерный фильтр выбросов **IQR** по признакам `trip_miles`, `trip_seconds`, `fare`.

## API эндпоинты

- `GET /api/summary` — сводные карточки и распределение поездок по часам
- `GET /api/trip/{trip_id}` — поиск поездки через `MyHashMap` и линейный поиск
- `GET /api/index-stats` — статистика хеш-таблицы
- `GET /api/range?from=...&to=...` — агрегаты за период через `SegmentTree` и наивный проход
- `GET /api/bs/ceiling?percent=1` — потолок тарифа (Binary Search on Answer)
- `GET /api/bs/batches?k=24` — оптимальное разбиение на батчи (Binary Search on Answer)
- `GET /api/heapsort?field=fare&order=desc&limit=10000&top_k=10` — сортировка кучей по `fare`, `trip_total`, `tips`, `trip_miles`, `trip_seconds` и сравнение с `sorted()`
- `GET /api/graph/pagerank?damping=0.85&weight=trips&top_k=15` — рейтинг районов по PageRank
- `GET /api/bootstrap?target=taxi_revenue&statistic=mean&repeats=1000` — 95% доверительный интервал (по умолчанию выручка по `taxi_id`)
- `GET /api/minhash/entities?mode=taxi` — список доступных профилей (`taxi`, `company` или `area`)
- `GET /api/minhash/similar?mode=taxi&entity=...&num_hashes=128&band_width=4` — похожие объекты через MinHash + LSH
- `GET /api/anomalies?sample_size=10000&n_estimators=100&max_samples=256&top_k=10` — топ аномальных поездок
- `GET /health` — проверка состояния сервиса
