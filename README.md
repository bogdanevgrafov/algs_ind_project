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

## Реализованные алгоритмы и модули

- `app/hashmap.py` — `MyHashMap`.
- `app/segtree.py` — `SegmentTree` с агрегатами `(count, sum_fare, max_fare)` по 15-минутным слотам времени.
- `app/binsearch.py` — **Binary Search on Answer**:
  1. Поиск минимального потолка тарифа $C$ в центах при ограничении потерь выручки $\le P\%$.
  2. Разбиение потока поездок на $K$ подряд идущих батчей с минимизацией максимальной нагрузки.
- `app/heap.py` — `BinaryHeap` (min-heap и max-heap, построение по Флойду за $O(n)$), `heapsort` за $O(n \log n)$ и `heap_top_k` за $O(n \log k)$.
- `app/pagerank.py` — **PageRank** на направленном взвешенном графе переходов между 77 районами Чикаго (степенные итерации с обработкой висячих вершин).
- `app/bootstrap.py` — **Bootstrap** (непараметрическая оценка 95% доверительных интервалов среднего и медианы по выручке такси `taxi_id`, районам, компаниям, тарифам и пробегу).
- `app/minhash_lsh.py` — ручной **MinHash + LSH** (линейные хеши $(a x + b) \bmod p$, полосы LSH, поиск похожих `taxi_id[:8]`, компаний или районов и сравнение с точным коэффициентом Жаккара).
- `app/anomaly.py` — ручной **Isolation Forest** и одномерный фильтр выбросов **IQR** по признакам `trip_miles`, `trip_seconds`, `fare`.

