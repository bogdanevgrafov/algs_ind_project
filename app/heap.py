class BinaryHeap:
    def __init__(self, items=None, is_max=False, key=None):
        """Метод для создания бинарной кучи (min-heap или max-heap).

        Args:
            items: iterable | None. Начальная коллекция элементов.
            is_max: bool. Если True — создаётся max-heap, иначе min-heap.
            key: callable | None. Функция извлечения ключа сравнения из элемента.
        """
        self.is_max = bool(is_max)
        self.key = key if key is not None else (lambda item: item)
        self._data = []
        self._counter = 0
        if items is not None:
            self.build_heap(items)

    def __len__(self):
        """Метод для получения числа элементов в куче.

        Returns:
            int: Количество элементов в куче.
        """
        return len(self._data)

    def _comes_before(self, a, b):
        """Метод для сравнения двух внутренних записей кучи с учётом типа кучи и стабильности.

        Args:
            a: tuple. Первая запись вида (key_val, order_id, item).
            b: tuple. Вторая запись вида (key_val, order_id, item).

        Returns:
            bool: True, если запись a должна находиться выше записи b.
        """
        if self.is_max:
            return (a[0] > b[0]) or (a[0] == b[0] and a[1] < b[1])
        return (a[0] < b[0]) or (a[0] == b[0] and a[1] < b[1])

    def _sift_up(self, index):
        """Метод для просеивания элемента вверх для восстановления свойства кучи.

        Args:
            index: int. Индекс элемента, который поднимается вверх.
        """
        while index > 0:
            parent = (index - 1) // 2
            if self._comes_before(self._data[index], self._data[parent]):
                self._data[index], self._data[parent] = self._data[parent], self._data[index]
                index = parent
            else:
                break

    def _sift_down(self, index):
        """Метод для просеивания элемента вниз для восстановления свойства кучи.

        Args:
            index: int. Индекс элемента, который опускается вниз.
        """
        n = len(self._data)
        while True:
            best = index
            left = 2 * index + 1
            right = 2 * index + 2

            if left < n and self._comes_before(self._data[left], self._data[best]):
                best = left
            if right < n and self._comes_before(self._data[right], self._data[best]):
                best = right

            if best == index:
                break

            self._data[index], self._data[best] = self._data[best], self._data[index]
            index = best

    def build_heap(self, items):
        """Метод для построения кучи за O(n) алгоритмом Флойда снизу вверх.

        Args:
            items: iterable. Коллекция элементов для построения кучи.
        """
        self._data = []
        for item in items:
            self._data.append((self.key(item), self._counter, item))
            self._counter += 1

        for index in range(len(self._data) // 2 - 1, -1, -1):
            self._sift_down(index)

    def push(self, item):
        """Метод для добавления нового элемента в кучу.

        Args:
            item: object. Добавляемый элемент.
        """
        entry = (self.key(item), self._counter, item)
        self._counter += 1
        self._data.append(entry)
        self._sift_up(len(self._data) - 1)

    def peek(self):
        """Метод для просмотра корневого элемента кучи без его удаления.

        Returns:
            object: Минимальный (или максимальный) элемент в куче.
        """
        if not self._data:
            raise IndexError("Куча пуста")
        return self._data[0][2]

    def pop(self):
        """Метод для извлечения и возврата корневого элемента кучи.

        Returns:
            object: Извлечённый минимальный (или максимальный) элемент.
        """
        if not self._data:
            raise IndexError("Куча пуста")
        top = self._data[0][2]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            self._sift_down(0)
        return top


def heapsort(items, key=None, reverse=False):
    """Метод для сортировки последовательности с помощью собственной бинарной кучи.

    Args:
        items: iterable. Исходные элементы для сортировки.
        key: callable | None. Функция извлечения ключа сортировки.
        reverse: bool. Если True — сортировка по убыванию, иначе по возрастанию.

    Returns:
        list: Отсортированный список элементов.
    """
    heap = BinaryHeap(items, is_max=reverse, key=key)
    result = []
    while len(heap) > 0:
        result.append(heap.pop())
    return result


def heap_top_k(items, k, key=None, reverse=True):
    """Метод для поиска k экстремальных элементов за O(n log k) через ограниченную кучу.

    Args:
        items: iterable. Коллекция элементов.
        k: int. Количество выбираемых элементов.
        key: callable | None. Функция извлечения ключа сравнения.
        reverse: bool. Если True — выбираются k наибольших, иначе k наименьших.

    Returns:
        list: Отсортированный список из не более чем k элементов.
    """
    if k < 0:
        raise ValueError("Параметр k должен быть неотрицательным")
    if k == 0:
        return []

    key_fn = key if key is not None else (lambda item: item)
    # Для топ-K наибольших держим min-heap размера k (чтобы вытеснять минимум), и наоборот
    heap = BinaryHeap(is_max=not reverse, key=key_fn)

    for item in items:
        if len(heap) < k:
            heap.push(item)
        else:
            item_key = key_fn(item)
            top_key = key_fn(heap.peek())
            should_replace = (item_key > top_key) if reverse else (item_key < top_key)
            if should_replace:
                heap.pop()
                heap.push(item)

    result = []
    while len(heap) > 0:
        result.append(heap.pop())
    result.reverse()
    return result
