from collections import OrderedDict


class LRUCache:
    def __init__(self, max_items=256):
        self.max_items = max(8, int(max_items))
        self._store = OrderedDict()

    def clear(self):
        self._store.clear()

    def get(self, key):
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def set(self, key, value):
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.max_items:
            self._store.popitem(last=False)
