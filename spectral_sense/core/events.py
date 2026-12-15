"""Small synchronous event mechanism for UI-independent core services."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Callable


@dataclass(frozen=True)
class Event:
    name: str
    data: object = None


class Subscription:
    def __init__(self, bus: EventBus, name: str, key: int):
        self._bus = bus
        self._name = name
        self._key = key
        self._closed = False

    def close(self):
        if not self._closed:
            self._bus._unsubscribe(self._name, self._key)
            self._closed = True


class EventBus:
    """Dispatch events to callbacks on the publishing thread."""

    def __init__(self):
        self._lock = RLock()
        self._callbacks: dict[str, dict[int, Callable[[Event], None]]] = {}
        self._next_key = 0

    def subscribe(self, name: str, callback: Callable[[Event], None]) -> Subscription:
        if not name:
            raise ValueError("event name must not be empty")
        if not callable(callback):
            raise TypeError("callback must be callable")

        with self._lock:
            key = self._next_key
            self._next_key += 1
            self._callbacks.setdefault(name, {})[key] = callback
        return Subscription(self, name, key)

    def publish(self, name: str, data: object = None):
        event = Event(name, data)
        with self._lock:
            callbacks = tuple(self._callbacks.get(name, {}).values())
        for callback in callbacks:
            callback(event)

    def _unsubscribe(self, name: str, key: int):
        with self._lock:
            callbacks = self._callbacks.get(name)
            if callbacks is None:
                return
            callbacks.pop(key, None)
            if not callbacks:
                self._callbacks.pop(name, None)
