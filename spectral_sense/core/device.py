"""Exclusive ownership for the application's single RTL-SDR device."""

from __future__ import annotations

from threading import RLock
from typing import Callable


class DeviceBusyError(RuntimeError):
    """Raised when another core component currently owns the SDR."""


class DeviceLease:
    def __init__(self, manager: DeviceManager, owner: str, device):
        self._manager = manager
        self.owner = owner
        self._device = device
        self._closed = False

    @property
    def device(self):
        if self._closed:
            raise RuntimeError("device lease is closed")
        return self._device

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self):
        self._manager.release(self)

    def __enter__(self):
        if self._closed:
            raise RuntimeError("device lease is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class DeviceManager:
    """Create and hand out one device lease at a time.

    A factory can be injected for tests or alternate hardware. The default
    imports the existing RTL-SDR wrapper only when a lease is requested.
    """

    def __init__(self, device_factory: Callable[[], object] | None = None):
        self._device_factory = device_factory or self._rtl_sdr_factory
        self._lock = RLock()
        self._lease: DeviceLease | None = None

    @staticmethod
    def _rtl_sdr_factory():
        from .rtl_sdr_device import rtl_sdr_device

        return rtl_sdr_device()

    @property
    def owner(self) -> str | None:
        with self._lock:
            return None if self._lease is None else self._lease.owner

    def acquire(self, owner: str) -> DeviceLease:
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner must be a non-empty string")

        with self._lock:
            if self._lease is not None:
                raise DeviceBusyError(
                    f"SDR is already owned by {self._lease.owner!r}"
                )

            device = self._device_factory()
            lease = DeviceLease(self, owner, device)
            self._lease = lease
            return lease

    def release(self, lease: DeviceLease):
        with self._lock:
            if lease._closed:
                return
            if self._lease is not lease:
                raise RuntimeError("device lease does not belong to this manager")

            try:
                lease._device.close()
            finally:
                lease._closed = True
                self._lease = None
