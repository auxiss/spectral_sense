"""Qt signal adapter for the UI-independent observer worker."""

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

from spectral_sense.core import DeviceManager, Event, EventBus, ObserverWorker


class ObserverAdapter(QObject):
    wideband_ready = pyqtSignal(object, object)
    features_ready = pyqtSignal(object)
    channel_changed = pyqtSignal(int)
    channel_geometry = pyqtSignal(int, float, float)
    channel_ids_merged = pyqtSignal(int, int)
    channels_changed = pyqtSignal()
    activity_changed = pyqtSignal(int, bool)
    capture_saved = pyqtSignal(int, str)
    progress = pyqtSignal(object, object)
    observer_stats = pyqtSignal(object)
    audio_ready = pyqtSignal(object)
    finished = pyqtSignal()
    stopped = pyqtSignal()
    error = pyqtSignal(str)

    def __setattr__(self, name, value):
        worker = self.__dict__.get("worker")
        if (
            worker is not None
            and name not in {"worker", "stop_requested"}
            and not hasattr(type(self), name)
        ):
            setattr(worker, name, value)
            return
        super().__setattr__(name, value)

    def __init__(
        self,
        manager,
        config,
        sdr_factory=None,
        demod_sink=None,
        *,
        device_manager=None,
    ):
        super().__init__()
        self.events = EventBus()
        self.worker = ObserverWorker(
            manager,
            config,
            sdr_factory=sdr_factory,
            demod_sink=demod_sink,
            device_manager=(
                device_manager
                if device_manager is not None or sdr_factory is not None
                else DeviceManager()
            ),
            events=self.events,
        )
        self.stop_requested = False
        self._subscriptions = [
            self.events.subscribe("observer.wideband", self._wideband),
            self.events.subscribe("observer.features", self._features),
            self.events.subscribe("observer.channel_changed", self._channel_changed),
            self.events.subscribe("observer.channel_geometry", self._channel_geometry),
            self.events.subscribe("observer.channel_merged", self._channel_merged),
            self.events.subscribe("observer.channels_changed", self._channels_changed),
            self.events.subscribe("observer.activity_changed", self._activity_changed),
            self.events.subscribe("observer.capture_saved", self._capture_saved),
            self.events.subscribe("observer.progress", self._progress),
            self.events.subscribe("observer.stats", self._stats),
            self.events.subscribe("observer.audio", self.audio_ready.emit),
            self.events.subscribe("observer.error", self._error),
            self.events.subscribe("observer.state_changed", self._state_changed),
        ]

    def __getattr__(self, name):
        worker = self.__dict__.get("worker")
        if worker is not None:
            return getattr(worker, name)
        raise AttributeError(name)

    def start(self):
        self.worker.start()

    @pyqtSlot()
    def run(self):
        self.worker.run()

    @pyqtSlot()
    def request_stop(self):
        self.stop_requested = True
        self.worker.request_stop()

    def update_config(self, **changes):
        self.worker.update_config(**changes)

    def wait(self, timeout=None):
        return self.worker.wait(timeout)

    def close(self):
        self.worker.request_stop()
        if not self.worker.wait(5.0):
            raise TimeoutError("observer thread did not stop cleanly")
        for subscription in self._subscriptions:
            subscription.close()
        self._subscriptions.clear()

    def _wideband(self, event: Event):
        self.wideband_ready.emit(
            event.data["frequencies"],
            event.data["power"],
        )

    def _features(self, event: Event):
        self.features_ready.emit(event.data)

    def _channel_changed(self, event: Event):
        self.channel_changed.emit(event.data["channel_id"])

    def _channel_geometry(self, event: Event):
        data = event.data
        self.channel_geometry.emit(
            data["channel_id"],
            data["start_frequency"],
            data["stop_frequency"],
        )

    def _channel_merged(self, event: Event):
        data = event.data
        self.channel_ids_merged.emit(data["removed_id"], data["surviving_id"])

    def _channels_changed(self, _event: Event):
        self.channels_changed.emit()

    def _activity_changed(self, event: Event):
        data = event.data
        self.activity_changed.emit(data["channel_id"], data["active"])

    def _capture_saved(self, event: Event):
        data = event.data
        self.capture_saved.emit(data["channel_id"], data["path"])

    def _progress(self, event: Event):
        data = event.data
        self.progress.emit(data["collected"], data["capture_counts"])

    def _stats(self, event: Event):
        self.observer_stats.emit(event.data)

    def _error(self, event: Event):
        self.error.emit(event.data["message"])

    def _state_changed(self, event: Event):
        state = event.data["state"]
        if state == "finished":
            self.finished.emit()
        elif state == "idle":
            if self.stop_requested:
                self.stopped.emit()
            else:
                self.finished.emit()
