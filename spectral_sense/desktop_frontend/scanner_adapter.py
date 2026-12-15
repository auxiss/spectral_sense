"""Qt signal adapter for the UI-independent scanner service."""

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

from spectral_sense.core import DeviceManager, Event, EventBus, Scanner, ScannerConfig


class ScannerAdapter(QObject):
    frame_ready = pyqtSignal(object, object, object, object)
    beacons_ready = pyqtSignal(object)
    center_frequency_ready = pyqtSignal(float)
    threshold_ready = pyqtSignal(float)
    finished = pyqtSignal()
    stopped = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, config, continuous=False, device_manager=None):
        super().__init__()
        self.continuous = continuous
        self.stop_requested = False
        self.events = EventBus()
        self.scanner = Scanner(
            ScannerConfig.from_mapping(config),
            device_manager=device_manager or DeviceManager(),
            events=self.events,
        )
        self._subscriptions = [
            self.events.subscribe("scanner.frequency_changed", self._frequency_changed),
            self.events.subscribe("scanner.spectrum_frame", self._frame_ready),
            self.events.subscribe("scanner.scan_completed", self._beacons_ready),
            self.events.subscribe("scanner.state_changed", self._state_changed),
            self.events.subscribe("scanner.error", self._error_received),
        ]
        self._stop_emitted = False

    @pyqtSlot()
    def run(self):
        if self.continuous:
            self.scanner.start()
        else:
            self.scanner.single_shot()

    @pyqtSlot()
    def request_stop(self):
        self.stop_requested = True
        self.scanner.stop()

    def update_config(self, **changes):
        self.scanner.update_config(**changes)

    def close(self):
        self.scanner.close()
        self._unsubscribe()

    def _frequency_changed(self, event: Event):
        self.center_frequency_ready.emit(event.data["frequency"])

    def _frame_ready(self, event: Event):
        frame = event.data
        self.frame_ready.emit(
            frame["power"],
            frame["frequencies"],
            frame["max_hold"],
            frame["threshold"],
        )
        self.threshold_ready.emit(float(frame["threshold_level"]))

    def _beacons_ready(self, event: Event):
        self.beacons_ready.emit(event.data)

    def _error_received(self, event: Event):
        self.error.emit(event.data["message"])

    def _state_changed(self, event: Event):
        state = event.data["state"]
        if state == "finished":
            self.finished.emit()
            self._unsubscribe()
        elif state == "idle":
            if self.stop_requested:
                self._stop_emitted = True
                self.stopped.emit()
            else:
                self.finished.emit()
            self._unsubscribe()

    def _unsubscribe(self):
        for subscription in self._subscriptions:
            subscription.close()
        self._subscriptions.clear()
