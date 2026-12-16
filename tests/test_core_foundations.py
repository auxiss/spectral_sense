import unittest
import threading
import tempfile

from spectral_sense.core.demod import ModulationRegistry

from spectral_sense.core import (
    DeviceBusyError,
    DeviceManager,
    EventBus,
    ObserverConfig,
    ObserverWorker,
    Scanner,
    ScannerConfig,
)


class FakeDevice:
    def __init__(self):
        self.close_count = 0

    def close(self):
        self.close_count += 1


class CoreFoundationTests(unittest.TestCase):
    def test_default_scanner_and_observer_settings(self):
        scanner = ScannerConfig()
        observer = ObserverConfig()

        self.assertEqual(scanner.smoothing, 10)
        self.assertEqual(scanner.gain, 40)
        self.assertEqual(observer.gain, 60)
        self.assertEqual(observer.target_samples, 16384)

    def test_modulation_registry_categories_and_case_insensitive_names(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = ModulationRegistry(folder)
            names = registry.names()
            self.assertIn("AM", names)
            self.assertIn("NFM", names)
            self.assertIn("WFM", names)
            self.assertIn("FSK", names)
            self.assertIn("PSK", names)
            self.assertIn("QAM", names)
            self.assertIn("ASK / OOK", names)
            self.assertIn("CSS", names)
            self.assertIn("Pulse modulation", names)
            self.assertIn("unknown", names)
            self.assertNotIn("BPSK", names)
            self.assertNotIn("QPSK", names)
            self.assertNotIn("OOK", names)

            self.assertFalse(registry.add_modulation("am"))
            self.assertFalse(registry.add_modulation("bPsK"))
            self.assertEqual(registry.canonical_name("qpsk"), "PSK")
            self.assertEqual(registry.canonical_name("ask"), "ASK / OOK")
            self.assertEqual(registry.canonical_name("lora"), "CSS")

    def test_device_manager_allows_only_one_owner_and_releases(self):
        devices = []

        def create_device():
            device = FakeDevice()
            devices.append(device)
            return device

        manager = DeviceManager(create_device)
        lease = manager.acquire("scanner")
        self.assertEqual(manager.owner, "scanner")
        with self.assertRaises(DeviceBusyError):
            manager.acquire("observer")

        lease.close()
        lease.close()
        self.assertEqual(devices[0].close_count, 1)
        self.assertIsNone(manager.owner)

        next_lease = manager.acquire("observer")
        self.assertEqual(manager.owner, "observer")
        next_lease.close()

    def test_device_factory_failure_does_not_leave_manager_owned(self):
        def fail_to_create():
            raise OSError("no SDR")

        manager = DeviceManager(fail_to_create)
        with self.assertRaisesRegex(OSError, "no SDR"):
            manager.acquire("scanner")
        self.assertIsNone(manager.owner)

    def test_event_subscriptions_receive_events_and_can_be_closed(self):
        bus = EventBus()
        received = []
        subscription = bus.subscribe("frame", received.append)

        bus.publish("frame", {"sequence": 1})
        subscription.close()
        bus.publish("frame", {"sequence": 2})

        self.assertEqual([event.data for event in received], [{"sequence": 1}])

    def test_observer_accepts_config_object_and_applies_live_refinement(self):
        manager = type("Manager", (), {"channels": {}})()
        config = ObserverConfig(
            sample_rate=1.2e6,
            channel_id=7,
            record_ids=frozenset({7}),
            refine_channels=False,
        )

        worker = ObserverWorker(manager, config, device_manager=DeviceManager(FakeDevice))
        self.assertEqual(worker._manual_id, 7)
        self.assertEqual(worker._record_ids, frozenset({7}))

        worker.update_config(refine_channels=True)
        self.assertTrue(worker.refine_channels)

    def test_scanner_single_shot_publishes_data_and_final_state(self):
        class FakeScanner:
            def __init__(self, **_settings):
                self.running = True

            def scan(self, center_frequency_callback=None):
                center_frequency_callback(100.0)

            def get_frame(self):
                return {
                    "power": [1.0],
                    "freqs": [100.0],
                    "max": [1.0],
                    "threshold": [0.0],
                }

            def get_beacons(self):
                return [{"frequency": 100.0, "bandwidth": 1.0}]

            def get_threshold(self):
                return 0.0

            def close(self):
                self.running = False

        device_manager = DeviceManager(FakeDevice)
        bus = EventBus()
        received = []
        for event_name in (
            "scanner.frequency_changed",
            "scanner.spectrum_frame",
            "scanner.signal_detected",
            "scanner.state_changed",
        ):
            bus.subscribe(event_name, received.append)

        scanner = Scanner(
            ScannerConfig(start_frequency=90.0, stop_frequency=110.0),
            device_manager=device_manager,
            events=bus,
            scanner_factory=FakeScanner,
        )
        scanner.single_shot()
        self.assertTrue(scanner.wait(1))

        self.assertEqual(scanner.state, "finished")
        self.assertIsNone(device_manager.owner)
        self.assertEqual(
            [event.name for event in received],
            [
                "scanner.state_changed",
                "scanner.frequency_changed",
                "scanner.spectrum_frame",
                "scanner.signal_detected",
                "scanner.state_changed",
            ],
        )
        self.assertEqual(received[-1].data, {"state": "finished"})

    def test_scanner_config_updates_are_forwarded_while_running(self):
        scan_started = threading.Event()
        allow_scan_to_finish = threading.Event()
        engine_instances = []

        class BlockingScanner:
            def __init__(self, **_settings):
                self.updated = {}
                engine_instances.append(self)

            def scan(self, center_frequency_callback=None):
                scan_started.set()
                allow_scan_to_finish.wait(1)

            def update_config(self, **settings):
                self.updated.update(settings)

            def get_frame(self):
                return None

            def get_beacons(self):
                return []

            def close(self):
                pass

        scanner = Scanner(
            ScannerConfig(start_frequency=90.0, stop_frequency=110.0),
            device_manager=DeviceManager(FakeDevice),
            scanner_factory=BlockingScanner,
        )
        scanner.start()
        self.assertTrue(scan_started.wait(1))
        scanner.update_config(gain=45, smoothing=3, threshold_offset=8.0)
        scanner.stop()
        allow_scan_to_finish.set()
        self.assertTrue(scanner.wait(1))

        self.assertEqual(engine_instances[0].updated["gain"], 45)
        self.assertEqual(engine_instances[0].updated["smothnes"], 3)
        self.assertEqual(engine_instances[0].updated["threshold"], 8.0)


if __name__ == "__main__":
    unittest.main()
