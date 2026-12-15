import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from spectral_sense.core import ChannelManager, ObserverWorker


class ObserverCumulativeRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.manager = ChannelManager(self.temp_dir.name)
        self.channel = self.manager.add_update_channel(100, 110)

    def add_capture(self, sample_count):
        return self.manager.append_capture(
            self.channel.id,
            np.ones(sample_count, dtype=np.complex64),
            48_000,
        )

    def make_worker(self, target_samples):
        return ObserverWorker(
            self.manager,
            {
                "sample_rate": 2.4e6,
                "mode": "auto",
                "target_samples": target_samples,
                "record_ids": {self.channel.id},
            },
        )

    def test_existing_recordings_count_toward_auto_target(self):
        self.add_capture(10)

        worker = self.make_worker(target_samples=10)

        self.assertEqual(worker._collected[self.channel.id], 10)
        self.assertEqual(worker._capture_counts[self.channel.id], 1)
        self.assertTrue(worker._is_done(self.channel.id))
        self.assertEqual(worker._auto_order(), [])
        self.assertTrue(worker._auto_finished())

    def test_final_burst_can_pass_cumulative_target(self):
        self.add_capture(4)
        worker = self.make_worker(target_samples=9)
        burst = SimpleNamespace(
            ch=self.channel,
            burst=[],
            burst_len=0,
            active_len=0,
        )

        finished = worker._add_to_burst(
            burst,
            np.ones(6, dtype=np.complex64),
            active=True,
        )

        self.assertTrue(finished)
        self.assertEqual(burst.burst_len, 6)
        self.assertEqual(worker._collected[self.channel.id], 4)


if __name__ == "__main__":
    unittest.main()
