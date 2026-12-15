import tempfile
import unittest
from pathlib import Path

import numpy as np

from spectral_sense.core import ChannelManager


class ChannelManagerRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.manager = ChannelManager(self.temp_dir.name)

    def add_channel(self, start, end):
        return self.manager.add_update_channel(start, end)

    def add_capture(self, channel_id):
        return self.manager.append_capture(
            channel_id,
            np.array([1 + 1j, 2 + 2j], dtype=np.complex64),
            48_000,
        )

    def test_deleted_channel_id_is_not_reused_while_samples_remain(self):
        old_channel = self.add_channel(100, 110)
        old_capture = self.add_capture(old_channel.id)

        self.assertTrue(self.manager.delete_channel(old_channel.id))
        new_channel = self.add_channel(200, 210)

        self.assertNotEqual(new_channel.id, old_channel.id)
        self.assertTrue(old_capture.exists())
        self.assertEqual(self.manager.get_captures(new_channel.id), [])

    def test_range_update_merge_moves_captures_to_survivor(self):
        first = self.add_channel(100, 110)
        second = self.add_channel(120, 130)
        self.add_capture(first.id)
        self.add_capture(second.id)

        merged = self.manager.add_update_channel(90, 140)

        captures = self.manager.get_captures(merged.id)
        self.assertEqual(len(captures), 2)
        self.assertEqual(len({row["capture_file"] for row in captures}), 2)
        self.assertTrue(all(Path(row["path"]).is_file() for row in captures))
        self.assertNotIn(second.id, self.manager.channels)
        self.assertFalse((Path(self.temp_dir.name) / second.samples_dir).exists())

    def test_refinement_merge_moves_captures_to_survivor(self):
        first = self.add_channel(100, 110)
        second = self.add_channel(110, 120)
        self.add_capture(first.id)
        self.add_capture(second.id)

        survivor = self.manager.refine_channel(first.id, 105, 115)

        captures = self.manager.get_captures(survivor.id)
        self.assertEqual(len(captures), 2)
        self.assertTrue(all(Path(row["path"]).is_file() for row in captures))
        self.assertNotIn(second.id, self.manager.channels)
        self.assertFalse((Path(self.temp_dir.name) / second.samples_dir).exists())

    def test_delete_capture_removes_file_and_index_row(self):
        channel = self.add_channel(100, 110)
        capture_path = self.add_capture(channel.id)

        self.manager.delete_capture(channel.id, capture_path.name)

        self.assertFalse(capture_path.exists())
        self.assertEqual(self.manager.get_captures(channel.id), [])

    def test_delete_capture_rejects_unindexed_paths(self):
        channel = self.add_channel(100, 110)
        capture_path = self.add_capture(channel.id)

        with self.assertRaises(ValueError):
            self.manager.delete_capture(channel.id, "../capture.wav")

        self.assertTrue(capture_path.exists())
        self.assertEqual(len(self.manager.get_captures(channel.id)), 1)


if __name__ == "__main__":
    unittest.main()
