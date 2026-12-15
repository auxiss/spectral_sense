import tempfile
import unittest

from spectral_sense.core import ChannelManager, ObserverWorker


class ObserverWorkerMergeTests(unittest.TestCase):
    def test_refine_remaps_every_merged_channel_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = ChannelManager(temp_dir)
            survivor = manager.add_update_channel(100, 110)
            merged = manager.add_update_channel(110, 120)
            worker = ObserverWorker(
                manager,
                {
                    "sample_rate": 2.4e6,
                    "channel_id": merged.id,
                    "record_ids": {merged.id},
                    "demod_ids": {merged.id},
                },
            )
            worker._collected = {survivor.id: 3, merged.id: 5}
            emitted_merges = []
            worker.events.subscribe(
                "observer.channel_merged",
                lambda event: emitted_merges.append(
                    (event.data["removed_id"], event.data["surviving_id"])
                ),
            )

            worker._refine(survivor, 110, 10)

            self.assertEqual(worker._record_ids, {survivor.id})
            self.assertEqual(worker._demod_ids, {survivor.id})
            self.assertEqual(worker._manual_id, survivor.id)
            self.assertEqual(worker._collected, {survivor.id: 8})
            self.assertEqual(emitted_merges, [(merged.id, survivor.id)])


if __name__ == "__main__":
    unittest.main()
