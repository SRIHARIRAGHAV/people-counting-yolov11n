import unittest

from counting.unique_person_counter import UniquePersonCounter
from tracking.bytetrack_manager import Track


class TestUniquePersonCounter(unittest.TestCase):
    def test_one_person_across_100_frames_counts_once(self):
        counter = UniquePersonCounter(track_buffer=30)
        for _ in range(100):
            counter.update([1])
        self.assertEqual(counter.get_unique_count(), 1)

    def test_two_people_in_same_frame_count_twice(self):
        counter = UniquePersonCounter()
        counter.update([1, 2])
        self.assertEqual(counter.get_unique_count(), 2)

    def test_previously_counted_people_keep_count(self):
        counter = UniquePersonCounter()
        counter.update([1, 2])
        counter.update([1, 2])
        self.assertEqual(counter.get_unique_count(), 2)

    def test_new_track_id_increments_once(self):
        counter = UniquePersonCounter()
        counter.update([1])
        counter.update([1])
        counter.update([1, 3])
        self.assertEqual(counter.get_unique_count(), 2)

    def test_multiple_new_ids_in_one_frame(self):
        counter = UniquePersonCounter()
        counter.update([4, 5, 6])
        self.assertEqual(counter.get_unique_count(), 3)

    def test_empty_frame_does_not_change_count(self):
        counter = UniquePersonCounter()
        counter.update([1])
        counter.update([])
        self.assertEqual(counter.get_unique_count(), 1)

    def test_track_disappearance_does_not_decrease_count(self):
        counter = UniquePersonCounter(track_buffer=30)
        counter.update([1])
        for _ in range(29):
            counter.update([])
        self.assertEqual(counter.get_unique_count(), 1)

    def test_track_buffer_releases_reused_id_lifecycle(self):
        counter = UniquePersonCounter(track_buffer=2)
        counter.update([1])
        counter.update([])
        counter.update([])
        counter.update([1])
        self.assertEqual(counter.get_unique_count(), 2)

    def test_session_reset_clears_counter(self):
        counter = UniquePersonCounter()
        counter.update([1, 2])
        counter.reset()
        self.assertEqual(counter.get_unique_count(), 0)
        self.assertEqual(counter.counted_track_ids, set())

    def test_process_tracks_accepts_valid_track_objects(self):
        counter = UniquePersonCounter()
        counter.process_tracks([
            Track(10, (10, 20, 30, 40), 0.9),
            Track(11, (20, 20, 40, 40), 0.9),
        ])
        self.assertEqual(counter.get_unique_count(), 2)


if __name__ == "__main__":
    unittest.main()
