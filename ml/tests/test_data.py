import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from tinyvision import data


class DataRulesTest(unittest.TestCase):
    def test_split_is_fixed_per_person_and_roughly_sized(self):
        splits = [data.split_of(f"user-{i}") for i in range(20_000)]
        self.assertEqual(data.split_of("user-1"), data.split_of("user-1"))
        self.assertAlmostEqual(splits.count("test") / len(splits), 0.04, delta=0.01)
        self.assertAlmostEqual(splits.count("val") / len(splits), 0.05, delta=0.01)

    def test_sample_ignores_input_order(self):
        self.assertEqual(data.sample(["b", "a", "c"], 2), data.sample(["c", "b", "a"], 2))

    def test_yolo_line_converts_and_clips(self):
        self.assertEqual(data.yolo_line(1, 0.2, 0.4, 0.2, 0.2),
                         "1 0.300000 0.500000 0.200000 0.200000")
        self.assertEqual(data.yolo_line(0, -0.1, 0.9, 0.3, 0.3),
                         "0 0.100000 0.950000 0.200000 0.100000")

    def test_crop_is_square_and_padded(self):
        self.assertEqual(data.crop_box((0.4, 0.4, 0.2, 0.1), 100, 100), (36, 31, 64, 59))
        self.assertEqual(data.crop_box((0.0, 0.0, 0.2, 0.2), 100, 100), (0, 0, 24, 24))

    def test_every_mapped_label_is_a_known_gesture(self):
        self.assertEqual(set(data.TO_GESTURE.values()), set(data.GESTURES))


if __name__ == "__main__":
    unittest.main()
