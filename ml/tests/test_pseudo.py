import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from tinyvision.pseudo import merge

A = (0, 0.5, 0.5, 0.2, 0.2)
NEAR_A = (0, 0.51, 0.5, 0.2, 0.2)
B = (1, 0.2, 0.2, 0.1, 0.1)


def test_real_box_is_kept_and_not_duplicated():
    out, counts = merge([A], [], [(NEAR_A, 0.9)])
    assert out == [A]
    assert counts == {"replaced": 0, "added": 0}


def test_teacher_replaces_a_filled_box():
    out, counts = merge([], [A], [(NEAR_A, 0.4)])
    assert out == [NEAR_A]
    assert counts["replaced"] == 1


def test_only_confident_unmatched_boxes_are_added():
    assert merge([A], [], [(B, 0.6)])[0] == [A, B]
    assert merge([A], [], [(B, 0.4)])[0] == [A]


def test_tiny_boxes_are_dropped():
    assert merge([(0, 0.5, 0.5, 0.01, 0.2)], [], [])[0] == []
