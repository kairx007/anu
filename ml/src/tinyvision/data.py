"""Pure rules for the dataset: splits, classes, box formats and crop geometry."""

import hashlib
import random

GESTURES = ["palm", "fist", "thumbs_up", "peace", "one", "no_gesture"]
# HaGRID label -> our label. Look-alikes (stop, two_up, three, four ...) are left out on purpose.
TO_GESTURE = {"palm": "palm", "fist": "fist", "like": "thumbs_up", "peace": "peace", "one": "one",
              "no_gesture": "no_gesture", "call": "no_gesture", "rock": "no_gesture",
              "ok": "no_gesture", "mute": "no_gesture", "dislike": "no_gesture"}
MAIN_FOLDERS = ["palm", "fist", "like", "peace", "one"]
EXTRA_FOLDERS = ["call", "rock", "ok", "mute", "dislike"]


def split_of(user_id: str) -> str:
    """Fixed by the person, so nobody appears in two splits. About 4% test, 5% val."""
    bucket = int(hashlib.sha1(user_id.encode()).hexdigest(), 16) % 100
    return "test" if bucket < 4 else "val" if bucket < 9 else "train"


def sample(items, count: int, seed: int = 0) -> list:
    """Same result on every run, whatever order the items arrive in."""
    ordered = sorted(items)
    return random.Random(seed).sample(ordered, min(count, len(ordered)))


def yolo_line(cls: int, left: float, top: float, width: float, height: float) -> str:
    """Normalised top-left box -> a YOLO label line, clipped to the image."""
    x1, y1 = max(left, 0.0), max(top, 0.0)
    x2, y2 = min(left + width, 1.0), min(top + height, 1.0)
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def crop_box(box, image_width: int, image_height: int, shift=(0.0, 0.0), scale=1.0):
    """Hand box (normalised left, top, width, height) -> square pixel crop, 20% wider each side.

    `shift` is a fraction of the box size. Returns (x1, y1, x2, y2) inside the image,
    so a hand at the edge gives a crop that is not quite square.
    """
    left, top, width, height = box
    cx = (left + width / 2 + shift[0] * width) * image_width
    cy = (top + height / 2 + shift[1] * height) * image_height
    half = max(width * image_width, height * image_height) * 1.4 * scale / 2
    return (max(round(cx - half), 0), max(round(cy - half), 0),
            min(round(cx + half), image_width), min(round(cy + half), image_height))
