"""Merges teacher predictions into the training labels.

A box is (class, cx, cy, w, h), all as fractions of the image.
"""


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union if union > 0 else 0.0


def merge(real, filled, teacher, add_conf=0.5, min_side=6 / 352):
    """`teacher` rows are (box, confidence). Returns the boxes and what changed.

    Real boxes stay. A filled box gives way to a teacher box of the same object.
    Confident teacher boxes that match nothing are added.
    """
    counts = {"replaced": 0, "added": 0}
    used = set()
    out = list(real)
    for box in filled:
        match = next((i for i, (t, _) in enumerate(teacher)
                      if i not in used and t[0] == box[0] and iou(t, box) > 0.5), None)
        if match is None:
            out.append(box)
        else:
            used.add(match)
            out.append(teacher[match][0])
            counts["replaced"] += 1
    for i, (box, conf) in enumerate(teacher):
        if i not in used and conf >= add_conf and all(
                k[0] != box[0] or iou(k, box) < 0.3 for k in out):
            out.append(box)
            counts["added"] += 1
    return [b for b in out if b[3] >= min_side and b[4] >= min_side], counts
