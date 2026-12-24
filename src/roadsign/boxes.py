"""Box operations using xyxy coordinates with exclusive upper bounds."""

from math import isfinite


def _box(box):
    if len(box) != 4 or not all(isfinite(v) for v in box):
        raise ValueError("A box needs four finite coordinates")
    x1, y1, x2, y2 = box
    if x2 < x1 or y2 < y1:
        raise ValueError("Box endpoints must be ordered")
    return x1, y1, x2, y2


def iou(a, b):
    """Intersection over union; zero-area unions return zero."""
    ax1, ay1, ax2, ay2 = _box(a)
    bx1, by1, bx2, by2 = _box(b)
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0, min(ay2, by2) - max(ay1, by1))
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - intersection
    return intersection / union if union else 0.0


def to_yolo(box, width, height):
    """Convert an in-image xyxy box to normalized cx, cy, w, h."""
    x1, y1, x2, y2 = _box(box)
    if not all(isfinite(v) and v > 0 for v in (width, height)):
        raise ValueError("Image dimensions must be finite and positive")
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Box must be nonempty and within the image")
    return ((x1+x2)/(2*width), (y1+y2)/(2*height),
            (x2-x1)/width, (y2-y1)/height)


def nms(boxes, scores, threshold=0.5, labels=None):
    """Return kept indices; optional labels enable class-aware suppression."""
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    if len(boxes) != len(scores) or (labels is not None and len(labels) != len(boxes)):
        raise ValueError("Boxes, scores and labels must have matching lengths")
    for box in boxes:
        _box(box)
    if not all(isfinite(s) for s in scores):
        raise ValueError("Scores must be finite")
    pending = sorted(range(len(boxes)), key=lambda i: (-scores[i], i))
    kept = []
    while pending:
        selected = pending.pop(0)
        kept.append(selected)
        pending = [i for i in pending if
                   (labels is not None and labels[i] != labels[selected])
                   or iou(boxes[selected], boxes[i]) <= threshold]
    return kept
