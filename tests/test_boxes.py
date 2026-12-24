import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadsign.boxes import iou, nms, to_yolo


class BoxTests(unittest.TestCase):
    def test_known_overlap_and_symmetry(self):
        a, b = (0, 0, 2, 2), (1, 1, 3, 3)
        self.assertAlmostEqual(iou(a, b), 1/7)
        self.assertEqual(iou(a, b), iou(b, a))

    def test_identical_disjoint_touching_degenerate(self):
        self.assertEqual(iou((0, 0, 2, 2), (0, 0, 2, 2)), 1)
        self.assertEqual(iou((0, 0, 1, 1), (2, 2, 3, 3)), 0)
        self.assertEqual(iou((0, 0, 1, 1), (1, 0, 2, 1)), 0)
        self.assertEqual(iou((0, 0, 0, 0), (0, 0, 0, 0)), 0)

    def test_yolo_conversion(self):
        self.assertEqual(to_yolo((10, 20, 30, 60), 100, 100), (.2, .4, .2, .4))

    def test_nms_suppression_and_class_awareness(self):
        boxes = [(0, 0, 2, 2), (0, 0, 2, 2), (5, 5, 6, 6)]
        self.assertEqual(nms(boxes, [.8, .9, .7]), [1, 2])
        self.assertEqual(nms(boxes, [.8, .9, .7], labels=[0, 1, 0]), [1, 0, 2])

    def test_nms_empty_ties_and_threshold_boundary(self):
        self.assertEqual(nms([], []), [])
        boxes = [(0, 0, 1, 1)] * 2
        self.assertEqual(nms(boxes, [.5, .5]), [0])
        self.assertEqual(nms(boxes, [.5, .5], threshold=1), [0, 1])

    def test_invalid_inputs_rejected(self):
        for box in [(2, 0, 1, 1), (0, 0, float('nan'), 1), (0, 1)]:
            with self.assertRaises(ValueError):
                iou(box, (0, 0, 1, 1))
        for args in [([(0, 0, 1, 1)], []), ([], [], -1),
                     ([(0, 0, 1, 1)], [float('inf')])]:
            with self.assertRaises(ValueError):
                nms(*args)
        with self.assertRaises(ValueError):
            to_yolo((0, 0, 101, 1), 100, 100)


if __name__ == '__main__':
    unittest.main()
