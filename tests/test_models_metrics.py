import sys
import unittest
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from roadsign.classifiers import SignCNN, manual_layers
from roadsign.metrics import fixed_metrics, coco_metrics
from roadsign.common import rows


class ModelMetricsTests(unittest.TestCase):
    def test_dimensions_and_manual_parameters(self):
        model = SignCNN().eval()
        with torch.inference_mode():
            self.assertEqual(tuple(model.features(torch.zeros(2, 3, 64, 64)).shape), (2, 128, 8, 8))
            self.assertEqual(tuple(model(torch.zeros(2, 3, 64, 64)).shape), (2, 43))
            x, actual = torch.zeros(2, 3, 64, 64), []
            for index, layer in enumerate(model.features):
                x = layer(x)
                if index % 4 in (0, 2, 3):
                    actual.append(list(x.shape[1:]))
            self.assertEqual(actual, [row['shape'] for row in manual_layers()[:9]])
        self.assertEqual(sum(p.numel() for p in model.parameters()), sum(r['parameters'] for r in manual_layers()))

    def test_wrong_classes_duplicates_and_empty_scene_count(self):
        target = [{'boxes': [[0, 0, 10, 10]], 'labels': [0]}, {'boxes': [], 'labels': []}]
        predictions = [{'boxes': [[0, 0, 10, 10]]*3, 'labels': [1, 0, 0], 'scores': [.99, .9, .8]},
                       {'boxes': [[1, 1, 3, 3]], 'labels': [0], 'scores': [.9]}]
        result = fixed_metrics(predictions, target)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 3, 0))

    def test_standard_ap_perfect_and_missed(self):
        truth = [{'boxes': [[0, 0, 10, 10]], 'labels': [0]}]
        perfect = [{'boxes': [[0, 0, 10, 10]], 'labels': [0], 'scores': [.9]}]
        empty = [{'boxes': [], 'labels': [], 'scores': []}]
        self.assertAlmostEqual(coco_metrics(perfect, truth)['map'], 1.)
        self.assertEqual(coco_metrics(empty, truth)['map'], 0.)

    def test_training_loader_rejects_official_test(self):
        with self.assertRaises(ValueError):
            rows('gtsrb', 'test')
