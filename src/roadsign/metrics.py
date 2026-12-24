"""Standard COCO AP and explicit fixed-threshold one-to-one matching."""
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from .boxes import iou


def fixed_metrics(predictions, targets, confidence=.25, threshold=.5):
    tp = fp = total = 0
    for prediction, target in zip(predictions, targets, strict=True):
        used = set()
        total += len(target['boxes'])
        order = sorted(range(len(prediction['scores'])), key=lambda i: -prediction['scores'][i])
        for index in order:
            if prediction['scores'][index] < confidence:
                continue
            candidates = [(iou(prediction['boxes'][index], box), j) for j, box in enumerate(target['boxes'])
                          if j not in used and target['labels'][j] == prediction['labels'][index]]
            match = max(candidates, default=(0., -1))
            if match[0] >= threshold:
                tp += 1
                used.add(match[1])
            else:
                fp += 1
    fn = total-tp
    precision, recall = tp/max(tp+fp, 1), tp/max(total, 1)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall,
            'f1': 2*precision*recall/max(precision+recall, 1e-12), 'confidence': confidence, 'iou': threshold}


def coco_metrics(predictions, targets):
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox', class_metrics=True)
    def convert(row, prediction):
        value = {'boxes': torch.tensor(row['boxes'], dtype=torch.float32).reshape(-1, 4),
                 'labels': torch.tensor(row['labels'], dtype=torch.int64)}
        if prediction:
            value['scores'] = torch.tensor(row['scores'], dtype=torch.float32)
        return value
    metric.update([convert(p, True) for p in predictions], [convert(t, False) for t in targets])
    result = metric.compute()
    return {key: value.tolist() for key, value in result.items()}
