"""Torchvision two-stage detector and independent data loader."""
import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import (fasterrcnn_mobilenet_v3_large_320_fpn,
                                        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .common import ROOT


def faster_model(pretrained=False):
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT if pretrained else None,
        weights_backbone=None, min_size=640, max_size=640, box_score_thresh=.001,
        box_nms_thresh=1., box_detections_per_img=100, progress=True)
    # Pretrained detection checkpoints use FrozenBatchNorm; preserve this structure offline.
    if not pretrained:
        from torchvision.ops.misc import FrozenBatchNorm2d
        def replace(module):
            for name, child in module.named_children():
                if isinstance(child, torch.nn.BatchNorm2d):
                    setattr(module, name, FrozenBatchNorm2d(child.num_features))
                else:
                    replace(child)
        replace(model.backbone)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


class DetectionData(torch.utils.data.Dataset):
    def __init__(self, rows, augment=False):
        self.rows, self.augment = rows, augment
        self.images = []
        self.boxes = []
        for row in rows:
            with Image.open(ROOT/row['path']) as im:
                scale = 640/max(im.size)
                size = tuple(round(v*scale) for v in im.size)
                self.images.append(np.asarray(im.convert('RGB').resize(size, Image.Resampling.BILINEAR)).copy())
            self.boxes.append(torch.tensor([a['box'] for a in row['annotations']], dtype=torch.float32).reshape(-1, 4)*scale)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        x = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1).float()/255
        if self.augment:
            x = (x*(.8+torch.rand(1)*.4)).clamp(0, 1)
        boxes = self.boxes[index].clone()
        return x, {'boxes': boxes, 'labels': torch.ones(len(boxes), dtype=torch.int64),
                   'image_id': torch.tensor(index)}


def collate_detection(batch):
    return tuple(zip(*batch))
