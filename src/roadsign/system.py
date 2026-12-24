"""Finite, offline inference using this project's independently trained models."""
import re
import os
import time
import numpy as np
from PIL import Image, ImageDraw
import torch

from .common import ROOT, load, seed_all
from .classifiers import make_classifier, preprocess
from .detectors import faster_model
from .boxes import nms

os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'.ultralytics'))


def class_names():
    source = (ROOT/'data/raw/FullIJCNN2013/ReadMe.txt').read_text()
    return {int(k): v.strip() for k, v in re.findall(r'^(\d+) = (.*?) \([^\n]+', source, re.MULTILINE)}


class Classifier:
    def __init__(self, name):
        checkpoint = torch.load(ROOT/f'results/classification/{name}/best.pt', map_location='cpu', weights_only=True)
        self.model = make_classifier(checkpoint['config']['kind'], checkpoint['config']['dropout']).cuda().eval()
        self.model.load_state_dict(checkpoint['state'])

    @torch.inference_mode()
    def predict(self, images):
        if not images:
            return [], []
        array = np.stack([np.asarray(im.convert('RGB').resize((64, 64), Image.Resampling.BILINEAR)).transpose(2, 0, 1) for im in images])
        with torch.autocast('cuda', dtype=torch.float16):
            logits = self.model(preprocess(torch.from_numpy(array).cuda()))
        probability, label = logits.float().softmax(1).max(1)
        return label.tolist(), probability.tolist()


class Detector:
    def __init__(self, family):
        self.family = family
        if family == 'yolo':
            from ultralytics import YOLO
            self.model = YOLO(str(ROOT/'results/detection/yolo/weights/best.pt'))
        elif family == 'faster':
            self.model = faster_model(False).cuda().eval()
            checkpoint = torch.load(ROOT/'results/detection/faster/best.pt', map_location='cpu', weights_only=True)
            self.model.load_state_dict(checkpoint['state'])
        else:
            raise ValueError(family)

    @torch.inference_mode()
    def predict(self, image):
        if self.family == 'yolo':
            result = self.model.predict(image, imgsz=640, conf=.001, iou=1., max_det=300, device=0, verbose=False)[0]
            boxes, scores = result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()
        else:
            # Match the training loader's resize, without a second anisotropic resize.
            scale = 640/max(image.size)
            resized = image.resize(tuple(round(v*scale) for v in image.size), Image.Resampling.BILINEAR)
            x = torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).float().cuda()/255
            result = self.model([x])[0]
            boxes, scores = (result['boxes']/scale).cpu().tolist(), result['scores'].cpu().tolist()
        width, height = image.size
        valid_boxes, valid_scores = [], []
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box
            clipped = [max(0., min(width, x1)), max(0., min(height, y1)),
                       max(0., min(width, x2)), max(0., min(height, y2))]
            if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
                valid_boxes.append(clipped)
                valid_scores.append(score)
        return {'boxes': valid_boxes, 'scores': valid_scores, 'labels': [0]*len(valid_boxes)}


def suppress(raw, threshold=.5, confidence=.001):
    keep = [i for i in nms(raw['boxes'], raw['scores'], threshold) if raw['scores'][i] >= confidence][:100]
    return {key: [raw[key][i] for i in keep] for key in ['boxes', 'scores', 'labels']}


def recognize(image, prediction, classifier):
    crops = []
    for box in prediction['boxes']:
        x1, y1, x2, y2 = box
        crops.append(image.crop((int(x1), int(y1), max(int(x1)+1, int(np.ceil(x2))), max(int(y1)+1, int(np.ceil(y2))))))
    labels, probabilities = classifier.predict(crops)
    return {'boxes': prediction['boxes'], 'labels': labels,
            'scores': [float(a*b) for a, b in zip(prediction['scores'], probabilities)],
            'detection_scores': prediction['scores'], 'classification_scores': probabilities}


class RoadSignSystem:
    def __init__(self):
        seed_all()
        self.config = load(ROOT/'results/evaluation/frozen.json')
        self.family = self.config['recommended_detector']
        self.detector = Detector(self.family)
        self.classifier = Classifier(self.config['recommended_classifier'])
        self.names = class_names()

    def predict(self, image):
        image = image.convert('RGB')
        torch.cuda.synchronize()
        started = time.perf_counter()
        raw = self.detector.predict(image)
        settings = self.config['detectors'][self.family]
        selected = suppress(raw, settings['nms'], settings['confidence'])
        recognized = recognize(image, selected, self.classifier)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-started)*1000
        signs = []
        for i, label in enumerate(recognized['labels']):
            if recognized['scores'][i] >= settings['pipeline_confidence']:
                signs.append({'box_xyxy': recognized['boxes'][i], 'class_id': label,
                              'class_name': self.names.get(label, str(label)),
                              'score': recognized['scores'][i], 'detector_score': recognized['detection_scores'][i],
                              'classifier_score': recognized['classification_scores'][i]})
        return {'image_size': list(image.size), 'signs': signs, 'sign_count': len(signs),
                'inference_ms': elapsed, 'detector': self.family,
                'classifier': self.config['recommended_classifier'],
                'coordinate_convention': 'xyxy exclusive upper bounds'}


def annotate(image, result):
    image = image.convert('RGB').copy()
    draw = ImageDraw.Draw(image)
    for sign in result['signs']:
        draw.rectangle(sign['box_xyxy'], outline='lime', width=3)
        x, y = sign['box_xyxy'][:2]
        text = f'{sign["class_id"]}: {sign["class_name"]} ({sign["score"]:.2f})'
        draw.text((x, max(0, y-16)), text, fill='black', stroke_width=2, stroke_fill='white')
    return image
