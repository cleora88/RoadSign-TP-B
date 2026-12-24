"""A fixed, non-learning HSV/shape detector. No fitted parameters."""
import cv2
import numpy as np
from .boxes import nms


def classical_signs(rgb):
    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 75, 50), (12, 255, 255)) | cv2.inRange(hsv, (165, 75, 50), (179, 255, 255))
    blue = cv2.inRange(hsv, (90, 75, 45), (135, 255, 255))
    yellow = cv2.inRange(hsv, (15, 80, 70), (40, 255, 255))
    mask = cv2.morphologyEx(red | blue | yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes, scores = [], []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area/max(hull_area, 1)
        if 12 <= min(w, h) and max(w, h) <= 200 and .5 <= w/h <= 2 and area >= 50 and solidity >= .6:
            boxes.append([x, y, x+w, y+h])
            scores.append(float(min(.99, .5*solidity+.5*area/(w*h))))
    keep = nms(boxes, scores, .5)
    return {'boxes': [boxes[i] for i in keep], 'scores': [scores[i] for i in keep], 'labels': [0]*len(keep)}
