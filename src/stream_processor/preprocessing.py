import cv2
import numpy as np


def crop_from_bbox(frame, bbox, min_size=40):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = frame.shape[:2]
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    return frame[y1:y2, x1:x2]


def sharpness_score(crop_bgr):
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def rectify_plate(crop_bgr, keypoints, out_w=256, out_h=64):
    src = np.array(keypoints, dtype=np.float32)
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(crop_bgr, M, (out_w, out_h))
