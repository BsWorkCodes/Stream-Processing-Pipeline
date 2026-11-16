from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from ultralytics import YOLO

from stream_processor.utils.logger import log

IMG_W, IMG_H = 94, 24


class VehicleDetector:
    def __init__(self, weights, device, conf=0.4):
        self.model = YOLO(weights)
        self.device = device
        self.conf = conf
        self.names = dict(self.model.names)

    def track(self, frame):
        result = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf,
            verbose=False,
            device=self.device,
        )[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.cpu().numpy().astype(int)
        classes = result.boxes.cls.cpu().numpy().astype(int)
        return [(int(t), b, int(c)) for t, b, c in zip(ids, boxes, classes)]


class PlatePoseDetector:
    def __init__(self, weights, device, conf=0.3):
        self.model = YOLO(weights)
        self.device = device
        self.conf = conf

    def detect(self, crop_bgr):
        result = self.model(
            crop_bgr, conf=self.conf, verbose=False, device=self.device
        )[0]
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return None, 0.0
        confs = result.boxes.conf.cpu().numpy()
        best = int(np.argmax(confs))
        kpts = result.keypoints.xy[best].cpu().numpy().astype(np.float32)
        if len(kpts) < 4:
            return None, 0.0
        return kpts[:4], float(confs[best])


class LPRNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Dropout(0.3),
            nn.Conv2d(256, 256, 4, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.head = nn.Conv2d(256, num_classes + 1, 1)

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        B, C, H, W = x.shape
        x = x.permute(3, 0, 1, 2).reshape(W, B, -1)
        return x.log_softmax(2)


class OCRReader:
    def __init__(self, weights, charset_path, device, ocr_cfg=None):
        ocr_cfg = ocr_cfg or {}
        self.device = device
        self.charset = (
            Path(charset_path).read_text(encoding="utf-8").strip().split("\n")
        )
        self.model = LPRNet(num_classes=len(self.charset)).to(device)
        self.model.load_state_dict(torch.load(weights, map_location=device))
        self.model.eval()
        self.transform = T.Compose(
            [
                T.Grayscale(),
                T.Resize((IMG_H, IMG_W)),
                T.ToTensor(),
                T.Normalize(mean=[0.5], std=[0.5]),
            ]
        )
        self.use_clahe = bool(ocr_cfg.get("clahe", False))
        self.clahe = cv2.createCLAHE(
            clipLimit=float(ocr_cfg.get("clahe_clip", 2.0)),
            tileGridSize=(
                int(ocr_cfg.get("clahe_tile", 8)),
                int(ocr_cfg.get("clahe_tile", 8)),
            ),
        )

    def read(self, rectified_bgr):

        gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
        if self.use_clahe:
            gray = self.clahe.apply(gray)
        pil = Image.fromarray(gray)
        tensor = self.transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            log_probs = self.model(tensor)
        probs = log_probs.exp()
        _, indices = log_probs.max(2)
        indices = indices.squeeze(1).tolist()
        probs_seq = probs.max(2)[0].squeeze(1).tolist()
        idx_to_char = {i + 1: ch for i, ch in enumerate(self.charset)}
        out_chars, out_confs = [], []
        prev = -1
        for idx, prob in zip(indices, probs_seq):
            if idx != prev and idx != 0:
                ch = idx_to_char.get(idx)
                if ch:
                    out_chars.append(ch)
                    out_confs.append(prob)
            prev = idx
        return "".join(out_chars), float(min(out_confs) if out_confs else 0.0)
