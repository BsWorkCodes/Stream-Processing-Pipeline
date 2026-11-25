import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2

from stream_processor.utils.logger import log


@dataclass
class Event:
    timestamp: str
    track_id: int
    status: str
    text: str = ""
    reason: str = ""
    plate_conf: float = 0.0
    ocr_conf: float = 0.0
    crop_path: str = ""
    lane: str = ""
    meta: dict = field(default_factory=dict)


class EventEmitter:
    def __init__(self, output_dir, jsonl_name="events.jsonl"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir = self.output_dir / "crops"
        self.crops_dir.mkdir(exist_ok=True)
        self.log_path = self.output_dir / jsonl_name
        self.stats = {"accepted": 0, "rejected": 0}

    def timestamp(self):
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def save_crop(self, crop, ts, track_id, tag="rect"):
        if crop is None or crop.size == 0:
            return ""
        name = f"{ts}_{track_id}_{tag}.jpg"
        path = self.crops_dir / name
        cv2.imwrite(str(path), crop)
        return str(path)

    def emit(self, event: Event):
        def to_native(o):
            if isinstance(o, dict):
                return {k: to_native(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [to_native(v) for v in o]
            if hasattr(o, "item"):
                return o.item()
            return o

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(to_native(asdict(event)), ensure_ascii=False) + "\n")
        self.stats[event.status] = self.stats.get(event.status, 0) + 1
