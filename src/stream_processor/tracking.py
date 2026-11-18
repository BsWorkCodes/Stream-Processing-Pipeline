from dataclasses import dataclass, field

import numpy as np


class TriggerLine:
    def __init__(self, p1, p2, hysteresis=8.0):
        self.x1, self.y1 = p1
        self.x2, self.y2 = p2
        self.hysteresis = hysteresis
        if abs(self.x2 - self.x1) >= abs(self.y2 - self.y1):
            if self.x1 > self.x2:
                self.x1, self.x2 = self.x2, self.x1
                self.y1, self.y2 = self.y2, self.y1
        else:
            if self.y1 > self.y2:
                self.x1, self.x2 = self.x2, self.x1
                self.y1, self.y2 = self.y2, self.y1
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        self.length = float(np.hypot(dx, dy)) or 1.0

    def normalized_side(self, x, y):
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        return (dx * (y - self.y1) - dy * (x - self.x1)) / self.length


@dataclass
class TrackState:
    track_id: int
    cls_id: int = 0
    prev_side: float = 0.0
    crossed: bool = False
    was_before: bool = False
    best_crop: np.ndarray = None
    best_sharpness: float = 0.0
    lost_frames: int = 0
    home_lane_idx: int = None  # 0-based lane index, set once on first frame
    emission: dict = field(default_factory=dict)


class TrackRegistry:
    def __init__(self, max_lost_frames=30):
        self.tracks = {}
        self.max_lost_frames = max_lost_frames

    def get_or_create(self, track_id, initial_side):
        if track_id not in self.tracks:
            self.tracks[track_id] = TrackState(
                track_id=track_id, prev_side=initial_side
            )
        return self.tracks[track_id]

    def cleanup(self, active_ids):
        for tid in list(self.tracks.keys()):
            if tid not in active_ids:
                self.tracks[tid].lost_frames += 1
                if self.tracks[tid].lost_frames > self.max_lost_frames:
                    del self.tracks[tid]
