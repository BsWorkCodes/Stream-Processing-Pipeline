import time
from pathlib import Path

import cv2
import torch

from stream_processor.events import Event, EventEmitter
from stream_processor.lanes import LaneMap
from stream_processor.live_ui import LiveDisplay, display_plate
from stream_processor.models import (OCRReader, PlatePoseDetector,
                                     VehicleDetector)
from stream_processor.preprocessing import (crop_from_bbox, rectify_plate,
                                            sharpness_score)
from stream_processor.tracking import TrackRegistry, TriggerLine
from stream_processor.utils.logger import log


def _denorm(coords, W, H):
    """Convert normalized [x1,y1,x2,y2] to absolute pixels.
    Legacy absolute coords (any value > 1.0) pass through unchanged."""
    x1, y1, x2, y2 = coords
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
        return [x1 * W, y1 * H, x2 * W, y2 * H]
    return [x1, y1, x2, y2]


def _norm_point(x, y, W, H):
    return [round(x / W, 4), round(y / H, 4)]


class LPRPipeline:
    def __init__(self, config):
        self.config = config
        self._config_path = config.get("_config_path")
        dev = config["runtime"]["device"]
        if dev == "auto":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = dev
        log.info(f"Device: {self.device}")

        log.info("Loading models...")
        self.vehicle = VehicleDetector(
            config["models"]["vehicle"],
            self.device,
            conf=config["thresholds"]["vehicle_conf"],
        )
        self.plate = PlatePoseDetector(
            config["models"]["plate"],
            self.device,
            conf=config["thresholds"]["plate_conf"],
        )
        self.ocr = OCRReader(
            config["models"]["ocr"],
            config["models"]["charset"],
            self.device,
            ocr_cfg=config.get("ocr", {}),
        )
        log.info(f"  ✓ Models ready (charset: {len(self.ocr.charset)} chars)")

        self.tracks = TrackRegistry(config["runtime"]["max_lost_frames"])
        self.emitted_tracks = set()
        self.emitter = EventEmitter(config["output"]["dir"], config["output"]["jsonl"])

        self.plate_w = config["plate"]["width"]
        self.plate_h = config["plate"]["height"]
        self.expected_len = config["thresholds"]["expected_len"]
        self.min_crop = config["thresholds"]["min_crop_size"]
        self.display = config["runtime"]["display"]
        self.save_rect = config["output"]["save_plate_rect"]
        self.save_vehicle = config["output"].get("save_vehicle_crop", False)
        self.save_plate_diag = config["output"].get("save_plate_diag", False)
        self.direction = config["trigger"].get("direction", "down")
        self.stats = dict(
            frames=0, vehicles=0, triggers=0, no_plate=0, accepted=0, rejected=0
        )
        self.latest_result, self.live = None, None
        self.best_crop_frames = (
            {}
        )  # track_id -> frame index when best_crop last updated
        self.current_frame_idx = 0  # frame counter, advanced in run()

    def _build_geometry(self):
        """Called after source is open — W and H are known."""
        W, H = self.W, self.H
        hyst = self.config["trigger"]["hysteresis_px"]

        # Master line (legacy single-line)
        master_coords = self.config["trigger"]["line"]
        mx1, my1, mx2, my2 = _denorm(master_coords, W, H)
        self.trigger = TriggerLine((mx1, my1), (mx2, my2), hysteresis=hyst)

        # Per-lane lines
        num_lanes = max(1, len(self.config.get("lanes", {}).get("dividers", [])) + 1)
        lines_cfg = self.config["trigger"].get("lines") or []
        self.trigger_lines = []
        for i in range(num_lanes):
            if i < len(lines_cfg):
                lx1, ly1, lx2, ly2 = _denorm(lines_cfg[i], W, H)
            else:
                lx1, ly1, lx2, ly2 = mx1, my1, mx2, my2
            self.trigger_lines.append(
                TriggerLine((lx1, ly1), (lx2, ly2), hysteresis=hyst)
            )
        if lines_cfg:
            log.info(f"Per-lane triggers: {len(self.trigger_lines)} lines")
        else:
            log.info(f"No trigger.lines — using single line for {num_lanes} lanes")

        # Lane dividers
        lane_cfg = self.config.get("lanes", {})
        denormed_dividers = [_denorm(d, W, H) for d in lane_cfg.get("dividers", [])]
        self.lanes = LaneMap(
            denormed_dividers,
            tolerance_px=lane_cfg.get("tolerance_px", 30),
            numbering=lane_cfg.get("numbering", "right_to_left"),
        )

    def _open_source(self):
        src = self.config["source"]
        path = src["path"]
        if src["type"] == "camera":
            path = int(path)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {path}")
        self.W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info(f"Source resolution: {self.W}x{self.H}")
        return cap

    def _should_fire(self, state, cs):
        h = self.trigger.hysteresis
        if self.direction == "down":
            if cs < -h:
                state.was_before = True
            if state.was_before and cs > h and not state.crossed:
                return True
        else:
            if cs > h:
                state.was_before = True
            if state.was_before and cs < -h and not state.crossed:
                return True
        return False

    def _update_trigger_line(self, lane_idx_or_coords, coords=None):
        if coords is None:
            lane_idx, coords = None, lane_idx_or_coords
        else:
            lane_idx = lane_idx_or_coords

        x1, y1, x2, y2 = coords
        new_line = TriggerLine((x1, y1), (x2, y2), self.trigger.hysteresis)

        if lane_idx is None:
            self.trigger_lines = [new_line] * len(self.trigger_lines)
            self.trigger = new_line
            log.info(f"✓ Trigger updated (all lanes): ({x1},{y1})→({x2},{y2})")
            affected = lambda st: True
        else:
            lane_idx = max(0, min(lane_idx, len(self.trigger_lines) - 1))
            self.trigger_lines[lane_idx] = new_line
            if lane_idx == 0:
                self.trigger = new_line
            log.info(
                f"✓ Trigger updated for lane {lane_idx + 1}: ({x1},{y1})→({x2},{y2})"
            )
            affected = lambda st: st.home_lane_idx in (None, lane_idx)

        for st in self.tracks.tracks.values():
            if affected(st):
                st.prev_side, st.crossed, st.was_before = 0.0, False, False
        self._save_config()

    def _update_lanes(self, dividers):
        self.lanes = LaneMap(dividers, self.lanes.tolerance_px, self.lanes.numbering)
        log.info(f"✓ Lanes updated: {len(dividers)} dividers")
        self._save_config()

    def _clear_triggers(self):
        """Reset all trigger lines to a single horizontal line at 85% height."""
        W, H = self.W, self.H
        y = int(H * 0.85)
        default = TriggerLine((0, y), (W, y), self.trigger.hysteresis)
        self.trigger = default
        self.trigger_lines = [
            TriggerLine((0, y), (W, y), self.trigger.hysteresis)
            for _ in self.trigger_lines
        ]
        for st in self.tracks.tracks.values():
            st.prev_side, st.crossed, st.was_before = 0.0, False, False
        log.info("✓ All trigger lines reset to default horizontal line")
        self._save_config()

    def _save_config(self):
        if not self._config_path:
            return
        import yaml

        W, H = self.W, self.H
        self.config["trigger"]["line"] = _norm_point(
            self.trigger.x1, self.trigger.y1, W, H
        ) + _norm_point(self.trigger.x2, self.trigger.y2, W, H)
        self.config["trigger"]["lines"] = [
            _norm_point(t.x1, t.y1, W, H) + _norm_point(t.x2, t.y2, W, H)
            for t in self.trigger_lines
        ]
        self.config["lanes"] = {
            "dividers": [
                _norm_point(d[0], d[1], W, H) + _norm_point(d[2], d[3], W, H)
                for d in self.lanes.dividers
            ],
            "tolerance_px": self.lanes.tolerance_px,
            "numbering": self.lanes.numbering,
        }
        cfg_copy = {k: v for k, v in self.config.items() if k != "_config_path"}
        try:
            with open(self._config_path, "w", encoding="utf-8") as f:
                yaml.dump(
                    cfg_copy,
                    f,
                    default_flow_style=False,
                    sort_keys=False,
                    allow_unicode=True,
                )
            log.info(f"  💾 Config saved: {self._config_path}")
        except Exception as e:
            log.error(f"Config save failed: {e}")

    def _process_triggered(self, state, ts, ax, ay):
        if state.track_id in self.emitted_tracks:
            log.info(f"[track {state.track_id}] SUPPRESSED (emitted_tracks)")
            return
        self.emitted_tracks.add(state.track_id)
        kpts, plate_conf = self.plate.detect(state.best_crop)
        if kpts is None:
            self.stats["no_plate"] += 1
            shape = getattr(state.best_crop, "shape", None)
            log.info(
                f"[track {state.track_id}] PLATE DETECT FAILED " f"(crop shape={shape})"
            )
            return
        crop_frame = self.best_crop_frames.get(state.track_id)
        if crop_frame is not None:
            log.info(
                f"[track {state.track_id}] trigger frame "
                f"{self.current_frame_idx}, best_crop from frame "
                f"{crop_frame} ({self.current_frame_idx - crop_frame} frames ago)"
            )
        rect = rectify_plate(state.best_crop, kpts, self.plate_w, self.plate_h)

        vehicle_path = (
            self.emitter.save_crop(state.best_crop, ts, state.track_id, tag="vehicle")
            if self.save_vehicle
            else ""
        )

        if self.save_plate_diag:
            # Bounding box of the 4 pose keypoints, relative to the vehicle crop
            xs = [p[0] for p in kpts]
            ys = [p[1] for p in kpts]
            x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
            x2 = min(state.best_crop.shape[1], int(max(xs)))
            y2 = min(state.best_crop.shape[0], int(max(ys)))
            diag_crop = state.best_crop[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None
            diag_path = (
                self.emitter.save_crop(diag_crop, ts, state.track_id, tag="plate_diag")
                if diag_crop is not None
                else ""
            )
        else:
            diag_path = ""

        crop_path = (
            self.emitter.save_crop(rect, ts, state.track_id) if self.save_rect else ""
        )
        text, ocr_conf = self.ocr.read(rect)
        ok = len(text) == self.expected_len
        lane_str, between = self.lanes.locate(ax, ay)
        event = Event(
            timestamp=ts,
            track_id=int(state.track_id),
            status="accepted" if ok else "rejected",
            text=text,
            reason="ok" if ok else f"length_{len(text)}",
            plate_conf=float(plate_conf),
            ocr_conf=float(ocr_conf),
            crop_path=crop_path,
            lane=lane_str,
            meta={
                "between_lanes": between,
                "vehicle_path": vehicle_path,
                "plate_diag_path": diag_path,
                "text_display": display_plate(text),
            },
        )
        self.emitter.emit(event)
        self.latest_result = {
            "text": text,
            "ocr_conf": float(ocr_conf),
            "lane": lane_str,
            "track_id": int(state.track_id),
        }
        sym = "✓" if ok else "✗"
        log.info(
            f"  {sym} [{state.track_id}] {text!r} | lane {lane_str} | plate={plate_conf:.2f} ocr={ocr_conf:.2f}"
        )

    def run(self):
        cap = self._open_source()
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W, H = self.W, self.H
        log.info(f"Source: {W}x{H} @ {fps:.1f} fps")
        self._build_geometry()  # ← NEW: build triggers/lanes now that W,H known
        if self.display:
            self.live = LiveDisplay(
                "LPR Pipeline",
                W,
                H,
                max_w=self.config["runtime"].get("display_max_width", 1600),
                max_h=self.config["runtime"].get("display_max_height", 900),
                num_lanes=len(self.trigger_lines),
            )
            self.live.set_callbacks(
                on_trigger_update=self._update_trigger_line,
                on_lanes_update=self._update_lanes,
                on_save=self._save_config,
                on_clear_triggers=self._clear_triggers,
            )
            log.info(f"Display: scaled to {self.live.display_w}x{self.live.display_h}")

        t_start, fps_window = time.time(), []
        frame_idx = 0
        t_fps_prev = time.time()
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                t_frame = time.time()
                frame_idx += 1
                self.current_frame_idx = frame_idx
                self.stats["frames"] += 1
                ts = self.emitter.timestamp()

                # FPS + frame-drop diagnostics (every 30 processed frames)
                if frame_idx % 30 == 0:
                    dt = t_frame - t_fps_prev
                    wall_fps = 30.0 / dt if dt else 0.0
                    video_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    drop = video_pos - frame_idx
                    log.info(
                        f"frame {frame_idx} | wall-fps {wall_fps:.1f} | "
                        f"video_pos {video_pos} | dropped {drop}"
                    )
                    t_fps_prev = t_frame
                detections = self.vehicle.track(frame)
                active, fired = set(), []
                for track_id, bbox, cls_id in detections:
                    active.add(track_id)
                    x1, y1, x2, y2 = bbox
                    ax, ay = (x1 + x2) / 2, y2
                    state = self.tracks.get_or_create(track_id, 0.0)
                    if state.home_lane_idx is None:
                        state.home_lane_idx = self.lanes.primary_index(ax, ay)
                    lane_i = min(state.home_lane_idx, len(self.trigger_lines) - 1)
                    trigger = self.trigger_lines[lane_i]
                    cs = trigger.normalized_side(ax, ay)
                    if (
                        not state.crossed
                        and not state.was_before
                        and state.prev_side == 0.0
                    ):
                        state.prev_side = cs  # first-frame reference
                    state.cls_id = cls_id
                    if not state.crossed:
                        crop = crop_from_bbox(frame, bbox, self.min_crop)
                        if crop is not None:
                            sh, area = (
                                sharpness_score(crop),
                                crop.shape[0] * crop.shape[1],
                            )
                            score = sh * area
                            prev_frame = self.best_crop_frames.get(state.track_id)
                            stale = (
                                prev_frame is not None and (frame_idx - prev_frame) > 50
                            )
                            if stale or score > state.best_sharpness:
                                state.best_crop, state.best_sharpness = (
                                    crop.copy(),
                                    score,
                                )
                                self.best_crop_frames[state.track_id] = frame_idx
                    if self._should_fire(state, cs):
                        state.crossed = True
                        self.stats["triggers"] += 1
                        fired.append((state, ax, ay))
                    state.prev_side = cs
                for state, ax, ay in fired:
                    if state.best_crop is not None:
                        self._process_triggered(state, ts, ax, ay)
                before = set(self.tracks.tracks.keys())
                self.tracks.cleanup(active)
                for tid in before - set(self.tracks.tracks.keys()):
                    self.emitted_tracks.discard(tid)
                    self.best_crop_frames.pop(tid, None)
                    st = self.tracks.tracks.get(tid)
                    if st is not None and not st.crossed:
                        log.info(
                            f"[track {tid}] EXITED WITHOUT CROSSING "
                            f"(was_before={st.was_before})"
                        )
                self.stats["vehicles"] = len(active)
                self.stats["accepted"] = self.emitter.stats.get("accepted", 0)
                self.stats["rejected"] = self.emitter.stats.get("rejected", 0)
                fps_window.append(t_frame)
                fps_window = [t for t in fps_window if t > t_frame - 2.0]
                cur_fps = len(fps_window) / 2.0 if fps_window else 0.0
                if self.live:
                    if self.live.render(
                        frame,
                        detections,
                        self.trigger_lines,
                        self.lanes,
                        self.stats,
                        cur_fps,
                        self.latest_result,
                        self.vehicle.names,
                    ):
                        break
        except KeyboardInterrupt:
            log.info("Interrupted.")
        finally:
            cap.release()
            if self.display:
                cv2.destroyAllWindows()
        log.info("=" * 60)
        for k, v in self.stats.items():
            log.info(f"  {k:<12}: {v}")
        log.info("=" * 60)
