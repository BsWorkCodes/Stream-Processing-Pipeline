import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stream_processor.utils.logger import log

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    HAS_PERSIAN = True
except ImportError:
    HAS_PERSIAN = False

FONT_CANDIDATES = [
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _load_font(size):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _persian(text):
    if not HAS_PERSIAN or not text:
        return text
    try:
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


DISPLAY_MAP = {"ا": "الف"}


def display_plate(text):
    """Convert canonical label (8 chars, uses ا) to human-readable form (uses الف)."""
    if text and len(text) == 8 and text[2] in DISPLAY_MAP:
        return text[:2] + DISPLAY_MAP[text[2]] + text[3:]
    return text


class LiveDisplay:
    MODE_VIEW = "view"
    MODE_TRIGGER = "trigger"
    MODE_LANES = "lanes"

    def __init__(
        self, window_name, source_w, source_h, max_w=1600, max_h=900, num_lanes=4
    ):
        self.window_name = window_name
        self.scale = min(1.0, max_w / source_w, max_h / source_h)
        self.display_w = int(source_w * self.scale)
        self.display_h = int(source_h * self.scale)
        self.sidebar_w = 340
        self.num_lanes = max(1, num_lanes)
        self.active_lane_idx = 0
        self.font_lg = _load_font(22)
        self.font_md = _load_font(16)
        self.font_sm = _load_font(13)
        self.mode = self.MODE_VIEW
        self.temp_points = []
        self.temp_dividers = []
        self.latest_result = None
        self.on_trigger_update = None
        self.on_lanes_update = None
        self.on_clear_triggers = None
        self.on_save = None
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, self._on_mouse)

    def set_callbacks(
        self, on_trigger_update, on_lanes_update, on_save, on_clear_triggers=None
    ):
        self.on_trigger_update = on_trigger_update
        self.on_lanes_update = on_lanes_update
        self.on_save = on_save
        self.on_clear_triggers = on_clear_triggers

    def _on_mouse(self, event, dx, dy, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or dx >= self.display_w:
            return
        sx, sy = int(dx / self.scale), int(dy / self.scale)
        if self.mode == self.MODE_TRIGGER:
            self.temp_points.append((sx, sy))
            if len(self.temp_points) == 2:
                if self.on_trigger_update:
                    self.on_trigger_update(
                        self.active_lane_idx,
                        self.temp_points[0] + self.temp_points[1],
                    )
                self.temp_points = []
                self.mode = self.MODE_VIEW
        elif self.mode == self.MODE_LANES:
            self.temp_points.append((sx, sy))
            if len(self.temp_points) == 2:
                self.temp_dividers.append(self.temp_points[0] + self.temp_points[1])
                self.temp_points = []

    def handle_key(self, key):
        if key == ord("q") or key == 27:
            if self.mode != self.MODE_VIEW:
                self.mode = self.MODE_VIEW
                self.temp_points = []
                self.temp_dividers = []
                return False
            return True
        if key == ord("t"):
            self.mode = (
                self.MODE_VIEW if self.mode == self.MODE_TRIGGER else self.MODE_TRIGGER
            )
            self.temp_points = []
        elif key == ord("l"):
            self.mode = (
                self.MODE_VIEW if self.mode == self.MODE_LANES else self.MODE_LANES
            )
            self.temp_points, self.temp_dividers = [], []
        elif key in (ord(str(d)) for d in range(1, 10)):
            if self.mode == self.MODE_TRIGGER:
                new_idx = min(int(chr(key)) - 1, self.num_lanes - 1)
                if new_idx != self.active_lane_idx:
                    self.active_lane_idx = new_idx
                    self.temp_points = []  # discard half-drawn point on old lane
                    log.info(f"Editing trigger for lane {self.active_lane_idx + 1}")
        elif key in (13, 10):
            if self.mode == self.MODE_LANES and self.temp_dividers:
                if self.on_lanes_update:
                    self.on_lanes_update(self.temp_dividers)
                self.mode, self.temp_dividers, self.temp_points = self.MODE_VIEW, [], []
        elif key == ord("s"):
            if self.on_save:
                self.on_save()

        elif key == ord("c"):
            if self.mode == self.MODE_TRIGGER:
                if self.on_clear_triggers:
                    self.on_clear_triggers()
                self.temp_points = []
                self.mode = self.MODE_VIEW
            elif self.mode == self.MODE_LANES:
                self.temp_dividers = []
                self.temp_points = []
        return False

    def render(
        self,
        frame,
        detections,
        trigger_lines,
        lanes,
        stats,
        fps,
        latest_result=None,
        class_names=None,
    ):
        # Accept either a list of TriggerLine or a single TriggerLine (legacy)
        if trigger_lines is None:
            trigger_lines = []
        elif not isinstance(trigger_lines, (list, tuple)):
            trigger_lines = [trigger_lines]
        main = cv2.resize(
            frame, (self.display_w, self.display_h), interpolation=cv2.INTER_AREA
        )
        CLASS_COLORS = {0: (0, 200, 255), 1: (255, 100, 100)}
        DEFAULT_COLOR = (200, 200, 200)

        for detection in detections:
            track_id, bbox, cls_id = detection
            color = CLASS_COLORS.get(cls_id, DEFAULT_COLOR)
            name = (
                str(cls_id) if not class_names else class_names.get(cls_id, str(cls_id))
            )
            x1, y1, x2, y2 = [int(v * self.scale) for v in bbox]
            cv2.rectangle(main, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                main,
                f"ID{track_id} {name}",
                (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        for i, trig in enumerate(trigger_lines):
            if trig is None:
                continue
            is_active = i == self.active_lane_idx and self.mode == self.MODE_TRIGGER
            color = (0, 255, 0) if is_active else (0, 180, 0)
            thickness = 3 if is_active else 1
            cv2.line(
                main,
                (int(trig.x1 * self.scale), int(trig.y1 * self.scale)),
                (int(trig.x2 * self.scale), int(trig.y2 * self.scale)),
                color,
                thickness,
            )
            lx = int(trig.x1 * self.scale) + 5
            ly = int(trig.y1 * self.scale) - 5
            cv2.putText(
                main,
                f"L{i + 1}",
                (lx, max(15, ly)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        if lanes is not None:
            for d in lanes.dividers:
                cv2.line(
                    main,
                    (int(d[0] * self.scale), int(d[1] * self.scale)),
                    (int(d[2] * self.scale), int(d[3] * self.scale)),
                    (0, 255, 255),
                    2,
                )

        if self.mode == self.MODE_TRIGGER:
            for pt in self.temp_points:
                cv2.circle(
                    main,
                    (int(pt[0] * self.scale), int(pt[1] * self.scale)),
                    6,
                    (0, 0, 255),
                    -1,
                )
        if self.mode == self.MODE_LANES:
            for d in self.temp_dividers:
                cv2.line(
                    main,
                    (int(d[0] * self.scale), int(d[1] * self.scale)),
                    (int(d[2] * self.scale), int(d[3] * self.scale)),
                    (255, 0, 255),
                    2,
                )
            for pt in self.temp_points:
                cv2.circle(
                    main,
                    (int(pt[0] * self.scale), int(pt[1] * self.scale)),
                    6,
                    (255, 0, 255),
                    -1,
                )

        sidebar = np.full((self.display_h, self.sidebar_w, 3), 40, dtype=np.uint8)
        combo = np.hstack([main, sidebar])
        pil_img = Image.fromarray(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        x, y = self.display_w + 12, 12
        draw.text((x, y), "LATEST PLATE", font=self.font_md, fill=(180, 180, 255))
        y += 26
        if latest_result:
            draw.text(
                (x, y),
                _persian(display_plate(latest_result.get("text", ""))),
                font=self.font_lg,
                fill=(0, 255, 0),
            )
            y += 32
            for label, val in [
                ("Conf", f"{latest_result.get('ocr_conf', 0):.2f}"),
                ("Lane", latest_result.get("lane", "-")),
                ("Track", str(latest_result.get("track_id", "-"))),
            ]:
                draw.text(
                    (x, y), f"{label}: {val}", font=self.font_sm, fill=(200, 200, 200)
                )
                y += 18
        else:
            draw.text((x, y), "(waiting...)", font=self.font_sm, fill=(120, 120, 120))
            y += 30
        draw.line(
            [(x, y), (self.display_w + self.sidebar_w - 12, y)],
            fill=(100, 100, 100),
            width=1,
        )
        y += 12
        draw.text((x, y), "STATS", font=self.font_md, fill=(180, 180, 255))
        y += 26
        for label, val in [
            ("FPS", f"{fps:.1f}"),
            ("Frame", stats.get("frames", 0)),
            ("Vehicles", stats.get("vehicles", 0)),
            ("Triggers", stats.get("triggers", 0)),
        ]:
            draw.text(
                (x, y), f"{label}: {val}", font=self.font_sm, fill=(220, 220, 220)
            )
            y += 18
        y += 8
        draw.line(
            [(x, y), (self.display_w + self.sidebar_w - 12, y)],
            fill=(100, 100, 100),
            width=1,
        )
        y += 12
        mode_lines = {
            self.MODE_VIEW: [
                ("MODE: VIEW", (100, 200, 100)),
                ("[t] edit trigger", (200, 200, 200)),
                ("[l] edit lanes", (200, 200, 200)),
                ("[q] quit", (200, 200, 200)),
            ],
            self.MODE_TRIGGER: [
                (f"▶ DRAWING LANE {self.active_lane_idx + 1} ◀", (255, 255, 0)),
                ("Click 2 points for THIS lane", (200, 200, 200)),
                (f"[1-{self.num_lanes}] switch lane", (255, 200, 100)),
                ("[c] clear all triggers", (200, 200, 200)),
                ("[t] cancel", (200, 200, 200)),
            ],
            self.MODE_LANES: [
                ("MODE: DRAW LANES", (255, 100, 255)),
                ("Click 2 pts per divider", (200, 200, 200)),
                ("Enter=save ESC=cancel", (200, 200, 200)),
            ],
        }
        for text, col in mode_lines[self.mode]:
            draw.text((x, y), text, font=self.font_sm, fill=col)
            y += 18

        final = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        cv2.imshow(self.window_name, final)
        return self.handle_key(cv2.waitKey(1) & 0xFF)
