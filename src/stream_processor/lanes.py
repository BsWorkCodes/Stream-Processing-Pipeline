import numpy as np


class LaneMap:
    def __init__(self, dividers, tolerance_px=30, numbering="right_to_left"):
        self.dividers = [list(map(float, d)) for d in dividers]
        self.tolerance_px = float(tolerance_px)
        self.num_lanes = len(dividers) + 1 if dividers else 1
        self.numbering = numbering

    def _map_number(self, old_num):
        if self.numbering == "left_to_right":
            return old_num
        return self.num_lanes - old_num + 1

    def _x_at_y(self, line, y):
        x1, y1, x2, y2 = line
        if abs(y2 - y1) < 1e-6:
            return (x1 + x2) / 2
        t = (y - y1) / (y2 - y1)
        return x1 + t * (x2 - x1)

    def locate(self, x, y):
        if not self.dividers:
            return "1", False
        xs = [self._x_at_y(d, y) for d in self.dividers]
        sorted_xs = sorted(xs)
        between_ranks = [
            r for r, dx in enumerate(sorted_xs) if abs(x - dx) < self.tolerance_px
        ]
        if between_ranks:
            lanes = set()
            for r in between_ranks:
                lanes.add(self._map_number(r + 1))
                lanes.add(self._map_number(r + 2))
            return ",".join(str(n) for n in sorted(lanes)), True
        rank = 0
        for dx in sorted_xs:
            if x > dx:
                rank += 1
            else:
                break
        return str(self._map_number(rank + 1)), False

    def primary_index(self, x, y):
        """0-based lane index for trigger selection.
        For between-lanes points, returns the first (lower) lane of the pair."""
        lane_str, _ = self.locate(x, y)
        if not lane_str:
            return 0
        first = lane_str.split(",")[0].strip()
        try:
            return max(0, int(first) - 1)
        except ValueError:
            return 0
