"""Screen-space chevron geometry for the lane-hint arrow (no raylib).

Raylib's 2D projection uses y-down. Its front face is counter-clockwise as
seen on screen, which is a negative raw shoelace. FRONT_FACE_SIGN is the
only constant to flip if a device check shows the opposite convention.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

Point = tuple[float, float]

# Raw shoelace sign that raylib treats as front-facing (on-screen CCW, y down).
# Same convention as the upstream lead chevron.
FRONT_FACE_SIGN = -1


def signed_area(points: Sequence[Point]) -> float:
  """Shoelace area / 2. Positive is clockwise when y points down."""
  if len(points) < 3:
    return 0.0
  acc = 0.0
  n = len(points)
  for i in range(n):
    x1, y1 = points[i]
    x2, y2 = points[(i + 1) % n]
    acc += x1 * y2 - x2 * y1
  return acc * 0.5


def orient_fan(points: Sequence[Point]) -> list[Point]:
  """Keep points[0] as the fan centre; reverse the rest if the winding is back-facing."""
  pts = list(points)
  if len(pts) < 3:
    return pts
  area = signed_area(pts)
  if area == 0.0:
    return pts
  if math.copysign(1.0, area) != FRONT_FACE_SIGN:
    return [pts[0]] + list(reversed(pts[1:]))
  return pts


def chevron_polygons(cx: float, cy: float, size: float, direction: int) -> tuple[list[Point], list[Point]]:
  """Return (outline, fill) fans for a left (-1) or right (+1) chevron.

  Valid for size >= 28: the outline shoelace flips sign below that.
  Vertex sets match the previous per-direction formula; only winding changes.
  """
  if direction == 0:
    return [], []
  d = 1.0 if direction > 0 else -1.0
  w = 0.72 * size
  h = size
  fill_local = ((0.55 * w, 0.0), (-0.35 * w, -0.5 * h), (-0.63 * w, 0.0), (-0.35 * w, 0.5 * h))
  outline_local = ((0.55 * w - 10.0, 0.0), (-0.35 * w + 8.0, -0.55 * h), (-0.35 * w + 8.0, 0.55 * h))

  def place(shape):
    return [(cx + d * dx, cy + dy) for dx, dy in shape]

  return orient_fan(place(outline_local)), orient_fan(place(fill_local))
