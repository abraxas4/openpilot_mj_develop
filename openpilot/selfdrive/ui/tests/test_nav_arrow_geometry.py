"""Chevron winding for both hint directions. Core tests need no raylib."""
from __future__ import annotations

import math
import os

import pytest

from openpilot.selfdrive.ui.onroad.nav_arrow_geometry import (
  FRONT_FACE_SIGN, chevron_polygons, orient_fan, signed_area,
)


def _sign(area: float) -> int:
  return 0 if area == 0.0 else int(math.copysign(1.0, area))


def _old_chevron(cx, cy, size, direction):
  """Previous per-direction formula, kept only as a vertex-set reference."""
  arrow_h = size
  arrow_w = size * 0.72
  if direction < 0:
    tip_x = cx - arrow_w * 0.55
    base_x = cx + arrow_w * 0.35
  else:
    tip_x = cx + arrow_w * 0.55
    base_x = cx - arrow_w * 0.35
  notch = arrow_w * 0.28
  fill = [
    (tip_x, cy),
    (base_x, cy - arrow_h * 0.5),
    (base_x - math.copysign(notch, direction), cy),
    (base_x, cy + arrow_h * 0.5),
  ]
  outline = [
    (tip_x + math.copysign(10.0, -direction), cy),
    (base_x + math.copysign(8.0, direction), cy - arrow_h * 0.55),
    (base_x + math.copysign(8.0, direction), cy + arrow_h * 0.55),
  ]
  return outline, fill


@pytest.mark.parametrize('size', [72.0, 168.0])
@pytest.mark.parametrize('direction', [-1, 1])
def test_fill_and_outline_ccw_both_directions(size, direction):
  outline, fill = chevron_polygons(400.0, 240.0, size, direction)
  assert _sign(signed_area(outline)) == FRONT_FACE_SIGN
  assert _sign(signed_area(fill)) == FRONT_FACE_SIGN


@pytest.mark.parametrize('size', [72.0, 168.0])
@pytest.mark.parametrize('direction', [-1, 1])
def test_every_fan_triangle_front_facing(size, direction):
  for poly in chevron_polygons(400.0, 240.0, size, direction):
    for i in range(1, len(poly) - 1):
      tri = [poly[0], poly[i], poly[i + 1]]
      assert _sign(signed_area(tri)) == FRONT_FACE_SIGN


@pytest.mark.parametrize('size', [72.0, 168.0])
def test_left_is_mirror_of_right(size):
  cx = 400.0
  left_o, left_f = chevron_polygons(cx, 240.0, size, -1)
  right_o, right_f = chevron_polygons(cx, 240.0, size, 1)

  def mirror(pts):
    return {(round(2 * cx - x, 6), round(y, 6)) for x, y in pts}

  def keyset(pts):
    return {(round(x, 6), round(y, 6)) for x, y in pts}

  assert mirror(left_o) == keyset(right_o)
  assert mirror(left_f) == keyset(right_f)


@pytest.mark.parametrize('direction', [-1, 1])
def test_fan_center_is_tip(direction):
  _, fill = chevron_polygons(400.0, 240.0, 72.0, direction)
  tip = fill[0]
  if direction > 0:
    assert tip[0] == max(p[0] for p in fill)
  else:
    assert tip[0] == min(p[0] for p in fill)


@pytest.mark.parametrize('size', [72.0, 168.0])
@pytest.mark.parametrize('direction', [-1, 1])
def test_vertex_set_unchanged_from_previous_formula(size, direction):
  outline, fill = chevron_polygons(400.0, 240.0, size, direction)
  old_o, old_f = _old_chevron(400.0, 240.0, size, direction)

  def keyset(pts):
    return {(round(x, 6), round(y, 6)) for x, y in pts}

  assert keyset(outline) == keyset(old_o)
  assert keyset(fill) == keyset(old_f)


def test_direction_zero_returns_empty():
  assert chevron_polygons(0.0, 0.0, 72.0, 0) == ([], [])


def test_orient_fan_keeps_center():
  pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
  out = orient_fan(pts)
  assert out[0] == pts[0]


def test_draw_chevron_passes_oriented_points():
  pytest.importorskip('raylib_nb')
  from unittest.mock import patch
  from openpilot.selfdrive.ui.onroad import nav_lane_change_arrow as mod

  arrow = mod.NavLaneChangeArrow(hint=_InactiveHint())
  for direction in (-1, 1):
    captured = []

    def capture(points, count, color, _captured=captured):
      _captured.append([(p.x, p.y) for p in points[:count]])

    with patch.object(mod.rl, 'draw_triangle_fan', side_effect=capture):
      arrow._draw_chevron(400.0, 240.0, 72.0, direction, 255)
    assert len(captured) == 2
    for pts in captured:
      assert _sign(signed_area(pts)) == FRONT_FACE_SIGN


def test_both_chevrons_render_pixels():
  pytest.importorskip('raylib_nb')
  os.environ.setdefault('RAYLIB_BACKEND', 'headless')
  import raylib_nb as rl
  from openpilot.selfdrive.ui.onroad.nav_lane_change_arrow import NavLaneChangeArrow

  rl.init_window(320, 240, 'chevron')
  try:
    arrow = NavLaneChangeArrow(hint=_InactiveHint())
    counts = {}
    for direction in (-1, 1):
      rl.begin_drawing()
      rl.clear_background(rl.BLACK)
      arrow._draw_chevron(160.0, 120.0, 72.0, direction, 255)
      rl.end_drawing()
      img = rl.load_image_from_screen()
      raw = img.to_bytes(img.width * img.height * 4)
      counts[direction] = sum(1 for i in range(0, len(raw), 4) if raw[i] or raw[i + 1] or raw[i + 2])
      rl.unload_image(img)
    assert counts[-1] > 0, f'left chevron drew {counts[-1]} pixels'
    assert counts[1] > 0, f'right chevron drew {counts[1]} pixels'
  finally:
    rl.close_window()


class _InactiveHint:
  def state(self):
    from openpilot.selfdrive.ui.onroad.lane_change_hint import LaneChangeHintState
    return LaneChangeHintState.inactive()
