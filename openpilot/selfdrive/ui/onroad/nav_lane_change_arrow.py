"""Onroad lane-change hint display (small/large arrow, text, screen flash).

Reads only LaneChangeHint.state() — does not know about nav messages.
Any unknown/invalid state collapses to inactive. Touch is not blocked.
"""
from __future__ import annotations

import math
import time

import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui import UI_BORDER_SIZE
from openpilot.selfdrive.ui.onroad.lane_change_hint import (
  HintStage, LaneChangeHint, LaneChangeHintState, NavLaneAdvisor,
)
from openpilot.selfdrive.ui.onroad.nav_control_switches import SWITCHES_WIDTH
from openpilot.selfdrive.ui.onroad.nav_destination_button import BTN_SIZE, MARGIN
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

BLINK_PERIOD_S = 0.67
OVERLAY_RGB = (40, 190, 230)
OVERLAY_ALPHA_ON = 76  # ~30%
ARROW_COLOR = rl.Color(40, 200, 240, 255)
ARROW_OUTLINE = rl.Color(10, 30, 40, 230)
TEXT_COLOR = rl.Color(240, 245, 250, 255)
TEXT_BG = rl.Color(0, 0, 0, 150)
LARGE_ARROW_SIZE = 168.0
SMALL_ARROW_SIZE = 72.0
ARROW_GAP = 16.0
DIST_FONT = 36
HINT_FONT = 44


def _sanitize(state: LaneChangeHintState) -> LaneChangeHintState:
  try:
    direction = int(state.direction)
    stage = state.stage
    if direction not in (-1, 0, 1):
      direction = int(math.copysign(1, direction)) if direction else 0
    if not isinstance(stage, HintStage):
      stage = HintStage.none
    text = str(state.text or "")
    distance_m = state.distance_m
    if distance_m is not None:
      distance_m = float(distance_m)
    if direction == 0 and not text:
      return LaneChangeHintState.inactive()
    maneuver_id = str(getattr(state, 'maneuver_id', '') or '')
    return LaneChangeHintState(direction, stage, text, distance_m, maneuver_id)
  except Exception:
    return LaneChangeHintState.inactive()


class NavLaneChangeArrow(Widget):
  def __init__(self, hint: LaneChangeHint | None = None):
    super().__init__()
    self.set_enabled(False)  # overlay must not steal touches
    self._hint = hint if hint is not None else NavLaneAdvisor()
    self._alpha = FirstOrderFilter(0.0, 0.12, 1 / 60.0)
    self._blink_t0 = time.monotonic()
    self._blink_key = None
    self._state = LaneChangeHintState.inactive()
    self._font = None
    self._font_sm = None

  @property
  def hint(self) -> LaneChangeHint:
    return self._hint

  def _ensure_fonts(self):
    if self._font is None:
      self._font = gui_app.font(FontWeight.BOLD)
      self._font_sm = gui_app.font(FontWeight.MEDIUM)

  def _update_state(self) -> None:
    try:
      self._state = _sanitize(self._hint.state())
    except Exception:
      self._state = LaneChangeHintState.inactive()

  def _blink_on(self) -> bool:
    phase = (time.monotonic() - self._blink_t0) % BLINK_PERIOD_S
    return phase < (BLINK_PERIOD_S * 0.55)

  def _cluster_anchor(self, content_rect: rl.Rectangle) -> tuple[float, float, float]:
    """(arrow_cx, arrow_cy, cluster_left_x) beside GEN/USE + NAV."""
    nav_x = content_rect.x + content_rect.width - BTN_SIZE - MARGIN
    nav_y = content_rect.y + content_rect.height - BTN_SIZE - MARGIN - UI_BORDER_SIZE
    cluster_left = nav_x - MARGIN - SWITCHES_WIDTH
    cy = nav_y + BTN_SIZE * 0.5
    return cluster_left, cy, cluster_left

  def _draw_overlay(self, rect: rl.Rectangle, alpha: int) -> None:
    if alpha < 2:
      return
    r, g, b = OVERLAY_RGB
    rl.draw_rectangle(int(rect.x), int(rect.y), int(rect.width), int(rect.height),
                      rl.Color(r, g, b, alpha))

  def _draw_chevron(self, cx: float, cy: float, size: float, direction: int, alpha: int) -> None:
    if alpha < 2 or direction == 0:
      return
    arrow_h = size
    arrow_w = size * 0.72
    if direction < 0:
      tip_x = cx - arrow_w * 0.55
      base_x = cx + arrow_w * 0.35
    else:
      tip_x = cx + arrow_w * 0.55
      base_x = cx - arrow_w * 0.35
    p_tip = rl.Vector2(tip_x, cy)
    p_top = rl.Vector2(base_x, cy - arrow_h * 0.5)
    p_bot = rl.Vector2(base_x, cy + arrow_h * 0.5)
    notch = arrow_w * 0.28
    p_in = rl.Vector2(base_x - math.copysign(notch, direction), cy)
    fill = rl.Color(ARROW_COLOR.r, ARROW_COLOR.g, ARROW_COLOR.b, alpha)
    outline = rl.Color(ARROW_OUTLINE.r, ARROW_OUTLINE.g, ARROW_OUTLINE.b, min(220, alpha))
    outer = [
      rl.Vector2(tip_x + math.copysign(10.0, -direction), cy),
      rl.Vector2(base_x + math.copysign(8.0, direction), cy - arrow_h * 0.55),
      rl.Vector2(base_x + math.copysign(8.0, direction), cy + arrow_h * 0.55),
    ]
    rl.draw_triangle_fan(outer, len(outer), outline)
    rl.draw_triangle_fan([p_tip, p_top, p_in, p_bot], 4, fill)

  def _format_distance(self, distance_m: float | None) -> str:
    if distance_m is None:
      return ""
    d = max(0.0, float(distance_m))
    if d >= 1000.0:
      return f"{d / 1000.0:.1f} km"
    return f"{int(round(d))} m"

  def _draw_text_banner(self, content_rect: rl.Rectangle, text: str) -> None:
    if not text:
      return
    self._ensure_fonts()
    size = measure_text_cached(self._font, text, HINT_FONT)
    pad_x, pad_y = 28, 18
    w = size.x + 2 * pad_x
    h = size.y + 2 * pad_y
    x = content_rect.x + (content_rect.width - w) * 0.5
    y = content_rect.y + content_rect.height * 0.18
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, w, h), 0.2, 8, TEXT_BG)
    rl.draw_text_ex(self._font, text, rl.Vector2(x + pad_x, y + pad_y), HINT_FONT, 0, TEXT_COLOR)

  def _draw_distance(self, cx: float, cy: float, size: float, distance_m: float | None) -> None:
    label = self._format_distance(distance_m)
    if not label:
      return
    self._ensure_fonts()
    sz = measure_text_cached(self._font_sm, label, DIST_FONT)
    x = cx - sz.x * 0.5
    y = cy - size * 0.5 - sz.y - 8
    rl.draw_text_ex(self._font_sm, label, rl.Vector2(x, y), DIST_FONT, 0, TEXT_COLOR)

  def _render(self, rect: rl.Rectangle):
    self._update_state()
    st = self._state

    large = st.stage == HintStage.large
    if large:
      if (st.maneuver_id, True) != self._blink_key:
        self._blink_t0 = time.monotonic()
        self._blink_key = (st.maneuver_id, True)
    else:
      self._blink_key = None

    # Text-only phase (stage none with guidance text).
    if st.text and st.stage == HintStage.none and st.direction != 0:
      self._alpha.update(0.0)
      self._draw_text_banner(rect, st.text)
      return

    if st.direction == 0 or st.stage == HintStage.none:
      self._alpha.update(0.0)
      return

    cluster_left, cy, _ = self._cluster_anchor(rect)
    size = LARGE_ARROW_SIZE if large else SMALL_ARROW_SIZE
    cx = cluster_left - ARROW_GAP - size * 0.5

    if large:
      target = float(OVERLAY_ALPHA_ON) if self._blink_on() else 8.0
      self._alpha.update(target)
      alpha = int(max(0.0, min(255.0, self._alpha.x)))
      self._draw_overlay(rect, alpha)
      arrow_alpha = 255 if self._blink_on() else max(40, alpha)
      self._draw_chevron(cx, cy, size, st.direction, min(255, arrow_alpha))
    else:
      # Small stage: steady arrow + remaining distance, no blink / no overlay.
      self._alpha.update(0.0)
      self._draw_chevron(cx, cy, size, st.direction, 255)
      self._draw_distance(cx, cy, size, st.distance_m)
