"""Onroad lane-change hint display (arrow + screen flash).

Reads only a LaneChangeHint — does not know about nav messages. Drawing is
information only and never commands car blinkers or steers.

While direction != none:
  - large flashing chevron immediately left of the NAV / GEN / USE controls
  - semi-transparent cyan overlay over the whole driving view (~1.5 Hz blink)
Touch is not blocked (widget disabled for hit testing).
"""
from __future__ import annotations

import math
import time

import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui import UI_BORDER_SIZE
from openpilot.selfdrive.ui.onroad.lane_change_hint import LaneChangeHint, NavLaneAdvisor
from openpilot.selfdrive.ui.onroad.nav_control_switches import SWITCHES_WIDTH
from openpilot.selfdrive.ui.onroad.nav_destination_button import BTN_SIZE, MARGIN
from openpilot.system.ui.widgets import Widget

# ~1.5 Hz blink — visible without matching openpilot alert cadence exactly.
BLINK_PERIOD_S = 0.67
# Distinct from alert colors (orange prompt / red critical / dark normal).
OVERLAY_RGB = (40, 190, 230)  # cyan
OVERLAY_ALPHA_ON = 76         # ~30% of 255
ARROW_COLOR = rl.Color(40, 200, 240, 255)
ARROW_OUTLINE = rl.Color(10, 30, 40, 230)
# Large glanceable icon beside the bottom-right nav control cluster.
ARROW_SIZE = 168.0
ARROW_GAP = 16.0


class NavLaneChangeArrow(Widget):
  def __init__(self, hint: LaneChangeHint | None = None):
    super().__init__()
    # Display-only: do not steal touches from nav controls under the overlay.
    self.set_enabled(False)
    self._hint = hint if hint is not None else NavLaneAdvisor()
    self._alpha = FirstOrderFilter(0.0, 0.12, 1 / 60.0)
    self._blink_t0 = time.monotonic()
    self._direction = 0  # -1 left, 0 none, +1 right

  @property
  def hint(self) -> LaneChangeHint:
    return self._hint

  def _update_state(self) -> None:
    direction = int(self._hint.direction())
    if direction not in (-1, 0, 1):
      direction = int(math.copysign(1, direction)) if direction else 0
    self._direction = direction

  def _blink_on(self) -> bool:
    phase = (time.monotonic() - self._blink_t0) % BLINK_PERIOD_S
    return phase < (BLINK_PERIOD_S * 0.55)

  def _arrow_anchor(self, content_rect: rl.Rectangle) -> tuple[float, float]:
    """Center of the large arrow, immediately left of GEN/USE + NAV cluster."""
    nav_x = content_rect.x + content_rect.width - BTN_SIZE - MARGIN
    nav_y = content_rect.y + content_rect.height - BTN_SIZE - MARGIN - UI_BORDER_SIZE
    # Match NavControlSwitches.layout_in: switches sit left of the NAV icon.
    cluster_left = nav_x - MARGIN - SWITCHES_WIDTH
    cx = cluster_left - ARROW_GAP - ARROW_SIZE * 0.5
    cy = nav_y + BTN_SIZE * 0.5
    return cx, cy

  def _draw_overlay(self, rect: rl.Rectangle, alpha: int) -> None:
    if alpha < 2:
      return
    r, g, b = OVERLAY_RGB
    # Full driving-view flash; alerts drawn after this remain readable on off-phase.
    rl.draw_rectangle(int(rect.x), int(rect.y), int(rect.width), int(rect.height),
                      rl.Color(r, g, b, alpha))

  def _draw_arrow(self, content_rect: rl.Rectangle, alpha: int) -> None:
    if alpha < 2 or self._direction == 0:
      return
    cx, cy = self._arrow_anchor(content_rect)
    arrow_h = ARROW_SIZE
    arrow_w = ARROW_SIZE * 0.72
    if self._direction < 0:
      tip_x = cx - arrow_w * 0.55
      base_x = cx + arrow_w * 0.35
    else:
      tip_x = cx + arrow_w * 0.55
      base_x = cx - arrow_w * 0.35

    p_tip = rl.Vector2(tip_x, cy)
    p_top = rl.Vector2(base_x, cy - arrow_h * 0.5)
    p_bot = rl.Vector2(base_x, cy + arrow_h * 0.5)
    notch = arrow_w * 0.28
    p_in = rl.Vector2(base_x - math.copysign(notch, self._direction), cy)

    fill = rl.Color(ARROW_COLOR.r, ARROW_COLOR.g, ARROW_COLOR.b, alpha)
    outline = rl.Color(ARROW_OUTLINE.r, ARROW_OUTLINE.g, ARROW_OUTLINE.b, min(220, alpha))
    outer = [
      rl.Vector2(tip_x + math.copysign(10.0, -self._direction), cy),
      rl.Vector2(base_x + math.copysign(8.0, self._direction), cy - arrow_h * 0.55),
      rl.Vector2(base_x + math.copysign(8.0, self._direction), cy + arrow_h * 0.55),
    ]
    rl.draw_triangle_fan(outer, len(outer), outline)
    inner = [p_tip, p_top, p_in, p_bot]
    rl.draw_triangle_fan(inner, len(inner), fill)

  def _render(self, rect: rl.Rectangle):
    self._update_state()
    if self._direction == 0:
      self._alpha.update(0.0)
    else:
      target = float(OVERLAY_ALPHA_ON) if self._blink_on() else 8.0
      self._alpha.update(target)

    alpha = int(max(0.0, min(255.0, self._alpha.x)))
    # Overlay first (full content rect), then the large cluster arrow.
    self._draw_overlay(rect, alpha)
    arrow_alpha = 255 if self._direction != 0 and self._blink_on() else (40 if self._direction != 0 else 0)
    if self._direction != 0:
      # Smooth arrow a bit with overlay filter so it does not hard-cut.
      arrow_alpha = max(arrow_alpha, alpha + 40) if self._blink_on() else max(30, alpha)
      arrow_alpha = min(255, arrow_alpha)
      self._draw_arrow(rect, arrow_alpha)
