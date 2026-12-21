"""Large flashing left/right arrow for nav lane-change intent.

Shown when controlsd publishes navLateralAssistState.laneChangeUiArrow.
This is a driver notice only — it does not turn on the car's turn lights.
"""
from __future__ import annotations

import math
import time

import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.widgets import Widget

# ~75 blinks/min — similar cadence to turn signals, but on-screen only.
BLINK_PERIOD_S = 0.55
ARROW_COLOR = rl.Color(255, 210, 40, 255)
ARROW_OUTLINE = rl.Color(20, 20, 20, 220)


class NavLaneChangeArrow(Widget):
  def __init__(self):
    super().__init__()
    self._alpha = FirstOrderFilter(0.0, 0.15, 1 / 60.0)
    self._blink_t0 = time.monotonic()
    self._direction = 0  # -1 left, 0 none, +1 right

  def _update_state(self) -> None:
    sm = ui_state.sm
    direction = 0
    if ui_state.received_since_started('navLateralAssistState'):
      try:
        direction = int(sm['navLateralAssistState'].laneChangeUiArrow)
      except Exception:
        direction = 0
    if direction not in (-1, 0, 1):
      direction = int(math.copysign(1, direction)) if direction else 0
    self._direction = direction

  def _render(self, rect: rl.Rectangle):
    self._update_state()
    if self._direction == 0:
      self._alpha.update(0.0)
    else:
      phase = (time.monotonic() - self._blink_t0) % BLINK_PERIOD_S
      target = 255.0 if phase < (BLINK_PERIOD_S * 0.55) else 40.0
      self._alpha.update(target)

    alpha = int(max(0.0, min(255.0, self._alpha.x)))
    if alpha < 2 or self._direction == 0:
      return

    # Large chevron on the intent side of the driving view.
    h = rect.height
    w = rect.width
    arrow_h = min(h * 0.42, 280.0)
    arrow_w = arrow_h * 0.72
    cy = rect.y + h * 0.48
    if self._direction < 0:
      cx = rect.x + w * 0.18
      tip_x = cx - arrow_w * 0.55
      base_x = cx + arrow_w * 0.35
    else:
      cx = rect.x + w * 0.82
      tip_x = cx + arrow_w * 0.55
      base_x = cx - arrow_w * 0.35

    p_tip = rl.Vector2(tip_x, cy)
    p_top = rl.Vector2(base_x, cy - arrow_h * 0.5)
    p_bot = rl.Vector2(base_x, cy + arrow_h * 0.5)
    # Notch so it reads as a chevron / turn arrow, not a solid triangle.
    notch = arrow_w * 0.28
    p_in = rl.Vector2(base_x - math.copysign(notch, self._direction), cy)

    fill = rl.Color(ARROW_COLOR.r, ARROW_COLOR.g, ARROW_COLOR.b, alpha)
    # Outer chevron outline slightly darker for contrast on bright road video.
    outline = rl.Color(ARROW_OUTLINE.r, ARROW_OUTLINE.g, ARROW_OUTLINE.b, min(220, alpha))
    outer = [
      rl.Vector2(tip_x + math.copysign(10.0, -self._direction), cy),
      rl.Vector2(base_x + math.copysign(8.0, self._direction), cy - arrow_h * 0.55),
      rl.Vector2(base_x + math.copysign(8.0, self._direction), cy + arrow_h * 0.55),
    ]
    rl.draw_triangle_fan(outer, len(outer), outline)
    inner = [p_tip, p_top, p_in, p_bot]
    rl.draw_triangle_fan(inner, len(inner), fill)
