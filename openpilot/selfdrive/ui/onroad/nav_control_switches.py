"""Onroad Generation / Use switches for navigation on the comma 3X driving screen.

GEN  -> NavigationEnabled (starts/stops navd+mapsd; route, guidance, map)
USE  -> NavLateralAssistEnabled (gates on-screen lane-change hint; never steers)
ALC  -> AutoLaneChangeEnabled (virtual blinker; car starts the change itself when gated; default/boot OFF)
TRN  -> NavTurnAssistEnabled (low-speed turn and ramp curvature assist; default ON)
"""
from __future__ import annotations

import raylib_nb as rl

from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.auto_lane_change_controller import alc_indicator, bsm_available
from openpilot.selfdrive.ui import UI_BORDER_SIZE
from openpilot.selfdrive.ui.onroad.nav_destination_button import BTN_SIZE, MARGIN
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, MousePos, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.toggle import Toggle, WIDTH as TOGGLE_W, HEIGHT as TOGGLE_H


def _param_bool(params, key, default=False):
  try:
    return bool(params.get_bool(key))
  except Exception:
    return default

LABEL_GAP = 8
ROW_GAP = 10
LABEL_FONT = 28
LABEL_W = 70
# Width of the GEN/USE control panel (used to place the lane-hint arrow to its left).
SWITCHES_WIDTH = LABEL_W + LABEL_GAP + TOGGLE_W
ACTIVE_COLOR = rl.Color(128, 216, 166, 255)
INACTIVE_COLOR = rl.Color(180, 180, 180, 255)
AMBER_COLOR = rl.Color(230, 180, 60, 255)
CYAN_COLOR = rl.Color(40, 200, 240, 255)
BG_COLOR = rl.Color(0, 0, 0, 160)
_ALC_COLORS = {
  'off': INACTIVE_COLOR,
  'unavailable': AMBER_COLOR,
  'armed': ACTIVE_COLOR,
  'active': CYAN_COLOR,
}


class NavControlSwitches(Widget):
  """Finger-friendly GEN/USE/ALC toggles placed left of the bottom-right NAV destination icon."""

  def __init__(self, params: Params | None = None):
    super().__init__()
    self._params = params if params is not None else Params()
    self._font = gui_app.font(FontWeight.BOLD)
    self._gen = Toggle(initial_state=self._params.get_bool("NavigationEnabled"), callback=self._on_gen)
    self._use = Toggle(initial_state=self._params.get_bool("NavLateralAssistEnabled"), callback=self._on_use)
    self._alc = Toggle(initial_state=self._params.get_bool("AutoLaneChangeEnabled"), callback=self._on_alc)
    self._trn = Toggle(initial_state=_param_bool(self._params, "NavTurnAssistEnabled", True), callback=self._on_trn)
    # Label column + toggle; height covers four rows, growing upward from the NAV icon.
    height = 4 * TOGGLE_H + 3 * ROW_GAP
    self._label_w = LABEL_W
    self.set_rect(rl.Rectangle(0, 0, SWITCHES_WIDTH, height))

  def contains_point(self, mouse_pos: MousePos) -> bool:
    return bool(rl.check_collision_point_rec(rl.Vector2(mouse_pos.x, mouse_pos.y), self._rect))

  def layout_in(self, content_rect: rl.Rectangle) -> None:
    # Sit immediately left of the NAV destination icon (same bottom margin).
    nav_x = content_rect.x + content_rect.width - BTN_SIZE - MARGIN
    nav_y = content_rect.y + content_rect.height - BTN_SIZE - MARGIN - UI_BORDER_SIZE
    x = nav_x - MARGIN - self._rect.width
    y = nav_y + BTN_SIZE - self._rect.height
    self.set_rect(rl.Rectangle(x, y, self._rect.width, self._rect.height))

  def _sync_from_params(self):
    # Mirror Settings / other writers so the onroad controls stay consistent.
    gen = self._params.get_bool("NavigationEnabled")
    use = self._params.get_bool("NavLateralAssistEnabled")
    alc = self._params.get_bool("AutoLaneChangeEnabled")
    trn = _param_bool(self._params, "NavTurnAssistEnabled", True)
    if self._gen.get_state() != gen:
      self._gen.set_state(gen)
    if self._use.get_state() != use:
      self._use.set_state(use)
    if self._alc.get_state() != alc:
      self._alc.set_state(alc)
    if self._trn.get_state() != trn:
      self._trn.set_state(trn)
    ui_state.navigation_enabled = gen
    ui_state.nav_lateral_assist_enabled = use

  def _on_gen(self, state: bool):
    self._params.put_bool("NavigationEnabled", state, block=True)
    ui_state.navigation_enabled = state

  def _on_use(self, state: bool):
    self._params.put_bool("NavLateralAssistEnabled", state, block=True)
    ui_state.nav_lateral_assist_enabled = state

  def _on_alc(self, state: bool):
    self._params.put_bool("AutoLaneChangeEnabled", state, block=True)

  def _on_trn(self, state: bool):
    try:
      self._params.put_bool("NavTurnAssistEnabled", state, block=True)
    except Exception:
      return

  def _alc_label_state(self) -> str:
    gen = self._gen.get_state()
    use = self._use.get_state()
    alc = self._alc.get_state()
    bsm = bsm_available(ui_state.CP)
    lc_active = False
    try:
      meta = ui_state.sm['modelV2'].meta
      cs = ui_state.sm['carState']
      lc_active = (
        meta.laneChangeState != log.LaneChangeState.off
        and not cs.leftBlinker and not cs.rightBlinker
      )
    except Exception:
      lc_active = False
    return alc_indicator(gen, use, alc, bsm, lc_active)

  def _draw_label(self, text: str, rect: rl.Rectangle, on: bool, color=None):
    if color is None:
      color = ACTIVE_COLOR if on else INACTIVE_COLOR
    size = measure_text_cached(self._font, text, LABEL_FONT)
    rl.draw_text_ex(
      self._font,
      text,
      rl.Vector2(rect.x + (rect.width - size.x) / 2, rect.y + (rect.height - size.y) / 2),
      LABEL_FONT,
      0,
      color,
    )

  def _render(self, rect: rl.Rectangle):
    self._sync_from_params()
    rl.draw_rectangle_rounded(rect, 0.12, 8, BG_COLOR)

    gen_y = rect.y
    use_y = rect.y + TOGGLE_H + ROW_GAP
    alc_y = rect.y + 2 * (TOGGLE_H + ROW_GAP)
    trn_y = rect.y + 3 * (TOGGLE_H + ROW_GAP)
    label_rect_gen = rl.Rectangle(rect.x, gen_y, self._label_w, TOGGLE_H)
    label_rect_use = rl.Rectangle(rect.x, use_y, self._label_w, TOGGLE_H)
    label_rect_alc = rl.Rectangle(rect.x, alc_y, self._label_w, TOGGLE_H)
    label_rect_trn = rl.Rectangle(rect.x, trn_y, self._label_w, TOGGLE_H)
    self._draw_label("GEN", label_rect_gen, self._gen.get_state())
    self._draw_label("USE", label_rect_use, self._use.get_state())
    self._draw_label("ALC", label_rect_alc, self._alc.get_state(), _ALC_COLORS[self._alc_label_state()])
    self._draw_label("TRN", label_rect_trn, self._trn.get_state())

    toggle_x = rect.x + self._label_w + LABEL_GAP
    self._gen.render(rl.Rectangle(toggle_x, gen_y, TOGGLE_W, TOGGLE_H))
    self._use.render(rl.Rectangle(toggle_x, use_y, TOGGLE_W, TOGGLE_H))
    self._alc.render(rl.Rectangle(toggle_x, alc_y, TOGGLE_W, TOGGLE_H))
    self._trn.render(rl.Rectangle(toggle_x, trn_y, TOGGLE_W, TOGGLE_H))
