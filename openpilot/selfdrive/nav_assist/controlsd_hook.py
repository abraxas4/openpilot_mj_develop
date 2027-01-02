"""controlsd hook. Never raises into the control loop."""
from __future__ import annotations

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.lane_center_guard import LaneCenterGuard
from openpilot.selfdrive.nav_assist.turn.assist import NavTurnAssist
from openpilot.selfdrive.nav_assist.turn.blinker_yield import BlinkerYield

NAV_TURN_SERVICES = ('navInstruction', 'navRoute', 'gpsLocation', 'gpsLocationExternal')


class NavTurnAssistHook:
  def __init__(self, params, CP):
    self._assist = NavTurnAssist(params, CP)
    self._center = LaneCenterGuard(params)
    self._yield = BlinkerYield(params)
    self._latched = False
    self._failed_logged = False

  def apply(self, k_in, CS, sm, curvature, VM, lp, lat_delay, active):
    k_in = float(k_in)
    k_trn = self._apply_trn(k_in, CS, sm, curvature, VM, lp, lat_delay, active)
    # Chain: TRN, then lane-center guard, then blinker yield.
    trn_active = bool(getattr(self._assist, '_assisting', False))
    k_center = self._center.apply(k_trn, CS, sm, curvature, active, trn_active=trn_active)
    return self._yield.apply(k_center, CS, sm, curvature, active)

  def _apply_trn(self, k_in, CS, sm, curvature, VM, lp, lat_delay, active):
    if self._latched:
      try:
        return self._assist.fail_fade(k_in)
      except Exception:
        return k_in
    try:
      return self._assist.update(k_in, CS, sm, curvature, VM, lp, lat_delay, active)
    except Exception:
      if not self._failed_logged:
        cloudlog.exception("nav_turn_assist.failed")
        self._failed_logged = True
      self._latched = True
      try:
        return self._assist.fail_fade(k_in)
      except Exception:
        return k_in
