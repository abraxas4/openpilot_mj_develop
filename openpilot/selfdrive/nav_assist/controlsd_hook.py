"""controlsd hook. Never raises into the control loop."""
from __future__ import annotations

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.turn.assist import NavTurnAssist

NAV_TURN_SERVICES = ('navInstruction', 'navRoute', 'gpsLocation', 'gpsLocationExternal')


class NavTurnAssistHook:
  def __init__(self, params, CP):
    self._assist = NavTurnAssist(params, CP)
    self._latched = False
    self._failed_logged = False

  def apply(self, k_in, CS, sm, curvature, VM, lp, lat_delay, active):
    k_in = float(k_in)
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
