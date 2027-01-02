"""Shared longitudinal hook. Only lowers acceleration. Never raises into the planner."""
from __future__ import annotations

from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.speed.coast import CoastCap
from openpilot.selfdrive.nav_assist.speed.decel import TurnSpeedCap

NAV_LONG_SERVICES = ('navInstruction', 'navRoute', 'gpsLocation', 'gpsLocationExternal')


class NavLongitudinalHook:
  def __init__(self, params=None):
    self._params = params if params is not None else Params()
    self._speed = TurnSpeedCap(self._params, nav_sm_factory=self._nav_factory)
    self._coast = CoastCap(self._params)
    self._latched = False
    self._failed_logged = False

  def apply(self, a_target, sm, CP) -> float:
    a_target = float(a_target)
    if self._latched:
      return a_target
    try:
      caps = [cap for cap in (self._speed.cap(sm), self._coast.cap(sm)) if cap is not None]
      if not caps:
        return a_target
      return min(a_target, min(caps))
    except Exception:
      if not self._failed_logged:
        cloudlog.exception('nav_longitudinal.failed')
        self._failed_logged = True
      self._latched = True
      return a_target

  @staticmethod
  def _nav_factory():
    import openpilot.cereal.messaging as messaging
    return messaging.SubMaster(list(NAV_LONG_SERVICES))
