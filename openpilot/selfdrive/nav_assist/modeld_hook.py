"""modeld hook. The nav advisor loads only after ALC is first turned on."""
from __future__ import annotations

import importlib

from openpilot.selfdrive.nav_assist.alc.blinker import BlinkerLaneChangeController
from openpilot.selfdrive.nav_assist.alc.controller import AutoLaneChangeController

ALC_NAV_SERVICES = (
  'navInstruction', 'navLaneHintContext', 'navRoute',
  'gpsLocation', 'gpsLocationExternal', 'radarState',
)
BLINKER_NAV_SERVICES = ('navInstruction',)


class CombinedLaneChangeController:
  """Real blinker wins. Nav ALC runs only when both real blinkers are off."""

  def __init__(self, alc, blinker):
    self._alc = alc
    self._blinker = blinker

  def update(self, sm, model_v2, dh_state):
    alc_req = self._alc.update(sm, model_v2, dh_state)
    blink_req = self._blinker.update(sm, model_v2, dh_state)
    # Opposite-blinker cancellation from nav ALC must survive every new switch.
    if getattr(alc_req, 'abort', False):
      return alc_req
    try:
      cs = sm['carState']
      real = bool(cs.leftBlinker) or bool(cs.rightBlinker)
    except (KeyError, TypeError, AttributeError):
      real = False
    if real:
      return blink_req
    return alc_req


def make_lane_change_controller(CP, params):
  def loader():
    import openpilot.cereal.messaging as messaging
    module = importlib.import_module('openpilot.selfdrive.nav_assist.alc.nav_advisor')
    return module.create_advisor(
      CP, params, nav_sm_factory=lambda: messaging.SubMaster(list(ALC_NAV_SERVICES)),
    )

  def blinker_nav():
    import openpilot.cereal.messaging as messaging
    return messaging.SubMaster(list(BLINKER_NAV_SERVICES))

  alc = AutoLaneChangeController(CP, params, loader=loader)
  blinker = BlinkerLaneChangeController(CP, params, nav_sm_factory=blinker_nav)
  return CombinedLaneChangeController(alc, blinker)
