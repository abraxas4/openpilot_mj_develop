"""modeld hook. The nav advisor loads only after ALC is first turned on."""
from __future__ import annotations

import importlib

from openpilot.selfdrive.nav_assist.alc.controller import AutoLaneChangeController

ALC_NAV_SERVICES = (
  'navInstruction', 'navLaneHintContext', 'navRoute',
  'gpsLocation', 'gpsLocationExternal', 'radarState',
)


def make_lane_change_controller(CP, params):
  def loader():
    import openpilot.cereal.messaging as messaging
    module = importlib.import_module('openpilot.selfdrive.nav_assist.alc.nav_advisor')
    return module.create_advisor(
      CP, params, nav_sm_factory=lambda: messaging.SubMaster(list(ALC_NAV_SERVICES)),
    )

  return AutoLaneChangeController(CP, params, loader=loader)
