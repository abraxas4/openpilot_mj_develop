"""Developer-settings section for navigation toggles."""
from __future__ import annotations

from openpilot.selfdrive.nav_assist.ui.nav_destination import nav_destination_item
from openpilot.selfdrive.nav_assist.ui.road_stream import always_wide_road_cam_enabled
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.widgets.list_view import toggle_item

DESCRIPTIONS = {
  'navigation': tr_noop(
    "Generation switch: starts turn-by-turn navigation (navd/mapsd) with a route map. " +
    "Also available as GEN on the driving screen. Set a destination below or from comma connect."
  ),
  'nav_lateral_assist': tr_noop(
    "Use switch: show lane-change guidance (arrow / text / screen flash) while a destination is set. " +
    "Also available as USE on the driving screen. Default on. " +
    "ALC can start a gated lane change, and TRN can follow the route's turns."
  ),
  'nav_turn_assist': tr_noop(
    "Follow the route's own turns, complex curves, and exit loops. Stronger at low speed. " +
    "The driver keeps the wheel. Default on."
  ),
  'nav_blinker_yield': tr_noop(
    "Below 25 km/h, if you signal and steer that way, do not fight you with opposite curvature. " +
    "Lateral stays on. Default on."
  ),
  'nav_blinker_lane_change': tr_noop(
    "After your blinker, change lane without a wheel nudge when the blind spot is clear. " +
    "Separate from nav auto lane change. Default on."
  ),
  'nav_turn_speed': tr_noop(
    "Slow before a signalled nav turn and before a sharp curve. " +
    "Gas cancels the turn slowdown. Default on."
  ),
  'nav_coast': tr_noop(
    "Limit acceleration when a lead is closing, the model expects a slowdown, or the road is downhill. " +
    "Default on. Map-signal coasting is not active."
  ),
  'nav_lane_center': tr_noop(
    "Nudge back toward the lane center above 40 km/h when both lane lines are clear. " +
    "Default off: the guard only logs."
  ),
  'nav_destination': tr_noop(
    "Open the destination menu: Korean address search, latitude/longitude, favorites, and save/clear. " +
    "Same menu as the onroad NAV icon. Needs KakaoRestApiKey (preferred) or MapboxToken for address search."
  ),
  'always_wide_road_cam': tr_noop(
    "Display only. The onroad screen stays on the wide road camera. Far cars look smaller. Default on."
  ),
}


def _nav_turn_assist_enabled(params) -> bool:
  try:
    return bool(params.get_bool("NavTurnAssistEnabled"))
  except Exception:
    return True


def _param_bool(params, key: str, default: bool) -> bool:
  try:
    return bool(params.get_bool(key))
  except Exception:
    return default


class NavSettingsSection:
  def __init__(self, params):
    self._params = params
    self._navigation_toggle = toggle_item(
      lambda: tr("Navigation (Alpha)"),
      description=lambda: tr(DESCRIPTIONS["navigation"]),
      initial_state=self._params.get_bool("NavigationEnabled"),
      callback=self._on_navigation_enabled,
    )
    self._nav_lateral_assist_toggle = toggle_item(
      lambda: tr("Nav Lateral Assist"),
      description=lambda: tr(DESCRIPTIONS["nav_lateral_assist"]),
      initial_state=self._params.get_bool("NavLateralAssistEnabled"),
      callback=self._on_nav_lateral_assist_enabled,
    )
    self._nav_turn_assist_toggle = toggle_item(
      lambda: tr("Nav Turn Assist"),
      description=lambda: tr(DESCRIPTIONS["nav_turn_assist"]),
      initial_state=_nav_turn_assist_enabled(self._params),
      callback=self._on_nav_turn_assist_enabled,
    )
    self._nav_blinker_yield_toggle = toggle_item(
      lambda: tr("Blinker Yield"),
      description=lambda: tr(DESCRIPTIONS["nav_blinker_yield"]),
      initial_state=_param_bool(self._params, "NavBlinkerYieldEnabled", True),
      callback=self._on_nav_blinker_yield_enabled,
    )
    self._nav_lane_center_toggle = toggle_item(
      lambda: tr("Lane Center Guard"),
      description=lambda: tr(DESCRIPTIONS["nav_lane_center"]),
      initial_state=_param_bool(self._params, "NavLaneCenterEnabled", False),
      callback=self._on_nav_lane_center_enabled,
    )
    self._nav_coast_toggle = toggle_item(
      lambda: tr("Coast Cap"),
      description=lambda: tr(DESCRIPTIONS["nav_coast"]),
      initial_state=_param_bool(self._params, "NavCoastEnabled", True),
      callback=self._on_nav_coast_enabled,
    )
    self._nav_turn_speed_toggle = toggle_item(
      lambda: tr("Turn Speed Cap"),
      description=lambda: tr(DESCRIPTIONS["nav_turn_speed"]),
      initial_state=_param_bool(self._params, "NavTurnSpeedEnabled", True),
      callback=self._on_nav_turn_speed_enabled,
    )
    self._nav_blinker_lane_change_toggle = toggle_item(
      lambda: tr("Blinker Lane Change"),
      description=lambda: tr(DESCRIPTIONS["nav_blinker_lane_change"]),
      initial_state=_param_bool(self._params, "NavBlinkerLaneChangeEnabled", True),
      callback=self._on_nav_blinker_lane_change_enabled,
    )
    self._nav_destination = nav_destination_item(
      lambda: tr("Destination"),
      description=lambda: tr(DESCRIPTIONS["nav_destination"]),
    )
    self._always_wide_road_cam_toggle = toggle_item(
      lambda: tr("항상 광각 카메라"),
      description=lambda: tr(DESCRIPTIONS["always_wide_road_cam"]),
      initial_state=always_wide_road_cam_enabled(self._params),
      callback=self._on_always_wide_road_cam,
    )
    self.items = (
      self._navigation_toggle,
      self._nav_lateral_assist_toggle,
      self._nav_turn_assist_toggle,
      self._nav_blinker_yield_toggle,
      self._nav_blinker_lane_change_toggle,
      self._nav_turn_speed_toggle,
      self._nav_coast_toggle,
      self._nav_lane_center_toggle,
      self._nav_destination,
      self._always_wide_road_cam_toggle,
    )

  def update(self, is_release: bool) -> None:
    for item in (self._navigation_toggle, self._nav_lateral_assist_toggle, self._nav_destination):
      item.set_visible(not is_release)
    self._nav_turn_assist_toggle.set_visible(True)
    self._nav_blinker_yield_toggle.set_visible(True)
    self._nav_destination.action_item.refresh()
    self._navigation_toggle.action_item.set_state(self._params.get_bool("NavigationEnabled"))
    self._nav_lateral_assist_toggle.action_item.set_state(self._params.get_bool("NavLateralAssistEnabled"))
    self._nav_turn_assist_toggle.action_item.set_state(_nav_turn_assist_enabled(self._params))
    self._nav_blinker_yield_toggle.action_item.set_state(_param_bool(self._params, "NavBlinkerYieldEnabled", True))
    self._nav_blinker_lane_change_toggle.set_visible(True)
    self._nav_blinker_lane_change_toggle.action_item.set_state(
      _param_bool(self._params, "NavBlinkerLaneChangeEnabled", True))
    self._nav_turn_speed_toggle.set_visible(True)
    self._nav_turn_speed_toggle.action_item.set_state(_param_bool(self._params, "NavTurnSpeedEnabled", True))
    self._nav_coast_toggle.set_visible(True)
    self._nav_coast_toggle.action_item.set_state(_param_bool(self._params, "NavCoastEnabled", True))
    self._nav_lane_center_toggle.set_visible(True)
    self._nav_lane_center_toggle.action_item.set_state(_param_bool(self._params, "NavLaneCenterEnabled", False))
    self._always_wide_road_cam_toggle.set_visible(True)
    self._always_wide_road_cam_toggle.action_item.set_state(always_wide_road_cam_enabled(self._params))

  def _on_navigation_enabled(self, state: bool):
    self._params.put_bool("NavigationEnabled", state, block=True)

  def _on_nav_lateral_assist_enabled(self, state: bool):
    self._params.put_bool("NavLateralAssistEnabled", state, block=True)

  def _on_nav_turn_assist_enabled(self, state: bool):
    self._params.put_bool("NavTurnAssistEnabled", state, block=True)

  def _on_nav_blinker_yield_enabled(self, state: bool):
    self._params.put_bool("NavBlinkerYieldEnabled", state, block=True)

  def _on_nav_blinker_lane_change_enabled(self, state: bool):
    self._params.put_bool("NavBlinkerLaneChangeEnabled", state, block=True)

  def _on_nav_turn_speed_enabled(self, state: bool):
    self._params.put_bool("NavTurnSpeedEnabled", state, block=True)

  def _on_nav_coast_enabled(self, state: bool):
    self._params.put_bool("NavCoastEnabled", state, block=True)

  def _on_nav_lane_center_enabled(self, state: bool):
    self._params.put_bool("NavLaneCenterEnabled", state, block=True)

  def _on_always_wide_road_cam(self, state: bool):
    self._params.put_bool("AlwaysWideRoadCam", state, block=True)
