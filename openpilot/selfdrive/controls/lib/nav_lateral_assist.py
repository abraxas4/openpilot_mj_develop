"""Comma-nav on-screen lane-change guidance (no lateral steering).

Navigation never modifies desired curvature. Intersection / same-lane turns
behave exactly as without nav. PathSteerHelper (low-speed path-follow) is
unchanged and is applied separately in controlsd.

What this module does:
  When NavLateralAssistEnabled is on, a destination is set, and navInstruction
  reports a lane-intent maneuver (fork / merge / ramp / …) inside the assist
  distance window, publish laneChangeUiArrow for the large flashing on-screen
  arrow (nav_lane_change_arrow.py). The arrow is information only.

What this module does NOT do:
  - Add route or maneuver curvature bias
  - Set Desire.turnLeft / turnRight / keepLeft / keepRight
  - Command CarControl leftBlinker / rightBlinker
  - Perform or request a lane change

Actual lane changes use the official DesireHelper flow only: the driver turns
on the real blinker stalk and applies steering torque (blindspot block, min
speed, and model lane judgement are all unchanged upstream).

AutoLaneChangeEnabled may remain defined as a param. A future auto mode would
feed a virtual blinker into DesireHelper via a carState adapter plus a
side-lane check; do not implement that here — this module must never steer.
"""
from __future__ import annotations

import numpy as np

# Distance / timing window for the UI arrow (seconds of travel, meters).
NAV_ASSIST_LOOKAHEAD_S = 5.0
NAV_ASSIST_MIN_START_M = 25.0
NAV_ASSIST_MAX_START_M = 120.0
NAV_ASSIST_FULL_M = 20.0
NAV_ASSIST_END_M = -8.0  # keep the notice briefly past the maneuver point

# Mapbox-style modifiers from navInstruction.maneuverModifier.
_LEFT = {
  'left', 'slight left', 'sharp left', 'uturn',
}
_RIGHT = {
  'right', 'slight right', 'sharp right',
}

# Types that imply leaving the current lane / choosing an adjacent path.
# These show a UI arrow; same-lane turns (turn / roundabout / …) do not.
_LANE_CHANGE_TYPES = {
  'merge', 'fork', 'off ramp', 'on ramp', 'ramp',
}


def maneuver_direction(maneuver_type: str, maneuver_modifier: str) -> float:
  """Signed lane-intent direction for the UI arrow: +1 right, -1 left, 0 none.

  Sign matches desiredCurvature / model path y (positive = right) so the arrow
  agrees with the rest of the lateral stack, even though nav never steers.
  """
  mtype = (maneuver_type or '').strip().lower()
  mod = (maneuver_modifier or '').strip().lower()
  if mtype in ('arrive', 'depart'):
    return 0.0
  if not is_lane_change_maneuver(mtype):
    return 0.0
  if mod in _RIGHT:
    return 1.0
  if mod in _LEFT:
    return -1.0
  return 0.0


def is_lane_change_maneuver(maneuver_type: str) -> bool:
  return (maneuver_type or '').strip().lower() in _LANE_CHANGE_TYPES


def assist_window_start_m(v_ego: float) -> float:
  return float(np.clip(v_ego * NAV_ASSIST_LOOKAHEAD_S, NAV_ASSIST_MIN_START_M, NAV_ASSIST_MAX_START_M))


def in_assist_window(maneuver_distance: float, v_ego: float) -> bool:
  """True when the maneuver is close enough to show the UI arrow."""
  start = assist_window_start_m(v_ego)
  return NAV_ASSIST_END_M <= float(maneuver_distance) <= start


class NavLateralAssist:
  """UI-only nav lane-intent notice. Never returns or applies curvature bias."""

  def __init__(self, params=None):
    if params is None:
      from openpilot.common.params import Params
      params = Params()
    self.params = params
    # Always false for steering: nav does not modify lateral control.
    # Kept so navLateralAssistState.active stays schema-compatible (UI may ignore it).
    self.active = False
    # UI-only lane-change notice: -1 left, 0 none, +1 right (curvature sign).
    # Never used to command CarControl blinkers or DesireHelper.
    self.lane_change_ui_arrow = 0

  def destination_set(self) -> bool:
    return self.params.get("NavDestination") is not None

  def assist_enabled(self) -> bool:
    """Persistent Use switch; default on when the param is unset."""
    return bool(self.params.get_bool("NavLateralAssistEnabled"))

  def reset(self):
    self.active = False
    self.lane_change_ui_arrow = 0

  def update(self, v_ego: float, sm) -> None:
    """Refresh laneChangeUiArrow from navInstruction. Does not touch curvature.

    Call from controlsd outside the lateral curvature path so official steering
    (model action -> PathSteerHelper -> clip_curvature -> LatControl) stays
    independent of navigation.
    """
    self.active = False
    if not self.assist_enabled() or not self.destination_set():
      self.lane_change_ui_arrow = 0
      return

    if not (sm.valid['navInstruction'] and sm.alive['navInstruction']):
      self.lane_change_ui_arrow = 0
      return

    instruction = sm['navInstruction']

    direction = maneuver_direction(instruction.maneuverType, instruction.maneuverModifier)
    if direction == 0.0 or not in_assist_window(float(instruction.maneuverDistance), v_ego):
      self.lane_change_ui_arrow = 0
      return

    self.lane_change_ui_arrow = int(np.sign(direction))
