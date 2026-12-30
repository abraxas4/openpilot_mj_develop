"""Lane-change hint strategy for onroad UI (information only; never steers).

LaneChangeHint is the display-facing interface. NavLaneAdvisor is the nav
strategy: it reads messages the UI already has (navInstruction, carState,
params) and returns left / none / right. Exceptional cases all collapse to
none inside the advisor so callers stay simple.

A future AutoLaneChangeEnabled mode would consume the same LaneChangeHint to
feed a virtual blinker into DesireHelper via a carState adapter plus a
side-lane check. Do not implement that here — hints never modify steering.
"""
from __future__ import annotations

import abc

import numpy as np

# Tunable from drive logs: how early to show the hint before the maneuver.
LANE_HINT_LOOKAHEAD_S = 15.0
LANE_HINT_MIN_START_M = 60.0
LANE_HINT_MAX_START_M = 400.0
# Keep the hint briefly past the maneuver point so it does not flicker off early.
LANE_HINT_END_M = -8.0

# Mapbox-style modifiers from navInstruction.maneuverModifier.
_LEFT = {'left', 'slight left', 'sharp left', 'uturn'}
_RIGHT = {'right', 'slight right', 'sharp right'}

# Types that imply leaving the current lane / choosing an adjacent path.
_LANE_CHANGE_TYPES = {
  'merge', 'fork', 'off ramp', 'on ramp', 'ramp',
}


def hint_window_start_m(v_ego: float) -> float:
  return float(np.clip(float(v_ego) * LANE_HINT_LOOKAHEAD_S, LANE_HINT_MIN_START_M, LANE_HINT_MAX_START_M))


def in_hint_window(maneuver_distance: float, v_ego: float) -> bool:
  start = hint_window_start_m(v_ego)
  return LANE_HINT_END_M <= float(maneuver_distance) <= start


def is_lane_change_maneuver(maneuver_type: str) -> bool:
  return (maneuver_type or '').strip().lower() in _LANE_CHANGE_TYPES


def maneuver_direction(maneuver_type: str, maneuver_modifier: str) -> int:
  """+1 right, -1 left, 0 none. Same sign as desiredCurvature / model path y."""
  mtype = (maneuver_type or '').strip().lower()
  mod = (maneuver_modifier or '').strip().lower()
  if mtype in ('arrive', 'depart'):
    return 0
  if not is_lane_change_maneuver(mtype):
    return 0
  if mod in _RIGHT:
    return 1
  if mod in _LEFT:
    return -1
  return 0


class LaneChangeHint(abc.ABC):
  """Abstract lane-change notice for the onroad UI."""

  @abc.abstractmethod
  def direction(self) -> int:
    """Return -1 (left), 0 (none), or +1 (right)."""


class NavLaneAdvisor(LaneChangeHint):
  """Nav strategy: fork/merge/ramp hints from navInstruction.

  All exceptional cases return none here so NavLaneChangeArrow stays dumb.
  """

  def __init__(self, params=None, sm=None):
    """params/sm may be injected for tests; otherwise use live ui_state."""
    self._params = params
    self._sm = sm

  def _get_params(self):
    if self._params is not None:
      return self._params
    from openpilot.selfdrive.ui.ui_state import ui_state
    return ui_state.params

  def _get_sm(self):
    if self._sm is not None:
      return self._sm
    from openpilot.selfdrive.ui.ui_state import ui_state
    return ui_state.sm

  def direction(self) -> int:
    params = self._get_params()
    # USE switch: arrow guidance on/off (does not steer).
    if not params.get_bool("NavLateralAssistEnabled"):
      return 0
    if params.get("NavDestination") is None:
      return 0

    sm = self._get_sm()
    try:
      if not (sm.valid['navInstruction'] and sm.alive['navInstruction']):
        return 0
      instruction = sm['navInstruction']
    except (KeyError, TypeError):
      return 0
    if instruction is None:
      return 0

    # Arrow turns off once the driver signals with the real blinker stalk.
    try:
      cs = sm['carState']
    except (KeyError, TypeError):
      cs = None
    if cs is not None and (bool(getattr(cs, 'leftBlinker', False)) or bool(getattr(cs, 'rightBlinker', False))):
      return 0

    direction = maneuver_direction(instruction.maneuverType, instruction.maneuverModifier)
    if direction == 0:
      return 0

    if cs is None or not hasattr(cs, 'vEgo'):
      return 0
    v_ego = float(cs.vEgo)

    if not in_hint_window(float(instruction.maneuverDistance), v_ego):
      return 0

    return int(direction)
