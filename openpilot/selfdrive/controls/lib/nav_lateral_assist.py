"""Comma-nav assisted lateral bias for supervised following.

Curvature sign convention (DO NOT "fix" without new log evidence):
  The bias from this module is ADDED to model/action desiredCurvature in
  controlsd. On this branch that curvature is POSITIVE TO THE RIGHT
  (negative = left), matching modelV2.position.y and measured steering.

  Drive evidence (route 00000400--1bbbaf6b28, device on 8c022d612):
  - Right turn 20:08:51-55 KST: controls curvature +0.096, model
    desiredCurvature +0.070, model path y +7.2, steering angle ~-166 deg.
  - Left turn 20:06:05-09 KST: controls curvature -0.038, model path y -2.1.
  - Left turn 20:09:49-54 KST: controls curvature -0.096, model path y -4.8.
  An earlier y-left assumption here made right-turn bias NEGATIVE and pushed
  steering the wrong way. Tests encode positive=right; flipping signs again
  must fail those tests.

Uses navd outputs (NavDestination, navInstruction, navRoute) — not stock
turn-by-turn CAN. Activation requires NavLateralAssistEnabled (default on), a
set destination, and valid navInstruction. Bias is applied to desired curvature
and is still limited by clip_curvature (jerk / accel / max curvature).

Lane-centering priority:
  Same-lane turn assist (turn / roundabout / …) may add curvature bias without
  extra permission. Maneuvers that imply leaving the current lane (fork / merge /
  ramp / …) only add bias after the driver confirms with steering torque in that
  direction (same torque sign DesireHelper uses for blinker lane changes), or
  when AutoLaneChangeEnabled is on. A large flashing on-screen arrow notifies
  the driver; this module never requests the car's physical turn-signal lights.

  Soft route-geometry cues use the path's own bend only when cross-track is
  small, so a mapped line in another lane does not pull the car off center.

  On HYUNDAI_AZERA_HEV_6TH_GEN, opendbc does not set CANFD_ENABLE_BLINKERS /
  ENABLE_BLINKERS, so the software path cannot command real blinkers anyway.
  Keep it that way: do not set CarControl leftBlinker/rightBlinker for nav.

This does not set Desire.turnLeft / turnRight / keepLeft / keepRight. Those
enum values exist and the model accepts an 8-wide desire pulse, but DesireHelper
only ever pulses laneChangeLeft / laneChangeRight, and keep pulsing was removed
upstream as dead. Relying on turn/keep desires for intersection following is
unverified on the current driving model, so this assist uses the existing
curvature control path instead.

Limitation: this biases steering toward the upcoming nav maneuver (and, when
GPS + route are available and the car is already near the route line, a soft
route-geometry cue). It does not navigate the car unsupervised to the destination.
"""
from __future__ import annotations

import numpy as np

from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.route import local_meters

# Match drive_helpers.MIN_SPEED / PATH_ACTION_OPPOSE without importing that module
# (avoids pulling cereal/opendbc into unit tests of this assist).
MIN_SPEED = 1.0
NAV_ACTION_OPPOSE = 0.015

# Distance / timing window for maneuver bias (seconds of travel, meters).
NAV_ASSIST_LOOKAHEAD_S = 5.0
NAV_ASSIST_MIN_START_M = 25.0
NAV_ASSIST_MAX_START_M = 120.0
NAV_ASSIST_FULL_M = 20.0
NAV_ASSIST_END_M = -8.0  # keep a little bias just past the maneuver point

# Cap on the assist curvature offset before clip_curvature. Modest on purpose.
NAV_MAX_BIAS_CURVATURE = 0.06  # 1/m (~17 m radius contribution at full strength)
NAV_MAX_BIAS_LAT_ACCEL = 1.2   # m/s^2 additional lateral accel target from assist

# Soft route-geometry blend when GPS + navRoute are usable.
# Cross-track must stay small: a large offset means the mapped line is in
# another lane (or GPS noise). Do not steer toward that offset.
NAV_ROUTE_MAX_LATERAL_M = 1.5
NAV_ROUTE_BLEND = 0.35
NAV_ROUTE_MIN_CURVATURE = 0.02
NAV_ROUTE_LOOKAHEAD_S = 2.5
NAV_ROUTE_LOOKAHEAD_MIN_M = 4.0
NAV_ROUTE_LOOKAHEAD_MAX_M = 16.0
NAV_ROUTE_CURVATURE_DX_M = 2.0

# Mapbox-style modifiers from navInstruction.maneuverModifier.
_LEFT = {
  'left', 'slight left', 'sharp left', 'uturn',
}
_RIGHT = {
  'right', 'slight right', 'sharp right',
}
_SLIGHT = {'slight left', 'slight right'}
_SHARP = {'sharp left', 'sharp right', 'uturn'}

# Maneuver types that should influence lateral; straight / arrive stay out.
_LATERAL_TYPES = {
  'turn', 'merge', 'fork', 'off ramp', 'on ramp', 'ramp',
  'roundabout', 'exit roundabout', 'rotary', 'exit rotary',
  'end of road', 'notification',
}

# Types that imply leaving the current lane / choosing an adjacent path.
# These show a UI arrow and need driver steering confirm (or auto lane change).
_LANE_CHANGE_TYPES = {
  'merge', 'fork', 'off ramp', 'on ramp', 'ramp',
}


def maneuver_direction(maneuver_type: str, maneuver_modifier: str) -> float:
  """Signed lateral direction for curvature bias: +1 right, -1 left, 0 none.

  Matches desiredCurvature / model path y (positive = right). See module docstring.
  """
  mtype = (maneuver_type or '').strip().lower()
  mod = (maneuver_modifier or '').strip().lower()
  # Arrival / departure banners are not lateral cues.
  if mtype in ('arrive', 'depart'):
    return 0.0
  if mtype and mtype not in _LATERAL_TYPES and mod not in _LEFT and mod not in _RIGHT:
    return 0.0
  if mod in _RIGHT:
    return 1.0
  if mod in _LEFT:
    return -1.0
  return 0.0


def maneuver_strength(maneuver_modifier: str) -> float:
  mod = (maneuver_modifier or '').strip().lower()
  if mod in _SHARP:
    return 1.0
  if mod in _SLIGHT:
    return 0.55
  if mod in _LEFT or mod in _RIGHT:
    return 0.85
  return 0.0


def is_lane_change_maneuver(maneuver_type: str) -> bool:
  return (maneuver_type or '').strip().lower() in _LANE_CHANGE_TYPES


def assist_window_start_m(v_ego: float) -> float:
  return float(np.clip(v_ego * NAV_ASSIST_LOOKAHEAD_S, NAV_ASSIST_MIN_START_M, NAV_ASSIST_MAX_START_M))


def proximity_weight(maneuver_distance: float, v_ego: float) -> float:
  """0 outside the window, 1 near/at the maneuver."""
  start = assist_window_start_m(v_ego)
  if maneuver_distance > start or maneuver_distance < NAV_ASSIST_END_M:
    return 0.0
  if maneuver_distance <= NAV_ASSIST_FULL_M:
    return 1.0
  return float(np.clip((start - maneuver_distance) / max(start - NAV_ASSIST_FULL_M, 1.0), 0.0, 1.0))


def route_lookahead_x(v_ego: float) -> float:
  return float(np.clip(v_ego * NAV_ROUTE_LOOKAHEAD_S, NAV_ROUTE_LOOKAHEAD_MIN_M, NAV_ROUTE_LOOKAHEAD_MAX_M))


def curvature_from_path_xy(xs, ys, lookahead_x: float) -> float | None:
  """Constant-curvature arc through a path point at lookahead_x (same idea as PathSteer).

  Uses the ego origin, so a laterally offset parallel path produces a pull
  toward that offset. Prefer path_curvature_at for route geometry.
  """
  if xs is None or ys is None or len(xs) < 3 or len(ys) < 3:
    return None
  xs_a = np.asarray(xs, dtype=float)
  ys_a = np.asarray(ys, dtype=float)
  if xs_a[-1] < 3.0:
    return None
  x = float(np.clip(lookahead_x, xs_a[0], xs_a[-1]))
  y = float(np.interp(x, xs_a, ys_a))
  denom = x * x + y * y
  if denom < 1.0:
    return 0.0
  return float(2.0 * y / denom)


def path_curvature_at(xs, ys, lookahead_x: float, dx: float = NAV_ROUTE_CURVATURE_DX_M) -> float | None:
  """Intrinsic path curvature near lookahead_x (not relative to the ego origin).

  An offset parallel straight route yields ~0; a road bend yields signed
  curvature with positive = right. See module docstring.
  """
  if xs is None or ys is None or len(xs) < 3 or len(ys) < 3:
    return None
  xs_a = np.asarray(xs, dtype=float)
  ys_a = np.asarray(ys, dtype=float)
  if xs_a[-1] < 3.0:
    return None
  x = float(np.clip(lookahead_x, xs_a[0], xs_a[-1]))
  dx = max(float(dx), 0.5)
  x0 = float(np.clip(x - dx, xs_a[0], xs_a[-1]))
  x2 = float(np.clip(x + dx, xs_a[0], xs_a[-1]))
  if (x2 - x0) < 1.0:
    return None
  y0 = float(np.interp(x0, xs_a, ys_a))
  y1 = float(np.interp(x, xs_a, ys_a))
  y2 = float(np.interp(x2, xs_a, ys_a))
  # Finite-difference curvature of y(x): k = y'' / (1 + y'^2)^(3/2)
  span = x2 - x0
  yp = (y2 - y0) / span
  ypp = (y2 - 2.0 * y1 + y0) / ((span * 0.5) ** 2)
  return float(ypp / ((1.0 + yp * yp) ** 1.5))


def enu_to_vehicle(east_north: np.ndarray, bearing_deg: float) -> np.ndarray:
  """(N,2) east/north meters -> vehicle frame (x forward, y right).

  y-right so curvature_from_path_xy (2*y/(x^2+y^2)) matches desiredCurvature
  (positive = right). See module docstring.
  """
  heading = np.radians(bearing_deg)
  s, c = np.sin(heading), np.cos(heading)
  east, north = east_north[:, 0], east_north[:, 1]
  x = east * s + north * c
  y = east * c - north * s
  return np.column_stack((x, y))


def route_path_xy(route_coords, longitude: float, latitude: float, bearing_deg: float):
  """Upcoming route polyline in vehicle frame, or None if unusable."""
  route = np.asarray(route_coords, dtype=np.float64).reshape((-1, 2))
  if len(route) < 3:
    return None
  local = local_meters(route, (longitude, latitude))
  veh = enu_to_vehicle(local, bearing_deg)
  # Keep a short trail behind so curvature near the ego is stable.
  ahead = veh[:, 0] > -5.0
  veh = veh[ahead]
  if len(veh) < 3:
    return None
  # Require some progress along the route ahead of the car.
  if float(veh[-1, 0]) < 8.0:
    return None
  # Sort by forward distance in case the polyline folds; drop duplicates.
  order = np.argsort(veh[:, 0])
  veh = veh[order]
  xs, ys = veh[:, 0], veh[:, 1]
  uniq = np.concatenate(([True], np.diff(xs) > 0.05))
  xs, ys = xs[uniq], ys[uniq]
  if len(xs) < 3:
    return None
  return xs, ys


def route_lateral_offset_m(xs, ys) -> float:
  """Approximate cross-track at the closest forward/near point."""
  i = int(np.argmin(np.abs(xs)))
  return float(ys[i])


def nav_lane_change_allowed(
  intent_direction: float,
  *,
  steering_pressed: bool = False,
  steering_torque: float = 0.0,
  auto_lane_change: bool = False,
) -> bool:
  """Permit a nav lane-change bias without requiring the physical blinker stalk.

  Torque confirmation matches DesireHelper's preLaneChange rule
  (left: steeringTorque > 0, right: steeringTorque < 0). AutoLaneChangeEnabled
  skips the torque wait. Physical blinkers are intentionally not required so
  the car's real turn lights stay off; the UI arrow is the driver notice.
  """
  if intent_direction == 0.0:
    return False
  if auto_lane_change:
    return True
  if not steering_pressed:
    return False
  if intent_direction > 0.0:  # right
    return steering_torque < 0.0
  return steering_torque > 0.0


def _car_steer(sm) -> tuple[bool, float]:
  try:
    cs = sm['carState']
  except (KeyError, TypeError):
    return False, 0.0
  if cs is None:
    return False, 0.0
  return (
    bool(getattr(cs, 'steeringPressed', False)),
    float(getattr(cs, 'steeringTorque', 0.0) or 0.0),
  )


class NavLateralAssist:
  def __init__(self, params=None):
    if params is None:
      from openpilot.common.params import Params
      params = Params()
    self.params = params
    self.active = False
    self.last_bias = 0.0
    # UI-only lane-change notice: -1 left, 0 none, +1 right (curvature sign).
    # Never used to command CarControl blinkers.
    self.lane_change_ui_arrow = 0
    self._lane_change_confirmed = False

  def destination_set(self) -> bool:
    return self.params.get("NavDestination") is not None

  def assist_enabled(self) -> bool:
    """Persistent Use switch; default on when the param is unset."""
    return bool(self.params.get_bool("NavLateralAssistEnabled"))

  def auto_lane_change_enabled(self) -> bool:
    """When set, nav lane-change bias may apply without steering confirmation."""
    return bool(self.params.get_bool("AutoLaneChangeEnabled"))

  def reset(self):
    self.active = False
    self.last_bias = 0.0
    self.lane_change_ui_arrow = 0
    self._lane_change_confirmed = False

  def _update_lane_change_permission(self, sm, direction: float, in_window: bool) -> bool:
    if not in_window or direction == 0.0:
      self.lane_change_ui_arrow = 0
      self._lane_change_confirmed = False
      return False

    self.lane_change_ui_arrow = int(np.sign(direction))
    pressed, torque = _car_steer(sm)
    if nav_lane_change_allowed(
      direction,
      steering_pressed=pressed,
      steering_torque=torque,
      auto_lane_change=self.auto_lane_change_enabled(),
    ):
      self._lane_change_confirmed = True
    return self._lane_change_confirmed

  def maneuver_bias(self, v_ego: float, instruction, sm) -> float:
    direction = maneuver_direction(instruction.maneuverType, instruction.maneuverModifier)
    strength = maneuver_strength(instruction.maneuverModifier)
    if direction == 0.0 or strength <= 0.0:
      self.lane_change_ui_arrow = 0
      self._lane_change_confirmed = False
      return 0.0

    weight = proximity_weight(float(instruction.maneuverDistance), v_ego)
    in_window = weight > 0.0

    if is_lane_change_maneuver(instruction.maneuverType):
      allowed = self._update_lane_change_permission(sm, direction, in_window)
      if not allowed or not in_window:
        return 0.0
    else:
      self.lane_change_ui_arrow = 0
      self._lane_change_confirmed = False
      if not in_window:
        return 0.0

    v_clip = max(float(v_ego), MIN_SPEED)
    max_from_accel = NAV_MAX_BIAS_LAT_ACCEL / (v_clip ** 2)
    mag = min(NAV_MAX_BIAS_CURVATURE, max_from_accel) * strength * weight
    return float(direction * mag)

  def route_bias(self, v_ego: float, sm) -> float:
    source = latest_gps_source(sm)
    if source is None or not sm.valid['navRoute']:
      return 0.0
    coords = sm['navRoute'].coordinates
    if coords is None or len(coords) < 3:
      return 0.0
    gps = sm[source]
    route_ll = [(c.longitude, c.latitude) for c in coords]
    path = route_path_xy(route_ll, gps.longitude, gps.latitude, gps.bearingDeg)
    if path is None:
      return 0.0
    xs, ys = path
    # Large cross-track => mapped line is not this lane; do not pull sideways.
    if abs(route_lateral_offset_m(xs, ys)) > NAV_ROUTE_MAX_LATERAL_M:
      return 0.0
    # Intrinsic path bend only — never "steer toward offset line through ego".
    k = path_curvature_at(xs, ys, route_lookahead_x(v_ego))
    if k is None or abs(k) < NAV_ROUTE_MIN_CURVATURE:
      return 0.0
    return float(np.clip(k * NAV_ROUTE_BLEND, -NAV_MAX_BIAS_CURVATURE, NAV_MAX_BIAS_CURVATURE))

  def blend(self, action_curvature: float, v_ego: float, sm, lat_active: bool) -> float:
    """Return curvature with nav assist, or passthrough when inactive."""
    if not lat_active or not self.assist_enabled() or not self.destination_set():
      self.reset()
      return float(action_curvature)

    if not (sm.valid['navInstruction'] and sm.alive['navInstruction']):
      self.reset()
      return float(action_curvature)

    instruction = sm['navInstruction']
    man_bias = self.maneuver_bias(v_ego, instruction, sm)
    # Route cue is secondary: only when there is no maneuver bias and no
    # pending lane-change UI intent (stay centered until steer/auto confirms).
    route_b = 0.0
    if abs(man_bias) < 1e-6 and self.lane_change_ui_arrow == 0:
      route_b = self.route_bias(v_ego, sm)
    bias = man_bias if abs(man_bias) >= abs(route_b) else route_b

    if abs(bias) < 1e-9:
      self.active = False
      self.last_bias = 0.0
      return float(action_curvature)

    # If the model is already turning hard the other way, keep its action.
    if bias * action_curvature < 0.0 and abs(action_curvature) >= NAV_ACTION_OPPOSE:
      self.active = False
      self.last_bias = 0.0
      return float(action_curvature)

    self.active = True
    self.last_bias = float(bias)
    return float(action_curvature + bias)
