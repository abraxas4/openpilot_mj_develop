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

This does not set Desire.turnLeft / turnRight / keepLeft / keepRight. Those
enum values exist and the model accepts an 8-wide desire pulse, but DesireHelper
only ever pulses laneChangeLeft / laneChangeRight, and keep pulsing was removed
upstream as dead. Relying on turn/keep desires for intersection following is
unverified on the current driving model, so this assist uses the existing
curvature control path instead.

Limitation: this biases steering toward the upcoming nav maneuver (and, when
GPS + route are available, a soft route-geometry cue). It does not navigate
the car unsupervised to the destination.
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
NAV_ROUTE_MAX_LATERAL_M = 12.0
NAV_ROUTE_BLEND = 0.35
NAV_ROUTE_MIN_CURVATURE = 0.02
NAV_ROUTE_LOOKAHEAD_S = 2.5
NAV_ROUTE_LOOKAHEAD_MIN_M = 4.0
NAV_ROUTE_LOOKAHEAD_MAX_M = 16.0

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
  """Constant-curvature arc through a path point at lookahead_x (same idea as PathSteer)."""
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


class NavLateralAssist:
  def __init__(self, params=None):
    if params is None:
      from openpilot.common.params import Params
      params = Params()
    self.params = params
    self.active = False
    self.last_bias = 0.0

  def destination_set(self) -> bool:
    return self.params.get("NavDestination") is not None

  def assist_enabled(self) -> bool:
    """Persistent Use switch; default on when the param is unset."""
    return bool(self.params.get_bool("NavLateralAssistEnabled"))

  def reset(self):
    self.active = False
    self.last_bias = 0.0

  def maneuver_bias(self, v_ego: float, instruction) -> float:
    direction = maneuver_direction(instruction.maneuverType, instruction.maneuverModifier)
    strength = maneuver_strength(instruction.maneuverModifier)
    if direction == 0.0 or strength <= 0.0:
      return 0.0
    weight = proximity_weight(float(instruction.maneuverDistance), v_ego)
    if weight <= 0.0:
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
    if abs(route_lateral_offset_m(xs, ys)) > NAV_ROUTE_MAX_LATERAL_M:
      return 0.0
    k = curvature_from_path_xy(xs, ys, route_lookahead_x(v_ego))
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
    man_bias = self.maneuver_bias(v_ego, instruction)
    # Route cue is secondary and only used when the discrete maneuver bias is
    # quiet (straight / far), so it does not stack aggressively at turns.
    route_b = 0.0 if abs(man_bias) > 1e-6 else self.route_bias(v_ego, sm)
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
