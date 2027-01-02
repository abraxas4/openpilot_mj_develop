"""Low-speed blinker yield. Limits opposing curvature; never disables lateral."""
from __future__ import annotations

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.common.swaglog import cloudlog

YIELD_SPEED_MS = 25.0 / 3.6
FADE_S = 0.5
TORQUE_MIN = 40.0
ANGLE_MIN_DEG = 3.0
PARAM_CACHE_FRAMES = 100

LaneChangeState = log.LaneChangeState


def blinker_side(left: bool, right: bool) -> int:
  """+1 right, -1 left, 0 if neither or both."""
  if bool(left) == bool(right):
    return 0
  return -1 if left else 1


def driver_steers_toward(side: int, torque: float, pressed: bool, angle_deg: float) -> bool:
  """True when the driver is steering toward the blinker side.

  Positive steering torque and positive steering angle are left.
  """
  if side == 0:
    return False
  toward_torque = (side > 0 and torque < 0.0) or (side < 0 and torque > 0.0)
  toward_angle = (side > 0 and angle_deg < 0.0) or (side < 0 and angle_deg > 0.0)
  if pressed and toward_torque and abs(torque) >= TORQUE_MIN:
    return True
  return toward_angle and abs(angle_deg) >= ANGLE_MIN_DEG


def limit_opposing_curvature(k_des: float, k_car: float, side: int) -> float:
  """Keep curvature that fights the blinker from going past the car's current curvature."""
  if side > 0 and k_des < k_car:
    return float(k_car)
  if side < 0 and k_des > k_car:
    return float(k_car)
  return float(k_des)


def lane_change_active(sm) -> bool:
  try:
    state = sm['modelV2'].meta.laneChangeState
  except (KeyError, TypeError, AttributeError):
    return False
  return state != LaneChangeState.off


class BlinkerYield:
  def __init__(self, params, *, dt=DT_CTRL):
    self._params = params
    self._dt = float(dt)
    self._enabled = True
    self._frames = 0
    self._latched = False
    self._failed_logged = False
    self._fade = 0.0
    self._held = 0.0

  def apply(self, k_in, CS, sm, curvature, active) -> float:
    k_in = float(k_in)
    if self._latched:
      return k_in
    try:
      return self._apply(k_in, CS, sm, curvature, active)
    except Exception:
      if not self._failed_logged:
        cloudlog.exception('nav_blinker_yield.failed')
        self._failed_logged = True
      self._latched = True
      self._fade = 0.0
      return k_in

  def _apply(self, k_in, CS, sm, curvature, active) -> float:
    self._frames += 1
    if self._frames == 1 or self._frames % PARAM_CACHE_FRAMES == 0:
      self._read_params()
    if not self._enabled or not active or CS is None:
      self._fade = 0.0
      return k_in

    side = blinker_side(getattr(CS, 'leftBlinker', False), getattr(CS, 'rightBlinker', False))
    v_ego = float(getattr(CS, 'vEgo', 0.0))
    yielding = (
      side != 0
      and v_ego < YIELD_SPEED_MS
      and not lane_change_active(sm)
      and driver_steers_toward(
        side,
        float(getattr(CS, 'steeringTorque', 0.0)),
        bool(getattr(CS, 'steeringPressed', False)),
        float(getattr(CS, 'steeringAngleDeg', 0.0)),
      )
    )
    if yielding:
      k_car = float(curvature)
      held = limit_opposing_curvature(k_in, k_car, side)
      self._held = held
      self._fade = 1.0
      return held

    if self._fade <= 0.0:
      return k_in
    self._fade = max(0.0, self._fade - self._dt / FADE_S)
    return k_in + self._fade * (self._held - k_in)

  def _read_params(self) -> None:
    try:
      self._enabled = bool(self._params.get_bool('NavBlinkerYieldEnabled'))
    except Exception:
      self._enabled = True
