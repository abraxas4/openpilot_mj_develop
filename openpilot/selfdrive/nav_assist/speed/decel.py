"""Speed caps before nav turns and sharp curves. Only lowers the target."""
from __future__ import annotations

import math
import time

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.common.maneuver import turn_direction

TOGGLE_PARAM = 'NavTurnSpeedEnabled'
TARGET_TURN_MS = 17.5 / 3.6
TURN_DECEL_MIN = -1.3
TURN_ENTRY_M = 45.0
TURN_JERK = 1.0
CURVE_LAT_ACCEL = 1.4
STRAIGHT_K = 0.002
CURVE_SMOOTH = 0.25
NAV_STALE_S = 2.5
PARAM_CACHE_S = 1.0
# Approach speed km/h -> metres before the maneuver to begin slowing.
_BEGIN_BP = (30.0, 40.0, 50.0)
_BEGIN_M = (72.0, 98.0, 129.0)


def turn_begin_m(v_kph: float) -> float:
  v = float(v_kph)
  if v <= _BEGIN_BP[0]:
    return _BEGIN_M[0] * max(v, 0.0) / _BEGIN_BP[0]
  if v >= _BEGIN_BP[-1]:
    slope = (_BEGIN_M[-1] - _BEGIN_M[-2]) / (_BEGIN_BP[-1] - _BEGIN_BP[-2])
    return _BEGIN_M[-1] + slope * (v - _BEGIN_BP[-1])
  for i in range(len(_BEGIN_BP) - 1):
    if _BEGIN_BP[i] <= v <= _BEGIN_BP[i + 1]:
      span = _BEGIN_BP[i + 1] - _BEGIN_BP[i]
      w = (v - _BEGIN_BP[i]) / span
      return _BEGIN_M[i] + w * (_BEGIN_M[i + 1] - _BEGIN_M[i])
  return _BEGIN_M[0]


def curve_target_speed(k: float) -> float | None:
  ak = abs(float(k))
  if ak < 1e-4:
    return None
  return math.sqrt(CURVE_LAT_ACCEL / ak)


def required_accel(v_ego: float, v_target: float, distance_m: float) -> float:
  dist = max(float(distance_m), 1.0)
  return (float(v_target) ** 2 - float(v_ego) ** 2) / (2.0 * dist)


def model_curve_cap(model, v_ego: float) -> float | None:
  """Lowest curve speed from the model path. Straights return None."""
  try:
    ts = list(model.position.t)
    vs = list(model.velocity.x)
    rates = list(model.orientationRate.z)
  except (AttributeError, TypeError):
    return None
  best = None
  peak_k = 0.0
  for t, v, yaw in zip(ts, vs, rates, strict=False):
    try:
      t = float(t)
      v = float(v)
      yaw = float(yaw)
    except (TypeError, ValueError):
      continue
    if t <= 0.2 or t > 6.0 or v < 1.0:
      continue
    k = yaw / v
    peak_k = max(peak_k, abs(k))
    if abs(k) < STRAIGHT_K:
      continue
    v_allow = curve_target_speed(k)
    if v_allow is None or v_ego <= v_allow:
      continue
    dist = max(float(v_ego) * t, 1.0)
    accel = required_accel(v_ego, v_allow, dist)
    best = accel if best is None else min(best, accel)
  if peak_k < STRAIGHT_K or best is None:
    return None
  return max(best, TURN_DECEL_MIN)


def smooth_curve_cap(prev: float | None, raw: float | None) -> float | None:
  """Blend the curve cap so a single noisy frame cannot jump the command."""
  if raw is None:
    if prev is None:
      return None
    eased = prev + CURVE_SMOOTH
    return None if eased >= -0.02 else eased
  if prev is None:
    return raw
  return prev + CURVE_SMOOTH * (raw - prev)


def turn_accel_cap(v_ego: float, distance_m: float, begin_m: float, target_ms: float = TARGET_TURN_MS) -> float | None:
  """Slow so the car is at the turn speed by 45 m before the nav point."""
  if distance_m > begin_m or distance_m < -5.0:
    return None
  if v_ego <= target_ms:
    return None
  remain = float(distance_m) - TURN_ENTRY_M
  if remain <= 1.0:
    return TURN_DECEL_MIN
  accel = required_accel(v_ego, target_ms, remain)
  return max(accel, TURN_DECEL_MIN)


class TurnSpeedCap:
  def __init__(self, params, *, nav_sm_factory=None, clock=time.monotonic):
    self._params = params
    self._nav_sm_factory = nav_sm_factory
    self._nav_sm = None
    self._clock = clock
    self._enabled = False
    self._param_t = -1e9
    self._latched = False
    self._failed_logged = False
    self._cancel_key = None
    self._curve_cap = None
    self._turn_cap_prev = None
    self._cap_t = None

  def cap(self, sm) -> float | None:
    if self._latched:
      return None
    try:
      return self._cap(sm)
    except Exception:
      if not self._failed_logged:
        cloudlog.exception('nav_turn_speed.failed')
        self._failed_logged = True
      self._latched = True
      return None

  def _cap(self, sm) -> float | None:
    now = float(self._clock())
    self._read_params(now)
    if not self._enabled:
      self._cancel_key = None
      self._curve_cap = None
      self._turn_cap_prev = None
      self._cap_t = None
      return None
    cs = sm['carState']
    v_ego = float(cs.vEgo)
    caps = []
    self._curve_cap = smooth_curve_cap(self._curve_cap, model_curve_cap(sm['modelV2'], v_ego))
    if self._curve_cap is not None:
      caps.append(self._curve_cap)
    turn = self._jerk_limit(self._turn_cap(sm, cs, v_ego, now), now)
    if turn is not None:
      caps.append(turn)
    if not caps:
      return None
    return min(caps)

  def _jerk_limit(self, raw: float | None, now: float) -> float | None:
    dt = 0.05 if self._cap_t is None else max(0.01, min(0.2, now - self._cap_t))
    self._cap_t = now
    if raw is None:
      self._turn_cap_prev = None
      return None
    if self._turn_cap_prev is None:
      # Do not jump straight to the floor on the first frame.
      limited = max(raw, -TURN_JERK * dt)
    else:
      limited = max(raw, self._turn_cap_prev - TURN_JERK * dt)
    self._turn_cap_prev = limited
    return limited

  def _turn_cap(self, sm, cs, v_ego, now) -> float | None:
    instr, sent, key = self._read_nav(sm, now)
    if instr is None:
      self._cancel_key = None
      return None
    direction = turn_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
    if direction == 0:
      self._cancel_key = None
      return None
    left = bool(getattr(cs, 'leftBlinker', False))
    right = bool(getattr(cs, 'rightBlinker', False))
    match = (direction > 0 and right and not left) or (direction < 0 and left and not right)
    if not match:
      return None
    if bool(getattr(cs, 'gasPressed', False)):
      self._cancel_key = key
    if self._cancel_key == key:
      return None
    age = max(0.0, now - sent)
    dist = float(instr.maneuverDistance) - v_ego * age
    return turn_accel_cap(v_ego, dist, turn_begin_m(v_ego * 3.6))

  def _read_nav(self, sm, now):
    try:
      instr = sm['navInstruction']
      sent = float(sm.logMonoTime['navInstruction']) * 1e-9
      if now - sent > NAV_STALE_S:
        return None, 0.0, None
      key = (getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
      return instr, sent, key
    except (KeyError, TypeError, AttributeError, ValueError):
      pass
    nav_sm = self._ensure_nav()
    if nav_sm is None:
      return None, 0.0, None
    try:
      nav_sm.update(0)
      if not nav_sm.alive.get('navInstruction', False):
        return None, 0.0, None
      instr = nav_sm['navInstruction']
      sent = float(nav_sm.logMonoTime['navInstruction']) * 1e-9
      if now - sent > NAV_STALE_S:
        return None, 0.0, None
      key = (getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
      return instr, sent, key
    except Exception:
      return None, 0.0, None

  def _ensure_nav(self):
    if self._nav_sm is not None or self._nav_sm_factory is None:
      return self._nav_sm
    try:
      self._nav_sm = self._nav_sm_factory()
    except Exception:
      self._nav_sm_factory = None
    return self._nav_sm

  def _read_params(self, now: float) -> None:
    if now - self._param_t < PARAM_CACHE_S:
      return
    self._param_t = now
    try:
      self._enabled = bool(self._params.get_bool(TOGGLE_PARAM))
    except Exception:
      self._enabled = False
