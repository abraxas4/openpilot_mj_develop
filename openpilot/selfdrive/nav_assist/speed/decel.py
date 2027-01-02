"""Speed caps before nav turns and sharp curves. Only lowers the target."""
from __future__ import annotations

import math
import time

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.common.maneuver import turn_direction

TOGGLE_PARAM = 'NavTurnSpeedEnabled'
TARGET_TURN_MS = 17.5 / 3.6
FLOOR_TURN_MS = 12.0 / 3.6
HOLD_HYST_MS = 0.3 / 3.6
TURN_DECEL_MIN = -1.3
TURN_ENTRY_M = 45.0
TURN_JERK = 1.0
TURN_EXIT_M = -5.0
MANEUVER_JUMP_M = 25.0
CAP_RELEASE = 0.5
CURVE_LAT_ACCEL = 1.4
STRAIGHT_K = 0.002
CURVE_PREVIEW_S = 1.5
NAV_STALE_S = 2.5
PARAM_CACHE_S = 1.0
TURN_STEER_DEG = 20.0
TURN_CURVATURE = 0.015
CURVE_BLOCK_AHEAD_M = 80.0
CURVE_BLOCK_PAST_M = -20.0
CURVE_BLOCK_AFTER_S = 2.0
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
    # Use curvature ahead of the car. Near samples are the turn already underway.
    if t < CURVE_PREVIEW_S or t > 6.0 or v < 1.0:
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


def vehicle_turning(cs) -> bool:
  """True when the car is already in a turn. Speed must not be cut then."""
  try:
    if abs(float(getattr(cs, 'steeringAngleDeg', 0.0))) >= TURN_STEER_DEG:
      return True
  except (TypeError, ValueError):
    pass
  try:
    v_ego = float(cs.vEgo)
    yaw = float(cs.yawRate)
    if v_ego > 0.5 and abs(yaw / v_ego) >= TURN_CURVATURE:
      return True
  except (AttributeError, TypeError, ValueError):
    pass
  return False


def jerk_limit_cap(prev: float | None, raw: float | None, dt: float, jerk: float = TURN_JERK) -> float | None:
  """Move the cap by at most jerk*dt, including the ramp in and the ramp out."""
  step = float(jerk) * max(float(dt), 0.0)
  if raw is None:
    if prev is None:
      return None
    eased = float(prev) + step
    return None if eased >= CAP_RELEASE else eased
  raw = float(raw)
  start = 0.0 if prev is None else float(prev)
  return max(start - step, min(start + step, raw))


def turn_accel_cap(v_ego: float, distance_m: float, begin_m: float, target_ms: float = TARGET_TURN_MS) -> float | None:
  """Slow so the car is at the turn speed by 45 m before the nav point."""
  if distance_m > begin_m or distance_m < TURN_EXIT_M:
    return None
  if v_ego <= target_ms:
    return None
  remain = max(float(distance_m) - TURN_ENTRY_M, 1.0)
  accel = required_accel(v_ego, target_ms, remain)
  return max(accel, TURN_DECEL_MIN)


def turn_hold_cap(v_ego: float, distance_m: float, target_ms: float = TARGET_TURN_MS) -> float | None:
  """Keep the turn speed until the maneuver is passed. Never slow below the floor."""
  if float(distance_m) < TURN_EXIT_M:
    return None
  v = float(v_ego)
  if v <= FLOOR_TURN_MS:
    return None
  if v <= float(target_ms) + HOLD_HYST_MS:
    return 0.0
  remain = max(float(distance_m) - TURN_ENTRY_M, 1.0)
  accel = required_accel(v, target_ms, remain)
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
    self._cancel_id = None
    self._curve_cap = None
    self._turn_cap_prev = None
    self._cap_t = None
    self._holding = False
    self._begin_m = None
    self._maneuver_id = 0
    self._last_key = None
    self._last_dist = None
    self._curve_block_until = -1e9
    self._curve_zone = False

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
      self._reset_turn()
      self._curve_cap = None
      self._turn_cap_prev = None
      self._cap_t = None
      self._curve_block_until = -1e9
      self._curve_zone = False
      return None
    cs = sm['carState']
    v_ego = float(cs.vEgo)
    dt = 0.05 if self._cap_t is None else max(0.01, min(0.2, now - self._cap_t))
    self._cap_t = now
    turning = vehicle_turning(cs)
    curve_blocked = turning or self._curve_blocked(sm, now)
    caps = []
    raw_curve = None if curve_blocked else model_curve_cap(sm['modelV2'], v_ego)
    if v_ego <= FLOOR_TURN_MS and raw_curve is not None and raw_curve < 0.0:
      raw_curve = None
    # Mid-turn the curve cap may release, but it must not keep braking.
    if turning and raw_curve is not None and raw_curve < 0.0:
      raw_curve = None
    self._curve_cap = jerk_limit_cap(self._curve_cap, raw_curve, dt)
    if self._curve_cap is not None and not ((turning or curve_blocked) and self._curve_cap < 0.0):
      caps.append(self._curve_cap)
    turn_raw = self._turn_cap(sm, cs, v_ego, now, turning)
    turn = jerk_limit_cap(self._turn_cap_prev, turn_raw, dt)
    self._turn_cap_prev = turn
    if turn is not None and not (turning and turn < 0.0):
      caps.append(turn)
    if not caps:
      return None
    return min(caps)

  def _curve_blocked(self, sm, now: float) -> bool:
    instr, sent, _key = self._read_nav(sm, now)
    in_zone = False
    if instr is not None:
      direction = turn_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
      if direction != 0:
        try:
          dist = float(instr.maneuverDistance) - float(sm['carState'].vEgo) * max(0.0, now - sent)
        except (TypeError, ValueError, KeyError, AttributeError):
          dist = float(getattr(instr, 'maneuverDistance', 1e9))
        in_zone = CURVE_BLOCK_PAST_M <= dist <= CURVE_BLOCK_AHEAD_M
    if in_zone:
      self._curve_zone = True
      self._curve_block_until = now + CURVE_BLOCK_AFTER_S
      return True
    if self._curve_zone and now <= self._curve_block_until:
      return True
    self._curve_zone = False
    return now <= self._curve_block_until

  def _turn_cap(self, sm, cs, v_ego, now, turning=False) -> float | None:
    instr, sent, key = self._read_nav(sm, now)
    if instr is None:
      self._reset_turn()
      return None
    direction = turn_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
    if direction == 0:
      self._reset_turn()
      return None
    age = max(0.0, now - sent)
    dist = float(instr.maneuverDistance) - v_ego * age
    self._sync_maneuver(key, dist)
    left = bool(getattr(cs, 'leftBlinker', False))
    right = bool(getattr(cs, 'rightBlinker', False))
    match = (direction > 0 and right and not left) or (direction < 0 and left and not right)
    if not match:
      self._holding = False
      return None
    if bool(getattr(cs, 'gasPressed', False)):
      self._cancel_id = self._maneuver_id
    if self._cancel_id == self._maneuver_id:
      self._holding = False
      return None
    begin_now = turn_begin_m(v_ego * 3.6)
    if self._begin_m is None or begin_now > self._begin_m:
      self._begin_m = begin_now
    if not self._holding:
      if dist > self._begin_m or dist < TURN_EXIT_M:
        return None
      self._holding = True
    if dist < TURN_EXIT_M:
      self._holding = False
      return None
    # Slow only before the turn. Once the entry or the turn itself has started,
    # hold the speed and never cut it further.
    if turning or dist <= TURN_ENTRY_M or v_ego <= TARGET_TURN_MS + HOLD_HYST_MS:
      if v_ego <= FLOOR_TURN_MS:
        return None
      return 0.0
    return turn_hold_cap(v_ego, dist)

  def _sync_maneuver(self, key, dist: float) -> None:
    jumped = self._last_dist is not None and dist > self._last_dist + MANEUVER_JUMP_M
    changed = self._last_key is not None and key != self._last_key
    if jumped or changed:
      self._maneuver_id += 1
      self._holding = False
      self._begin_m = None
      self._cancel_id = None
    self._last_key = key
    self._last_dist = float(dist)

  def _reset_turn(self) -> None:
    self._cancel_id = None
    self._holding = False
    self._begin_m = None
    self._last_key = None
    self._last_dist = None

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
