"""Coasting caps. Only lowers acceleration. Map-signal coasting is deferred."""
from __future__ import annotations

import math
import time

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog

TOGGLE_PARAM = 'NavCoastEnabled'
COAST_ACCEL = -0.20
COAST_FLOOR = -0.50
FADE_KPH = 18.0
FADE_ZERO_KPH = 8.0
START_S = 0.3
RELEASE_S = 0.7
MIN_HOLD_S = 1.0
RELEASE_RATE = 0.5
GAS_PRESS_ON = 0.35
GAS_PRESS_OFF = 0.55
LEAD_SLOWER_MS = 1.0
LEAD_TTC_S = 15.0
MODEL_DECEL_DROP_MS = 1.5
GAS_PRESS_INDEX = 1
DOWNHILL_SLOPE = -0.02
DOWNHILL_SPEED_FRAC = 0.80
PARAM_CACHE_S = 1.0
MANEUVER_ZONE_M = 150.0
MANEUVER_PAST_M = -15.0
TURN_STEER_DEG = 20.0
TURN_CURVATURE = 0.015
TURN_HOLD_AFTER_S = 2.0
NAV_STALE_S = 2.5
# Former speed-dependent accel limits, km/h -> m/s^2.
_ACCEL_BP = (0.0, 36.0, 90.0, 144.0)
_ACCEL_MAX = (1.6, 1.2, 0.8, 0.6)


def speed_accel_limit(v_kph: float) -> float:
  return float(np.interp(float(v_kph), _ACCEL_BP, _ACCEL_MAX))


def pitch_slope(orientation_ned) -> float | None:
  """Road slope from pitch. Negative is downhill. Accepts radians or degrees."""
  try:
    pitch = float(orientation_ned[1])
  except (TypeError, ValueError, IndexError):
    return None
  if not math.isfinite(pitch):
    return None
  if abs(pitch) > 1.5:
    pitch = math.radians(pitch)
  return math.tan(pitch)


def gas_press_prob(model) -> float | None:
  try:
    probs = list(model.meta.disengagePredictions.gasPressProbs)
  except (AttributeError, TypeError):
    return None
  if len(probs) <= GAS_PRESS_INDEX:
    return None
  try:
    prob = float(probs[GAS_PRESS_INDEX])
  except (TypeError, ValueError):
    return None
  return prob if math.isfinite(prob) else None


def lead_closing(lead, v_ego: float) -> bool:
  """True only when the lead is at least 1 m/s slower and closes within 15 s."""
  try:
    if not bool(lead.present):
      return False
    v_rel = float(lead.vRel)
    d_rel = float(lead.dRel)
  except (AttributeError, TypeError, ValueError):
    return False
  if v_rel > -LEAD_SLOWER_MS or d_rel <= 0.0:
    return False
  return (d_rel / -v_rel) < LEAD_TTC_S


def model_predicts_decel(model, v_ego: float) -> bool:
  """True when the model predicts a slowdown beyond the coast threshold."""
  try:
    ts = list(model.velocity.t)
    vs = list(model.velocity.x)
  except (AttributeError, TypeError):
    ts, vs = [], []
  dropped = False
  for t, v in zip(ts, vs, strict=False):
    try:
      if 0.5 <= float(t) <= 6.0 and float(v) <= float(v_ego) - MODEL_DECEL_DROP_MS:
        dropped = True
        break
    except (TypeError, ValueError):
      continue
  if not dropped:
    return False
  try:
    return float(model.action.desiredAcceleration) <= -0.4
  except (AttributeError, TypeError, ValueError):
    return True


def fade_scale(v_kph: float) -> float:
  if v_kph >= FADE_KPH:
    return 1.0
  if v_kph <= FADE_ZERO_KPH:
    return 0.0
  return (v_kph - FADE_ZERO_KPH) / (FADE_KPH - FADE_ZERO_KPH)


def map_signal_coast_cap(*_args, **_kwargs):
  """TODO: pmtiles likely lacks traffic-signal nodes. Reserved interface only."""
  return None


def vehicle_turning(cs) -> bool:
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


class CoastCap:
  def __init__(self, params, *, clock=time.monotonic, dt=DT_MDL, nav_sm_factory=None):
    self._params = params
    self._clock = clock
    self._dt = float(dt)
    self._nav_sm_factory = nav_sm_factory
    self._nav_sm = None
    self._turn_block_until = -1e9
    self._enabled = False
    self._param_t = -1e9
    self._latched = False
    self._failed_logged = False
    self._active = False
    self._cond_s = 0.0
    self._clear_s = 0.0
    self._hold_s = 0.0
    self._applied = None

  def cap(self, sm) -> float | None:
    if self._latched:
      return None
    try:
      return self._cap(sm)
    except Exception:
      if not self._failed_logged:
        cloudlog.exception('nav_coast.failed')
        self._failed_logged = True
      self._latched = True
      self._applied = None
      return None

  def _cap(self, sm) -> float | None:
    now = float(self._clock())
    self._read_params(now)
    if not self._enabled:
      self._reset()
      return None
    # Reserved. Map tiles do not currently provide signal nodes.
    map_signal_coast_cap(sm)

    cs = sm['carState']
    v_ego = float(cs.vEgo)
    v_kph = v_ego * 3.6
    if self._coast_blocked(sm, cs, now):
      self._reset()
      return None
    model = sm['modelV2']
    want = self._coast_wanted(sm, cs, model, v_ego)
    self._update_hysteresis(want)

    caps = [speed_accel_limit(v_kph)]
    if self._active:
      caps.append(COAST_ACCEL)
    slope = self._slope(sm)
    v_cruise = float(getattr(cs, 'vCruise', 0.0))
    if slope is not None and slope <= DOWNHILL_SLOPE and v_kph >= DOWNHILL_SPEED_FRAC * v_cruise:
      caps.append(0.0)

    raw = min(caps)
    scale = fade_scale(v_kph)
    if scale <= 0.0:
      target = None
    elif scale < 1.0 and raw < 0.0:
      target = raw * scale
    else:
      target = raw

    if target is not None:
      target = max(target, COAST_FLOOR) if target < 0.0 else target

    return self._release(target)

  def _coast_blocked(self, sm, cs, now: float) -> bool:
    turning = vehicle_turning(cs)
    if turning:
      self._turn_block_until = now + TURN_HOLD_AFTER_S
      return True
    if now <= self._turn_block_until:
      return True
    instr, sent = self._read_nav(sm, now)
    if instr is None:
      return False
    try:
      from openpilot.selfdrive.nav_assist.common.maneuver import turn_direction
      direction = turn_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
      if direction == 0:
        return False
      dist = float(instr.maneuverDistance) - float(cs.vEgo) * max(0.0, now - sent)
    except (TypeError, ValueError, AttributeError):
      return False
    return MANEUVER_PAST_M <= dist <= MANEUVER_ZONE_M

  def _read_nav(self, sm, now):
    try:
      instr = sm['navInstruction']
      sent = float(sm.logMonoTime['navInstruction']) * 1e-9
      if now - sent > NAV_STALE_S:
        return None, 0.0
      return instr, sent
    except (KeyError, TypeError, AttributeError, ValueError):
      pass
    if self._nav_sm is None and self._nav_sm_factory is not None:
      try:
        self._nav_sm = self._nav_sm_factory()
      except Exception:
        self._nav_sm_factory = None
    if self._nav_sm is None:
      return None, 0.0
    try:
      self._nav_sm.update(0)
      if not self._nav_sm.alive.get('navInstruction', False):
        return None, 0.0
      instr = self._nav_sm['navInstruction']
      sent = float(self._nav_sm.logMonoTime['navInstruction']) * 1e-9
      if now - sent > NAV_STALE_S:
        return None, 0.0
      return instr, sent
    except Exception:
      return None, 0.0

  def _coast_wanted(self, sm, cs, model, v_ego) -> bool:
    prob = gas_press_prob(model)
    # Missing or empty gasPressProbs must not keep coast latched. That signal
    # simply does not gate coasting until a probability is present again.
    if prob is None:
      gas_low = False
    elif self._active:
      gas_low = prob < GAS_PRESS_OFF
    else:
      gas_low = prob < GAS_PRESS_ON
    lead = None
    try:
      lead = sm['radarState'].leadOne
    except (KeyError, TypeError, AttributeError):
      lead = None
    closing = lead_closing(lead, v_ego) if lead is not None else False
    decel = model_predicts_decel(model, v_ego)
    if self._active:
      return gas_low or closing or decel
    return gas_low or closing or decel

  def _update_hysteresis(self, want: bool) -> None:
    if want:
      self._cond_s += self._dt
      self._clear_s = 0.0
    else:
      self._clear_s += self._dt
      self._cond_s = 0.0
    if not self._active and self._cond_s >= START_S:
      self._active = True
      self._hold_s = 0.0
    if self._active:
      self._hold_s += self._dt
      if self._hold_s >= MIN_HOLD_S and self._clear_s >= RELEASE_S:
        self._active = False

  def _slope(self, sm) -> float | None:
    try:
      return pitch_slope(sm['carControl'].orientationNED)
    except (KeyError, TypeError, AttributeError):
      return None

  def _release(self, target: float | None) -> float | None:
    if target is None:
      if self._applied is None:
        return None
      self._applied = self._applied + RELEASE_RATE * self._dt
      if self._applied >= 0.4:
        self._applied = None
        return None
      return self._applied
    if self._applied is None or target <= self._applied:
      self._applied = target
      return target
    self._applied = min(target, self._applied + RELEASE_RATE * self._dt)
    return self._applied

  def _reset(self) -> None:
    self._active = False
    self._cond_s = 0.0
    self._clear_s = 0.0
    self._hold_s = 0.0
    self._applied = None

  def _read_params(self, now: float) -> None:
    if now - self._param_t < PARAM_CACHE_S:
      return
    self._param_t = now
    try:
      self._enabled = bool(self._params.get_bool(TOGGLE_PARAM))
    except Exception:
      self._enabled = False
