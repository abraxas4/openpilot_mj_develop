"""Lane-center guard. Default is logging only; correction stays off."""
from __future__ import annotations

import math

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.common.swaglog import cloudlog

TOGGLE_PARAM = 'NavLaneCenterEnabled'
LOOKAHEAD_S = 1.2
MIN_SPEED_MS = 40.0 / 3.6
PROB_MIN = 0.75
WIDTH_MIN_M = 2.6
WIDTH_MAX_M = 4.5
CAP_ABS = 0.0008
CAP_LAT = 0.25
GAIN = 0.0008
DEADBAND_M = 0.25
RATE_PER_S = 0.0008
TORQUE_FADE = 120.0
LOG_EVERY = 200
PARAM_CACHE_FRAMES = 100

LaneChangeState = log.LaneChangeState


def sample_y(xs, ys, x: float) -> float | None:
  try:
    xs = [float(v) for v in xs]
    ys = [float(v) for v in ys]
  except (TypeError, ValueError):
    return None
  if len(xs) < 2 or len(xs) != len(ys):
    return None
  if x <= xs[0]:
    return ys[0]
  if x >= xs[-1]:
    return ys[-1]
  for i in range(len(xs) - 1):
    if xs[i] <= x <= xs[i + 1]:
      span = xs[i + 1] - xs[i]
      if span <= 1e-6:
        return ys[i]
      w = (x - xs[i]) / span
      return ys[i] + w * (ys[i + 1] - ys[i])
  return None


def lane_center_error(model, v_ego: float, k_cmd: float) -> tuple[float, float] | None:
  """(error_m, width_m). Model y is right-positive. k_cmd is the curvature command."""
  try:
    left = model.laneLines[1]
    right = model.laneLines[2]
    probs = model.laneLineProbs
    if float(probs[1]) < PROB_MIN or float(probs[2]) < PROB_MIN:
      return None
  except (AttributeError, IndexError, TypeError, ValueError):
    return None
  x = max(float(v_ego) * LOOKAHEAD_S, 1.0)
  y_left = sample_y(left.x, left.y, x)
  y_right = sample_y(right.x, right.y, x)
  if y_left is None or y_right is None:
    return None
  width = y_right - y_left
  if not (WIDTH_MIN_M <= width <= WIDTH_MAX_M):
    return None
  center = 0.5 * (y_left + y_right)
  # Positive curvature turns right, which increases model y.
  predicted = 0.5 * float(k_cmd) * x * x
  return center - predicted, width


def correction_cap(v_ego: float) -> float:
  v = max(float(v_ego), 1.0)
  return min(CAP_ABS, CAP_LAT / (v * v))


def curvature_correction(error_m: float, v_ego: float) -> float:
  """Positive error means the lane center is right of the predicted path."""
  if abs(float(error_m)) <= DEADBAND_M:
    return 0.0
  cap = correction_cap(v_ego)
  raw = GAIN * float(error_m)
  return max(-cap, min(cap, raw))


class LaneCenterGuard:
  def __init__(self, params, *, dt=DT_CTRL):
    self._params = params
    self._dt = float(dt)
    self._enabled = False
    self._frames = 0
    self._latched = False
    self._failed_logged = False
    self._corr = 0.0
    self.debug = {'active': False, 'error_m': 0.0, 'correction': 0.0, 'logged_only': True}

  def apply(self, k_in, CS, sm, curvature, active, trn_active=False) -> float:
    k_in = float(k_in)
    if self._latched:
      return k_in
    try:
      return self._apply(k_in, CS, sm, curvature, active, trn_active)
    except Exception:
      if not self._failed_logged:
        cloudlog.exception('nav_lane_center.failed')
        self._failed_logged = True
      self._latched = True
      self._corr = 0.0
      return k_in

  def _apply(self, k_in, CS, sm, curvature, active, trn_active) -> float:
    self._frames += 1
    if self._frames == 1 or self._frames % PARAM_CACHE_FRAMES == 0:
      self._read_params()
    measured = self._measure(k_in, CS, sm, active, trn_active)
    self.debug = measured
    if self._frames % LOG_EVERY == 1:
      cloudlog.info('nav_lane_center %s', measured)
    if not self._enabled:
      self._corr = 0.0
      return k_in
    target = float(measured['correction']) if measured['active'] else 0.0
    step = RATE_PER_S * self._dt
    self._corr = max(self._corr - step, min(self._corr + step, target))
    return k_in + self._corr

  def _measure(self, k_in, CS, sm, active, trn_active) -> dict:
    idle = {
      'active': False, 'error_m': 0.0, 'width_m': 0.0, 'correction': 0.0,
      'logged_only': not self._enabled, 'reason': 'idle',
    }
    if not active or CS is None or trn_active:
      idle['reason'] = 'inactive'
      return idle
    try:
      v_ego = float(CS.vEgo)
      if v_ego < MIN_SPEED_MS:
        idle['reason'] = 'speed'
        return idle
      if bool(CS.leftBlinker) or bool(CS.rightBlinker):
        idle['reason'] = 'blinker'
        return idle
      model = sm['modelV2']
      if model.meta.laneChangeState != LaneChangeState.off:
        idle['reason'] = 'lane_change'
        return idle
      sample = lane_center_error(model, v_ego, float(k_in))
      if sample is None:
        idle['reason'] = 'lanes'
        return idle
      error, width = sample
      corr = curvature_correction(error, v_ego)
      torque = float(getattr(CS, 'steeringTorque', 0.0))
      fade = max(0.0, 1.0 - abs(torque) / TORQUE_FADE)
      corr *= fade
      # Positive correction steers right. That side's BSM must be clear.
      if corr < 0.0 and bool(getattr(CS, 'leftBlindspot', False)):
        idle.update(error_m=error, width_m=width, reason='bsm')
        return idle
      if corr > 0.0 and bool(getattr(CS, 'rightBlindspot', False)):
        idle.update(error_m=error, width_m=width, reason='bsm')
        return idle
      reason = 'deadband' if abs(error) <= DEADBAND_M else 'ok'
      return {
        'active': abs(corr) > 1e-6,
        'error_m': error,
        'width_m': width,
        'correction': corr,
        'logged_only': not self._enabled,
        'reason': reason,
      }
    except (KeyError, TypeError, AttributeError, ValueError):
      idle['reason'] = 'bad_input'
      return idle

  def _read_params(self) -> None:
    try:
      self._enabled = bool(self._params.get_bool(TOGGLE_PARAM))
    except Exception:
      self._enabled = False
