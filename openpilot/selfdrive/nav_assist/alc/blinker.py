"""Driver-blinker nudgeless lane change. Separate from nav AutoLaneChange."""
from __future__ import annotations

import time

from openpilot.cereal import log
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.alc.controller import bsm_available
from openpilot.selfdrive.nav_assist.alc.request import NO_REQUEST, LaneChangeRequest
from openpilot.selfdrive.nav_assist.common.maneuver import turn_direction

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

TOGGLE_PARAM = 'NavBlinkerLaneChangeEnabled'
WAIT_S = 1.2
MIN_SPEED_MS = 25.0 / 3.6
NAV_START_M = 100.0
NAV_CANCEL_M = 60.0
NAV_BLOCK_M = 150.0
CURVE_K = 0.006
ABORT_ANGLE_DEG = 25.0
NAV_STALE_S = 2.5
PARAM_CACHE_S = 1.0


def same_direction_turn_distance(instr, now_s: float, sent_s: float, v_ego: float, blinker_dir: int):
  """Distance to a same-direction nav turn, or None if unknown or the other way."""
  if instr is None or blinker_dir == 0:
    return None
  try:
    age = max(0.0, float(now_s) - float(sent_s))
    if age > NAV_STALE_S:
      return None
    direction = turn_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
    if direction != blinker_dir:
      return None
    dist = float(instr.maneuverDistance) - float(v_ego) * age
    return dist
  except (TypeError, ValueError, AttributeError):
    return None


def curving_toward_blinker(k: float, blinker_dir: int) -> bool:
  if blinker_dir > 0:
    return float(k) >= CURVE_K
  if blinker_dir < 0:
    return float(k) <= -CURVE_K
  return False


def nudgeless_evidence(model, blinker_dir: int) -> bool:
  """Left needs a same-direction lane. Right needs adjacent-lane evidence."""
  from openpilot.selfdrive.nav_assist.alc.nav_advisor import adjacent_lane_evidence, same_direction_left_lane
  if blinker_dir < 0:
    return bool(same_direction_left_lane(model))
  if blinker_dir > 0:
    return bool(adjacent_lane_evidence(model, 1))
  return False


class BlinkerLaneChangeController:
  def __init__(self, CP, params, *, nav_sm_factory=None, clock=time.monotonic, evidence=nudgeless_evidence):
    self._CP = CP
    self._params = params
    self._nav_sm_factory = nav_sm_factory
    self._nav_sm = None
    self._clock = clock
    self._evidence = evidence
    self._enabled = False
    self._param_t = -1e9
    self._latched = False
    self._failed_logged = False
    self._blinker_on_t = None
    self._side = 0
    self._used = False

  def update(self, sm, model_v2, dh_state) -> LaneChangeRequest:
    if self._latched:
      return NO_REQUEST
    try:
      return self._update(sm, model_v2, dh_state)
    except Exception:
      if not self._failed_logged:
        cloudlog.exception('nav_blinker_lane_change.failed')
        self._failed_logged = True
      self._latched = True
      return NO_REQUEST

  def _update(self, sm, model_v2, dh_state) -> LaneChangeRequest:
    now = float(self._clock())
    self._read_params(now)
    cs = sm['carState']
    side = _blinker_side(cs)
    if side == 0:
      self._blinker_on_t = None
      self._side = 0
      self._used = False
      return NO_REQUEST
    if not self._enabled:
      return NO_REQUEST
    if side != self._side:
      self._side = side
      self._blinker_on_t = now
      self._used = False

    # preLaneChange is only the wait. Count the blinker as used once the change starts.
    if dh_state == LaneChangeState.laneChangeStarting:
      self._used = True

    nav_dist = self._nav_distance(sm, cs, side, now)
    if dh_state != LaneChangeState.off and self._should_abort(cs, nav_dist):
      return LaneChangeRequest(abort=True)

    if self._used:
      return NO_REQUEST

    min_speed = None
    if self._min_speed_ok(cs, side, nav_dist, model_v2):
      min_speed = MIN_SPEED_MS

    nudgeless = (
      min_speed is not None
      and self._blinker_on_t is not None
      and (now - self._blinker_on_t) >= WAIT_S - 1e-6
      and self._bsm_clear(cs, side)
      and (nav_dist is None or nav_dist > NAV_BLOCK_M)
      and self._evidence_ok(model_v2, side)
    )
    if min_speed is None and not nudgeless:
      return NO_REQUEST
    direction = LaneChangeDirection.left if side < 0 else LaneChangeDirection.right
    return LaneChangeRequest(
      direction, real_blinker_nudgeless=nudgeless, min_speed=min_speed,
    )

  def _should_abort(self, cs, nav_dist) -> bool:
    try:
      if abs(float(cs.steeringAngleDeg)) > ABORT_ANGLE_DEG:
        return True
    except (TypeError, ValueError, AttributeError):
      pass
    return nav_dist is not None and nav_dist <= NAV_CANCEL_M

  def _min_speed_ok(self, cs, side, nav_dist, model_v2) -> bool:
    if not bsm_available(self._CP) or not self._bsm_clear(cs, side):
      return False
    if nav_dist is not None and nav_dist <= NAV_START_M:
      return False
    k = _model_curvature(model_v2)
    return not curving_toward_blinker(k, side)

  def _bsm_clear(self, cs, side) -> bool:
    if not bsm_available(self._CP):
      return False
    if side < 0:
      return not bool(getattr(cs, 'leftBlindspot', False))
    return not bool(getattr(cs, 'rightBlindspot', False))

  def _evidence_ok(self, model_v2, side) -> bool:
    try:
      return bool(self._evidence(model_v2, side))
    except Exception:
      return False

  def _nav_distance(self, sm, cs, side, now):
    instr, sent = self._read_nav(sm)
    v_ego = float(getattr(cs, 'vEgo', 0.0))
    return same_direction_turn_distance(instr, now, sent, v_ego, side)

  def _read_nav(self, sm):
    try:
      instr = sm['navInstruction']
      sent = float(sm.logMonoTime['navInstruction']) * 1e-9
      return instr, sent
    except (KeyError, TypeError, AttributeError):
      pass
    nav_sm = self._ensure_nav_sm()
    if nav_sm is None:
      return None, 0.0
    try:
      nav_sm.update(0)
      if not nav_sm.alive.get('navInstruction', False):
        return None, 0.0
      sent = float(nav_sm.logMonoTime['navInstruction']) * 1e-9
      return nav_sm['navInstruction'], sent
    except Exception:
      return None, 0.0

  def _ensure_nav_sm(self):
    if self._nav_sm is not None or self._nav_sm_factory is None:
      return self._nav_sm
    try:
      self._nav_sm = self._nav_sm_factory()
    except Exception:
      self._nav_sm_factory = None
      self._nav_sm = None
    return self._nav_sm

  def _read_params(self, now: float) -> None:
    if now - self._param_t < PARAM_CACHE_S:
      return
    self._param_t = now
    try:
      self._enabled = bool(self._params.get_bool(TOGGLE_PARAM))
    except Exception:
      self._enabled = False


def _blinker_side(cs) -> int:
  left = bool(getattr(cs, 'leftBlinker', False))
  right = bool(getattr(cs, 'rightBlinker', False))
  if left == right:
    return 0
  return -1 if left else 1


def _model_curvature(model_v2) -> float:
  try:
    return float(model_v2.action.desiredCurvature)
  except (AttributeError, TypeError, ValueError):
    return 0.0
