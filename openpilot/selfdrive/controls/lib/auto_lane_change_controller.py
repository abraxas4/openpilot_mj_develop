"""Generic auto lane-change controller. It knows nothing about navigation.

The advisor is loaded only after the toggle is first seen ON. The default
request path matches official DesireHelper behaviour. Real blinkers are never
commanded here.
"""
from __future__ import annotations

import abc
import importlib
import time
from dataclasses import dataclass

from openpilot.cereal import log
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN
from openpilot.selfdrive.controls.lib.lane_change_request import NO_REQUEST, LaneChangeRequest

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

ADVISOR_MODULE = 'openpilot.selfdrive.navigation.auto_lane_change'
TOGGLE_PARAM = 'AutoLaneChangeEnabled'
SIGNAL_MIN_S = 2.0
PENDING_TIMEOUT_S = 6.0

_IDLE = 'idle'
_PENDING = 'pending'
_OWNED = 'owned'


@dataclass(frozen=True)
class LaneChangeProposal:
  direction: int = 0  # hint sign: -1 left, +1 right
  maneuver_id: str = ''
  distance_m: float | None = None
  start_ok: bool = False
  keep_ok: bool = False
  nudgeless_ok: bool = False
  reason: str = ''


NO_PROPOSAL = LaneChangeProposal()


class LaneChangeAdvisor(abc.ABC):
  @abc.abstractmethod
  def reset(self, now: float) -> None:
    ...

  @abc.abstractmethod
  def evaluate(self, sm, model_v2, now: float) -> LaneChangeProposal:
    ...

  @abc.abstractmethod
  def on_prompt(self, proposal: LaneChangeProposal, now: float) -> None:
    ...


def bsm_available(CP) -> bool:
  """Fail closed unless blindspot monitoring is known to be present."""
  if CP is None:
    return False
  if getattr(CP, 'enableBsm', False):
    return True
  if getattr(CP, 'brand', '') == 'hyundai':
    try:
      from opendbc.car.hyundai.values import HyundaiFlags
    except ImportError:
      return False
    return bool(getattr(CP, 'flags', 0) & HyundaiFlags.HAS_BSM)
  return False


def alc_indicator(gen, use, alc, bsm, lc_active) -> str:
  if not alc:
    return 'off'
  if not (gen and use and bsm):
    return 'unavailable'
  if lc_active:
    return 'active'
  return 'armed'


def _lc_direction(hint_direction: int):
  if hint_direction < 0:
    return LaneChangeDirection.left
  if hint_direction > 0:
    return LaneChangeDirection.right
  return LaneChangeDirection.none


class AutoLaneChangeController:
  def __init__(self, CP, params, *, loader=None, clock=time.monotonic):
    self._CP = CP
    self._params = params
    self._loader = loader
    self._clock = clock
    self._advisor = None
    self._advisor_latched = False
    self._controller_latched = False
    self._load_failed_logged = False
    self._phase = _IDLE
    self._prev_dh = LaneChangeState.off
    self._virtual_applied = False
    self._prompt_t = 0.0
    self._dir = LaneChangeDirection.none
    self._hint_dir = 0
    self._id = ''
    self._was_on = False

  def update(self, sm, model_v2, dh_state) -> LaneChangeRequest:
    if self._controller_latched:
      self._prev_dh = dh_state
      return NO_REQUEST
    try:
      request = self._update(sm, model_v2, dh_state)
    except Exception:
      cloudlog.exception("alc.controller_failed")
      self._controller_latched = True
      self._phase = _IDLE
      request = NO_REQUEST
    self._prev_dh = dh_state
    return request

  def _update(self, sm, model_v2, dh_state) -> LaneChangeRequest:
    now = float(self._clock())
    toggle = self._read_toggle()

    # Ownership is decided from the previous frame's request before anything else.
    if self._phase == _PENDING and dh_state == LaneChangeState.laneChangeStarting:
      if self._virtual_applied:
        self._phase = _OWNED
        self._log('start', '')
      else:
        self._phase = _IDLE
        self._virtual_applied = False

    if self._phase == _OWNED:
      return self._owned(sm, dh_state, toggle, now, model_v2)

    if self._phase == _PENDING:
      request = self._pending(sm, model_v2, dh_state, toggle, now)
      if toggle is not True:
        self._was_on = False
      return request

    # IDLE
    if toggle is not True:
      self._was_on = False
      return NO_REQUEST
    if not self._was_on:
      self._was_on = True
      advisor = self._ensure_advisor()
      if advisor is not None:
        advisor.reset(now)
    if dh_state != LaneChangeState.off:
      return NO_REQUEST
    if not self._car_ok(sm) or not self._driver_idle(sm):
      return NO_REQUEST
    proposal = self._advise(sm, model_v2, now)
    if proposal is None or not proposal.start_ok or proposal.direction == 0:
      return NO_REQUEST
    if self._target_blind(sm, proposal.direction):
      return NO_REQUEST
    advisor = self._advisor
    if advisor is not None:
      advisor.on_prompt(proposal, now)
    self._phase = _PENDING
    self._prompt_t = now
    self._hint_dir = proposal.direction
    self._dir = _lc_direction(proposal.direction)
    self._id = proposal.maneuver_id
    self._virtual_applied = self._blinkers_clear(sm)
    self._log('prompt', '', proposal)
    return LaneChangeRequest(self._dir, nudgeless=False)

  def _pending(self, sm, model_v2, dh_state, toggle, now) -> LaneChangeRequest:
    reason = self._pending_cancel_reason(sm, model_v2, dh_state, toggle, now)
    if reason:
      self._phase = _IDLE
      self._virtual_applied = False
      self._log('cancel', reason)
      return NO_REQUEST
    proposal = self._advise(sm, model_v2, now)
    if proposal is None:
      self._phase = _IDLE
      self._virtual_applied = False
      self._log('cancel', 'advisor')
      return NO_REQUEST
    if (not proposal.keep_ok) or proposal.direction != self._hint_dir or proposal.maneuver_id != self._id:
      self._phase = _IDLE
      self._virtual_applied = False
      self._log('cancel', proposal.reason or 'keep')
      return NO_REQUEST
    nudgeless = (
      (now - self._prompt_t) >= SIGNAL_MIN_S
      and proposal.nudgeless_ok
      and not self._target_blind(sm, self._hint_dir)
    )
    self._virtual_applied = self._blinkers_clear(sm)
    return LaneChangeRequest(self._dir, nudgeless=nudgeless)

  def _owned(self, sm, dh_state, toggle, now, model_v2) -> LaneChangeRequest:
    if dh_state != LaneChangeState.laneChangeStarting:
      self._phase = _IDLE
      self._virtual_applied = False
      self._log('done', '')
      # Keep advisor trackers continuous; ignore the result.
      self._advise(sm, model_v2, now)
      return NO_REQUEST
    reason = self._owned_cancel_reason(sm, toggle)
    # Advisor exceptions must not block a driver cancel.
    self._advise(sm, model_v2, now)
    if reason:
      self._phase = _IDLE
      self._virtual_applied = False
      self._log('abort', reason)
      return LaneChangeRequest(abort=True)
    return NO_REQUEST

  def _pending_cancel_reason(self, sm, model_v2, dh_state, toggle, now) -> str:
    if toggle is not True:
      return 'toggle'
    if dh_state == LaneChangeState.off and self._prev_dh == LaneChangeState.preLaneChange:
      return 'dh_off'
    if now - self._prompt_t >= PENDING_TIMEOUT_S and dh_state != LaneChangeState.laneChangeStarting:
      return 'timeout'
    try:
      cs = sm['carState']
      cc = sm['carControl']
    except (KeyError, TypeError, AttributeError):
      return 'car'
    if bool(getattr(cs, 'leftBlinker', False)) or bool(getattr(cs, 'rightBlinker', False)):
      return 'blinker'
    if self._opposite_torque(cs):
      return 'torque'
    if bool(getattr(cs, 'brakePressed', False)) or bool(getattr(cs, 'standstill', False)):
      return 'driver'
    if not bool(getattr(cc, 'enabled', False)) or not bool(getattr(cc, 'latActive', False)):
      return 'lat'
    if not self._car_state_ok(sm):
      return 'car'
    if not bsm_available(self._CP):
      return 'bsm'
    return ''

  def _owned_cancel_reason(self, sm, toggle) -> str:
    # Toggle read error continues the change. Only an explicit OFF aborts.
    if toggle is False:
      return 'toggle'
    try:
      cs = sm['carState']
    except (KeyError, TypeError, AttributeError):
      return ''
    if self._opposite_blinker(cs):
      return 'blinker'
    if self._opposite_torque(cs):
      return 'torque'
    return ''

  def _read_toggle(self):
    try:
      return bool(self._params.get_bool(TOGGLE_PARAM))
    except Exception:
      return None

  def _ensure_advisor(self):
    if self._advisor_latched:
      return None
    if self._advisor is not None:
      return self._advisor
    try:
      if self._loader is not None:
        self._advisor = self._loader()
      else:
        module = importlib.import_module(ADVISOR_MODULE)
        self._advisor = module.create_advisor(self._CP, self._params)
    except Exception:
      if not self._load_failed_logged:
        cloudlog.exception("alc.load_failed")
        self._load_failed_logged = True
      self._advisor_latched = True
      self._advisor = None
    return self._advisor

  def _advise(self, sm, model_v2, now) -> LaneChangeProposal | None:
    advisor = self._ensure_advisor()
    if advisor is None:
      return None
    try:
      return advisor.evaluate(sm, model_v2, now)
    except Exception:
      cloudlog.exception("alc.advisor_failed")
      self._advisor_latched = True
      self._advisor = None
      return None

  def _car_ok(self, sm) -> bool:
    if not bsm_available(self._CP) or not self._car_state_ok(sm):
      return False
    try:
      cs = sm['carState']
      cc = sm['carControl']
    except (KeyError, TypeError, AttributeError):
      return False
    if not bool(getattr(cc, 'enabled', False)) or not bool(getattr(cc, 'latActive', False)):
      return False
    try:
      return float(cs.vEgo) >= LANE_CHANGE_SPEED_MIN
    except (TypeError, ValueError, AttributeError):
      return False

  def _car_state_ok(self, sm) -> bool:
    try:
      if not (sm.alive['carState'] and sm.valid['carState']):
        return False
      return bool(getattr(sm['carState'], 'canValid', True))
    except (KeyError, TypeError, AttributeError):
      return False

  def _driver_idle(self, sm) -> bool:
    try:
      cs = sm['carState']
    except (KeyError, TypeError, AttributeError):
      return False
    if bool(getattr(cs, 'leftBlinker', False)) or bool(getattr(cs, 'rightBlinker', False)):
      return False
    if bool(getattr(cs, 'steeringPressed', False)) or bool(getattr(cs, 'brakePressed', False)):
      return False
    return not bool(getattr(cs, 'standstill', False))

  def _blinkers_clear(self, sm) -> bool:
    try:
      cs = sm['carState']
    except (KeyError, TypeError, AttributeError):
      return False
    return not (bool(getattr(cs, 'leftBlinker', False)) or bool(getattr(cs, 'rightBlinker', False)))

  def _target_blind(self, sm, hint_dir: int) -> bool:
    try:
      cs = sm['carState']
    except (KeyError, TypeError, AttributeError):
      return True
    if hint_dir < 0:
      return bool(getattr(cs, 'leftBlindspot', False))
    return bool(getattr(cs, 'rightBlindspot', False))

  def _opposite_torque(self, cs) -> bool:
    if not bool(getattr(cs, 'steeringPressed', False)):
      return False
    try:
      torque = float(getattr(cs, 'steeringTorque', 0.0) or 0.0)
    except (TypeError, ValueError):
      return False
    return (self._dir == LaneChangeDirection.left and torque < 0) or (self._dir == LaneChangeDirection.right and torque > 0)

  def _opposite_blinker(self, cs) -> bool:
    left = bool(getattr(cs, 'leftBlinker', False))
    right = bool(getattr(cs, 'rightBlinker', False))
    return (self._dir == LaneChangeDirection.left and right) or (self._dir == LaneChangeDirection.right and left)

  def _log(self, phase: str, reason: str, proposal: LaneChangeProposal | None = None) -> None:
    dist = None if proposal is None else proposal.distance_m
    cloudlog.event(
      'nav_alc',
      phase=phase,
      reason=reason,
      dir=int(self._hint_dir),
      d_m=None if dist is None else int(round(float(dist) / 10.0) * 10),
    )
