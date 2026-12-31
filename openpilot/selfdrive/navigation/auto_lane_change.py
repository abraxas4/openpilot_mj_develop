"""Opt-in auto lane change from a nav lane-maneuver hint.

Default and boot OFF. Motorway only in this version: Mapbox never sets
isMotorway, so ALC does not fire on Mapbox routes. Turns never drive ALC.
The virtual blinker is local to DesireHelper and never commands the real lamps.

AutoLaneChangeEnabled is read every modeld frame so the toggle stops a change
promptly. GEN, USE and destination use a <=1 s cache.
"""
from __future__ import annotations

import collections
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN
from openpilot.selfdrive.controls.lib.lane_change_request import (
  NO_REQUEST, LaneChangeRequest, LaneChangeRequestSource,
)
from openpilot.selfdrive.navigation.lane_hint_target import (
  is_lane_change_maneuver, maneuver_direction, select_lane_hint_index,
)
from openpilot.selfdrive.ui.onroad.lane_change_hint import HintStage, ManeuverKind, NavLaneAdvisor

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

AUTO_LC_MOTORWAY_ONLY = True
AUTO_LC_MIN_REMAINING_M = 100.0
AUTO_LC_LEAD_TIME_S = 8.0
AUTO_LC_SIGNAL_S = 2.0
AUTO_LC_START_TIMEOUT_S = 6.0
NAV_STALE_S = 2.5
PARAM_CACHE_S = 1.0
ADJ_IDX = 9  # X_IDXS[9] ≈ 15.2 m ahead

_IDLE = 'idle'
_SIGNALING = 'signaling'
_REQUESTING = 'requesting'
_CHANGING = 'changing'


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


def adjacent_lane_available(m, direction) -> bool:
  """Heuristic: outer line looks like a lane and the road edge is beyond it."""
  try:
    s = -1.0 if direction < 0 else 1.0
    inner, outer, edge = (1, 0, 0) if direction < 0 else (2, 3, 1)
    if m.laneLineProbs[inner] < 0.5 or m.laneLineProbs[outer] < 0.5:
      return False
    y_in = s * m.laneLines[inner].y[ADJ_IDX]
    y_out = s * m.laneLines[outer].y[ADJ_IDX]
    w = y_out - y_in
    if not (2.8 <= w <= 4.2):
      return False
    if m.roadEdgeStds[edge] > 1.0:
      return False
    return s * m.roadEdges[edge].y[ADJ_IDX] - y_in >= w + 1.0
  except (AttributeError, IndexError, TypeError):
    return False


def _lc_direction(hint_direction: int):
  if hint_direction < 0:
    return LaneChangeDirection.left
  if hint_direction > 0:
    return LaneChangeDirection.right
  return LaneChangeDirection.none


class _CachedParams:
  """GEN/USE/destination refresh at 1 Hz. AutoLaneChangeEnabled is read every call."""

  def __init__(self, params):
    self._params = params
    self._last = -1e9
    self._assist = False
    self._gen = False
    self._dest = None
    self._manual = None
    self.alc = False

  def refresh(self, now: float) -> None:
    self.alc = bool(self._params.get_bool('AutoLaneChangeEnabled'))
    if now - self._last >= PARAM_CACHE_S:
      self._assist = bool(self._params.get_bool('NavLateralAssistEnabled'))
      self._gen = bool(self._params.get_bool('NavigationEnabled'))
      self._dest = self._params.get('NavDestination')
      self._manual = self._params.get('NavLaneHintManual')
      self._last = now

  def get(self, key):
    if key == 'NavDestination':
      return self._dest
    if key == 'NavLaneHintManual':
      return self._manual
    return self._params.get(key)

  def get_bool(self, key):
    if key == 'NavLateralAssistEnabled':
      return self._assist
    if key == 'NavigationEnabled':
      return self._gen
    if key == 'AutoLaneChangeEnabled':
      return self.alc
    return bool(self._params.get_bool(key))

  def put(self, key, value, block=True):
    return self._params.put(key, value, block=block)


class NavAutoLaneChange(LaneChangeRequestSource):
  def __init__(self, CP, params):
    self._CP = CP
    self._params = _CachedParams(params)
    self._advisor = None
    self._phase = _IDLE
    self._t = 0.0
    self._t0 = 0.0
    self._fire_t = 0.0
    self._dir = LaneChangeDirection.none
    self._hint_dir = 0
    self._id = ''
    self._done = collections.deque(maxlen=64)
    self._abort_sent = False
    self._last_nav_t = None
    self._last_nav_d = None
    self._last_nav_id = ''
    self._nav_progress_ok = False
    self._shadow_ids = set()

  def _get_advisor(self, sm) -> NavLaneAdvisor:
    if self._advisor is None:
      self._advisor = NavLaneAdvisor(params=self._params, sm=sm, auto_record=False)
    else:
      self._advisor._sm = sm
      self._advisor._params = self._params
    return self._advisor

  def update(self, sm, model_v2, lane_change_state) -> LaneChangeRequest:
    self._t += DT_MDL
    try:
      self._params.refresh(self._t)
      return self._update(sm, model_v2, lane_change_state)
    except Exception:
      cloudlog.exception("nav_alc.update_failed")
      if self._phase == _CHANGING or lane_change_state == LaneChangeState.laneChangeStarting:
        self._phase = _IDLE
        return LaneChangeRequest(abort=True)
      self._phase = _IDLE
      return NO_REQUEST

  def _update(self, sm, model_v2, lane_change_state) -> LaneChangeRequest:
    if self._phase == _CHANGING:
      return self._changing(sm, lane_change_state)

    if self._phase in (_SIGNALING, _REQUESTING):
      if self._should_abort_or_cancel(sm, lane_change_state, changing=False):
        self._phase = _IDLE
        return NO_REQUEST
      if self._t - self._fire_t >= AUTO_LC_START_TIMEOUT_S and lane_change_state != LaneChangeState.laneChangeStarting:
        self._phase = _IDLE
        return NO_REQUEST
      if lane_change_state == LaneChangeState.laneChangeStarting:
        self._phase = _CHANGING
        return NO_REQUEST
      if self._phase == _SIGNALING and self._t - self._t0 >= AUTO_LC_SIGNAL_S:
        self._phase = _REQUESTING
      if self._phase == _SIGNALING:
        return LaneChangeRequest(self._dir, nudgeless=False)
      nudgeless = adjacent_lane_available(model_v2, self._hint_dir)
      return LaneChangeRequest(self._dir, nudgeless=nudgeless)

    # IDLE
    if lane_change_state == LaneChangeState.laneChangeStarting:
      return NO_REQUEST
    gate = self._gates(sm, model_v2, lane_change_state)
    if not self._params.alc:
      self._maybe_shadow(sm, model_v2, gate)
      return NO_REQUEST
    if not gate['ok']:
      return NO_REQUEST
    self._done.append(gate['maneuver_id'])
    self._phase = _SIGNALING
    self._t0 = self._t
    self._fire_t = self._t
    self._dir = _lc_direction(gate['direction'])
    self._hint_dir = gate['direction']
    self._id = gate['maneuver_id']
    self._abort_sent = False
    return LaneChangeRequest(self._dir, nudgeless=False)

  def _changing(self, sm, lane_change_state) -> LaneChangeRequest:
    if lane_change_state != LaneChangeState.laneChangeStarting:
      self._phase = _IDLE
      return NO_REQUEST
    if self._should_abort_or_cancel(sm, lane_change_state, changing=True):
      self._phase = _IDLE
      return LaneChangeRequest(abort=True)
    return NO_REQUEST

  def _should_abort_or_cancel(self, sm, lane_change_state, *, changing: bool) -> bool:
    if not self._params.alc:
      return True
    try:
      cs = sm['carState']
      cc = sm['carControl']
    except (KeyError, TypeError, AttributeError):
      return True
    left = bool(getattr(cs, 'leftBlinker', False))
    right = bool(getattr(cs, 'rightBlinker', False))
    if changing:
      opposite = (self._dir == LaneChangeDirection.left and right) or (self._dir == LaneChangeDirection.right and left)
      if opposite:
        return True
    elif left or right:
      return True
    torque = float(getattr(cs, 'steeringTorque', 0.0) or 0.0)
    pressed = bool(getattr(cs, 'steeringPressed', False))
    # Same sign convention as desire_helper: left wants torque > 0.
    opposite_torque = pressed and (
      (self._dir == LaneChangeDirection.left and torque < 0) or
      (self._dir == LaneChangeDirection.right and torque > 0)
    )
    if opposite_torque:
      return True
    if not bool(getattr(cc, 'enabled', False)) or not bool(getattr(cc, 'latActive', False)):
      return True
    blind = bool(getattr(cs, 'leftBlindspot', False)) if self._dir == LaneChangeDirection.left else bool(getattr(cs, 'rightBlindspot', False))
    if changing and blind:
      return True
    if not changing:
      # Id, stage, distance window, nav freshness.
      gate = self._gates(sm, None, lane_change_state, check_lane=False, check_model=False)
      if gate.get('maneuver_id') != self._id or gate.get('direction') != self._hint_dir:
        return True
      if not gate.get('stage_ok') or not gate.get('window_ok') or not gate.get('nav_ok'):
        return True
    return False

  def _note_nav(self, sm, maneuver_id, distance) -> None:
    updated = False
    try:
      updated = bool(sm.updated['navInstruction'])
    except (KeyError, TypeError, AttributeError):
      updated = False
    if updated:
      if self._last_nav_id == maneuver_id and self._last_nav_d is not None and distance is not None:
        self._nav_progress_ok = distance < self._last_nav_d
      else:
        self._nav_progress_ok = False
      self._last_nav_t = self._t
      self._last_nav_d = distance
      self._last_nav_id = maneuver_id
    if self._last_nav_t is None or (self._t - self._last_nav_t) > NAV_STALE_S:
      self._nav_progress_ok = False

  def _gates(self, sm, model_v2, lane_change_state, *, check_lane=True, check_model=True) -> dict:
    fail = {'ok': False, 'reason': 'gate', 'direction': 0, 'maneuver_id': '', 'distance': None,
            'stage_ok': False, 'window_ok': False, 'nav_ok': False}
    if not bsm_available(self._CP):
      fail['reason'] = 'bsm'
      return fail
    advisor = self._get_advisor(sm)
    state = advisor.state()
    fail['direction'] = int(state.direction)
    fail['maneuver_id'] = state.maneuver_id
    fail['distance'] = state.distance_m
    if state.kind is not ManeuverKind.lane or state.stage != HintStage.large or state.direction == 0:
      fail['reason'] = 'hint'
      fail['stage_ok'] = state.stage == HintStage.large
      return fail
    fail['stage_ok'] = True

    try:
      instruction = sm['navInstruction']
      mans = list(getattr(instruction, 'allManeuvers', None) or [])
    except (KeyError, TypeError, AttributeError):
      fail['reason'] = 'nav'
      return fail
    idx = select_lane_hint_index(mans) if mans else None
    if idx is None:
      fail['reason'] = 'target'
      return fail
    target = mans[idx]
    if not is_lane_change_maneuver(getattr(target, 'type', '')):
      fail['reason'] = 'not_lane'
      return fail
    if maneuver_direction(getattr(target, 'type', ''), getattr(target, 'modifier', '')) != state.direction:
      fail['reason'] = 'direction'
      return fail

    try:
      if not sm.valid['navLaneHintContext']:
        fail['reason'] = 'context'
        return fail
      ctx = sm['navLaneHintContext']
    except (KeyError, TypeError, AttributeError):
      fail['reason'] = 'context'
      return fail
    mid = str(getattr(ctx, 'maneuverId', '') or '')
    if not mid or mid != state.maneuver_id:
      fail['reason'] = 'id'
      return fail
    # The active id is added to the done set when the virtual blinker starts.
    # Only a new fire is blocked by that set; an in-progress change keeps the id.
    if self._phase == _IDLE and mid in self._done:
      fail['reason'] = 'id'
      return fail
    if AUTO_LC_MOTORWAY_ONLY and not bool(getattr(ctx, 'isMotorway', False)):
      fail['reason'] = 'motorway'
      return fail

    try:
      cs = sm['carState']
      v_ego = float(cs.vEgo)
    except (KeyError, TypeError, AttributeError, ValueError):
      fail['reason'] = 'car'
      return fail
    window = max(AUTO_LC_MIN_REMAINING_M, v_ego * AUTO_LC_LEAD_TIME_S)
    dist = state.distance_m
    fail['window_ok'] = dist is not None and dist >= window
    if not fail['window_ok']:
      fail['reason'] = 'window'
      return fail

    self._note_nav(sm, mid, dist)
    nav_fresh = self._last_nav_t is not None and (self._t - self._last_nav_t) <= NAV_STALE_S
    fail['nav_ok'] = nav_fresh and self._nav_progress_ok
    if not fail['nav_ok']:
      fail['reason'] = 'nav_stale'
      return fail

    if check_lane:
      try:
        cc = sm['carControl']
      except (KeyError, TypeError, AttributeError):
        fail['reason'] = 'control'
        return fail
      if not bool(getattr(cc, 'enabled', False)) or not bool(getattr(cc, 'latActive', False)):
        fail['reason'] = 'lat'
        return fail
      if v_ego < LANE_CHANGE_SPEED_MIN:
        fail['reason'] = 'speed'
        return fail
      if bool(getattr(cs, 'leftBlinker', False)) or bool(getattr(cs, 'rightBlinker', False)):
        fail['reason'] = 'blinker'
        return fail
      if bool(getattr(cs, 'steeringPressed', False)) or bool(getattr(cs, 'brakePressed', False)) or bool(getattr(cs, 'standstill', False)):
        fail['reason'] = 'driver'
        return fail
      blind = bool(getattr(cs, 'leftBlindspot', False)) if state.direction < 0 else bool(getattr(cs, 'rightBlindspot', False))
      if blind:
        fail['reason'] = 'blindspot'
        return fail
      if lane_change_state != LaneChangeState.off:
        fail['reason'] = 'dh'
        return fail
      if check_model and not adjacent_lane_available(model_v2, state.direction):
        fail['reason'] = 'lane'
        return fail

    fail['ok'] = True
    fail['reason'] = ''
    return fail

  def _maybe_shadow(self, sm, model_v2, gate: dict) -> None:
    if not bsm_available(self._CP):
      return
    if not (self._params.get_bool('NavigationEnabled') and self._params.get_bool('NavLateralAssistEnabled')
            and self._params.get('NavDestination') is not None):
      return
    mid = gate.get('maneuver_id') or ''
    if not mid or mid in self._shadow_ids:
      return
    # Wait until the hint is a large lane maneuver so one log covers the decision.
    # nav_stale on the first sample is transient: the progress gate needs two updates.
    if gate.get('reason') in ('hint', 'nav', 'target', 'not_lane', 'bsm', 'id', 'nav_stale'):
      return
    self._shadow_ids.add(mid)
    kind = 'shadow_fire' if gate.get('ok') else 'blocked'
    dist = gate.get('distance')
    v_kph = None
    try:
      v_kph = round(float(sm['carState'].vEgo) * 3.6)
    except (KeyError, TypeError, AttributeError, ValueError):
      v_kph = None
    motorway = False
    try:
      motorway = bool(getattr(sm['navLaneHintContext'], 'isMotorway', False))
    except (KeyError, TypeError, AttributeError):
      motorway = False
    lane_w = edge_gap = None
    probs = None
    try:
      direction = int(gate.get('direction') or 0)
      s = -1.0 if direction < 0 else 1.0
      inner, outer, edge = (1, 0, 0) if direction < 0 else (2, 3, 1)
      y_in = s * model_v2.laneLines[inner].y[ADJ_IDX]
      y_out = s * model_v2.laneLines[outer].y[ADJ_IDX]
      lane_w = round(y_out - y_in, 2)
      edge_gap = round(s * model_v2.roadEdges[edge].y[ADJ_IDX] - y_out, 2)
      probs = [round(float(model_v2.laneLineProbs[i]), 2) for i in range(4)]
    except (AttributeError, IndexError, TypeError):
      pass
    cloudlog.event(
      'nav_alc',
      kind=kind,
      reason=gate.get('reason') or '',
      dir=int(gate.get('direction') or 0),
      d_m=None if dist is None else int(round(float(dist) / 10.0) * 10),
      v_kph=v_kph,
      motorway=motorway,
      lane_w=lane_w,
      edge_gap=edge_gap,
      probs=probs,
    )


def model_stub(lane_y=(-5.25, -1.75, 1.75, 5.25), edge_y=(-9.0, 9.0), probs=(0.9, 0.9, 0.9, 0.9), edge_std=(0.2, 0.2)):
  """Synthetic modelV2 for tests. y > 0 is right."""
  n = 33
  lines = [SimpleNamespace(y=[y] * n) for y in lane_y]
  edges = [SimpleNamespace(y=[y] * n) for y in edge_y]
  return SimpleNamespace(
    laneLines=lines,
    laneLineProbs=list(probs),
    roadEdges=edges,
    roadEdgeStds=list(edge_std),
  )
