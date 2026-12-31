"""Closed-loop auto lane change on synthetic Kakao routes. No real coordinates or place names."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.lane_change_request import NO_REQUEST
from openpilot.selfdrive.navigation.auto_lane_change import NavAutoLaneChange, model_stub
from openpilot.selfdrive.navigation.kakao_directions import kakao_response_to_steps
from openpilot.selfdrive.navigation.navd import RouteEngine
from openpilot.selfdrive.navigation.tests.test_lane_hint_e2e import (
  REVIEWED_ROUTE_SHAPE, _StaticRouting, _last_builders, _sample_path, guides_on_line,
)

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

_V_EGO = 100.0 / 3.6  # 222 m window at the 8 s lead time


class _Params:
  def __init__(self, alc):
    self.store = {
      'AutoLaneChangeEnabled': alc,
      'NavLateralAssistEnabled': True,
      'NavigationEnabled': True,
      'NavDestination': {'latitude': 0.0, 'longitude': 0.02},
      'NavLaneHintManual': None,
    }

  def get(self, key):
    return self.store.get(key)

  def get_bool(self, key):
    return bool(self.store.get(key, False))

  def put(self, key, value, block=True):
    self.store[key] = value


class _SM:
  def __init__(self, car, control):
    self.car = car
    self.control = control
    self.instruction = None
    self.hint = None
    self.valid = {
      'navInstruction': False, 'navLaneHintContext': False, 'carState': True, 'carControl': True,
    }
    self.alive = {'navInstruction': False}
    self.updated = {'navInstruction': False}

  def set_msgs(self, instruction_builder, hint_builder, updated):
    self.instruction = instruction_builder.navInstruction
    self.hint = hint_builder.navLaneHintContext
    self.valid['navInstruction'] = bool(instruction_builder.valid)
    self.valid['navLaneHintContext'] = bool(hint_builder.valid)
    self.alive['navInstruction'] = bool(instruction_builder.valid)
    self.updated['navInstruction'] = updated

  def __getitem__(self, key):
    return {
      'navInstruction': self.instruction,
      'navLaneHintContext': self.hint,
      'carState': self.car,
      'carControl': self.control,
    }[key]


def _car():
  return SimpleNamespace(
    leftBlinker=False, rightBlinker=False, vEgo=_V_EGO, steeringPressed=False,
    steeringTorque=0.0, brakePressed=False, standstill=False,
    leftBlindspot=False, rightBlindspot=False,
  )


def drive_alc(spec, *, alc=True, car=None, torque_fn=None, blindspot_fn=None):
  steps = kakao_response_to_steps(guides_on_line(spec))
  params = _Params(alc)
  pm = MagicMock()
  engine = RouteEngine(MagicMock(), pm, params=params, routing=_StaticRouting(steps))
  engine.last_position = (steps[0]['geometry']['coordinates'][0][0], steps[0]['geometry']['coordinates'][0][1])
  engine.last_bearing = 90.0
  engine.calculate_route((engine.last_position[0] + 0.01, engine.last_position[1]))
  assert engine.route is not None
  path = np.concatenate(engine.route_geometry)
  car = car if car is not None else _car()
  control = SimpleNamespace(enabled=True, latActive=True)
  sm = _SM(car, control)
  cp = SimpleNamespace(brand='x', flags=0, enableBsm=True)
  source = NavAutoLaneChange(cp, params)
  dh = DesireHelper()
  model = model_stub()
  frames_per = max(1, int(round(20.0 / _V_EGO / DT_MDL)))
  records = []
  t = 0.0
  changing_since = None
  for lon, lat, progress in _sample_path(path):
    engine.last_position = (lon, lat)
    engine.send_instruction()
    instr, hint = _last_builders(pm)
    if instr is None or hint is None:
      continue
    mans = list(instr.navInstruction.allManeuvers)
    target_type = mans[0].type if mans else ''
    target_d = float(mans[0].distance) if mans else None
    if mans:
      from openpilot.selfdrive.navigation.lane_hint_target import select_lane_hint_index
      idx = select_lane_hint_index(mans)
      if idx is not None:
        target_type = mans[idx].type
        target_d = float(mans[idx].distance)
    for i in range(frames_per):
      sm.set_msgs(instr, hint, updated=(i == 0))
      if blindspot_fn is not None:
        blindspot_fn(car)
      if torque_fn is not None:
        torque_fn(t, changing_since, car, dh)
      req = source.update(sm, model, dh.lane_change_state)
      prob = 0.0
      if dh.lane_change_state == LaneChangeState.laneChangeStarting:
        if changing_since is None:
          changing_since = t
        if t - changing_since < 3.0:
          prob = 1.0
      else:
        changing_since = None
      dh.update(car, control.latActive, prob, req)
      records.append({
        't': t,
        'progress': progress,
        'target_type': target_type,
        'target_d': target_d,
        'state': dh.lane_change_state,
        'direction': dh.lane_change_direction,
        'desire': dh.desire,
        'request': req,
        'leftBlinker': car.leftBlinker,
        'rightBlinker': car.rightBlinker,
      })
      t += DT_MDL
  return records


def _desire_episodes(records, desire):
  episodes = []
  start = None
  for i, rec in enumerate(records):
    on = rec['desire'] == desire
    if on and start is None:
      start = i
    elif not on and start is not None:
      episodes.append((start, i - 1))
      start = None
  if start is not None:
    episodes.append((start, len(records) - 1))
  return episodes


class TestAutoLaneChangeE2E:
  def test_off_no_desire_on_exit_route(self):
    records = drive_alc(REVIEWED_ROUTE_SHAPE, alc=False)
    assert records
    assert all(r['desire'] == log.Desire.none for r in records)
    assert all(r['request'] == NO_REQUEST for r in records)

  def test_on_single_right_change_at_exit(self):
    records = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True)
    right = _desire_episodes(records, log.Desire.laneChangeRight)
    left = _desire_episodes(records, log.Desire.laneChangeLeft)
    assert len(right) == 1
    assert left == []
    start, _end = right[0]
    rec = records[start]
    assert rec['target_type'] == 'off ramp'
    assert rec['target_d'] is not None and 222.0 <= rec['target_d'] <= 500.0
    first_req = next(i for i, r in enumerate(records) if r['request'].direction == LaneChangeDirection.right)
    assert records[start]['t'] - records[first_req]['t'] >= 2.0 - 1e-6

  def test_on_turns_only_route_never_requests(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 1, 'dist': 200, 'guidance': '좌회전'},
      {'type': 2, 'dist': 200, 'guidance': '우회전'},
      {'type': 3, 'dist': 200, 'guidance': '유턴'},
      {'type': 23, 'dist': 200, 'guidance': '유턴'},
      {'type': 18, 'dist': 200, 'guidance': '오른쪽'},
      {'type': 26, 'dist': 200, 'guidance': '좌회전'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records = drive_alc(spec, alc=True)
    assert records
    assert all(r['request'] == NO_REQUEST for r in records)
    assert all(r['desire'] == log.Desire.none for r in records)

  def test_on_blindspot_blocks_then_times_out(self):
    def _blind(car):
      car.rightBlindspot = True

    records = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, blindspot_fn=_blind)
    assert all(r['state'] != LaneChangeState.laneChangeStarting for r in records)
    pre = [r for r in records if r['state'] == LaneChangeState.preLaneChange]
    if pre:
      assert pre[-1]['t'] - pre[0]['t'] <= 6.05
      after = [r for r in records if r['t'] > pre[-1]['t'] + 0.1]
      assert all(r['state'] != LaneChangeState.preLaneChange for r in after)

  def test_on_driver_opposite_torque_aborts(self):
    def _torque(t, changing_since, car, dh):
      if changing_since is not None and t - changing_since >= 1.0:
        car.steeringPressed = True
        car.steeringTorque = 1.0  # opposite a right change

    records = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, torque_fn=_torque)
    right = _desire_episodes(records, log.Desire.laneChangeRight)
    assert len(right) == 1
    start, end = right[0]
    assert records[end]['t'] - records[start]['t'] < 1.2
    after = records[end + 1:]
    assert all(r['desire'] != log.Desire.laneChangeRight for r in after)
    assert any(r['request'].abort for r in records)

  def test_real_carstate_never_shows_blinker(self):
    records = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True)
    assert any(r['desire'] == log.Desire.laneChangeRight for r in records)
    assert all(r['leftBlinker'] is False and r['rightBlinker'] is False for r in records)
