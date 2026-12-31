"""Closed-loop ALC on synthetic Kakao routes. No real coordinates or place names."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.auto_lane_change_controller import AutoLaneChangeController
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.lane_change_request import NO_REQUEST
from openpilot.selfdrive.navigation.auto_lane_change import NavLaneChangeAdvisor
from openpilot.selfdrive.navigation.kakao_directions import kakao_response_to_steps
from openpilot.selfdrive.navigation.navd import RouteEngine
from openpilot.selfdrive.navigation.tests.alc_fixtures import (
  CarSide, Clock, NavSide, Params, car_params, gps, left_turn_model, route_msg,
)
from openpilot.selfdrive.navigation.tests.test_lane_hint_e2e import (
  REVIEWED_ROUTE_SHAPE, _StaticRouting, _last_builders, _sample_path, guides_on_line,
)

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
_V_EGO = 100.0 / 3.6


def drive_alc(spec, *, alc=True, v_ego=_V_EGO, car=None, hook=None, gps_fix=True, lat_offset_m=0.0):
  steps = kakao_response_to_steps(guides_on_line(spec))
  params = Params(AutoLaneChangeEnabled=alc)
  pm = MagicMock()
  engine = RouteEngine(MagicMock(), pm, params=params, routing=_StaticRouting(steps))
  engine.last_position = tuple(steps[0]['geometry']['coordinates'][0])
  engine.last_bearing = 90.0
  engine.calculate_route((engine.last_position[0] + 0.01, engine.last_position[1]))
  assert engine.route is not None
  path = np.concatenate(engine.route_geometry)
  route_pts = [(float(p[0]), float(p[1])) for p in path]
  clock = Clock(5000.0)
  nav = NavSide(clock)
  nav.publish('navRoute', route_msg(route_pts), t=clock.t)
  car_side = car if car is not None else CarSide(v_ego=v_ego)
  car_side.car.vEgo = v_ego
  loads = {'n': 0}

  def loader():
    loads['n'] += 1
    adv = NavLaneChangeAdvisor(car_params(), params, nav_sm_factory=lambda: nav)
    adv.reset(clock.t)
    return adv

  ctl = AutoLaneChangeController(car_params(), params, loader=loader, clock=clock)
  dh = DesireHelper()
  # Left edge close enough that a left-turn change can still be offered.
  model = left_turn_model()
  frames_per = max(1, int(round(20.0 / v_ego / DT_MDL)))
  records = []
  changing_since = None
  lat = lat_offset_m / 111195.0
  for lon, lat0, progress in _sample_path(path):
    engine.last_position = (lon, lat0)
    engine.send_instruction()
    instr, hint = _last_builders(pm)
    if instr is None or hint is None:
      continue
    mans = list(instr.navInstruction.allManeuvers)
    target_type = ''
    target_d = None
    if mans:
      from openpilot.selfdrive.navigation.lane_hint_target import select_lane_hint_index
      idx = select_lane_hint_index(mans)
      if idx is not None:
        target_type = mans[idx].type
        target_d = float(mans[idx].distance)
    for i in range(frames_per):
      nav.publish('navInstruction', instr.navInstruction, t=clock.t if i == 0 else nav.logMonoTime['navInstruction'] * 1e-9)
      nav.publish('navLaneHintContext', hint.navLaneHintContext, t=clock.t if i == 0 else nav.logMonoTime['navLaneHintContext'] * 1e-9)
      # GPS must stay fresh between 20 m samples; at 12 m/s a sample is longer than 1.5 s.
      nav.publish('gpsLocation', gps(lon, lat0 + lat, has_fix=gps_fix), t=clock.t)
      if i == 0:
        nav.publish('navRoute', route_msg(route_pts), t=clock.t)
      if hook is not None:
        hook(clock.t, changing_since, car_side, dh, params)
      req = ctl.update(car_side, model, dh.lane_change_state)
      prob = 0.0
      if dh.lane_change_state == LaneChangeState.laneChangeStarting:
        if changing_since is None:
          changing_since = clock.t
        if clock.t - changing_since < 3.0:
          prob = 1.0
      else:
        changing_since = None
      dh.update(car_side.car, car_side.control.latActive, prob, req)
      records.append({
        't': clock.t,
        'progress': progress,
        'target_type': target_type,
        'target_d': target_d,
        'state': dh.lane_change_state,
        'desire': dh.desire,
        'request': req,
        'leftBlinker': car_side.car.leftBlinker,
        'rightBlinker': car_side.car.rightBlinker,
      })
      clock.advance(DT_MDL)
  return records, loads


def _episodes(records, desire):
  out = []
  start = None
  for i, rec in enumerate(records):
    on = rec['desire'] == desire
    if on and start is None:
      start = i
    elif not on and start is not None:
      out.append((start, i - 1))
      start = None
  if start is not None:
    out.append((start, len(records) - 1))
  return out


class TestAutoLaneChangeE2E:
  def test_off_no_desire_on_exit_route(self):
    records, loads = drive_alc(REVIEWED_ROUTE_SHAPE, alc=False)
    assert records
    assert loads['n'] == 0
    assert all(r['desire'] == log.Desire.none for r in records)
    assert all(r['request'] == NO_REQUEST for r in records)

  def test_on_single_right_change_at_exit(self):
    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True)
    right = _episodes(records, log.Desire.laneChangeRight)
    exit_right = [(a, b) for a, b in right if records[a]['target_type'] == 'off ramp']
    assert len(exit_right) == 1
    start, _ = exit_right[0]
    rec = records[start]
    assert rec['target_d'] is not None and 222.0 <= rec['target_d'] <= 500.0
    first_req = next(
      i for i, r in enumerate(records)
      if r['request'].direction == LaneChangeDirection.right and r['target_type'] == 'off ramp'
    )
    assert records[start]['t'] - records[first_req]['t'] >= 2.0 - 1e-6
    # Later right turns on this route may also request one change; the exit itself is a single right change.
    assert all(records[a]['target_type'] in ('off ramp', 'turn') for a, _ in right)

  def test_on_turn_route_requests_in_window(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 800, 'guidance': '직진'},
      {'type': 2, 'dist': 200, 'guidance': '우회전'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, _ = drive_alc(spec, alc=True, v_ego=12.0)
    right = _episodes(records, log.Desire.laneChangeRight)
    assert len(right) == 1
    start, _ = right[0]
    d = records[start]['target_d']
    assert d is not None and 150.0 < d <= 300.0

  def test_on_roundabout_never_requests(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 600, 'guidance': '직진'},
      {'type': 72, 'dist': 200, 'guidance': '회전'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, _ = drive_alc(spec, alc=True, v_ego=12.0)
    assert all(r['request'] == NO_REQUEST for r in records)

  def test_on_blindspot_blocks_then_times_out(self):
    car = CarSide(v_ego=_V_EGO)
    car.car.rightBlindspot = True
    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, car=car)
    # Right blind spot blocks the exit. A later left turn is a different side and may still start.
    assert all(
      not (r['state'] == LaneChangeState.laneChangeStarting and r['target_type'] == 'off ramp')
      for r in records
    )

  def test_real_carstate_never_shows_blinker(self):
    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True)
    assert any(r['desire'] == log.Desire.laneChangeRight for r in records)
    assert all(r['leftBlinker'] is False and r['rightBlinker'] is False for r in records)

  def test_on_driver_opposite_torque_aborts(self):
    def hook(t, changing_since, car, dh, params):
      if changing_since is not None and t - changing_since >= 1.0:
        car.car.steeringPressed = True
        car.car.steeringTorque = 1.0

    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, hook=hook)
    right = _episodes(records, log.Desire.laneChangeRight)
    assert len(right) == 1
    assert any(r['request'].abort for r in records)

  def test_on_opposite_real_blinker_aborts(self):
    def hook(t, changing_since, car, dh, params):
      if changing_since is not None and t - changing_since >= 0.2:
        car.car.leftBlinker = True

    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, hook=hook)
    assert any(r['request'].abort for r in records)

  def test_on_toggle_off_mid_change_aborts(self):
    def hook(t, changing_since, car, dh, params):
      if changing_since is not None and t - changing_since >= 0.2:
        params.store['AutoLaneChangeEnabled'] = False

    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, hook=hook)
    assert any(r['request'].abort for r in records)

  def test_on_blindspot_mid_change_no_abort(self):
    def hook(t, changing_since, car, dh, params):
      if changing_since is not None and t - changing_since >= 0.2:
        car.car.rightBlindspot = True

    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, hook=hook)
    assert not any(r['request'].abort for r in records)
    assert any(r['desire'] == log.Desire.laneChangeRight for r in records)

  def test_on_gps_stall_never_prompts(self):
    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, gps_fix=False)
    assert all(r['request'].direction == 0 for r in records)

  def test_on_off_route_blocks(self):
    records, _ = drive_alc(REVIEWED_ROUTE_SHAPE, alc=True, lat_offset_m=20.0)
    assert all(r['desire'] == log.Desire.none for r in records)
