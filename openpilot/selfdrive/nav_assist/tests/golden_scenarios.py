"""Deterministic golden scenarios. Synthetic equator geometry only."""
from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.nav_assist.turn.assist import NavTurnAssist, cycle_work
from openpilot.selfdrive.nav_assist.routing.kakao import kakao_response_to_steps
from openpilot.selfdrive.nav_assist.tests.navd_engine import make_engine
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE, cumulative_distance
from openpilot.selfdrive.nav_assist.tests.test_auto_lane_change_e2e import drive_alc
from openpilot.selfdrive.nav_assist.tests.test_lane_hint_e2e import (
  REVIEWED_ROUTE_SHAPE, drive, guides_on_line,
)

_MODE = {'pass': 0, 'idle': 1, 'assist': 2}


class _Params:
  def __init__(self):
    self.enabled = True

  def get_bool(self, key):
    return self.enabled if key == 'NavTurnAssistEnabled' else False

  def get(self, key):
    if key == 'NavDestination':
      return {'latitude': 0.0, 'longitude': 0.02}
    return None


class _VM:
  sR = 14.5
  l = 2.885

  def calc_curvature(self, sa, u, roll):
    return sa / self.sR / self.l


class _SM:
  def __init__(self):
    self.valid = {
      'navInstruction': True, 'navRoute': True, 'modelV2': True,
      'gpsLocation': True, 'gpsLocationExternal': False,
    }
    self.alive = {'navInstruction': True}
    self.logMonoTime = {'carState': 0, 'navInstruction': 0, 'gpsLocation': 0}
    self.data = {}

  def __getitem__(self, key):
    return self.data[key]


def _ll(x, y):
  return SimpleNamespace(longitude=float(x) / METERS_PER_DEGREE, latitude=float(y) / METERS_PER_DEGREE)


def _poly(points, step=4.0):
  coords = []
  for (x0, y0), (x1, y1) in zip(points, points[1:]):
    dist = math.hypot(x1 - x0, y1 - y0)
    n = max(1, int(round(dist / step)))
    for i in range(n):
      t = i / n
      coords.append(_ll(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
  coords.append(_ll(points[-1][0], points[-1][1]))
  return coords


def _corner_route():
  return _poly([(0.0, 0.0), (80.0, 0.0), (80.0, -80.0)])


def _s_curve_route():
  pts = []
  for x in np.arange(0.0, 160.0, 4.0):
    pts.append((float(x), 8.0 * math.sin(x / 18.0)))
  return _poly(pts, step=4.0)


def _loop_route():
  pts = [(0.0, 0.0), (40.0, 0.0)]
  for a in np.linspace(-math.pi / 2, math.pi, 24):
    pts.append((40.0 + 18.0 * math.cos(a), -18.0 + 18.0 * math.sin(a)))
  pts.append((10.0, -36.0))
  return _poly(pts, step=4.0)


def _uturn_route():
  return _poly([(0.0, 0.0), (90.0, 0.0), (90.0, 8.0), (0.0, 8.0)])


def _pose_on(coords, s):
  xy = np.array([[c.longitude * METERS_PER_DEGREE, c.latitude * METERS_PER_DEGREE] for c in coords])
  seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
  cum = np.r_[0.0, np.cumsum(seg)]
  s = float(np.clip(s, 0.0, cum[-1]))
  x = float(np.interp(s, cum, xy[:, 0]))
  y = float(np.interp(s, cum, xy[:, 1]))
  i = int(np.searchsorted(cum, s, side='right') - 1)
  i = max(0, min(i, len(seg) - 1))
  bearing = math.degrees(math.atan2(xy[i + 1, 0] - xy[i, 0], xy[i + 1, 1] - xy[i, 1])) % 360.0
  return x, y, bearing, float(cum[-1])


def _drive_nta(coords, *, seconds, speed, start_s=0.0, stopped_s=0.0, stale_after=None,
               toggle_at=None, cancel_at=None, reroute=None, maneuver_s=80.0, modifier='right'):
  params = _Params()
  assist = NavTurnAssist(params, SimpleNamespace(brand='hyundai'))
  route = SimpleNamespace(coordinates=coords)
  rows = []
  n = int(seconds / DT_CTRL)
  t0 = 10.0
  for i in range(n):
    t = t0 + i * DT_CTRL
    moving_t = max(0.0, t - t0 - stopped_s)
    s = start_s + speed * moving_t
    if reroute is not None and t - t0 >= reroute[0]:
      route = SimpleNamespace(coordinates=reroute[1])
      coords = reroute[1]
    x, y, bearing, length = _pose_on(coords, min(s, length_or(coords)))
    v = 0.0 if (t - t0) < stopped_s else speed
    torque = 0.0
    pressed = False
    if cancel_at is not None and t - t0 >= cancel_at:
      torque = -180.0
      pressed = True
    if toggle_at is not None and t - t0 >= toggle_at:
      params.enabled = False
    gps_t = t
    if stale_after is not None and t - t0 >= stale_after:
      gps_t = t0 + stale_after - 2.0
    sm = _SM()
    sm.logMonoTime = {
      'carState': int(t * 1e9),
      'navInstruction': int(t * 1e9),
      'gpsLocation': int(gps_t * 1e9),
    }
    sm.data = {
      'navRoute': route,
      'navInstruction': SimpleNamespace(
        maneuverType='turn', maneuverModifier=modifier,
        maneuverDistance=max(0.0, maneuver_s - s),
      ),
      'modelV2': SimpleNamespace(meta=SimpleNamespace(laneChangeState='off', laneChangeDirection='none')),
      'gpsLocation': SimpleNamespace(
        longitude=x / METERS_PER_DEGREE, latitude=y / METERS_PER_DEGREE, hasFix=True,
        bearingDeg=bearing if v >= 2.0 else None, horizontalAccuracy=3.0, bearingAccuracyDeg=5.0,
      ),
    }
    cs = SimpleNamespace(
      vEgo=v, steeringTorque=torque, steeringPressed=pressed,
      steeringAngleDeg=0.0, steeringRateDeg=0.0,
    )
    k_out = assist.update(0.0, cs, sm, 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
    rows.append((
      float(k_out),
      _MODE.get(assist.debug.mode, 9),
      float(assist.debug.w),
      float(assist._est.s_est),
      float(assist._est.xtrack),
      int(bool(assist._est.available)),
      int(bool(assist._route.profile.ready)),
      int(bool(assist._route.profile.complete)),
      int(cycle_work()),
    ))
  arr = np.asarray(rows, dtype=np.float64)
  return {
    'k_out': arr[:, 0],
    'mode': arr[:, 1].astype(np.int16),
    'w': arr[:, 2],
    's_est': arr[:, 3],
    'xtrack': arr[:, 4],
    'available': arr[:, 5].astype(np.uint8),
    'ready': arr[:, 6].astype(np.uint8),
    'complete': arr[:, 7].astype(np.uint8),
    'work': arr[:, 8].astype(np.int32),
  }


def length_or(coords):
  xy = np.array([[c.longitude * METERS_PER_DEGREE, c.latitude * METERS_PER_DEGREE] for c in coords])
  return float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))))


def record_nta():
  corner = _corner_route()
  return {
    'nta_corner': _drive_nta(corner, seconds=28.0, speed=4.0),
    'nta_s_curve': _drive_nta(_s_curve_route(), seconds=16.0, speed=4.0, maneuver_s=40.0),
    'nta_ic_loop': _drive_nta(_loop_route(), seconds=20.0, speed=4.0, maneuver_s=40.0),
    'nta_uturn_stopped': _drive_nta(_uturn_route(), seconds=40.0, speed=3.0, stopped_s=1.5, maneuver_s=90.0, modifier='uturn'),
    'nta_reroute': _drive_nta(corner, seconds=22.0, speed=4.0, reroute=(8.0, _poly([(0.0, 0.0), (60.0, 0.0), (60.0, -40.0)]))),
    'nta_trn_toggle': _drive_nta(corner, seconds=24.0, speed=4.0, toggle_at=18.0),
    'nta_stale_gps': _drive_nta(corner, seconds=24.0, speed=4.0, stale_after=16.0),
    'nta_driver_cancel': _drive_nta(corner, seconds=24.0, speed=4.0, cancel_at=18.0),
  }


def record_alc():
  spec = [
    {'type': 100, 'dist': 0, 'guidance': '출발지'},
    {'type': 29, 'dist': 400, 'guidance': '직진'},
    {'type': 2, 'dist': 200, 'guidance': '우회전'},
    {'type': 101, 'dist': 80, 'guidance': '목적지'},
  ]
  events = []

  def _event(name, *args, **kwargs):
    events.append(str(name))

  with patch('openpilot.selfdrive.nav_assist.alc.nav_advisor.cloudlog.event', side_effect=_event):
    records, _loads = drive_alc(spec, alc=True, v_ego=12.0)
  direction = np.array([int(r['request'].direction) for r in records], dtype=np.int16)
  abort = np.array([int(bool(r['request'].abort)) for r in records], dtype=np.uint8)
  desire = np.array([int(r['desire']) for r in records], dtype=np.int16)
  return {
    'alc_turn': {
      'direction': direction,
      'abort': abort,
      'desire': desire,
      'events': np.asarray(events, dtype='U32'),
    },
  }


def record_hint():
  steps = kakao_response_to_steps(guides_on_line(REVIEWED_ROUTE_SHAPE))
  records, _store, _advisor = drive(steps)
  stage = np.array([int(r[2].value) for r in records], dtype=np.int16)
  direction = np.array([int(r[3]) for r in records], dtype=np.int16)
  text = np.array([r[4] for r in records], dtype='U64')
  maneuver = np.array([r[5] for r in records], dtype='U64')
  turn_spec = [
    {'type': 100, 'dist': 0, 'guidance': '출발지'},
    {'type': 29, 'dist': 200, 'guidance': '직진'},
    {'type': 1, 'dist': 300, 'guidance': '좌회전'},
    {'type': 101, 'dist': 80, 'guidance': '목적지'},
  ]
  turn_records, _store, _advisor = drive(kakao_response_to_steps(guides_on_line(turn_spec)))
  return {
    'hint_reviewed': {
      'stage': stage,
      'direction': direction,
      'text': text,
      'maneuver': maneuver,
    },
    'hint_turn': {
      'stage': np.array([int(r[2].value) for r in turn_records], dtype=np.int16),
      'direction': np.array([int(r[3]) for r in turn_records], dtype=np.int16),
      'text': np.array([r[4] for r in turn_records], dtype='U64'),
      'maneuver': np.array([r[5] for r in turn_records], dtype='U64'),
    },
  }


class _NavParams:
  def __init__(self):
    self.store = {
      'NavDestination': {'latitude': 0.0, 'longitude': 0.02},
      'LanguageSetting': 'main_en',
      'MapboxToken': 'test-token',
      'NavLateralAssistEnabled': True,
    }

  def get(self, key):
    return self.store.get(key)

  def get_bool(self, key):
    return bool(self.store.get(key, False))

  def put(self, key, value, block=True):
    self.store[key] = value

  def remove(self, key):
    self.store.pop(key, None)


class _NavSM:
  def __init__(self):
    self.frame = 0
    self.valid = {'gpsLocation': True, 'gpsLocationExternal': False, 'carState': True}
    self.updated = {'carState': True, 'gpsLocation': True, 'gpsLocationExternal': False}
    self.recv_time = {'gpsLocation': 100.0, 'gpsLocationExternal': 0.0, 'carState': 100.0}
    self.logMonoTime = {'gpsLocation': 100_000_000_000, 'gpsLocationExternal': 0, 'carState': 100_000_000_000}
    self.gps = SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0, bearingDeg=90.0)
    self.car = SimpleNamespace(vEgo=12.0)

  def update(self, timeout=0):
    self.frame += 1

  def __getitem__(self, key):
    if key == 'gpsLocation':
      return self.gps
    if key == 'carState':
      return self.car
    raise KeyError(key)


def record_navd():
  steps = kakao_response_to_steps(guides_on_line([
    {'type': 100, 'dist': 0, 'guidance': '출발지'},
    {'type': 2, 'dist': 200, 'guidance': '우회전'},
    {'type': 101, 'dist': 80, 'guidance': '목적지'},
  ]))
  routing = SimpleNamespace(
    name='kakao', last_provider_name='kakao',
    available=lambda: True,
    fetch=lambda *a, **k: steps,
  )
  sm = _NavSM()
  pm = MagicMock()
  engine = make_engine(sm, pm, params=_NavParams(), routing=routing)
  engine.last_position = (0.0, 0.0)
  engine.last_bearing = 90.0
  events = []

  def _event(name, *args, **kwargs):
    events.append(str(name) + ':' + str(kwargs.get('status', '')))

  distances = []
  valids = []
  hint_valid = []
  clock = {'t': 100.0}

  def _mono():
    return clock['t']

  path = None
  with patch('time.monotonic', side_effect=_mono), \
       patch('openpilot.selfdrive.navigation.helpers.time.monotonic', side_effect=_mono), \
       patch('openpilot.selfdrive.nav_assist.navd_hook.cloudlog.event', side_effect=_event):
    engine.calculate_route((0.02, 0.0))
    path = np.concatenate(engine.route_geometry)
    dist = cumulative_distance(path)
    total = float(dist[-1])
    s = 0.0
    stalled = False
    while s <= min(total, 80.0) + 1e-6:
      lon = float(np.interp(s, dist, path[:, 0]))
      lat = float(np.interp(s, dist, path[:, 1]))
      sm.gps.longitude = lon
      sm.gps.latitude = lat
      sm.car.vEgo = 12.0
      sm.recv_time['gpsLocation'] = clock['t']
      sm.recv_time['carState'] = clock['t']
      sm.logMonoTime['gpsLocation'] = int(clock['t'] * 1e9)
      sm.logMonoTime['carState'] = int(clock['t'] * 1e9)
      sm.updated['carState'] = True
      engine.update()
      msg = next(call.args[1] for call in reversed(pm.send.call_args_list) if call.args[0] == 'navInstruction')
      hint = next(call.args[1] for call in reversed(pm.send.call_args_list) if call.args[0] == 'navLaneHintContext')
      distances.append(float(msg.navInstruction.maneuverDistance) if msg.valid else -1.0)
      valids.append(int(bool(msg.valid)))
      hint_valid.append(int(bool(hint.valid)))
      clock['t'] += 1.0
      s += 20.0
    # GPS stall mid-route: dead reckoning should keep the published distance moving.
    stalled = True
    for _ in range(4):
      sm.recv_time['gpsLocation'] = clock['t'] - 3.0
      sm.recv_time['carState'] = clock['t']
      sm.logMonoTime['carState'] = int(clock['t'] * 1e9)
      sm.car.vEgo = 12.0
      sm.updated['carState'] = True
      engine.update()
      msg = next(call.args[1] for call in reversed(pm.send.call_args_list) if call.args[0] == 'navInstruction')
      distances.append(float(msg.navInstruction.maneuverDistance) if msg.valid else -1.0)
      valids.append(int(bool(msg.valid)))
      hint = next(call.args[1] for call in reversed(pm.send.call_args_list) if call.args[0] == 'navLaneHintContext')
      hint_valid.append(int(bool(hint.valid)))
      clock['t'] += 1.0
    assert stalled
  return {
    'navd_route': {
      'maneuver_distance': np.asarray(distances, dtype=np.float64),
      'valid': np.asarray(valids, dtype=np.uint8),
      'hint_valid': np.asarray(hint_valid, dtype=np.uint8),
      'events': np.asarray(events, dtype='U48'),
    },
  }


def record_all():
  out = {}
  out.update(record_nta())
  out.update(record_alc())
  out.update(record_hint())
  out.update(record_navd())
  return out
