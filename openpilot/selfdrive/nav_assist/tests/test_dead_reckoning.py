"""Dead reckoning along a synthetic equator route. No real coordinates or place names."""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from openpilot.selfdrive.nav_assist.navd.dead_reckoning import (
  MAX_DISTANCE_M, RouteDeadReckoning, car_speed_sample,
)
from openpilot.selfdrive.nav_assist.tests.navd_engine import dead_reckon, make_engine
from openpilot.selfdrive.navigation.navd import REROUTE_DISTANCE
from openpilot.selfdrive.navigation.route import RouteTracker, cumulative_distance

# 0.01 deg at the equator is about 1112 m with route.METERS_PER_DEGREE.
_STEP_DEG = 0.01


def _geometry():
  return [
    np.array([[0.0, 0.0], [_STEP_DEG, 0.0]], dtype=np.float64),
    np.array([[_STEP_DEG, 0.0], [2 * _STEP_DEG, 0.0]], dtype=np.float64),
    np.array([[2 * _STEP_DEG, 0.0], [3 * _STEP_DEG, 0.0]], dtype=np.float64),
  ]


def _step_len(geometry, idx=0):
  return float(cumulative_distance(geometry[idx])[-1])


def _dr():
  dr = RouteDeadReckoning(REROUTE_DISTANCE)
  dr.set_route(_geometry())
  return dr


def _progress(dr):
  pose = dr.estimate()
  assert pose is not None
  tracker = RouteTracker(np.concatenate(_geometry()))
  return tracker.project(pose[0], pose[1])


class TestCarSpeedSample:
  def test_magicmock_rejected(self):
    assert car_speed_sample(MagicMock()) is None

  def test_fresh_sample(self):
    class SM:
      updated = {'carState': True}
      valid = {'carState': True}
      logMonoTime = {'carState': 2_000_000_000}

      def __getitem__(self, key):
        return SimpleNamespace(vEgo=12.5)

    assert car_speed_sample(SM()) == (2.0, 12.5)


class TestRouteDeadReckoning:
  def test_none_without_route_or_fix(self):
    dr = RouteDeadReckoning(REROUTE_DISTANCE)
    assert dr.estimate() is None
    dr.set_route(_geometry())
    assert dr.estimate() is None

  def test_integrates_from_fix_time(self):
    dr = _dr()
    geo = _geometry()
    dr.on_fix(100.0, (0.0, 0.0), 0)
    dr.on_speed(100.0, 20.0)
    for t in (101.0, 102.0, 103.0):
      dr.on_speed(t, 20.0)
    assert dr.traveled_m == pytest.approx(60.0, abs=0.5)
    assert _progress(dr) == pytest.approx(60.0, abs=0.5)
    assert _step_len(geo) > 60.0

  def test_catch_up_counts_pre_stale_interval(self):
    dr = _dr()
    dr.on_fix(100.0, (0.0, 0.0), 0)
    dr.on_speed(100.0, 20.0)
    dr.on_speed(101.0, 20.0)
    dr.on_speed(102.0, 20.0)
    dr.on_speed(103.0, 20.0)
    # First estimate after 3 s includes the 0-2 s before the fix was declared stale.
    assert dr.estimate() is not None
    assert dr.traveled_m == pytest.approx(60.0, abs=0.5)

  def test_trapezoid_acceleration(self):
    dr = _dr()
    dr.on_fix(10.0, (0.0, 0.0), 0)
    dr.on_speed(10.0, 10.0)
    dr.on_speed(11.0, 20.0)
    assert dr.traveled_m == pytest.approx(15.0, abs=0.01)

  def test_partial_interval_after_fix(self):
    dr = _dr()
    dr.on_speed(99.5, 20.0)
    dr.on_fix(100.0, (0.0, 0.0), 0)
    dr.on_speed(100.5, 20.0)
    assert dr.traveled_m == pytest.approx(10.0, abs=0.01)

  def test_speed_gap_disables_until_next_fix(self):
    dr = _dr()
    dr.on_fix(100.0, (0.0, 0.0), 0)
    dr.on_speed(100.0, 20.0)
    dr.on_speed(103.0, 20.0)  # gap 3.0 > 2.5
    assert dr.estimate() is None
    dr.on_fix(104.0, (0.0002, 0.0), 0)
    dr.on_speed(104.0, 20.0)
    dr.on_speed(105.0, 20.0)
    assert dr.estimate() is not None

  def test_negative_speed_clamped(self):
    dr = _dr()
    dr.on_fix(1.0, (0.0, 0.0), 0)
    dr.on_speed(1.0, 10.0)
    dr.on_speed(2.0, -5.0)
    assert dr.traveled_m == pytest.approx(5.0, abs=0.01)

  def test_cap_returns_none_and_fix_resumes(self):
    dr = _dr()
    dr.on_fix(0.0, (0.0, 0.0), 0)
    dr.on_speed(0.0, 40.0)
    t = 0.0
    while dr.traveled_m <= MAX_DISTANCE_M:
      t += 1.0
      dr.on_speed(t, 40.0)
    assert dr.estimate() is None
    dr.on_fix(t + 1.0, (0.001, 0.0), 0)
    assert dr.traveled_m == 0.0
    assert dr.estimate() is not None

  def test_off_route_fix_disables(self):
    dr = _dr()
    dr.on_fix(1.0, (0.0, 0.01), 0)  # far north of the equator route
    assert dr.estimate() is None

  def test_never_enters_final_step(self):
    dr = _dr()
    geo = _geometry()
    final_start = _step_len(geo, 0) + _step_len(geo, 1)
    # Anchor near the end of step 1, then travel past the final-step start.
    dr.on_fix(0.0, (2 * _STEP_DEG - 0.0001, 0.0), 1)
    dr.on_speed(0.0, 30.0)
    dr.on_speed(1.0, 30.0)
    dr.on_speed(2.0, 30.0)
    pose = dr.estimate()
    assert pose is not None
    progress = RouteTracker(np.concatenate(geo)).project(pose[0], pose[1])
    assert progress <= final_start + 1.0
    # Once the anchor itself is on the final step, dead reckoning stops.
    dr.on_fix(3.0, (2 * _STEP_DEG + 0.001, 0.0), 2)
    assert dr.estimate() is None

  def test_route_change_resets(self):
    dr = _dr()
    dr.on_fix(1.0, (0.0, 0.0), 0)
    dr.on_speed(1.0, 20.0)
    dr.on_speed(2.0, 20.0)
    assert dr.estimate() is not None
    dr.set_route(_geometry())
    assert dr.estimate() is None
    assert dr.traveled_m == 0.0

  def test_crosses_step_boundary_pose_on_next_step(self):
    dr = _dr()
    geo = _geometry()
    step0 = _step_len(geo, 0)
    dr.on_fix(0.0, (_STEP_DEG - 0.00005, 0.0), 0)
    dr.on_speed(0.0, 40.0)
    dr.on_speed(1.0, 40.0)
    assert dr.traveled_m == pytest.approx(40.0, abs=0.5)
    progress = _progress(dr)
    assert progress > step0

  def test_clock_mismatch_fix_time_clamped(self):
    dr = _dr()
    dr.on_speed(50.0, 20.0)
    # Fix clock is far from the speed clock (boottime vs monotonic).
    dr.on_fix(10_000.0, (0.0, 0.0), 0)
    dr.on_speed(51.0, 20.0)
    assert dr.traveled_m == pytest.approx(20.0, abs=0.01)

  def test_on_fix_returns_correction(self):
    dr = _dr()
    assert dr.on_fix(1.0, (0.0, 0.0), 0) is None
    dr.on_speed(1.0, 20.0)
    dr.on_speed(2.0, 20.0)
    # Dead-reckoned progress is ~20 m; the new fix is still at the origin.
    correction = dr.on_fix(2.0, (0.0, 0.0), 0)
    assert correction == pytest.approx(-20.0, abs=1.0)


def _steps():
  def step(coords, distance, mtype, modifier):
    banners = []
    if mtype:
      banners = [{
        'distanceAlongGeometry': distance,
        'primary': {'text': mtype, 'type': mtype, 'modifier': modifier},
      }]
    return {
      'geometry': {'coordinates': coords},
      'distance': distance,
      'duration': max(1.0, distance / 20.0),
      'bannerInstructions': banners,
      'maneuver': {'type': mtype or 'arrive', 'modifier': modifier or ''},
      '_provider': {'name': 'mapbox'},
    }

  geo = _geometry()
  d0 = _step_len(geo, 0)
  d1 = _step_len(geo, 1)
  d2 = _step_len(geo, 2)
  return [
    step([[0.0, 0.0], [_STEP_DEG, 0.0]], d0, 'off ramp', 'right'),
    step([[_STEP_DEG, 0.0], [2 * _STEP_DEG, 0.0]], d1, 'continue', 'straight'),
    step([[2 * _STEP_DEG, 0.0], [3 * _STEP_DEG, 0.0]], d2, '', ''),
  ]


class _Params:
  def __init__(self):
    self.store = {
      'NavDestination': {'latitude': 0.0, 'longitude': 3 * _STEP_DEG},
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


class _SM:
  def __init__(self):
    now = time.monotonic()
    self.frame = 0
    self.valid = {'gpsLocation': True, 'gpsLocationExternal': False, 'carState': True}
    self.updated = {'carState': True, 'gpsLocation': True, 'gpsLocationExternal': False}
    self.recv_time = {'gpsLocation': now, 'gpsLocationExternal': 0.0, 'carState': now}
    self.logMonoTime = {
      'gpsLocation': time.monotonic_ns(),
      'gpsLocationExternal': 0,
      'carState': time.monotonic_ns(),
    }
    self.gps = SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0, bearingDeg=90.0)
    self.car = SimpleNamespace(vEgo=20.0)

  def update(self, timeout=0):
    self.frame += 1

  def __getitem__(self, key):
    if key == 'gpsLocation':
      return self.gps
    if key == 'carState':
      return self.car
    raise KeyError(key)

  def set_fix(self, lon, lat, *, fresh=True):
    self.gps.longitude = lon
    self.gps.latitude = lat
    self.gps.hasFix = True
    self.valid['gpsLocation'] = True
    self.logMonoTime['gpsLocation'] = time.monotonic_ns()
    self.recv_time['gpsLocation'] = time.monotonic() if fresh else time.monotonic() - 3.0
    self.logMonoTime['carState'] = time.monotonic_ns()
    self.recv_time['carState'] = time.monotonic()
    self.updated['carState'] = True
    self.valid['carState'] = True

  def stall(self):
    self.recv_time['gpsLocation'] = time.monotonic() - 3.0
    self.logMonoTime['carState'] = time.monotonic_ns()
    self.updated['carState'] = True
    self.valid['carState'] = True


class _Routing:
  def __init__(self, steps):
    self._steps = steps
    self.name = 'mapbox'
    self.last_provider_name = 'mapbox'

  def available(self):
    return True

  def fetch(self, origin, destination, *, bearing_deg=None, language=None):
    return self._steps


def _engine():
  sm = _SM()
  pm = MagicMock()
  params = _Params()
  engine = make_engine(sm, pm, params=params, routing=_Routing(_steps()))
  engine.last_position = (0.0, 0.0)
  engine.last_bearing = 90.0
  engine.calculate_route((3 * _STEP_DEG, 0.0))
  assert engine.route is not None
  return engine, sm, pm


def _last(pm, service):
  return next(call.args[1] for call in reversed(pm.send.call_args_list) if call.args[0] == service)


def _tick(engine, sm, *, lon=None, lat=0.0, speed=20.0, fresh=True):
  sm.car.vEgo = speed
  if fresh:
    if lon is None:
      lon = engine.last_position[0] if engine.last_position else 0.0
    sm.set_fix(lon, lat, fresh=True)
  else:
    sm.stall()
  engine.update()


class TestRouteEngineDeadReckoning:
  def test_stall_distances_keep_decreasing(self):
    engine, sm, pm = _engine()
    _tick(engine, sm, lon=0.0, fresh=True)
    d0 = _last(pm, 'navInstruction').navInstruction.maneuverDistance
    rem0 = _last(pm, 'navInstruction').navInstruction.distanceRemaining
    man0 = list(_last(pm, 'navInstruction').navInstruction.allManeuvers)[0].distance
    assert _last(pm, 'navLaneHintContext').valid
    t = time.monotonic()
    engine.ext.dead_reckoning.on_speed(t, 20.0)
    engine.ext.dead_reckoning.on_speed(t + 1.0, 20.0)
    pose = engine.ext.dead_reckoning.estimate()
    assert pose is not None
    engine.last_position = (pose[0], pose[1])
    engine.last_bearing = pose[2]
    engine.send_instruction()
    d1 = _last(pm, 'navInstruction').navInstruction.maneuverDistance
    rem1 = _last(pm, 'navInstruction').navInstruction.distanceRemaining
    man1 = list(_last(pm, 'navInstruction').navInstruction.allManeuvers)[0].distance
    assert d1 == pytest.approx(d0 - 20.0, abs=1.0)
    assert rem1 == pytest.approx(rem0 - 20.0, abs=1.0)
    assert man1 == pytest.approx(man0 - 20.0, abs=1.0)
    assert _last(pm, 'navLaneHintContext').valid

  def test_stall_small_stage_reached(self):
    engine, sm, pm = _engine()
    # Place the fix so remaining maneuver distance is about 1300 m: start of step is ~1112 m,
    # so put the maneuver further by using progress near the start... step 0 is ~1112 m.
    # Use a point near the start: maneuverDistance ~= step length ~1112, not 1300.
    # The route step is ~1112 m, so start at the origin (~1112 m remaining) which is already
    # inside 1000-500 after a short stall. Assert the published distance falls through 1000.
    _tick(engine, sm, lon=0.0, fresh=True)
    start = _last(pm, 'navInstruction').navInstruction.maneuverDistance
    assert start > 1000.0
    t = time.monotonic()
    engine.ext.dead_reckoning.on_speed(t, 25.0)
    seen_band = False
    for i in range(1, 30):
      engine.ext.dead_reckoning.on_speed(t + i, 25.0)
      pose = engine.ext.dead_reckoning.estimate()
      if pose is None:
        break
      engine.last_position = (pose[0], pose[1])
      engine.send_instruction()
      d = _last(pm, 'navInstruction').navInstruction.maneuverDistance
      if 500.0 <= d <= 1000.0:
        seen_band = True
        break
    assert seen_band, 'stall never entered the 1000-500 m band'

  def test_stall_passes_maneuver_advances_step(self):
    engine, sm, _pm = _engine()
    geo = engine.route_geometry
    step0 = float(cumulative_distance(geo[0])[-1])
    # Start 5 m before the maneuver.
    lon = _STEP_DEG * (1.0 - 5.0 / step0)
    _tick(engine, sm, lon=lon, fresh=True)
    assert engine.step_idx == 0
    engine.ext.dead_reckoning.on_fix(time.monotonic(), engine.last_position, 0)
    t = time.monotonic()
    engine.ext.dead_reckoning.on_speed(t, 20.0)
    engine.ext.dead_reckoning.on_speed(t + 1.0, 20.0)
    pose = engine.ext.dead_reckoning.estimate()
    assert pose is not None
    engine.last_position = (pose[0], pose[1])
    engine.send_instruction()
    assert engine.step_idx == 1

  def test_no_route_request_during_stall(self):
    engine, sm, _pm = _engine()
    _tick(engine, sm, lon=0.0, fresh=True)
    with patch.object(engine.ext.routing, 'fetch', wraps=engine.ext.routing.fetch) as fetch:
      for _ in range(5):
        _tick(engine, sm, speed=20.0, fresh=False)
      fetch.assert_not_called()

  def test_recovery_uses_fix(self):
    engine, sm, _pm = _engine()
    _tick(engine, sm, lon=0.0, fresh=True)
    _tick(engine, sm, speed=20.0, fresh=False)
    # Fresh fix at a known longitude.
    _tick(engine, sm, lon=0.001, fresh=True)
    assert engine.last_position[0] == pytest.approx(0.001, abs=1e-9)

  def test_cap_holds_last_distance(self):
    engine, sm, pm = _engine()
    _tick(engine, sm, lon=0.0, fresh=True)
    engine.ext.dead_reckoning._traveled = MAX_DISTANCE_M + 1.0
    sm.stall()
    dead_reckon(engine, None)
    held = engine.last_position
    engine.send_instruction()
    d1 = _last(pm, 'navInstruction').navInstruction.maneuverDistance
    engine.send_instruction()
    d2 = _last(pm, 'navInstruction').navInstruction.maneuverDistance
    assert d1 == pytest.approx(d2)
    assert engine.last_position == held

  def test_without_carstate_legacy_freeze(self):
    engine, sm, pm = _engine()
    _tick(engine, sm, lon=0.0, fresh=True)
    d0 = _last(pm, 'navInstruction').navInstruction.maneuverDistance
    sm.stall()
    sm.valid['carState'] = False
    sm.updated['carState'] = False
    engine.update()
    d1 = _last(pm, 'navInstruction').navInstruction.maneuverDistance
    assert d1 == pytest.approx(d0)

  def test_destination_not_cleared_by_dead_reckoning(self):
    engine, sm, _pm = _engine()
    # Jump onto the final step with a real fix, then stall and try to DR past the end.
    _tick(engine, sm, lon=2 * _STEP_DEG + 0.001, fresh=True)
    engine.step_idx = 2
    sm.stall()
    for _ in range(3):
      dead_reckon(engine, None)
      engine.send_instruction()
    assert engine.params.get('NavDestination') is not None
    assert engine.route is not None

  def test_dr_exception_does_not_block_instruction(self):
    engine, sm, pm = _engine()
    _tick(engine, sm, lon=0.0, fresh=True)
    with patch.object(engine.ext.dead_reckoning, 'estimate', side_effect=RuntimeError('boom')):
      sm.stall()
      engine.update()
    assert _last(pm, 'navInstruction').valid
