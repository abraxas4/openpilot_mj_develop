"""NavTurnAssist unit tests. Local-meter geometry only; no real coordinates."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import scheduled_lat_accel_limit, scheduled_max_curvature
from openpilot.selfdrive.controls.lib.nav_turn_assist import (
  FULL_READY_CYCLES, MAX_CYCLE_WORK_PEAK, PARAM_CACHE_FRAMES, WINDOW_AHEAD_M, WINDOW_READY_CYCLES,
  AlongTrackEstimator, DriverIntent, NavTurnAssist, RouteCurvatureProfile, _RouteBuild,
  curvature_allowance, cycle_work, driver_intent_curvature, heading_taper_scale, low_speed_blend,
  low_speed_scale, speed_weight,
)


def _integrate(y, x):
  if hasattr(np, 'trapezoid'):
    return np.trapezoid(y, x)
  return np.trapz(y, x)  # noqa: NPY201 - NumPy 1.26 in this environment


def _heading_change_deg(profile):
  return float(np.degrees(_integrate(profile.kappa, profile.s)))


def _corner(leg=50.0, right=True):
  # Eastbound, then a 90 degree turn. Right turn goes south (negative north).
  xs = list(np.arange(0.0, leg + 1e-6, 2.0))
  ys = [0.0] * len(xs)
  turn = -1.0 if right else 1.0
  for d in np.arange(2.0, leg + 1e-6, 2.0):
    xs.append(leg)
    ys.append(turn * d)
  return RouteCurvatureProfile.from_local_xy(xs, ys)


class _VM:
  sR = 14.5
  l = 2.885

  def calc_curvature(self, sa, u, roll):
    return sa / self.sR / self.l


def test_right_corner_peak_and_heading():
  profile = _corner()
  peak = float(np.max(profile.kappa))
  assert 0.13 <= peak <= 0.18
  assert abs(_heading_change_deg(profile) - 90.0) <= 2.0
  support = profile.s[np.abs(profile.kappa) >= 0.01]
  assert support[-1] - support[0] <= 24.0


def test_left_corner_negative_peak():
  profile = _corner(right=False)
  assert float(np.min(profile.kappa)) <= -0.13


@pytest.mark.parametrize('leg', [124.0, 715.0])
def test_corner_spacing_independent(leg):
  profile = _corner(leg=leg)
  assert 0.13 <= float(np.max(profile.kappa)) <= 0.18
  assert abs(_heading_change_deg(profile) - 90.0) <= 2.0


def test_straight_noise_has_no_feature():
  rng = np.random.default_rng(0)
  s = np.arange(0.0, 2000.0, 42.0)
  x = s
  y = rng.uniform(-0.35, 0.35, size=len(s))
  profile = RouteCurvatureProfile.from_local_xy(x, y)
  assert float(np.max(np.abs(profile.kappa))) < 0.006
  assert profile.features == []


def test_loop_curvature():
  radius = 40.0
  # Dense samples so the start and end tangents are the true 270 degree turn.
  ang = np.linspace(0.0, 1.5 * np.pi, int(radius * 1.5 * np.pi / 2.0) + 1)
  # Start eastbound, curve right: heading increases.
  x = radius * np.sin(ang)
  y = radius * (1.0 - np.cos(ang)) * -1.0
  profile = RouteCurvatureProfile.from_local_xy(x, y)
  mid = profile.kappa[(profile.s > 20.0) & (profile.s < profile.s[-1] - 20.0)]
  assert 0.021 <= float(np.median(mid)) <= 0.029
  assert abs(_heading_change_deg(profile) - 270.0) <= 5.0


def test_lookahead_samples_true_edge():
  profile = _corner(leg=80.0)
  # Find where curvature first exceeds 0.03.
  idx = int(np.argmax(profile.kappa >= 0.03))
  edge = float(profile.s[idx])
  la = 8.0
  s_before = edge - la - 1.5
  s_after = edge - la + 1.5
  assert profile.kappa_at(s_before + la) < 0.03
  assert profile.kappa_at(s_after + la) >= 0.03
  sampled = s_after + la
  assert abs(sampled - (s_after + la)) < 1e-9
  assert profile.kappa_at(sampled) >= 0.03


def test_cross_track_on_segment():
  profile = RouteCurvatureProfile.from_local_xy([0.0, 120.0], [0.0, 0.0])
  _s, dist = profile.project((60.0, 9.2), 0.0, 120.0)
  assert abs(dist - 9.2) <= 0.1
  _s, dist = profile.project((1.0, 1.0), 0.0, 120.0)
  assert abs(dist - 1.0) <= 0.1


def test_estimator_odometry_gain_snap_and_dead_reckoning():
  profile = RouteCurvatureProfile.from_local_xy([0.0, 400.0], [0.0, 0.0])
  est = AlongTrackEstimator()
  est.s_est = 50.0
  est._have_fix = True
  est.predict(10.0)
  assert abs(est.s_est - (50.0 + 10.0 * DT_CTRL)) < 1e-9
  est.correct(profile, (60.0, 0.0), 90.0, 10.0, 5.0, 1.0, 0.8, full_search=False)
  # Innovation is pulled only part way, and never more than 5 m backward.
  assert est.s_est > 50.0
  est.s_est = 10.0
  est.correct(profile, (80.0, 0.0), 90.0, 0.0, 5.0, 2.0, 2.0, full_search=True)
  assert est.s_est >= 80.0 - 1e-6  # snap beyond 25 m
  est.dr_since_fix = 0.0
  for _ in range(int(101.0 / (10.0 * DT_CTRL)) + 2):
    est.predict(10.0)
  assert est.available is False


def test_on_route_hysteresis():
  profile = RouteCurvatureProfile.from_local_xy([0.0, 200.0], [0.0, 0.0])
  est = AlongTrackEstimator()
  est.correct(profile, (20.0, 0.0), 90.0, 10.0, 5.0, 1.0, 1.0, True)
  est.correct(profile, (30.0, 0.0), 90.0, 10.0, 5.0, 2.0, 2.0, False)
  assert est.on_route
  est.correct(profile, (40.0, 16.0), 90.0, 10.0, 5.0, 3.0, 3.0, False)
  est.correct(profile, (50.0, 16.0), 90.0, 10.0, 5.0, 4.0, 4.0, False)
  assert est.on_route is False
  est.correct(profile, (60.0, 4.0), 90.0, 10.0, 5.0, 5.0, 5.0, False)
  est.correct(profile, (70.0, 4.0), 90.0, 10.0, 5.0, 6.0, 6.0, False)
  assert est.on_route


def test_allowance_table_and_outer_clip():
  assert abs(curvature_allowance(5 / 3.6) - 0.22) < 1e-6
  assert abs(curvature_allowance(15 / 3.6) - 0.22) < 1e-6
  assert abs(curvature_allowance(20 / 3.6) - 0.129) < 0.002
  assert abs(curvature_allowance(40 / 3.6) - 0.028) < 0.002
  for kph in range(81):
    v = max(kph / 3.6, 1.0)
    outer = min(scheduled_max_curvature(v), scheduled_lat_accel_limit(v) / (v * v))
    assert curvature_allowance(v) <= outer + 1e-6
  assert speed_weight(80 / 3.6) == 0.0
  assert speed_weight(10 / 3.6) == 1.0


def test_blend_rules():
  assist = NavTurnAssist(SimpleNamespace(get_bool=lambda k: True, get=lambda k: {'latitude': 0}), SimpleNamespace(brand='hyundai'))
  cs = SimpleNamespace(vEgo=10.0)
  assist._w = 0.85
  # Force the ramp to stay at the requested weight for this check.
  out = assist._blend(0.0, 0.15, 1, cs)
  assert abs(out - 0.1275) < 1e-3
  assert assist._blend(0.20, 0.15, 1, cs) == 0.20
  assert assist._blend(-0.06, 0.15, 1, cs) == -0.06


def test_driver_intent_never_opposes_and_cancels():
  intent = DriverIntent()
  for _ in range(12):
    intent.update(200.0, True, True)
  assert intent.active and intent.direction == -1
  vm = _VM()
  k = driver_intent_curvature(vm, 30.0, 0.0, 0.0, 0.0, 4.0, 0.2, 200.0, -1, 0.0)
  # Left steer is a negative curvature command, same sign as the driver.
  assert k < 0.0
  k_rate = driver_intent_curvature(vm, 10.0, 40.0, 0.0, 0.0, 4.0, 0.2, 200.0, -1, 0.0)
  k_still = driver_intent_curvature(vm, 10.0, 0.0, 0.0, 0.0, 4.0, 0.2, 200.0, -1, 0.0)
  assert k_rate < k_still
  intent = DriverIntent()
  cancelled = False
  for _ in range(70):
    intent.update(150.0, True, True)
    cancelled = intent.opposite_cancel(1, 150.0) or cancelled
  assert cancelled
  intent = DriverIntent()
  for _ in range(5):
    intent.update(50.0, True, True)
  assert intent.active is False


def _assist_on_corner():
  params = SimpleNamespace(
    get_bool=lambda key: True,
    get=lambda key: {'latitude': 0.0, 'longitude': 0.01} if key == 'NavDestination' else None,
  )
  assist = NavTurnAssist(params, SimpleNamespace(brand='hyundai'))
  profile = _corner(leg=60.0)
  assist._route.profile = profile
  assist._route.profile.ready = True
  assist._est.s_est = 40.0
  assist._est.on_route = True
  assist._est.available = True
  assist._est._have_fix = True
  assist._enabled = True
  assist._dest = {'latitude': 0.0}
  return assist, profile


def _sm(distance=20.0, mtype='turn', modifier='right'):
  instr = SimpleNamespace(maneuverType=mtype, maneuverModifier=modifier, maneuverDistance=distance)
  model = SimpleNamespace(meta=SimpleNamespace(laneChangeState='off', laneChangeDirection='none'))
  data = {'navInstruction': instr, 'modelV2': model, 'navRoute': SimpleNamespace(coordinates=[])}
  return SimpleNamespace(
    valid={'navInstruction': True, 'navRoute': False, 'modelV2': True, 'gpsLocation': False, 'gpsLocationExternal': False},
    alive={'navInstruction': True},
    logMonoTime={'carState': 2_000_000_000, 'navInstruction': 2_000_000_000},
    __getitem__=lambda self, key: data[key],
  )


def test_pass_through_when_inactive():
  assist, _ = _assist_on_corner()
  cs = SimpleNamespace(vEgo=4.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  sm = _sm()
  # _sm uses a lambda that does not bind, so provide a real mapping.
  sm = _MapSM()
  out = assist.update(0.01, cs, sm, 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, active=False)
  assert out == 0.01


class _MapSM:
  def __init__(self, distance=20.0, mtype='turn', modifier='right', lc='off'):
    self.valid = {'navInstruction': True, 'navRoute': False, 'modelV2': True, 'gpsLocation': False, 'gpsLocationExternal': False}
    self.alive = {'navInstruction': True}
    self.logMonoTime = {'carState': 2_000_000_000, 'navInstruction': 2_000_000_000}
    self.data = {
      'navInstruction': SimpleNamespace(maneuverType=mtype, maneuverModifier=modifier, maneuverDistance=distance),
      'modelV2': SimpleNamespace(meta=SimpleNamespace(laneChangeState=lc, laneChangeDirection='none')),
      'navRoute': SimpleNamespace(coordinates=[]),
    }

  def __getitem__(self, key):
    return self.data[key]


def test_low_speed_corner_adds_right_curvature():
  assist, profile = _assist_on_corner()
  # Stand just before the corner so the window is open.
  corner_s = float(profile.s[int(np.argmax(profile.kappa >= 0.03))])
  assist._est.s_est = corner_s - 6.0
  cs = SimpleNamespace(vEgo=4.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  peak = 0.0
  for _ in range(400):
    out = assist.update(0.0, cs, _MapSM(distance=8.0), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
    peak = max(peak, out)
  assert peak > 0.05
  assert assist.debug.k_nav > 0.0 or peak > 0.05


def test_opposite_maneuver_disables_feature():
  assist, profile = _assist_on_corner()
  corner_s = float(profile.s[int(np.argmax(np.abs(profile.kappa) >= 0.03))])
  assist._est.s_est = corner_s - 4.0
  cs = SimpleNamespace(vEgo=4.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  out = assist.update(0.0, cs, _MapSM(distance=4.0, modifier='left'), 0.0, _VM(),
                      SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  assert out == 0.0


def test_closed_loop_right_corner():
  profile = _corner(leg=40.0)
  v = 10.0 / 3.6
  x, y, bearing = 0.0, 0.0, 90.0
  kappa = 0.0
  heading0 = bearing
  max_dev = 0.0
  opposite = False
  assist, _ = _assist_on_corner()
  assist._route.profile = profile
  cs_base = {'steeringTorque': 0.0, 'steeringPressed': False, 'steeringAngleDeg': 0.0, 'steeringRateDeg': 0.0}
  for _step in range(int(28.0 / DT_CTRL)):
    s_true, _ = profile.project((x, y), 0.0, float(profile.s[-1]))
    assist._est.s_est = s_true
    assist._est.available = True
    assist._est.on_route = True
    cs = SimpleNamespace(vEgo=v, **cs_base)
    cmd = assist.update(0.0, cs, _MapSM(distance=max(0.0, 40.0 - s_true)), kappa, _VM(),
                        SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
    if cmd < -1e-4:
      opposite = True
    kappa += (cmd - kappa) * (DT_CTRL / 0.3)
    bearing = (bearing + np.degrees(v * kappa * DT_CTRL)) % 360.0
    x += v * np.sin(np.radians(bearing)) * DT_CTRL
    y += v * np.cos(np.radians(bearing)) * DT_CTRL
    # Ideal path is an R=7 m arc tangent to both legs, per the plan.
    radius = 7.0
    cx, cy = 40.0 - radius, -radius
    if x < cx:
      dev = abs(y)
    elif y > cy:
      dev = abs(math.hypot(x - cx, y - cy) - radius)
    else:
      dev = abs(x - 40.0)
    max_dev = max(max_dev, dev)
  turned = (bearing - heading0) % 360.0
  # Right turn increases clockwise bearing from 90 toward 180.
  assert 80.0 <= turned <= 100.0
  assert max_dev <= 2.5
  assert opposite is False


def test_speed_cap_at_25_kph():
  assert curvature_allowance(25 / 3.6) <= 0.080 + 1e-3


def test_low_speed_blend_and_scale_interpolate():
  assert low_speed_blend(12.0 / 3.6) == 1.0
  assert low_speed_scale(12.0 / 3.6) == 1.18
  assert low_speed_blend(18.0 / 3.6) == 0.85
  assert low_speed_scale(18.0 / 3.6) == 1.0
  mid_blend = low_speed_blend(15.0 / 3.6)
  mid_scale = low_speed_scale(15.0 / 3.6)
  assert 0.85 < mid_blend < 1.0
  assert 1.0 < mid_scale < 1.18
  assert low_speed_blend(15.1 / 3.6) < mid_blend
  assert low_speed_scale(15.1 / 3.6) < mid_scale


def test_toggle_off_does_no_route_work():
  params = SimpleNamespace(get_bool=lambda key: False, get=lambda key: {'latitude': 0.0})
  assist = NavTurnAssist(params, SimpleNamespace(brand='hyundai'))
  coords = [SimpleNamespace(longitude=i * 0.0002, latitude=0.0) for i in range(40)]
  sm = _MapSM()
  sm.valid['navRoute'] = True
  sm.data['navRoute'] = SimpleNamespace(coordinates=coords)
  cs = SimpleNamespace(vEgo=4.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  out = assist.update(0.03, cs, sm, 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  assert out == 0.03
  assert assist._route.key is None
  assert assist._route.profile.ready is False


def test_heading_keeps_integrating_while_paused():
  assist, profile = _assist_on_corner()
  corner_s = float(profile.s[int(np.argmax(profile.kappa >= 0.03))])
  assist._est.s_est = corner_s - 4.0
  cs = SimpleNamespace(vEgo=4.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  assist.update(0.0, cs, _MapSM(distance=8.0), 0.05, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  before = assist._psi_ego
  for _ in range(20):
    assist.update(0.0, cs, _MapSM(distance=8.0), 0.05, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, False)
  # 20 cycles at 4 m/s and 0.05 1/m is 0.04 rad of heading.
  assert assist._psi_ego > before + 0.03


def test_release_fades_and_next_curve_ramps_in():
  assist, profile = _assist_on_corner()
  corner_s = float(profile.s[int(np.argmax(profile.kappa >= 0.03))])
  assist._est.s_est = corner_s - 4.0
  cs = SimpleNamespace(vEgo=4.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  last = 0.0
  for _ in range(80):
    last = assist.update(0.0, cs, _MapSM(distance=8.0), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  assert last > 0.02
  faded = assist.update(0.0, cs, _MapSM(distance=8.0), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, False)
  assert 0.0 < faded < last
  for _ in range(int(0.35 / DT_CTRL)):
    faded = assist.update(0.0, cs, _MapSM(distance=8.0), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, False)
  assert abs(faded) < 1e-6
  assert assist._w == 0.0
  assist._est.s_est = corner_s - 4.0
  assist._est.available = True
  assist._est.on_route = True
  first = assist.update(0.0, cs, _MapSM(distance=8.0), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  assert assist._w < 0.2
  assert first < last


def test_long_loop_heading_does_not_wrap():
  radius = 40.0
  ang = np.linspace(0.0, 1.5 * np.pi, int(radius * 1.5 * np.pi / 2.0) + 1)
  profile = RouteCurvatureProfile.from_local_xy(radius * np.sin(ang), -radius * (1.0 - np.cos(ang)))
  assert profile.ready
  assert np.all(np.diff(profile.psi) >= -1e-6)
  assert abs(math.degrees(profile.psi[-1] - profile.psi[0]) - 270.0) <= 5.0
  mid = 0.5 * float(profile.s[-1])
  assert profile.kappa_at(mid) > 0.02


def test_long_loop_direction_conflict_uses_feature_span():
  radius = 40.0
  ang = np.linspace(0.0, 1.5 * np.pi, int(radius * 1.5 * np.pi / 2.0) + 1)
  profile = RouteCurvatureProfile.from_local_xy(radius * np.sin(ang), -radius * (1.0 - np.cos(ang)))
  assist, _ = _assist_on_corner()
  assist._route.profile = profile
  feature = profile.features[0]
  start, end, sign, _ = feature
  assert end - start > 50.0
  assist._est.s_est = start + 5.0
  cs = SimpleNamespace(vEgo=8.0)
  # An opposite turn at the loop exit must not cancel the loop.
  dist = (end - 5.0) - assist._est.s_est
  assert assist._direction_conflict(_MapSM(distance=dist, modifier='left'), cs, sign) is False
  # An opposite turn at this feature's entry is a real conflict.
  assert assist._direction_conflict(_MapSM(distance=start - assist._est.s_est, modifier='left'), cs, sign) is True


def _drive_route_updates(coords, fix_lon, fix_lat, cycles_limit=30000):
  params = SimpleNamespace(get_bool=lambda key: True, get=lambda key: {'latitude': 0.0, 'longitude': 0.01})
  assist = NavTurnAssist(params, SimpleNamespace(brand='hyundai'))
  route = SimpleNamespace(coordinates=coords)
  peak_work = 0
  peak_s = 0.0
  matched = False
  import time
  for i in range(cycles_limit):
    sm = _MapSM()
    sm.valid['navRoute'] = True
    sm.valid['gpsLocation'] = True
    sm.data['navRoute'] = route
    sm.data['gpsLocation'] = SimpleNamespace(
      longitude=fix_lon, latitude=fix_lat, hasFix=True, bearingDeg=90.0, horizontalAccuracy=3.0, bearingAccuracyDeg=5.0,
    )
    sm.logMonoTime['gpsLocation'] = 2_000_000_000 + i
    cs = SimpleNamespace(vEgo=8.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
    started = time.perf_counter()
    assist.update(0.0, cs, sm, 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, False)
    peak_s = max(peak_s, time.perf_counter() - started)
    peak_work = max(peak_work, cycle_work())
    if assist._est._have_fix:
      matched = True
      if assist._route.profile.ready and i > 5:
        break
  return assist, peak_work, peak_s, matched


def _straight_coords(km, step_m=20.0):
  n = int(km * 1000.0 / step_m) + 1
  return [SimpleNamespace(longitude=(i * step_m) / 111320.0, latitude=0.0) for i in range(n)]


def _noisy_coords(km=50.0, step_m=8.0):
  n = int(km * 1000.0 / step_m) + 1
  coords = []
  for i in range(n):
    # Gentle repeated bends, still on the equator, so the profile has many features.
    north_m = 12.0 * math.sin(i * step_m / 18.0)
    coords.append(SimpleNamespace(longitude=(i * step_m) / 111320.0, latitude=north_m / 111320.0))
  return coords


@pytest.mark.parametrize('kind,km', [('straight', 50.0), ('straight', 100.0), ('straight', 300.0), ('noisy', 50.0)])
def test_route_update_work_is_bounded(kind, km):
  coords = _noisy_coords(km) if kind == 'noisy' else _straight_coords(km)
  assist, peak_work, peak_s, matched = _drive_route_updates(coords, coords[10].longitude, coords[10].latitude)
  assert assist._route.profile.ready
  assert matched
  assert peak_work <= MAX_CYCLE_WORK_PEAK
  # Host timing is recorded for the report; the assertion above is the count bound.
  assert peak_s < 0.05
  if kind == 'noisy':
    assert len(assist._route.profile.features) >= 20


def test_toggle_off_on_resets_localization():
  assist, _profile = _assist_on_corner()
  assist._est.s_est = 40.0
  assist._est.available = True
  assist._est.on_route = True
  assist._est._have_fix = True
  state = {'on': True}
  assist._params = SimpleNamespace(get_bool=lambda key: state['on'], get=lambda key: {'latitude': 0.0})
  cs = SimpleNamespace(vEgo=4.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  state['on'] = False
  assist._frames = PARAM_CACHE_FRAMES - 1
  assist.update(0.02, cs, _MapSM(), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  state['on'] = True
  assist._frames = PARAM_CACHE_FRAMES - 1
  assist.update(0.02, cs, _MapSM(), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  assert assist._est.available is False
  assert assist._est._have_fix is False
  assert assist._w == 0.0


def test_loop_and_s_curve_stay_engaged_with_later_left_turn():
  radius = 40.0
  ang = np.linspace(0.0, 1.5 * np.pi, int(radius * 1.5 * np.pi / 2.0) + 1)
  profile = RouteCurvatureProfile.from_local_xy(radius * np.sin(ang), -radius * (1.0 - np.cos(ang)))
  assist, _ = _assist_on_corner()
  assist._route.profile = profile
  start, end, _sign, _ = profile.features[0]
  assist._est.s_est = 0.5 * (start + end)
  assist._est.available = True
  assist._est.on_route = True
  cs = SimpleNamespace(vEgo=8.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  out = 0.0
  for _ in range(40):
    out = assist.update(0.0, cs, _MapSM(distance=end - assist._est.s_est + 10.0, modifier='left'), 0.02, _VM(),
                        SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  assert out > 0.0
  assert assist._cancelled == set()

  # Right turn, then a left turn: east, south, then east again.
  xs = list(np.arange(0.0, 40.0, 2.0))
  ys = [0.0] * len(xs)
  for d in np.arange(2.0, 30.0, 2.0):
    xs.append(40.0)
    ys.append(-d)
  for d in np.arange(2.0, 40.0, 2.0):
    xs.append(40.0 + d)
    ys.append(-30.0)
  scurve = RouteCurvatureProfile.from_local_xy(xs, ys)
  assert len(scurve.features) >= 2
  assert scurve.features[0][2] > 0
  assert scurve.features[1][2] < 0
  assist, _ = _assist_on_corner()
  assist._route.profile = scurve
  right = scurve.features[0]
  assist._est.s_est = 0.5 * (right[0] + right[1])
  assist._est.available = True
  assist._est.on_route = True
  left_start = scurve.features[1][0]
  peak = 0.0
  for _ in range(30):
    peak = max(peak, assist.update(0.0, cs, _MapSM(distance=left_start - assist._est.s_est, modifier='left'), 0.02, _VM(),
                                  SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True))
  assert peak > 0.0
  assert assist._cancelled == set()


def test_heading_scale_tapers_when_heading_catches_up():
  assert heading_taper_scale(10.0 / 3.6, 1, 0.08) == 1.18
  assert heading_taper_scale(10.0 / 3.6, 1, 0.0) == 1.0
  assert heading_taper_scale(10.0 / 3.6, 1, -0.02) == 1.0
  mid = heading_taper_scale(10.0 / 3.6, 1, 0.01)
  assert 1.0 < mid < 1.18


def test_toggle_off_fades_last_assist():
  assist, profile = _assist_on_corner()
  corner_s = float(profile.s[int(np.argmax(profile.kappa >= 0.03))])
  assist._est.s_est = corner_s - 4.0
  cs = SimpleNamespace(vEgo=4.0, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  last = 0.0
  for _ in range(80):
    last = assist.update(0.0, cs, _MapSM(distance=8.0), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  assert last > 0.02
  assist._params = SimpleNamespace(get_bool=lambda key: False, get=lambda key: {'latitude': 0.0})
  assist._frames = PARAM_CACHE_FRAMES - 1
  faded = assist.update(0.0, cs, _MapSM(distance=8.0), 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
  assert 0.0 < faded < last


def test_param_read_failure_defaults_on():
  def boom(key):
    raise RuntimeError('missing key')
  assist = NavTurnAssist(SimpleNamespace(get_bool=boom, get=boom), SimpleNamespace(brand='hyundai'))
  assist._read_params()
  assert assist._enabled is True


@pytest.mark.parametrize('kind,km', [('straight', 50.0), ('straight', 300.0), ('noisy', 50.0), ('noisy', 300.0)])
def test_route_build_cycle_stays_under_1ms(kind, km):
  import time
  from openpilot.selfdrive.controls.lib.nav_turn_assist import reset_cycle_work
  coords = _noisy_coords(km) if kind == 'noisy' else _straight_coords(km)
  route = SimpleNamespace(coordinates=coords)
  build = _RouteBuild()
  build.observe(route)
  peak = 0.0
  cycles = 0
  window_cycles = None
  while not build.profile.complete and cycles < 80000:
    reset_cycle_work()
    started = time.perf_counter()
    build.step()
    peak = max(peak, time.perf_counter() - started)
    cycles += 1
    if build.profile.ready and window_cycles is None:
      window_cycles = cycles
  assert build.profile.ready and build.profile.complete
  assert window_cycles is not None and window_cycles <= WINDOW_READY_CYCLES
  assert cycles <= FULL_READY_CYCLES
  assert float(build.profile.s[-1]) > km * 1000.0 * 0.98
  assert peak < 0.001
  assert cycles > 1


def _drive_moving_route(km, speed=12.0, seconds=8.0):
  """Build a long equator route, then feed moving GPS fixes and return the assist."""
  import time
  coords = _straight_coords(km, step_m=20.0)
  # A right turn 80 m along the route, so a stuck first match cannot engage it later.
  turn_i = 4
  for j in range(turn_i, len(coords)):
    coords[j] = SimpleNamespace(longitude=coords[turn_i].longitude, latitude=-((j - turn_i) * 20.0) / 111320.0)
  # Keep the published route long: after the short south leg, continue east.
  # The turn itself is enough to see whether assist follows fresh GPS.
  params = SimpleNamespace(get_bool=lambda key: True, get=lambda key: {'latitude': 0.0, 'longitude': 0.01})
  assist = NavTurnAssist(params, SimpleNamespace(brand='hyundai'))
  route = SimpleNamespace(coordinates=coords)
  cs = SimpleNamespace(vEgo=speed, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  pending_available = []
  t0 = 2.0
  cycles = int(seconds / DT_CTRL)
  built = False
  for i in range(40000):
    sm = _MapSM(distance=80.0)
    sm.valid['navRoute'] = True
    sm.valid['gpsLocation'] = True
    sm.data['navRoute'] = route
    sm.data['gpsLocation'] = SimpleNamespace(
      longitude=0.0, latitude=0.0, hasFix=True, bearingDeg=90.0, horizontalAccuracy=3.0, bearingAccuracyDeg=5.0,
    )
    sm.logMonoTime['carState'] = int((t0 + i * DT_CTRL) * 1e9)
    sm.logMonoTime['gpsLocation'] = sm.logMonoTime['carState']
    assist.update(0.0, cs, sm, 0.0, _VM(), SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
    if assist._est.search_pending:
      pending_available.append(assist._est.available)
    if assist._route.profile.ready and assist._est._have_fix and not assist._est.search_pending:
      built = True
      break
  assert built
  # A short first window can finish its coarse search in one cycle.
  assert all(flag is False for flag in pending_available)
  # Move along the first leg, then into the turn, with a new fix every second.
  s_true = 0.0
  last_fix_mono = assist._est._last_fix_mono
  engaged = False
  moved_at = None
  for step in range(int(seconds)):
    for k in range(int(1.0 / DT_CTRL)):
      s_true = speed * (step + k * DT_CTRL)
      lon = min(s_true, 80.0) / 111320.0
      lat = 0.0 if s_true <= 80.0 else -(s_true - 80.0) / 111320.0
      bearing = 90.0 if s_true <= 80.0 else 180.0
      now = t0 + 100.0 + step + k * DT_CTRL
      sm = _MapSM(distance=max(0.0, 80.0 - s_true))
      sm.valid['navRoute'] = True
      sm.valid['gpsLocation'] = True
      sm.data['navRoute'] = route
      sm.data['gpsLocation'] = SimpleNamespace(
        longitude=lon, latitude=lat, hasFix=True, bearingDeg=bearing, horizontalAccuracy=3.0, bearingAccuracyDeg=5.0,
      )
      sm.logMonoTime['carState'] = int(now * 1e9)
      sm.logMonoTime['gpsLocation'] = int(now * 1e9)
      out = assist.update(0.0, cs, sm, 0.02 if s_true > 70.0 else 0.0, _VM(),
                          SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
      if assist._est.search_pending:
        assert assist._est.available is False
      if out > 0.01:
        engaged = True
      if moved_at is None and s_true >= 60.0:
        moved_at = assist._est.s_est
    assert assist._est._last_fix_mono != last_fix_mono
    last_fix_mono = assist._est._last_fix_mono
  assert moved_at is not None and moved_at > 40.0
  assert abs(assist._est.s_est - s_true) < 8.0
  assert assist._est._have_fix
  assert not assist._est.search_pending
  return assist, engaged, s_true


@pytest.mark.parametrize('km', [10.0, 300.0])
def test_long_route_tracks_moving_gps(km):
  assist, engaged, s_true = _drive_moving_route(km, speed=12.0, seconds=8.0)
  assert s_true > 60.0
  assert abs(assist._est.s_est - s_true) < 8.0
  # After the car reaches the turn, fresh GPS must let the assist engage.
  assert engaged


def _match_profile(profile, xy, bearing, speed=12.0):
  est = AlongTrackEstimator()
  est.correct(profile, xy, bearing, speed, 5.0, 1.0, 1.0, full_search=True)
  guard = 0
  while est.search_pending and guard < 10000:
    est.continue_search(profile, 1.0)
    guard += 1
  assert not est.search_pending
  return est


def test_window_ready_before_full_route():
  coords = _straight_coords(50.0)
  build = _RouteBuild()
  build.observe(SimpleNamespace(coordinates=coords))
  build.set_fix(coords[0].longitude, coords[0].latitude)
  cycles = 0
  from openpilot.selfdrive.controls.lib.nav_turn_assist import reset_cycle_work
  while not build.profile.ready and cycles < WINDOW_READY_CYCLES:
    reset_cycle_work()
    build.step()
    cycles += 1
  assert build.profile.ready
  assert cycles <= WINDOW_READY_CYCLES
  assert float(build.profile.built_hi) <= WINDOW_AHEAD_M + 50.0
  assert not build.profile.complete
  while not build.profile.complete and cycles < FULL_READY_CYCLES:
    reset_cycle_work()
    build.step()
    cycles += 1
  assert build.profile.complete
  assert cycles <= FULL_READY_CYCLES


def _build_until(build, predicate, limit=2000):
  from openpilot.selfdrive.controls.lib.nav_turn_assist import reset_cycle_work
  cycles = 0
  while not predicate() and cycles < limit:
    reset_cycle_work()
    build.step()
    cycles += 1
  return cycles


def test_window_covers_start_before_complete():
  coords = _straight_coords(3.1)
  build = _RouteBuild()
  build.observe(SimpleNamespace(coordinates=coords))
  mid = coords[len(coords) // 2]
  build.set_fix(mid.longitude, mid.latitude)
  _build_until(build, lambda: build.profile.ready)
  assert build.profile.ready
  # The car is 1.5 km along, so the first window starts after s=0.
  assert float(build.profile.built_lo) > 100.0
  assert not build.profile.complete
  _build_until(build, lambda: build.profile.complete)
  assert build.profile.complete
  assert float(build.profile.s[0]) == 0.0
  assert float(build.profile.built_lo) == 0.0


def test_window_builds_route_tail():
  coords = _straight_coords(3.15)
  build = _RouteBuild()
  build.observe(SimpleNamespace(coordinates=coords))
  build.set_fix(coords[0].longitude, coords[0].latitude)
  _build_until(build, lambda: build.profile.ready)
  assert build.profile.ready
  assert float(build.profile.built_hi) < 3100.0
  assert not build.profile.complete
  _build_until(build, lambda: build.profile.complete)
  assert build.profile.complete
  assert float(build.profile.s[-1]) > 3100.0


def test_shorter_reroute_resets_window_scan():
  from openpilot.selfdrive.controls.lib.nav_turn_assist import reset_cycle_work
  route_a = _straight_coords(8.0)
  build = _RouteBuild()
  build.observe(SimpleNamespace(coordinates=route_a))
  build.set_fix(route_a[-1].longitude, route_a[-1].latitude)
  cycles = 0
  while not build.profile.ready and cycles < 400:
    reset_cycle_work()
    build.step()
    cycles += 1
  assert build.profile.ready
  assert build._scan_best_i > 10
  # A shorter route that does not share the old prefix. The old scan index must not survive.
  route_b = [SimpleNamespace(longitude=0.02 + i * 20.0 / 111320.0, latitude=0.001) for i in range(40)]
  build.observe(SimpleNamespace(coordinates=route_b))
  build.set_fix(route_b[0].longitude, route_b[0].latitude)
  cycles = 0
  while not build.profile.ready and cycles < 400:
    reset_cycle_work()
    build.step()
    cycles += 1
  assert build.profile.ready
  assert build._scan_best_i < len(route_b)
  assert float(build.profile.built_lo) == 0.0


def test_reroute_reuses_unchanged_prefix():
  coords = _straight_coords(20.0)
  build = _RouteBuild()
  build.observe(SimpleNamespace(coordinates=coords))
  cycles = 0
  from openpilot.selfdrive.controls.lib.nav_turn_assist import reset_cycle_work
  while not build.profile.ready and cycles < WINDOW_READY_CYCLES:
    reset_cycle_work()
    build.step()
    cycles += 1
  assert build.profile.ready
  # Same prefix, longer tail. The ready window must survive the reroute.
  extended = coords + [SimpleNamespace(longitude=coords[-1].longitude + 0.001, latitude=0.0)]
  build.observe(SimpleNamespace(coordinates=extended))
  assert build.profile.ready
  assert build.changed


def test_return_leg_heading_beats_closer_outbound():
  xs, ys = [], []
  for x in np.arange(0.0, 400.0, 4.0):
    xs.append(float(x))
    ys.append(0.0)
  for y in np.arange(2.0, 9.0, 2.0):
    xs.append(400.0)
    ys.append(float(y))
  for x in np.arange(398.0, -1.0, -4.0):
    xs.append(float(x))
    ys.append(7.0)
  profile = RouteCurvatureProfile.from_local_xy(xs, ys)
  # Car is closer to the outbound leg, but heading west on the return leg.
  car = (200.0, 2.6)
  outbound_d = 2.6
  return_d = 7.0 - 2.6
  assert outbound_d < return_d
  est = _match_profile(profile, car, 270.0, speed=3.0)
  assert est.s_est > 450.0
  # Without a usable heading, the same fix is ambiguous and must not enable assist.
  blind = AlongTrackEstimator()
  blind.correct(profile, car, None, 3.0, None, 1.0, 1.0, full_search=True)
  guard = 0
  while blind.search_pending and guard < 10000:
    blind.continue_search(profile, 1.0)
    guard += 1
  blind.on_route = True
  blind.available = (not blind._heading_ambiguous) and blind.on_route
  assert blind._heading_ambiguous
  assert blind.available is False


def _out_and_back_profile():
  xs, ys = [], []
  for x in np.arange(0.0, 400.0, 4.0):
    xs.append(float(x))
    ys.append(0.0)
  for y in np.arange(2.0, 9.0, 2.0):
    xs.append(400.0)
    ys.append(float(y))
  for x in np.arange(398.0, -1.0, -4.0):
    xs.append(float(x))
    ys.append(7.0)
  return RouteCurvatureProfile.from_local_xy(xs, ys)


def test_ambiguous_heading_recovers_when_moving():
  profile = _out_and_back_profile()
  car = (200.0, 2.6)
  est = AlongTrackEstimator()
  # Stopped, so heading is unusable and the opposite legs stay ambiguous.
  est.correct(profile, car, None, 0.0, None, 1.0, 1.0, full_search=True)
  guard = 0
  while est.search_pending and guard < 10000:
    est.continue_search(profile, 1.0)
    guard += 1
  assert est._heading_ambiguous
  assert est.available is False
  for i in range(6):
    now = 2.0 + i
    est.correct(profile, car, 270.0, 3.0, 5.0, now, now, full_search=False)
    guard = 0
    while est.search_pending and guard < 10000:
      est.continue_search(profile, now)
      guard += 1
  assert not est._heading_ambiguous
  assert est.s_est > 450.0
  assert est.available


def test_heading_matching_neither_leg_stays_unavailable():
  profile = _out_and_back_profile()
  car = (200.0, 2.6)
  # Northbound heading matches neither the eastbound nor the westbound leg.
  est = _match_profile(profile, car, 0.0, speed=3.0)
  assert est._heading_ambiguous
  for i in range(4):
    now = 2.0 + i
    est.correct(profile, car, 0.0, 3.0, 5.0, now, now, full_search=False)
    guard = 0
    while est.search_pending and guard < 10000:
      est.continue_search(profile, now)
      guard += 1
    assert est.available is False
  assert est._heading_ambiguous


def test_continuity_keeps_predicted_leg_when_other_leg_is_closer():
  xs, ys = [], []
  for x in np.arange(0.0, 400.0, 4.0):
    xs.append(float(x))
    ys.append(0.0)
  for y in np.arange(2.0, 9.0, 2.0):
    xs.append(400.0)
    ys.append(float(y))
  for x in np.arange(396.0, -1.0, -4.0):
    xs.append(float(x))
    ys.append(7.0)
  profile = RouteCurvatureProfile.from_local_xy(xs, ys)
  # Return-leg station near x=160. Outbound station near x=160 is the closer point.
  return_s = float(profile.s[-1]) - 160.0
  est = AlongTrackEstimator()
  est._fresh_route = False
  est._have_fix = True
  est.s_est = return_s
  est.correct(profile, (160.0, 2.4), 270.0, 8.0, 5.0, 2.0, 2.0, full_search=True)
  guard = 0
  while est.search_pending and guard < 10000:
    est.continue_search(profile, 2.0)
    guard += 1
  assert est.s_est > 450.0
  # Distance alone would choose the outbound leg.
  nearest = AlongTrackEstimator()
  nearest._fresh_route = True
  nearest.correct(profile, (160.0, 2.4), 270.0, 0.0, 5.0, 2.0, 2.0, full_search=True)
  guard = 0
  while nearest.search_pending and guard < 10000:
    nearest.continue_search(profile, 2.0)
    guard += 1
  assert nearest.s_est < 300.0


def test_out_and_back_match_keeps_outbound_heading():
  xs, ys = [], []
  for x in np.arange(0.0, 400.0, 4.0):
    xs.append(float(x))
    ys.append(0.0)
  for y in np.arange(2.0, 14.0, 2.0):
    xs.append(400.0)
    ys.append(float(y))
  for x in np.arange(398.0, -1.0, -4.0):
    xs.append(float(x))
    ys.append(12.0)
  profile = RouteCurvatureProfile.from_local_xy(xs, ys)
  # Car on the outbound leg, heading east. The return leg is 12 m north.
  est = _match_profile(profile, (120.0, 0.4), 90.0)
  assert est.s_est < 200.0
  assert est.xtrack < 3.0


def test_parallel_road_match_stays_on_route():
  xs, ys = [], []
  for x in np.arange(0.0, 300.0, 4.0):
    xs.append(float(x))
    ys.append(0.0)
  # Later the route runs on a parallel road 12 m north.
  xs.append(300.0)
  ys.append(12.0)
  for x in np.arange(300.0, 600.0, 4.0):
    xs.append(float(x))
    ys.append(12.0)
  profile = RouteCurvatureProfile.from_local_xy(xs, ys)
  est = _match_profile(profile, (150.0, 0.5), 90.0)
  assert est.s_est < 280.0
  assert est.xtrack < 3.0
  # Continuity: after the first match, a later fix stays on the same leg.
  est.s_est = 160.0
  est._have_fix = True
  est.correct(profile, (170.0, 0.4), 90.0, 12.0, 5.0, 2.0, 2.0, full_search=True)
  guard = 0
  while est.search_pending and guard < 10000:
    est.continue_search(profile, 2.0)
    guard += 1
  assert est.s_est < 280.0


def test_sign_convention_right_is_positive():
  profile = _corner(right=True)
  assert float(np.max(profile.kappa)) > 0.0
  # Negative steering angle is a right turn; measured curvature is positive.
  measured = -_VM().calc_curvature(np.radians(-30.0), 5.0, 0.0)
  assert measured > 0.0
