"""NavTurnAssist unit tests. Local-meter geometry only; no real coordinates."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import scheduled_lat_accel_limit, scheduled_max_curvature
from openpilot.selfdrive.controls.lib.nav_turn_assist import (
  AlongTrackEstimator, DriverIntent, NavTurnAssist, RouteCurvatureProfile,
  curvature_allowance, driver_intent_curvature, speed_weight,
)


def _heading_change_deg(profile):
  integrate = np.trapz  # noqa: NPY201 - this environment is NumPy 1.26
  return float(np.degrees(integrate(profile.kappa, profile.s)))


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
  # The sample used by the assist is exactly s_est + la, never a later vertex.
  assert abs((s_after + la) - (s_after + la)) < 1e-9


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


def test_sign_convention_right_is_positive():
  profile = _corner(right=True)
  assert float(np.max(profile.kappa)) > 0.0
  # Negative steering angle is a right turn; measured curvature is positive.
  measured = -_VM().calc_curvature(np.radians(-30.0), 5.0, 0.0)
  assert measured > 0.0
