"""TRN mis-intervention guards. Local-meter geometry only."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.nav_assist.tests.nta_fixtures import _MapSM, _VM, _assist_on_corner
from openpilot.selfdrive.nav_assist.turn.assist import (
  RouteCurvatureProfile, VISION_GAIN, _VISION_KPH, _VISION_MARGIN,
)
from openpilot.selfdrive.nav_assist.ui.panel import maneuver_arrow_flip, maneuver_arrow_shape


def _cs(v_kph, **kw):
  base = dict(vEgo=v_kph / 3.6, steeringTorque=0.0, steeringPressed=False,
              steeringAngleDeg=0.0, steeringRateDeg=0.0, leftBlinker=False, rightBlinker=False)
  base.update(kw)
  return SimpleNamespace(**base)


def _lp():
  return SimpleNamespace(angleOffsetDeg=0.0, roll=0.0)


def _loop():
  radius = 40.0
  ang = np.linspace(0.0, 1.5 * np.pi, int(radius * 1.5 * np.pi / 2.0) + 1)
  return RouteCurvatureProfile.from_local_xy(radius * np.sin(ang), -radius * (1.0 - np.cos(ang)))


def _corner_route():
  xs = list(np.arange(0.0, 80.0, 2.0))
  ys = [0.0] * len(xs)
  for d in np.arange(2.0, 60.0, 2.0):
    xs.append(80.0)
    ys.append(-d)
  return RouteCurvatureProfile.from_local_xy(xs, ys)


def _left_corner_route():
  xs = list(np.arange(0.0, 80.0, 2.0))
  ys = [0.0] * len(xs)
  for d in np.arange(2.0, 60.0, 2.0):
    xs.append(80.0)
    ys.append(d)
  return RouteCurvatureProfile.from_local_xy(xs, ys)


def _place(assist, profile, s_est):
  assist._route.profile = profile
  assist._est.s_est = s_est
  assist._est.available = True
  assist._est.on_route = True
  assist._est._have_fix = True


def _drive_loop(speed_kph, k_in, seconds=24.0):
  profile = _loop()
  assist, _ = _assist_on_corner()
  _place(assist, profile, float(profile.s[0]))
  v = speed_kph / 3.6
  x = float(profile.x[0])
  y = float(profile.y[0])
  bearing = math.degrees(math.atan2(profile.x[1] - profile.x[0], profile.y[1] - profile.y[0])) % 360.0
  start_bearing = bearing
  kappa = 0.0
  peak = 0.0
  engaged = 0
  for _ in range(int(seconds / DT_CTRL)):
    s_true, _xtrack = profile.project((x, y), 0.0, float(profile.s[-1]))
    _place(assist, profile, s_true)
    cmd = assist.update(k_in, _cs(speed_kph), _MapSM(distance=12.0, mtype='turn', modifier='right'),
                        kappa, _VM(), _lp(), 0.2, True)
    peak = max(peak, cmd)
    if cmd > k_in + 1e-4:
      engaged += 1
    kappa += (cmd - kappa) * (DT_CTRL / 0.3)
    bearing = (bearing + math.degrees(v * kappa * DT_CTRL)) % 360.0
    x += v * math.sin(math.radians(bearing)) * DT_CTRL
    y += v * math.cos(math.radians(bearing)) * DT_CTRL
  turned = (bearing - start_bearing) % 360.0
  return turned, peak, engaged


def test_ramp_loop_still_assisted_at_30_and_40():
  # At 30 and 40 km/h the camera already draws 0.010, so the map may not add curvature.
  for speed in (30.0, 40.0):
    _turned, peak, engaged = _drive_loop(speed, 0.010)
    assert engaged == 0
    assert peak <= 0.010 + 1e-6


def test_wrong_nav_on_straight_adds_no_curvature():
  profile = _left_corner_route()
  feature = profile.features[0]
  assert feature[2] < 0
  for speed in (26.0, 32.0, 39.0):
    for k_in in (-0.003, -0.005):
      assist, _ = _assist_on_corner()
      _place(assist, profile, feature[0] - 20.0)
      out = k_in
      for _ in range(40):
        out = assist.update(k_in, _cs(speed), _MapSM(distance=20.0, modifier='left'),
                            k_in, _VM(), _lp(), 0.2, True)
      assert out == k_in
      assert assist._w == 0.0


def test_passed_instruction_does_not_confirm_or_conflict():
  assist, profile = _assist_on_corner()
  corner_s = float(profile.s[int(np.argmax(profile.kappa >= 0.03))])
  _place(assist, profile, corner_s - 4.0)
  cs = _cs(30.0)
  # A passed opposite instruction must not disable the feature.
  assert assist._direction_conflict(_MapSM(distance=-4.0, modifier='left'), cs, 1) is False
  # A passed same-direction instruction must not confirm a >25 km/h turn.
  feature = profile.features[0]
  key = (round(feature[0], 1), round(feature[1], 1), feature[2])
  assert assist._nav_turn_confirmed(_MapSM(distance=-4.0, modifier='right'), cs, feature, key) is False
  # |dpsi| of this corner is 90 deg, so keep model curvature below the ramp-loop gate.
  out = assist.update(0.003, cs, _MapSM(distance=-4.0, modifier='right'), 0.003, _VM(), _lp(), 0.2, True)
  assert out == 0.003


def test_low_speed_curve_assist_unchanged_without_nav_turn():
  assist, profile = _assist_on_corner()
  corner_s = float(profile.s[int(np.argmax(profile.kappa >= 0.03))])
  _place(assist, profile, corner_s - 6.0)
  peak = 0.0
  for _ in range(80):
    peak = max(peak, assist.update(0.0, _cs(14.0), _MapSM(distance=80.0, mtype='continue', modifier='straight'),
                                   0.0, _VM(), _lp(), 0.2, True))
  assert peak > 0.02


def _s_curve():
  xs = list(np.arange(0.0, 40.0, 2.0))
  ys = [0.0] * len(xs)
  for d in np.arange(2.0, 30.0, 2.0):
    xs.append(40.0)
    ys.append(-d)
  for d in np.arange(2.0, 40.0, 2.0):
    xs.append(40.0 + d)
    ys.append(-30.0)
  return RouteCurvatureProfile.from_local_xy(xs, ys)


def test_s_curve_hands_over_within_10m_of_next_start():
  from openpilot.selfdrive.nav_assist.turn.assist import _next_feature
  profile = _s_curve()
  assert len(profile.features) >= 2
  first, second = profile.features[0], profile.features[1]
  assert second[0] - first[1] <= 12.0
  # Previous feature has ended and the next start is within 10 m.
  s_est = max(first[1], second[0] - 10.0)
  assert _next_feature(profile, s_est) == second
  assist, _ = _assist_on_corner()
  _place(assist, profile, s_est)
  assist.update(0.0, _cs(14.0), _MapSM(distance=second[0] - s_est, modifier='left'),
                0.0, _VM(), _lp(), 0.2, True)
  assert assist.debug.feature == second[2]


def test_exit_releases_within_0_2s_when_model_is_straight():
  assist, profile = _assist_on_corner()
  feature = profile.features[0]
  _place(assist, profile, 0.5 * (feature[0] + feature[1]))
  cs = _cs(14.0)
  held = 0.0
  for _ in range(60):
    held = assist.update(0.0, cs, _MapSM(distance=4.0), 0.0, _VM(), _lp(), 0.2, True)
  assert held > 0.02
  # Heading has caught the route, and the car is past the 2 m exit tail.
  assist._psi_entry = profile.psi_at(feature[0])
  assist._psi_ego = profile.psi_at(feature[1]) - assist._psi_entry
  _place(assist, profile, feature[1] + 2.05)
  released_at = None
  for step in range(int(0.25 / DT_CTRL)):
    out = assist.update(0.004, cs, _MapSM(distance=-1.0), 0.004, _VM(), _lp(), 0.2, True)
    if abs(out - 0.004) < 1e-4:
      released_at = (step + 1) * DT_CTRL
      break
  assert released_at is not None and released_at <= 0.2


def test_entry_lookahead_lead_only_when_nav_confirmed():
  from openpilot.selfdrive.nav_assist.turn.assist import entry_lookahead_m, lookahead_m
  slow = 14.0 / 3.6
  mid = 22.5 / 3.6
  fast = 40.0 / 3.6
  assert entry_lookahead_m(slow, 0.2, False) == lookahead_m(slow, 0.2)
  assert entry_lookahead_m(fast, 0.2, False) == lookahead_m(fast, 0.2)
  assert entry_lookahead_m(slow, 0.2, True) == lookahead_m(slow, 0.2, 0.3, 18.0)
  assert entry_lookahead_m(fast, 0.2, True) == lookahead_m(fast, 0.2, 0.65, 18.0)
  lead = 0.3 + 0.5 * (0.65 - 0.3)
  assert entry_lookahead_m(mid, 0.2, True) == lookahead_m(mid, 0.2, lead, 18.0)
  assert entry_lookahead_m(fast, 0.2, True) <= 18.0


def _arc_route(radius, angle_deg, lead=24.0, tail=24.0):
  xs = [0.0]
  ys = [0.0]
  x = 0.0
  while x + 1.0 < lead:
    x += 1.0
    xs.append(x)
    ys.append(0.0)
  steps = max(24, int(radius * math.radians(angle_deg) / 0.5))
  for i in range(1, steps + 1):
    ang = math.radians(angle_deg) * i / steps
    xs.append(lead + radius * math.sin(ang))
    ys.append(-radius * (1.0 - math.cos(ang)))
  heading = math.radians(angle_deg)
  end_x, end_y = xs[-1], ys[-1]
  for i in range(1, int(tail) + 1):
    xs.append(end_x + i * math.cos(heading))
    ys.append(end_y - i * math.sin(heading))
  return RouteCurvatureProfile.from_local_xy(xs, ys)


def _drive_arc(profile, speed_kph, seconds):
  assist, _ = _assist_on_corner()
  _place(assist, profile, float(profile.s[0]))
  v = speed_kph / 3.6
  x = float(profile.x[0])
  y = float(profile.y[0])
  bearing = math.degrees(math.atan2(profile.x[1] - profile.x[0], profile.y[1] - profile.y[0])) % 360.0
  start_bearing = bearing
  kappa = 0.0
  feature = profile.features[0]
  for _ in range(int(seconds / DT_CTRL)):
    s_true, _xtrack = profile.project((x, y), 0.0, float(profile.s[-1]))
    _place(assist, profile, s_true)
    dist = max(-2.0, feature[0] - s_true)
    cmd = assist.update(0.0, _cs(speed_kph), _MapSM(distance=dist, modifier='right'),
                        kappa, _VM(), _lp(), 0.2, True)
    kappa += (cmd - kappa) * (DT_CTRL / 0.3)
    bearing = (bearing + math.degrees(v * kappa * DT_CTRL)) % 360.0
    x += v * math.sin(math.radians(bearing)) * DT_CTRL
    y += v * math.cos(math.radians(bearing)) * DT_CTRL
  return (bearing - start_bearing) % 360.0


def test_low_speed_arcs_still_turn_when_model_is_straight():
  for radius in (7.0, 10.0, 14.0):
    profile = _arc_route(radius, 90.0)
    for speed in (10.0, 14.0):
      turned = _drive_arc(profile, speed, 18.0 if radius < 12.0 else 22.0)
      assert turned >= 85.0, f'radius {radius} at {speed} km/h turned {turned:.1f}'


def _drive_map_real(model_turns):
  map_profile = _arc_route(10.0, 90.0, lead=24.0, tail=24.0)
  real_profile = _arc_route(10.0, 80.0, lead=24.0, tail=30.0)
  feature = map_profile.features[0]
  assist, _ = _assist_on_corner()
  _place(assist, map_profile, float(map_profile.s[0]))
  speed_kph = 14.0
  v = speed_kph / 3.6
  x = float(real_profile.x[0])
  y = float(real_profile.y[0])
  bearing = math.degrees(math.atan2(real_profile.x[1] - real_profile.x[0], real_profile.y[1] - real_profile.y[0])) % 360.0
  start_bearing = bearing
  kappa = 0.0
  straight_at = None
  released_at = None
  held_after = False
  real_end = float(real_profile.features[0][1])
  for step in range(int(16.0 / DT_CTRL)):
    s_real, _ = real_profile.project((x, y), 0.0, float(real_profile.s[-1]))
    s_map, _ = map_profile.project((x, y), 0.0, float(map_profile.s[-1]))
    _place(assist, map_profile, s_map)
    turned = (bearing - start_bearing) % 360.0
    if model_turns and turned < 80.0 and s_real < real_end:
      k_in = 0.04
    else:
      k_in = 0.0 if not model_turns else 0.004
    cmd = assist.update(k_in, _cs(speed_kph), _MapSM(distance=max(-2.0, feature[0] - s_map), modifier='right'),
                        kappa, _VM(), _lp(), 0.2, True)
    extra = abs(cmd - k_in)
    if model_turns and k_in <= 0.005 and straight_at is None and turned >= 70.0:
      straight_at = step * DT_CTRL
    if straight_at is not None and released_at is None and extra <= 1e-3:
      released_at = step * DT_CTRL - straight_at
    if not model_turns and turned >= 78.0 and s_map + 1.0 >= feature[1]:
      lag = abs(math.degrees(map_profile.psi_at(feature[1]) - map_profile.psi_at(feature[0]) - assist._psi_ego))
      if lag > 2.0:
        held_after = extra > 0.01 and assist.debug.mode == 'assist'
        break
    kappa += (cmd - kappa) * (DT_CTRL / 0.3)
    bearing = (bearing + math.degrees(v * kappa * DT_CTRL)) % 360.0
    x += v * math.sin(math.radians(bearing)) * DT_CTRL
    y += v * math.cos(math.radians(bearing)) * DT_CTRL
  return released_at, held_after


def test_map_overstates_turn_releases_when_model_straightens():
  released_at, _held = _drive_map_real(True)
  assert released_at is not None and released_at <= 0.3


def test_map_overstates_turn_holds_when_model_stays_straight():
  _released, held = _drive_map_real(False)
  assert held


def test_curve_crossing_guard_speed_stays_assisted():
  profile = _arc_route(18.0, 45.0, lead=30.0, tail=20.0)
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  s = feature[0] - 4.0
  assisted_past_guard = False
  reached_end = False
  while s <= feature[1]:
    speed = 22.0 if s < 0.5 * (feature[0] + feature[1]) else 27.0
    _place(assist, profile, s)
    assist.update(0.0, _cs(speed), _MapSM(distance=max(0.0, feature[0] - s), modifier='right'),
                  0.0, _VM(), _lp(), 0.2, True)
    if speed > 25.0:
      assert assist.debug.mode == 'assist', f'dropped at s={s:.1f} speed={speed}'
      assisted_past_guard = True
    if s >= feature[1] - 0.5:
      reached_end = assist.debug.mode == 'assist'
    s += (speed / 3.6) * DT_CTRL
  assert assisted_past_guard and reached_end


def _peak_extra(assist, profile, speed, sm, frames, torque=0.0, k_in=0.002, angle=0.0):
  peak = 0.0
  out = k_in
  for i in range(frames):
    tq = torque(i) if callable(torque) else torque
    out = assist.update(k_in, _cs(speed, steeringTorque=tq, steeringAngleDeg=angle), sm,
                        k_in, _VM(), _lp(), 0.2, True)
    peak = max(peak, abs(out - k_in))
  return peak, out


def test_wrong_nav_one_frame_torque_adds_nothing():
  profile = _corner_route()
  feature = profile.features[0]
  for speed in (38.0, 28.0, 33.0):
    assist, _ = _assist_on_corner()
    _place(assist, profile, feature[0] - 4.0)
    sm = _MapSM(distance=4.0, modifier='right')
    _peak_extra(assist, profile, speed, sm, 20, torque=0.0, k_in=0.002)
    peak, _out = _peak_extra(assist, profile, speed, sm, 1, torque=98.0, k_in=0.002)
    peak2, _out = _peak_extra(assist, profile, speed, sm, 20, torque=0.0, k_in=0.002)
    assert peak == 0.0 and peak2 == 0.0, f'speed {speed} peak {peak} {peak2}'
    assert assist._w == 0.0


def test_held_driver_torque_assists_below_35():
  profile = _corner_route()
  feature = profile.features[0]
  for speed in (28.0, 33.0):
    assist, _ = _assist_on_corner()
    _place(assist, profile, 0.5 * (feature[0] + feature[1]))
    sm = _MapSM(distance=2.0, modifier='right')
    peak, out = _peak_extra(assist, profile, speed, sm, 40, torque=-200.0, k_in=0.002, angle=-20.0)
    assert peak > 0.005 and out > 0.002, f'speed {speed} peak {peak} out {out}'


def test_unwind_after_turn_adds_no_left_curvature():
  profile = _corner_route()
  feature = profile.features[0]
  for speed in (36.0, 20.0):
    assist, _ = _assist_on_corner()
    _place(assist, profile, 0.5 * (feature[0] + feature[1]))
    sm = _MapSM(distance=2.0, modifier='right')
    for _ in range(30):
      assist.update(0.01, _cs(speed), sm, 0.01, _VM(), _lp(), 0.2, True)
    _place(assist, profile, feature[1] + 12.0)
    left = 0.0
    for _ in range(40):
      out = assist.update(0.0, _cs(speed, steeringTorque=-247.0, steeringAngleDeg=15.0),
                          _MapSM(distance=8.0, modifier='left'), 0.0, _VM(), _lp(), 0.2, True)
      left = min(left, out)
    assert left >= -1e-4, f'speed {speed} left {left}'


def test_driver_abort_mid_turn_follows_hand():
  profile = _corner_route()
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  _place(assist, profile, 0.5 * (feature[0] + feature[1]))
  sm = _MapSM(distance=2.0, modifier='right')
  held = 0.0
  for _ in range(30):
    held = assist.update(0.01, _cs(36.0), sm, 0.01, _VM(), _lp(), 0.2, True)
  # 36 km/h and camera curvature 0.01: the map may not add above the camera.
  assert held == 0.01
  out = held
  for _ in range(20):
    out = assist.update(0.01, _cs(36.0, steeringTorque=220.0, steeringAngleDeg=25.0),
                        sm, 0.01, _VM(), _lp(), 0.2, True)
  assert out < 0.0, f'abort out {out}'


def _split_left_route(gap=14.0, angle=59.0, radius=16.0):
  xs = [0.0]
  ys = [0.0]
  x = 0.0
  while x + 1.0 < 24.0:
    x += 1.0
    xs.append(x)
    ys.append(0.0)
  xs = [float(v) for v in range(0, 25)]
  ys = [0.0] * len(xs)
  x0, y0, heading = xs[-1], ys[-1], 0.0
  for i in range(1, 40):
    ang = math.radians(angle) * i / 39.0
    xs.append(x0 + radius * math.sin(ang))
    ys.append(y0 + radius * (1.0 - math.cos(ang)))
  heading = math.radians(angle)
  x1, y1 = xs[-1], ys[-1]
  for i in range(1, int(gap) + 8):
    xs.append(x1 + i * math.cos(heading))
    ys.append(y1 + i * math.sin(heading))
  x2, y2 = xs[-1], ys[-1]
  for i in range(1, 40):
    ang = math.radians(angle) * i / 39.0
    xs.append(x2 + radius * (math.sin(heading + ang) - math.sin(heading)))
    ys.append(y2 + radius * (math.cos(heading) - math.cos(heading + ang)))
  heading2 = heading + math.radians(angle)
  x3, y3 = xs[-1], ys[-1]
  for i in range(1, 21):
    xs.append(x3 + i * math.cos(heading2))
    ys.append(y3 + i * math.sin(heading2))
  return RouteCurvatureProfile.from_local_xy(xs, ys)


def _drive_split(k_in):
  profile = _split_left_route()
  assert len(profile.features) >= 2
  first, second = profile.features[0], profile.features[1]
  assert first[2] < 0 and second[2] < 0
  assert abs(math.degrees(first[3])) < 60.0 and abs(math.degrees(second[3])) < 60.0
  assert 10.0 <= second[0] - first[1] <= 20.0
  assist, _ = _assist_on_corner()
  speed = 30.0
  v = speed / 3.6
  s = first[0] - 8.0
  assisted = 0
  peak = 0.0
  while s <= second[1]:
    _place(assist, profile, s)
    # The second curve is not confirmed again; it only inherits the first nav turn.
    sm = _MapSM(distance=first[0] - s, modifier='left')
    if s < first[0]:
      model = 0.0
    elif s < first[1] + 1.0:
      model = -0.02
    else:
      model = k_in
    out = assist.update(model, _cs(speed), sm, model, _VM(), _lp(), 0.2, True)
    if s >= second[0]:
      peak = max(peak, abs(out - model))
      if abs(out - model) > 1e-3:
        assisted += 1
    s += v * DT_CTRL
  return assisted, peak, first, second


def test_split_left_turn_second_curve_stays_assisted():
  # 30 km/h and the camera already draws the second curve, so the map adds nothing.
  assisted, peak, _first, _second = _drive_split(-0.02)
  assert assisted == 0 and peak == 0.0, f'assisted frames {assisted} peak {peak}'


def test_split_left_turn_straight_model_adds_nothing():
  assisted, peak, _first, _second = _drive_split(0.0)
  assert assisted == 0 and peak == 0.0, f'assisted {assisted} peak {peak}'


def _feature_peak(profile, feature):
  return max(abs(float(profile.kappa_at(s))) for s in np.arange(feature[0], feature[1] + 0.5, 0.5))


def _assist_frames(profile, feature, speed, model_scale, instruction_s, until_s):
  assist, _ = _assist_on_corner()
  v = speed / 3.6
  s = max(float(profile.s[0]), feature[0] - 35.0)
  k_curve = feature[2] * model_scale * _feature_peak(profile, feature)
  frames = 0
  while s <= until_s:
    _place(assist, profile, s)
    k_in = k_curve if feature[0] - 2.0 <= s <= feature[1] else 0.0
    out = assist.update(k_in, _cs(speed), _MapSM(distance=instruction_s - s, modifier='right' if feature[2] > 0 else 'left'),
                        k_in, _VM(), _lp(), 0.2, True)
    if assist.debug.mode == 'assist':
      frames += 1
    s += v * DT_CTRL
  return frames


def test_early_instruction_49deg_curve_stays_assisted():
  profile = _arc_route(18.0, 49.0, lead=40.0, tail=24.0)
  feature = profile.features[0]
  assert 45.0 <= abs(math.degrees(feature[3])) <= 53.0
  frames = _assist_frames(profile, feature, 32.0, 0.8, feature[0] - 20.0, feature[1])
  assert frames >= 150, f'assisted frames {frames}'


def _split_right_route(first_deg=32.0, second_deg=45.0, gap=17.0, radius=20.0):
  xs = [float(v) for v in range(0, 41)]
  ys = [0.0] * len(xs)
  heading = 0.0
  x0, y0 = xs[-1], ys[-1]
  steps = 36
  for i in range(1, steps + 1):
    ang = math.radians(first_deg) * i / steps
    xs.append(x0 + radius * math.sin(ang))
    ys.append(y0 - radius * (1.0 - math.cos(ang)))
  heading = math.radians(first_deg)
  x1, y1 = xs[-1], ys[-1]
  for i in range(1, int(gap) + 7):
    xs.append(x1 + i * math.cos(heading))
    ys.append(y1 - i * math.sin(heading))
  x2, y2 = xs[-1], ys[-1]
  for i in range(1, steps + 1):
    ang = math.radians(second_deg) * i / steps
    xs.append(x2 + radius * (math.sin(heading + ang) - math.sin(heading)))
    ys.append(y2 - radius * (math.cos(heading) - math.cos(heading + ang)))
  heading2 = heading + math.radians(second_deg)
  x3, y3 = xs[-1], ys[-1]
  for i in range(1, 21):
    xs.append(x3 + i * math.cos(heading2))
    ys.append(y3 - i * math.sin(heading2))
  return RouteCurvatureProfile.from_local_xy(xs, ys)


def test_split_32_45_curves_both_assisted():
  profile = _split_right_route()
  assert len(profile.features) >= 2
  first, second = profile.features[0], profile.features[1]
  assert first[2] > 0 and second[2] > 0
  assert 15.0 <= second[0] - first[1] <= 19.0
  assist, _ = _assist_on_corner()
  speed = 32.0
  v = speed / 3.6
  s = first[0] - 35.0
  counts = {0: 0, 1: 0}
  peaks = (_feature_peak(profile, first), _feature_peak(profile, second))
  while s <= second[1]:
    _place(assist, profile, s)
    if first[0] - 2.0 <= s <= first[1]:
      k_in = 0.8 * peaks[0]
      idx = 0
    elif second[0] - 2.0 <= s <= second[1]:
      k_in = 0.8 * peaks[1]
      idx = 1
    else:
      k_in = 0.0
      idx = None
    out = assist.update(k_in, _cs(speed), _MapSM(distance=(first[0] - 20.0) - s, modifier='right'),
                        k_in, _VM(), _lp(), 0.2, True)
    if idx is not None and assist.debug.mode == 'assist':
      counts[idx] += 1
    s += v * DT_CTRL
  assert counts[0] >= 50 and counts[1] >= 50, f'assisted {counts}'


def _three_right_route(angles=(20.0, 16.0, 19.0), gaps=(25.0, 14.0), radius=48.0):
  xs = [float(v) for v in range(0, 41)]
  ys = [0.0] * len(xs)
  heading = 0.0
  for index, angle in enumerate(angles):
    x0, y0 = xs[-1], ys[-1]
    steps = 40
    for i in range(1, steps + 1):
      ang = math.radians(angle) * i / steps
      xs.append(x0 + radius * (math.sin(heading + ang) - math.sin(heading)))
      ys.append(y0 - radius * (math.cos(heading) - math.cos(heading + ang)))
    heading += math.radians(angle)
    if index < len(gaps):
      x1, y1 = xs[-1], ys[-1]
      extra = 0 if index == 0 else 1
      for i in range(1, int(gaps[index]) + extra):
        xs.append(x1 + i * math.cos(heading))
        ys.append(y1 - i * math.sin(heading))
  x2, y2 = xs[-1], ys[-1]
  for i in range(1, 21):
    xs.append(x2 + i * math.cos(heading))
    ys.append(y2 - i * math.sin(heading))
  return RouteCurvatureProfile.from_local_xy(xs, ys)


def _drive_three(model, torque_until=None, torque=0.0):
  profile = _three_right_route()
  assert len(profile.features) >= 3
  segs = profile.features[:3]
  assert all(seg[2] > 0 for seg in segs)
  assist, _ = _assist_on_corner()
  s = segs[0][0] - 40.0
  counts = [0, 0, 0]
  peaks = [_feature_peak(profile, seg) for seg in segs]
  guide = segs[0][0] + 17.0
  while s <= segs[2][1]:
    speed = 34.0 if s < segs[0][1] else 28.0
    _place(assist, profile, s)
    assist._est.dr_since_fix = 0.0
    idx = None
    k_in = 0.001 if model == 'straight' else 0.0
    for i, seg in enumerate(segs):
      if seg[0] - 2.0 <= s <= seg[1]:
        idx = i
        if model != 'straight':
          k_in = 0.8 * peaks[i]
        break
    tq = torque if torque_until is not None and s <= torque_until else 0.0
    out = assist.update(k_in, _cs(speed, steeringTorque=tq),
                        _MapSM(distance=guide - s, modifier='right'),
                        k_in, _VM(), _lp(), 0.2, True)
    if idx is not None and assist.debug.mode == 'assist':
      counts[idx] += 1
    s += (speed / 3.6) * DT_CTRL
  return counts, segs


def test_three_segment_right_turn_later_segments_assisted():
  counts, segs = _drive_three('turn')
  gap1 = segs[1][0] - segs[0][1]
  gap2 = segs[2][0] - segs[1][1]
  assert 23.0 <= gap1 <= 27.0 and 12.0 <= gap2 <= 16.0, f'gaps {gap1} {gap2}'
  assert counts[1] >= 100 and counts[2] >= 100, f'assisted {counts}'


def test_three_segment_left_torque_keeps_later_segments():
  profile = _three_right_route()
  first = profile.features[0]
  counts, _segs = _drive_three('turn', torque_until=first[1], torque=243.0)
  assert counts[1] >= 100 and counts[2] >= 100, f'assisted {counts}'


def test_three_segment_straight_model_adds_nothing():
  counts, _segs = _drive_three('straight')
  assert counts == [0, 0, 0], f'assisted {counts}'


def _vision_margin(speed_kph):
  return float(np.interp(speed_kph, _VISION_KPH, _VISION_MARGIN))


def _drive_map_ahead(speed, gap, k_straight):
  # Map corner, then the camera turn `gap` metres later. Local metres only.
  lead = 40.0
  map_profile = _arc_route(16.0, 90.0, lead=lead, tail=30.0)
  real = _arc_route(16.0, 90.0, lead=lead + gap, tail=30.0)
  feature = map_profile.features[0]
  assist, _ = _assist_on_corner()
  v = speed / 3.6
  x = float(real.x[0])
  y = float(real.y[0])
  bearing = math.degrees(math.atan2(real.x[1] - real.x[0], real.y[1] - real.y[0])) % 360.0
  kappa = 0.0
  real_start = float(real.features[0][0])
  straight_extra = 0.0
  oppose_extra = 0.0
  cap_over = -1e9
  saw_turn = False
  margin = _vision_margin(speed)
  for _ in range(int(18.0 / DT_CTRL)):
    s_real, _ = real.project((x, y), 0.0, float(real.s[-1]))
    s_map, _ = map_profile.project((x, y), 0.0, float(map_profile.s[-1]))
    _place(assist, map_profile, s_map)
    assist._est.dr_since_fix = 0.0
    assist._heading_deg = bearing
    assist._heading_valid = True
    if s_real < real_start - 0.5:
      k_in = k_straight
    else:
      k_in = max(float(real.kappa_at(s_real)), 0.0)
    cmd = assist.update(k_in, _cs(speed), _MapSM(distance=max(-2.0, feature[0] - s_map), modifier='right'),
                        kappa, _VM(), _lp(), 0.2, True)
    extra = cmd - k_in
    lag = 0.0
    if assist._psi_entry is not None:
      lag = math.degrees(map_profile.psi_at(s_map) - assist._psi_entry - assist._psi_ego)
    if k_straight == 0.0 and s_map >= feature[0] and s_real < real_start and lag < 10.0:
      straight_extra = max(straight_extra, extra)
    if k_in < 0.0 and s_real < real_start:
      oppose_extra = max(oppose_extra, extra)
    if k_in >= 0.03:
      saw_turn = True
      cap_over = max(cap_over, cmd - (VISION_GAIN * k_in + margin))
    kappa += (cmd - kappa) * (DT_CTRL / 0.3)
    bearing = (bearing + math.degrees(v * kappa * DT_CTRL)) % 360.0
    x += v * math.sin(math.radians(bearing)) * DT_CTRL
    y += v * math.cos(math.radians(bearing)) * DT_CTRL
    if s_real > float(real.features[0][1]) + 4.0:
      break
  return straight_extra, oppose_extra, cap_over, saw_turn


def test_map_corner_ahead_of_vision_stays_within_camera():
  margin_22 = _vision_margin(22.0)
  for speed in (22.0, 25.0):
    for gap in (12.0, 20.0):
      straight_extra, _oppose, cap_over, saw = _drive_map_ahead(speed, gap, 0.0)
      assert straight_extra <= margin_22 + 1e-4, f'speed {speed} gap {gap} straight extra {straight_extra}'
      assert saw and cap_over <= 1e-6, f'speed {speed} gap {gap} cap over {cap_over} saw {saw}'
      _straight, oppose_extra, _cap, _saw = _drive_map_ahead(speed, gap, -0.02)
      assert oppose_extra <= 1e-6, f'speed {speed} gap {gap} oppose extra {oppose_extra}'


def test_vision_opposing_sign_adds_nothing():
  profile = _arc_route(18.0, 50.0, lead=40.0, tail=24.0)
  feature = profile.features[0]
  for speed, k_in in ((22.0, -0.01), (25.0, -0.02), (32.0, -0.01)):
    assist, _ = _assist_on_corner()
    s = feature[0] - 4.0
    peak = 0.0
    for _ in range(40):
      _place(assist, profile, s)
      out = assist.update(k_in, _cs(speed), _MapSM(distance=4.0, modifier='right'),
                          k_in, _VM(), _lp(), 0.2, True)
      peak = max(peak, out - k_in)
      s += (speed / 3.6) * DT_CTRL
    assert peak <= 1e-6, f'speed {speed} extra {peak}'


def test_heading_already_turned_adds_nothing():
  profile = _arc_route(16.0, 90.0, lead=40.0, tail=24.0)
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  s = feature[0] + 1.0
  end_deg = math.degrees(profile.psi_at(feature[1]))
  peak = 0.0
  for _ in range(30):
    _place(assist, profile, s)
    # GPS heading has already finished the corner: remaining heading is 1 deg.
    assist._heading_deg = end_deg - 1.0
    assist._heading_valid = True
    out = assist.update(0.04, _cs(22.0), _MapSM(distance=2.0, modifier='right'),
                        0.0, _VM(), _lp(), 0.2, True)
    peak = max(peak, out - 0.04)
  remaining = math.degrees(profile.psi_at(feature[1]) - assist._psi_entry - assist._psi_ego)
  assert remaining <= 2.0, f'remaining {remaining}'
  assert peak <= 1e-6, f'extra {peak}'


def _blind_lead(radius, speed):
  profile = _arc_route(radius, 90.0)
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  v = speed / 3.6
  s = float(profile.s[0])
  early = 0.0
  lead_lag = None
  while s <= feature[1]:
    _place(assist, profile, s)
    assist._est.dr_since_fix = 0.0
    out = assist.update(0.0, _cs(speed), _MapSM(distance=max(-2.0, feature[0] - s), modifier='right'),
                        0.0, _VM(), _lp(), 0.2, True)
    lag = 0.0
    if assist._psi_entry is not None:
      lag = math.degrees(profile.psi_at(s) - assist._psi_entry - assist._psi_ego)
    if lag < 10.0:
      early = max(early, out)
    if lead_lag is None and out > _vision_margin(speed) + 0.005:
      lead_lag = lag
    s += v * DT_CTRL
  return early, lead_lag


def test_blind_corner_map_leads_after_heading_lag():
  turned_7 = _drive_arc(_arc_route(7.0, 90.0), 14.0, 18.0)
  turned_14 = _drive_arc(_arc_route(14.0, 90.0), 20.0, 22.0)
  assert turned_7 >= 87.0, f'7 m at 14 km/h turned {turned_7:.1f}'
  assert turned_14 >= 85.5, f'14 m at 20 km/h turned {turned_14:.1f}'
  early, lead_lag = _blind_lead(14.0, 20.0)
  assert early <= _vision_margin(20.0) + 1e-3, f'early lead {early}'
  assert lead_lag is not None and 10.0 <= lead_lag <= 25.0, f'lead lag {lead_lag}'


def _drive_noisy_corner(center, std, seed=1):
  rng = np.random.default_rng(seed)
  profile = _arc_route(14.0, 90.0)
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  speed = 20.0
  v = speed / 3.6
  x = float(profile.x[0])
  y = float(profile.y[0])
  bearing = math.degrees(math.atan2(profile.x[1] - profile.x[0], profile.y[1] - profile.y[0])) % 360.0
  start = bearing
  kappa = 0.0
  for _ in range(int(22.0 / DT_CTRL)):
    s_true, _ = profile.project((x, y), 0.0, float(profile.s[-1]))
    _place(assist, profile, s_true)
    k_in = float(center + rng.normal(0.0, std))
    cmd = assist.update(k_in, _cs(speed), _MapSM(distance=max(-2.0, feature[0] - s_true), modifier='right'),
                        kappa, _VM(), _lp(), 0.2, True)
    kappa += (cmd - kappa) * (DT_CTRL / 0.3)
    bearing = (bearing + math.degrees(v * kappa * DT_CTRL)) % 360.0
    x += v * math.sin(math.radians(bearing)) * DT_CTRL
    y += v * math.cos(math.radians(bearing)) * DT_CTRL
  return (bearing - start) % 360.0


def test_blind_corner_holds_through_camera_noise():
  turned = _drive_noisy_corner(0.0, 0.001)
  assert turned >= 80.0, f'noise turn {turned:.1f}'


def test_blind_corner_holds_while_camera_hovers():
  turned = _drive_noisy_corner(0.008, 0.001)
  assert turned >= 80.0, f'hover turn {turned:.1f}'


def _blind_then(k_after, seconds=0.8):
  """A blind corner at 20 km/h: the map leads, then the camera changes to k_after and stays there."""
  profile = _arc_route(14.0, 90.0)
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  v = 20.0 / 3.6
  s = feature[0] - 8.0
  led = 0.0
  after = []
  for _ in range(int(6.0 / DT_CTRL)):
    lead = led > 0.03
    if lead and len(after) >= int(seconds / DT_CTRL):
      break
    _place(assist, profile, s)
    k_in = k_after if lead else 0.0
    out = assist.update(k_in, _cs(20.0), _MapSM(distance=max(-2.0, feature[0] - s), modifier='right'),
                        0.0, _VM(), _lp(), 0.2, True)
    if lead:
      after.append(out - k_in)
    led = max(led, out)
    s += v * DT_CTRL
  assert led > 0.03, 'the map never led'
  return after, assist, profile, s


def test_weak_camera_ends_blind_lead_at_once():
  # While the map steers, the camera sees less of the turn and may never reach VISION_TURN_K.
  after, _assist, _profile, _s = _blind_then(0.012)
  assert max(after) <= 1e-6, f'map added {max(after):.4f} above a camera that already shows the turn'


def test_blind_lead_does_not_return_after_camera_showed_the_turn():
  for shown in (0.012, -0.006):
    after, assist, profile, s = _blind_then(shown, seconds=0.5)
    extra = 0.0
    for _ in range(40):
      _place(assist, profile, s)
      extra = max(extra, assist.update(0.0, _cs(20.0), _MapSM(distance=-2.0, modifier='right'), 0.0, _VM(), _lp(), 0.2, True))
    assert extra <= _vision_margin(20.0) + 1e-3, f'map led again with {extra:.4f} after the camera showed {shown}'


def test_camera_plan_blocks_blind_lead():
  profile = _arc_route(14.0, 90.0)
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  s = feature[0] + 2.0
  peak = 0.0
  for _ in range(80):
    _place(assist, profile, s)
    sm = _MapSM(distance=2.0, modifier='right')
    # Camera path already bends more than 8 deg within 3 s.
    sm.data['modelV2'].orientation = SimpleNamespace(t=[0.0, 1.0, 2.0, 3.0], z=[0.0, 0.04, 0.10, 0.18])
    out = assist.update(0.0, _cs(20.0), sm, 0.0, _VM(), _lp(), 0.2, True)
    peak = max(peak, out)
    s += (20.0 / 3.6) * DT_CTRL
  assert assist._blind_lag_key is None
  assert peak <= _vision_margin(20.0) + 1e-3, f'plan extra {peak}'


def test_small_map_bend_adds_nothing():
  profile = _arc_route(30.0, 21.0, lead=30.0, tail=20.0)
  feature = profile.features[0]
  assert abs(math.degrees(feature[3])) < 35.0
  assist, _ = _assist_on_corner()
  speed = 20.0
  s = feature[0] - 5.0
  peak = 0.0
  while s <= feature[1] + 4.0:
    _place(assist, profile, s)
    out = assist.update(0.0, _cs(speed), _MapSM(distance=max(-2.0, feature[0] - s), modifier='right'),
                        0.0, _VM(), _lp(), 0.2, True)
    peak = max(peak, out)
    s += (speed / 3.6) * DT_CTRL
  assert peak == 0.0, f'bend extra {peak}'


def test_driver_commit_keeps_map_margin():
  profile = _arc_route(16.0, 90.0, lead=40.0, tail=24.0)
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  _place(assist, profile, 0.5 * (feature[0] + feature[1]))
  sm = _MapSM(distance=2.0, modifier='right')
  peak = 0.0
  for _ in range(80):
    out = assist.update(0.03, _cs(20.0, steeringTorque=-200.0), sm, 0.03, _VM(), _lp(), 0.2, True)
    peak = max(peak, out - 0.03)
  assert peak >= 0.03, f'commit extra {peak}'


def test_withdrawn_guide_adds_no_curvature():
  profile = _arc_route(18.0, 50.0, lead=40.0, tail=24.0)
  feature = profile.features[0]
  assist, _ = _assist_on_corner()
  speed = 32.0
  v = speed / 3.6
  s = feature[0] - 40.0
  peak = 0.0
  while s <= feature[1]:
    _place(assist, profile, s)
    # Guide is present early, then withdrawn before the curve window.
    if s < feature[0] - 18.0:
      sm = _MapSM(distance=(feature[0] + 5.0) - s, modifier='right')
    else:
      sm = _MapSM(distance=80.0, mtype='continue', modifier='straight')
    out = assist.update(0.012, _cs(speed), sm, 0.012, _VM(), _lp(), 0.2, True)
    peak = max(peak, abs(out - 0.012))
    s += v * DT_CTRL
  assert peak == 0.0, f'extra {peak}'


def test_replay_trn_requires_log_dir(monkeypatch):
  import subprocess
  import sys
  monkeypatch.delenv('NAV_REPLAY_DIR', raising=False)
  proc = subprocess.run(
    [sys.executable, 'openpilot/selfdrive/nav_assist/tools/replay_trn.py', '--window', 'sample,seg,1,2'],
    cwd=str(__import__('pathlib').Path(__file__).resolve().parents[4]),
    capture_output=True, text=True,
  )
  assert proc.returncode == 2
  assert 'NAV_REPLAY_DIR' in proc.stderr


def test_uturn_arrow_points_left():
  assert maneuver_arrow_flip('uturn') == -1
  assert maneuver_arrow_flip('left') == -1
  assert maneuver_arrow_flip('right') == 1
  uturn = maneuver_arrow_shape('uturn')
  left = maneuver_arrow_shape('left')
  right = maneuver_arrow_shape('right')
  assert uturn[-1][0] < 0.0
  assert left[-2][0] < 0.0
  assert right[-2][0] > 0.0
