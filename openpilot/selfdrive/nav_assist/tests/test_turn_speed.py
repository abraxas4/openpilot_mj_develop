"""Nav turn and curve speed caps."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from openpilot.selfdrive.nav_assist.longitudinal_hook import NavLongitudinalHook
from openpilot.selfdrive.nav_assist.speed.decel import (
  FLOOR_TURN_MS, TARGET_TURN_MS, TURN_DECEL_MIN, TurnSpeedCap, curve_target_speed,
  jerk_limit_cap, model_curve_cap, required_accel, turn_accel_cap, turn_begin_m,
  turn_hold_cap,
)

_KEYS = Path(__file__).resolve().parents[3] / 'common' / 'params_keys.h'


class _Params:
  def __init__(self, on=True):
    self.on = on

  def get_bool(self, key):
    return self.on if key == 'NavTurnSpeedEnabled' else False


def test_params_key_default_on():
  line = next(ln for ln in _KEYS.read_text().splitlines() if 'NavTurnSpeedEnabled' in ln)
  assert '"1"' in line and 'BOOL' in line


def test_begin_distances_match_review():
  assert turn_begin_m(30.0) == 72.0
  assert turn_begin_m(40.0) == 98.0
  assert turn_begin_m(50.0) == 129.0


def test_curve_target_is_sqrt_lat_accel():
  assert abs(curve_target_speed(0.02) - (1.4 / 0.02) ** 0.5) < 1e-9
  assert curve_target_speed(0.0) is None


def test_turn_cap_only_inside_window_and_floors_at_decel():
  assert turn_accel_cap(40.0 / 3.6, 200.0, turn_begin_m(40.0)) is None
  cap = turn_accel_cap(40.0 / 3.6, 90.0, turn_begin_m(40.0))
  assert cap is not None and TURN_DECEL_MIN <= cap < 0.0
  assert turn_accel_cap(TARGET_TURN_MS - 0.1, 40.0, 98.0) is None


def test_curve_cap_uses_preview_not_current_curvature():
  near = SimpleNamespace(
    position=SimpleNamespace(t=[0.4, 0.8]),
    velocity=SimpleNamespace(x=[12.0, 12.0]),
    orientationRate=SimpleNamespace(z=[0.6, 0.6]),
  )
  assert model_curve_cap(near, 12.0) is None
  ahead = SimpleNamespace(
    position=SimpleNamespace(t=[2.0, 3.0]),
    velocity=SimpleNamespace(x=[12.0, 12.0]),
    orientationRate=SimpleNamespace(z=[0.6, 0.6]),
  )
  cap = model_curve_cap(ahead, 12.0)
  assert cap is not None and cap < 0.0


def test_model_curve_cap_slows_for_sharp_yaw():
  model = SimpleNamespace(
    position=SimpleNamespace(t=[0.0, 2.0, 4.0]),
    velocity=SimpleNamespace(x=[20.0, 20.0, 20.0]),
    orientationRate=SimpleNamespace(z=[0.0, 0.5, 0.5]),
  )
  cap = model_curve_cap(model, 20.0)
  assert cap is not None and cap < 0.0
  straight = SimpleNamespace(
    position=SimpleNamespace(t=[1.0, 2.0]),
    velocity=SimpleNamespace(x=[20.0, 20.0]),
    orientationRate=SimpleNamespace(z=[0.0, 0.01]),
  )
  assert model_curve_cap(straight, 20.0) is None


def _sm(v_kph=40.0, dist=90.0, blinker=True, gas=False, modifier='right'):
  cs = SimpleNamespace(
    vEgo=v_kph / 3.6, leftBlinker=False, rightBlinker=blinker, gasPressed=gas,
  )
  model = SimpleNamespace(
    position=SimpleNamespace(t=[1.0]),
    velocity=SimpleNamespace(x=[v_kph / 3.6]),
    orientationRate=SimpleNamespace(z=[0.0]),
  )
  instr = SimpleNamespace(maneuverType='turn', maneuverModifier=modifier, maneuverDistance=dist)

  class SM(dict):
    logMonoTime = {'navInstruction': 5_000_000_000, 'carState': 5_000_000_000}

  return SM({'carState': cs, 'modelV2': model, 'navInstruction': instr})


def test_turn_cap_requires_matching_blinker_and_gas_cancels():
  capper = TurnSpeedCap(_Params(True), clock=lambda: 5.0)
  assert capper.cap(_sm(blinker=False)) is None
  assert capper.cap(_sm(blinker=True)) is not None
  gas = TurnSpeedCap(_Params(True), clock=lambda: 5.0)
  assert gas.cap(_sm(gas=True)) is None
  # Same turn stays cancelled after the pedal is released, including after the
  # remaining distance crosses a 20 m bucket.
  assert gas.cap(_sm(gas=False, dist=90.0)) is None
  assert gas.cap(_sm(gas=False, dist=70.0)) is None
  assert gas.cap(_sm(gas=False, dist=50.0)) is None


def test_switch_off_and_hook_only_lower():
  off = TurnSpeedCap(_Params(False), clock=lambda: 5.0)
  assert off.cap(_sm()) is None
  hook = NavLongitudinalHook(params=_Params(False))
  assert hook.apply(0.4, _sm(), None) == 0.4
  on = NavLongitudinalHook(params=_Params(True))
  on._speed = TurnSpeedCap(_Params(True), clock=lambda: 5.0)
  lowered = on.apply(0.4, _sm(), None)
  assert lowered < 0.4
  # Already braking harder than the cap stays with the planner.
  assert on.apply(-2.0, _sm(), None) == -2.0


def test_required_accel_sign():
  assert required_accel(10.0, 5.0, 25.0) < 0.0


def test_straight_model_path_does_not_brake():
  straight = SimpleNamespace(
    position=SimpleNamespace(t=[1.0, 2.0, 4.0]),
    velocity=SimpleNamespace(x=[25.0, 25.0, 25.0]),
    orientationRate=SimpleNamespace(z=[0.01, 0.02, -0.01]),
  )
  assert model_curve_cap(straight, 25.0) is None
  capper = TurnSpeedCap(_Params(True), clock=lambda: 5.0)
  sm = _sm(v_kph=90.0, blinker=False)
  sm['modelV2'] = straight
  assert capper.cap(sm) is None


def test_fifty_kph_approach_reaches_turn_speed():
  clock = {'t': 5.0}
  capper = TurnSpeedCap(_Params(True), clock=lambda: clock['t'])
  v = 50.0 / 3.6
  dist = 160.0
  dt = 0.05
  at_entry = None
  while dist > 0.0 and clock['t'] < 45.0:
    sm = _sm(v_kph=v * 3.6, dist=dist, blinker=True)
    sm.logMonoTime = {'navInstruction': int(clock['t'] * 1e9), 'carState': int(clock['t'] * 1e9)}
    cap = capper.cap(sm)
    accel = 0.3 if cap is None else min(0.3, cap)
    v = max(0.0, v + accel * dt)
    dist -= v * dt
    clock['t'] += dt
    if at_entry is None and dist <= 45.0:
      at_entry = v * 3.6
  assert at_entry is not None
  assert 16.0 <= at_entry <= 20.0
  assert v * 3.6 <= 18.5


def test_map_curve_cap_removed():
  import openpilot.selfdrive.nav_assist.speed.decel as decel
  assert not hasattr(decel, 'map_curve_cap')


def _advance(sm, clock, dist, v_kph, gas=False, blinker=True):
  sm['carState'].vEgo = v_kph / 3.6
  sm['carState'].gasPressed = gas
  sm['carState'].rightBlinker = blinker
  sm['navInstruction'].maneuverDistance = dist
  sm.logMonoTime = {'navInstruction': int(clock['t'] * 1e9), 'carState': int(clock['t'] * 1e9)}
  sm['modelV2'].velocity.x = [v_kph / 3.6]
  return sm


def test_hold_cap_stays_on_at_turn_speed_and_floors_at_12():
  assert turn_hold_cap(TARGET_TURN_MS, 30.0) == 0.0
  assert turn_hold_cap(TARGET_TURN_MS - 0.2, 10.0) == 0.0
  assert turn_hold_cap(FLOOR_TURN_MS, 20.0) is None
  assert turn_hold_cap(FLOOR_TURN_MS - 0.2, 20.0) is None
  assert turn_hold_cap(TARGET_TURN_MS + 0.2, -6.0) is None


def test_jerk_limit_ramps_in_and_out():
  first = jerk_limit_cap(None, -1.3, 0.05)
  assert first is not None and first == -0.05
  released = jerk_limit_cap(-0.05, None, 0.05)
  assert released is not None and released > -0.05


def test_ten_second_turn_approach_does_not_chatter():
  clock = {'t': 5.0}
  capper = TurnSpeedCap(_Params(True), clock=lambda: clock['t'])
  v = 50.0 / 3.6
  dist = 160.0
  dt = 0.05
  reached_t = None
  cmds = []
  hold_cmds = []
  hold_speeds = []
  min_kph = v * 3.6
  while clock['t'] < 50.0 and (reached_t is None or clock['t'] - reached_t <= 10.0):
    sm = _advance(_sm(v_kph=v * 3.6, dist=dist), clock, dist, v * 3.6)
    cap = capper.cap(sm)
    accel = 0.4 if cap is None else min(0.4, cap)
    holding = capper._holding
    v = max(0.0, v + accel * dt)
    dist -= v * dt
    clock['t'] += dt
    min_kph = min(min_kph, v * 3.6)
    if reached_t is None and v * 3.6 <= 18.0:
      reached_t = clock['t']
    elif reached_t is not None and clock['t'] - reached_t <= 10.0:
      cmds.append(accel)
      if holding:
        hold_cmds.append(accel)
        hold_speeds.append(v * 3.6)
  assert reached_t is not None
  assert len(cmds) >= int(9.0 / dt)
  sign_changes = 0
  prev = None
  for accel in cmds:
    sign = 0 if abs(accel) < 1e-3 else (1 if accel > 0.0 else -1)
    if prev is not None and sign != 0 and prev != 0 and sign != prev:
      sign_changes += 1
    if sign != 0:
      prev = sign
  assert sign_changes <= 1
  assert hold_cmds and max(hold_cmds) <= 0.05
  assert min(cmds) >= TURN_DECEL_MIN - 1e-6
  assert min_kph >= 12.0 - 0.2
  assert min(hold_speeds) >= 16.0
  assert max(hold_speeds) <= 20.5


def test_floor_does_not_slow_below_12_kph():
  clock = {'t': 5.0}
  capper = TurnSpeedCap(_Params(True), clock=lambda: clock['t'])
  # Enter the window above the floor, then drop through 12 km/h.
  sm = _advance(_sm(v_kph=40.0, dist=90.0), clock, 90.0, 40.0)
  assert capper.cap(sm) is not None
  clock['t'] += 0.05
  sm = _advance(sm, clock, 50.0, 11.5)
  cap = None
  for dist in (48.0, 46.0, 44.0, 42.0):
    clock['t'] += 0.05
    sm = _advance(sm, clock, dist, 11.5)
    cap = capper.cap(sm)
  # Jerk may still be easing a previous brake out; it must not keep slowing.
  assert cap is None or cap >= -0.05
  sharp = SimpleNamespace(
    position=SimpleNamespace(t=[1.0, 2.0]),
    velocity=SimpleNamespace(x=[11.5 / 3.6, 11.5 / 3.6]),
    orientationRate=SimpleNamespace(z=[0.4, 0.4]),
  )
  clock['t'] += 0.05
  sm = _advance(_sm(v_kph=11.5, dist=40.0, blinker=False), clock, 40.0, 11.5, blinker=False)
  sm['modelV2'] = sharp
  curve = TurnSpeedCap(_Params(True), clock=lambda: clock['t'])
  cap = curve.cap(sm)
  assert cap is None or cap >= 0.0


def test_no_decel_during_turn_and_speed_holds_entry():
  clock = {'t': 5.0}
  capper = TurnSpeedCap(_Params(True), clock=lambda: clock['t'])
  # Sharp model curvature that would otherwise brake, including a near sample.
  curve = SimpleNamespace(
    position=SimpleNamespace(t=[0.4, 2.0, 3.0]),
    velocity=SimpleNamespace(x=[20.0 / 3.6, 20.0 / 3.6, 20.0 / 3.6]),
    orientationRate=SimpleNamespace(z=[0.8, 0.8, 0.8]),
  )
  v = 20.0 / 3.6
  entry = v
  dist = 25.0
  dt = 0.05
  for _ in range(int(4.0 / dt)):
    sm = _advance(_sm(v_kph=v * 3.6, dist=dist, blinker=False), clock, dist, v * 3.6, blinker=False)
    sm['carState'].steeringAngleDeg = 35.0
    sm['carState'].yawRate = 0.04 * v
    sm['modelV2'] = curve
    cap = capper.cap(sm)
    assert cap is None or cap >= 0.0
    accel = 0.2 if cap is None else min(0.2, cap)
    v = max(0.0, v + accel * dt)
    dist -= v * dt
    clock['t'] += dt
    assert v + 1e-6 >= entry


def test_gas_cancel_resets_on_the_next_maneuver():
  clock = {'t': 5.0}
  gas = TurnSpeedCap(_Params(True), clock=lambda: clock['t'])
  sm = _advance(_sm(v_kph=40.0, dist=90.0, gas=True), clock, 90.0, 40.0, gas=True)
  assert gas.cap(sm) is None
  clock['t'] += 0.05
  sm = _advance(sm, clock, 70.0, 40.0, gas=False)
  assert gas.cap(sm) is None
  # Same-direction next turn: distance jumps back up.
  clock['t'] += 0.05
  sm = _advance(sm, clock, 120.0, 40.0, gas=False)
  resumed = None
  for dist in (118.0, 110.0, 100.0, 90.0):
    clock['t'] += 0.05
    sm = _advance(sm, clock, dist, 40.0, gas=False)
    resumed = gas.cap(sm)
    if resumed is not None:
      break
  assert resumed is not None and resumed < 0.0

