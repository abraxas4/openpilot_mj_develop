"""Nav turn and curve speed caps."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from openpilot.selfdrive.nav_assist.longitudinal_hook import NavLongitudinalHook
from openpilot.selfdrive.nav_assist.speed.decel import (
  TARGET_TURN_MS, TURN_DECEL_MIN, TurnSpeedCap, curve_target_speed,
  model_curve_cap, required_accel, turn_accel_cap, turn_begin_m,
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

