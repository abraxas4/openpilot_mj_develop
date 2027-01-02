"""Coasting caps, hysteresis, and the deferred map-signal interface."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.nav_assist.longitudinal_hook import NavLongitudinalHook
from openpilot.selfdrive.nav_assist.speed.coast import (
  COAST_ACCEL, COAST_FLOOR, CoastCap, fade_scale, lead_closing, map_signal_coast_cap,
  model_predicts_decel, pitch_slope, speed_accel_limit,
)

_KEYS = Path(__file__).resolve().parents[3] / 'common' / 'params_keys.h'


class _Params:
  def __init__(self, coast=True, speed=False):
    self.coast = coast
    self.speed = speed

  def get_bool(self, key):
    if key == 'NavCoastEnabled':
      return self.coast
    if key == 'NavTurnSpeedEnabled':
      return self.speed
    return False


def _model(prob=0.9, accel=0.2, v=25.0, v_later=None):
  pred = SimpleNamespace(gasPressProbs=[prob, prob])
  later = v if v_later is None else v_later
  return SimpleNamespace(
    meta=SimpleNamespace(disengagePredictions=pred),
    action=SimpleNamespace(desiredAcceleration=accel),
    velocity=SimpleNamespace(t=[1.0, 3.0], x=[v, later]),
  )


def _sm(v_kph=90.0, pitch=0.0, lead=None, model=None, v_cruise=100.0):
  cs = SimpleNamespace(vEgo=v_kph / 3.6, vCruise=v_cruise, gasPressed=False)
  radar = SimpleNamespace(leadOne=lead or SimpleNamespace(present=False, vRel=0.0, dRel=100.0))
  cc = SimpleNamespace(orientationNED=[0.0, pitch, 0.0])
  return {
    'carState': cs,
    'modelV2': model or _model(v=v_kph / 3.6),
    'radarState': radar,
    'carControl': cc,
  }


def test_params_key_default_on():
  line = next(ln for ln in _KEYS.read_text().splitlines() if 'NavCoastEnabled' in ln)
  assert '"1"' in line and 'BOOL' in line


def test_speed_limits_and_slope():
  assert speed_accel_limit(0.0) == 1.6
  assert speed_accel_limit(144.0) == 0.6
  assert pitch_slope([0.0, -0.03, 0.0]) < -0.02
  assert map_signal_coast_cap() is None


def test_lead_and_model_conditions():
  lead = SimpleNamespace(present=True, vRel=-2.0, dRel=20.0)
  assert lead_closing(lead, 20.0)
  assert not lead_closing(SimpleNamespace(present=True, vRel=-0.3, dRel=20.0), 20.0)
  assert not lead_closing(SimpleNamespace(present=True, vRel=1.0, dRel=20.0), 20.0)
  # Normal 1.45 s following is not a close.
  assert not lead_closing(SimpleNamespace(present=True, vRel=-0.2, dRel=20.0 * 1.45), 20.0)
  assert model_predicts_decel(_model(accel=-0.5, v=20.0, v_later=18.0), 20.0)
  assert not model_predicts_decel(_model(accel=-0.5, v=20.0), 20.0)
  assert not model_predicts_decel(_model(accel=0.1, v=20.0), 20.0)


def test_coast_starts_after_hold_and_floors():
  coast = CoastCap(_Params(True), clock=lambda: 1.0, dt=DT_MDL)
  lead = SimpleNamespace(present=True, vRel=-3.0, dRel=15.0)
  sm = _sm(lead=lead)
  first = coast.cap(sm)
  # Speed limit applies immediately; coast accel waits for hysteresis.
  assert first == speed_accel_limit(90.0)
  cap = first
  for _ in range(int(0.4 / DT_MDL)):
    cap = coast.cap(sm)
  assert cap is not None and COAST_FLOOR <= cap <= COAST_ACCEL


def test_downhill_blocks_acceleration():
  coast = CoastCap(_Params(True), clock=lambda: 1.0, dt=DT_MDL)
  cap = coast.cap(_sm(v_kph=90.0, pitch=-0.03, v_cruise=100.0))
  assert cap is not None and cap <= 0.0


def test_fade_below_18_and_switch_off():
  assert fade_scale(18.0) == 1.0
  assert fade_scale(8.0) == 0.0
  off = CoastCap(_Params(False), clock=lambda: 1.0)
  assert off.cap(_sm()) is None
  hook = NavLongitudinalHook(params=_Params(coast=False, speed=False))
  assert hook.apply(0.5, _sm(), None) == 0.5
  on = NavLongitudinalHook(params=_Params(coast=True, speed=False))
  assert on.apply(-1.5, _sm(pitch=-0.03), None) == -1.5


def test_coast_disabled_in_nav_maneuver_zone():
  coast = CoastCap(_Params(True), clock=lambda: 5.0, dt=DT_MDL)
  lead = SimpleNamespace(present=True, vRel=-3.0, dRel=15.0)
  sm = _sm(v_kph=16.0, lead=lead, model=_model(prob=0.1, accel=-0.6, v=16.0 / 3.6, v_later=2.0), v_cruise=16.0)
  instr = SimpleNamespace(maneuverType='turn', maneuverModifier='right', maneuverDistance=80.0)

  class SM(dict):
    logMonoTime = {'navInstruction': 5_000_000_000, 'carState': 5_000_000_000}

  blocked = SM(sm)
  blocked['navInstruction'] = instr
  for _ in range(int(1.0 / DT_MDL)):
    assert coast.cap(blocked) is None
  assert not coast._active
  # Outside the zone, the same closing lead may still coast.
  far = SM(sm)
  far['navInstruction'] = SimpleNamespace(maneuverType='turn', maneuverModifier='right', maneuverDistance=220.0)
  cap = None
  for _ in range(int(0.5 / DT_MDL)):
    cap = coast.cap(far)
  assert coast._active
  assert cap is not None and cap < 0.0


def test_missing_gas_press_probs_releases_coast():
  coast = CoastCap(_Params(True), clock=lambda: 1.0, dt=DT_MDL)
  lead = SimpleNamespace(present=True, vRel=-3.0, dRel=15.0)
  sm = _sm(lead=lead, model=_model(prob=0.1, accel=0.1, v=25.0))
  for _ in range(int(0.5 / DT_MDL)):
    coast.cap(sm)
  assert coast._active
  missing = _model(prob=0.1, accel=0.1, v=25.0)
  missing.meta.disengagePredictions.gasPressProbs = []
  clear = _sm(lead=SimpleNamespace(present=False, vRel=0.0, dRel=100.0), model=missing)
  for _ in range(int(2.0 / DT_MDL)):
    coast.cap(clear)
  assert not coast._active
  absent = _model(prob=0.1, accel=0.1, v=25.0)
  absent.meta.disengagePredictions = SimpleNamespace()
  coast2 = CoastCap(_Params(True), clock=lambda: 1.0, dt=DT_MDL)
  for _ in range(int(0.5 / DT_MDL)):
    coast2.cap(sm)
  assert coast2._active
  clear_absent = _sm(lead=SimpleNamespace(present=False, vRel=0.0, dRel=100.0), model=absent)
  for _ in range(int(2.0 / DT_MDL)):
    coast2.cap(clear_absent)
  assert not coast2._active


def test_normal_following_coast_duty_stays_low():
  coast = CoastCap(_Params(True), clock=lambda: 1.0, dt=DT_MDL)
  v = 25.0
  lead = SimpleNamespace(present=True, vRel=-0.2, dRel=v * 1.45)
  sm = _sm(v_kph=v * 3.6, lead=lead, model=_model(prob=0.9, accel=0.1, v=v), v_cruise=100.0)
  active = 0
  frames = int(120.0 / DT_MDL)
  for _ in range(frames):
    coast.cap(sm)
    if coast._active:
      active += 1
  assert active / frames < 0.05
