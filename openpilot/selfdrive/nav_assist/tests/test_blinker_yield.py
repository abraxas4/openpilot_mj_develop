"""Low-speed blinker yield. Pure functions and the switch-off identity."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.nav_assist.controlsd_hook import NavTurnAssistHook
from openpilot.selfdrive.nav_assist.turn.blinker_yield import (
  FADE_S, YIELD_SPEED_MS, BlinkerYield, blinker_side, driver_steers_toward,
  limit_opposing_curvature,
)

_KEYS = Path(__file__).resolve().parents[3] / 'common' / 'params_keys.h'


class _Params:
  def __init__(self, enabled=True):
    self.enabled = enabled

  def get_bool(self, key):
    if key == 'NavBlinkerYieldEnabled':
      return self.enabled
    return True


def _cs(**kwargs):
  base = dict(
    leftBlinker=False, rightBlinker=True, vEgo=20.0 / 3.6,
    steeringTorque=-80.0, steeringPressed=True, steeringAngleDeg=-8.0,
  )
  base.update(kwargs)
  return SimpleNamespace(**base)


def _sm(state=None):
  if state is None:
    state = log.LaneChangeState.off
  meta = SimpleNamespace(laneChangeState=state)
  return {'modelV2': SimpleNamespace(meta=meta)}


def test_params_key_default_on():
  text = _KEYS.read_text()
  line = next(ln for ln in text.splitlines() if 'NavBlinkerYieldEnabled' in ln)
  assert 'PERSISTENT' in line and 'BOOL' in line and '"1"' in line


def test_blinker_side():
  assert blinker_side(False, True) == 1
  assert blinker_side(True, False) == -1
  assert blinker_side(False, False) == 0
  assert blinker_side(True, True) == 0


def test_driver_must_steer_toward_blinker():
  assert driver_steers_toward(1, -80.0, True, 0.0)
  assert not driver_steers_toward(1, 0.0, False, 0.0)
  assert not driver_steers_toward(1, 80.0, True, 4.0)
  assert driver_steers_toward(-1, 80.0, True, 0.0)


def test_opposing_curvature_limited_to_car():
  # Right blinker, model wants left. Clamp to current curvature.
  assert limit_opposing_curvature(-0.009, 0.001, 1) == 0.001
  # Same-direction command is left alone.
  assert limit_opposing_curvature(0.004, 0.001, 1) == 0.004
  assert limit_opposing_curvature(0.009, -0.001, -1) == -0.001


def test_yield_requires_steer_and_low_speed():
  y = BlinkerYield(_Params(True))
  k = y.apply(-0.009, _cs(), _sm(), 0.001, True)
  assert k == 0.001
  hands_off = BlinkerYield(_Params(True))
  assert hands_off.apply(-0.009, _cs(steeringPressed=False, steeringTorque=0.0, steeringAngleDeg=0.0), _sm(), 0.001, True) == -0.009
  fast = BlinkerYield(_Params(True))
  assert fast.apply(-0.009, _cs(vEgo=YIELD_SPEED_MS + 0.1), _sm(), 0.001, True) == -0.009
  changing = BlinkerYield(_Params(True))
  assert changing.apply(-0.009, _cs(), _sm(log.LaneChangeState.laneChangeStarting), 0.001, True) == -0.009


def test_switch_off_is_identity():
  y = BlinkerYield(_Params(False))
  assert y.apply(-0.009, _cs(), _sm(), 0.001, True) == -0.009


def test_fade_back_over_half_second():
  y = BlinkerYield(_Params(True), dt=DT_CTRL)
  assert y.apply(-0.009, _cs(), _sm(), 0.0, True) == 0.0
  release = _cs(steeringPressed=False, steeringTorque=0.0, steeringAngleDeg=0.0)
  steps = int(round(FADE_S / DT_CTRL))
  mid = None
  for i in range(steps):
    mid = y.apply(-0.009, release, _sm(), 0.0, True)
    if i == steps // 2 - 1:
      assert -0.009 < mid < 0.0
  assert mid == -0.009


def test_hook_chain_yields_after_trn_passthrough():
  hook = NavTurnAssistHook.__new__(NavTurnAssistHook)
  hook._assist = SimpleNamespace(update=lambda k, *a, **kws: k, fail_fade=lambda k: k)
  hook._yield = BlinkerYield(_Params(True))
  hook._center = type('C', (), {'apply': staticmethod(lambda k, *a, **kws: k)})()
  hook._latched = False
  hook._failed_logged = False
  out = hook.apply(-0.009, _cs(), _sm(), 0.002, None, None, 0.2, True)
  assert out == 0.002
