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
  assert driver_steers_toward(1, -80.0)
  assert not driver_steers_toward(1, -79.0)
  assert not driver_steers_toward(1, 0.0)
  assert not driver_steers_toward(1, 80.0)
  assert driver_steers_toward(-1, 80.0)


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
  # Residual wheel angle after the driver lets go must not keep yielding.
  assert hands_off.apply(-0.009, _cs(steeringPressed=False, steeringTorque=0.0, steeringAngleDeg=-12.0), _sm(), 0.001, True) == -0.009
  fast = BlinkerYield(_Params(True))
  assert fast.apply(-0.009, _cs(vEgo=YIELD_SPEED_MS + 0.1), _sm(), 0.001, True) == -0.009
  included = BlinkerYield(_Params(True))
  assert included.apply(-0.009, _cs(vEgo=29.0 / 3.6), _sm(), 0.001, True) == 0.001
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


def test_blinker_off_does_not_add_curvature_at_crawl_speed():
  y = BlinkerYield(_Params(True))
  cs = _cs(rightBlinker=False, leftBlinker=False, vEgo=5.0 / 3.6, steeringTorque=-120.0)
  # Large measured curvature must not replace the incoming TRN command.
  assert y.apply(0.052, cs, _sm(), 0.114, True) == 0.052
  hands = BlinkerYield(_Params(True))
  cs_turn = _cs(vEgo=5.0 / 3.6, steeringTorque=0.0, steeringPressed=False)
  assert hands.apply(0.052, cs_turn, _sm(), 0.114, True) == 0.052


def test_hook_chain_yields_after_trn_passthrough():
  hook = NavTurnAssistHook.__new__(NavTurnAssistHook)
  hook._assist = SimpleNamespace(update=lambda k, *a, **kws: k, fail_fade=lambda k: k)
  hook._yield = BlinkerYield(_Params(True))
  hook._center = type('C', (), {'apply': staticmethod(lambda k, *a, **kws: k)})()
  hook._latched = False
  hook._failed_logged = False
  out = hook.apply(-0.009, _cs(), _sm(), 0.002, None, None, 0.2, True)
  assert out == 0.002


def test_hands_off_after_turn_releases_heading():
  """Hands off with the wheel still turned must not hold curvature through the exit."""
  import math
  y = BlinkerYield(_Params(True), dt=DT_CTRL)
  v = 20.0 / 3.6
  heading = 0.0
  held_heading = 0.0
  k_car = 0.0
  release_heading = None
  for i in range(int(8.0 / DT_CTRL)):
    t = i * DT_CTRL
    hands = t < 2.0
    cs = _cs(
      vEgo=v,
      steeringTorque=-120.0 if hands else 0.0,
      steeringPressed=hands,
      steeringAngleDeg=-25.0 if t < 4.0 else -8.0,
    )
    k_model = 0.055 if t < 2.5 else 0.0
    k_car = y.apply(k_model, cs, _sm(), k_car, True)
    heading += k_car * v * DT_CTRL
    # Old latch: residual angle kept the turn curvature after the hands left.
    held_k = 0.055 if t >= 2.0 else k_car
    held_heading += held_k * v * DT_CTRL
    if release_heading is None and t >= 2.0 + FADE_S:
      release_heading = heading
      assert y._fade == 0.0
      assert k_car == 0.0
  # Latched turn keeps adding heading (the review's 195 deg case). Released
  # heading stops once the fade ends, matching a completed turn near 88 deg
  # only if the turn itself produced that heading. Here the released path must
  # stay near the heading at release, far below the latched continuation.
  assert release_heading is not None
  assert math.degrees(heading) < math.degrees(release_heading) + 1.0
  assert math.degrees(held_heading) > math.degrees(heading) + 80.0
  assert math.degrees(heading) < 90.0
