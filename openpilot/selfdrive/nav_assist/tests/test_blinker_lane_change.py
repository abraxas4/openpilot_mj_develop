"""Driver-blinker nudgeless lane change gates."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN, DesireHelper
from openpilot.selfdrive.nav_assist.alc.blinker import (
  MIN_SPEED_MS, WAIT_S, BlinkerLaneChangeController, curving_toward_blinker,
  same_direction_turn_distance,
)
from openpilot.selfdrive.nav_assist.alc.request import LaneChangeRequest
from openpilot.selfdrive.nav_assist.modeld_hook import CombinedLaneChangeController

LaneChangeState = log.LaneChangeState
_KEYS = Path(__file__).resolve().parents[3] / 'common' / 'params_keys.h'


class _Clock:
  def __init__(self):
    self.t = 10.0

  def __call__(self):
    return self.t


class _Params:
  def __init__(self, on=True):
    self.on = on

  def get_bool(self, key):
    return self.on if key == 'NavBlinkerLaneChangeEnabled' else False


def _cs(**kwargs):
  base = dict(
    leftBlinker=False, rightBlinker=True, vEgo=30.0 / 3.6,
    leftBlindspot=False, rightBlindspot=False, steeringAngleDeg=0.0,
    steeringPressed=False, steeringTorque=0.0,
  )
  base.update(kwargs)
  return SimpleNamespace(**base)


def _model(k=0.0):
  return SimpleNamespace(action=SimpleNamespace(desiredCurvature=k))


def _sm(cs, instr=None, dist=400.0):
  data = {'carState': cs}
  times = {'carState': 10_000_000_000}
  if instr is not None:
    data['navInstruction'] = instr
    times['navInstruction'] = 10_000_000_000
  elif dist is not None:
    data['navInstruction'] = SimpleNamespace(
      maneuverType='turn', maneuverModifier='right', maneuverDistance=dist)
    times['navInstruction'] = 10_000_000_000

  class SM(dict):
    logMonoTime = times

  return SM(data)


def _ctl(clock, evidence=True, on=True):
  return BlinkerLaneChangeController(
    SimpleNamespace(enableBsm=True), _Params(on), clock=clock,
    evidence=lambda model, side: evidence,
  )


def test_params_key_default_on():
  line = next(ln for ln in _KEYS.read_text().splitlines() if 'NavBlinkerLaneChangeEnabled' in ln)
  assert 'BOOL' in line and '"1"' in line


def test_real_blinker_nudgeless_field():
  cs = _cs()
  assert LaneChangeRequest().resolve(cs) == (cs, False)
  req = LaneChangeRequest(real_blinker_nudgeless=True)
  assert req.resolve(cs)[1] is True


def test_min_speed_allows_start_from_25():
  dh = DesireHelper()
  cs = _cs(vEgo=MIN_SPEED_MS + 0.1)
  req = LaneChangeRequest(min_speed=MIN_SPEED_MS, real_blinker_nudgeless=True)
  dh.update(cs, True, 0.0, req)
  assert dh.lane_change_state == LaneChangeState.preLaneChange
  dh.update(cs, True, 0.0, req)
  assert dh.lane_change_state == LaneChangeState.laneChangeStarting
  slow = DesireHelper()
  slow.update(_cs(vEgo=MIN_SPEED_MS - 0.2), True, 0.0, req)
  assert slow.lane_change_state == LaneChangeState.off
  official = DesireHelper()
  official.update(_cs(vEgo=LANE_CHANGE_SPEED_MIN - 0.1), True, 0.0)
  assert official.lane_change_state == LaneChangeState.off


def test_pre_lane_change_does_not_consume_the_blinker():
  clock = _Clock()
  ctl = _ctl(clock)
  cs = _cs(vEgo=28.0 / 3.6)
  ctl.update(_sm(cs), _model(), LaneChangeState.off)
  clock.t += WAIT_S
  waiting = ctl.update(_sm(cs), _model(), LaneChangeState.preLaneChange)
  assert waiting.real_blinker_nudgeless is True
  assert waiting.min_speed == MIN_SPEED_MS
  started = ctl.update(_sm(cs), _model(), LaneChangeState.laneChangeStarting)
  assert started.real_blinker_nudgeless is False


def test_desire_helper_starts_once_from_28_kph():
  from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
  clock = _Clock()
  ctl = _ctl(clock)
  dh = DesireHelper()
  cs = _cs(vEgo=28.0 / 3.6)
  starts = 0
  prev = LaneChangeState.off
  for _ in range(int(22.0 / 0.05)):
    req = ctl.update(_sm(cs), _model(), dh.lane_change_state)
    dh.update(cs, True, 0.5 if dh.lane_change_state == LaneChangeState.laneChangeStarting else 0.0, req)
    if dh.lane_change_state == LaneChangeState.laneChangeStarting and prev != LaneChangeState.laneChangeStarting:
      starts += 1
    prev = dh.lane_change_state
    clock.t += 0.05
  assert starts == 1


def test_wait_then_one_change_per_blinker():
  clock = _Clock()
  ctl = _ctl(clock)
  cs = _cs()
  first = ctl.update(_sm(cs), _model(), LaneChangeState.off)
  assert first.min_speed == MIN_SPEED_MS
  assert first.real_blinker_nudgeless is False
  clock.t += WAIT_S
  ready = ctl.update(_sm(cs), _model(), LaneChangeState.off)
  assert ready.real_blinker_nudgeless is True
  ctl.update(_sm(cs), _model(), LaneChangeState.laneChangeStarting)
  again = ctl.update(_sm(cs), _model(), LaneChangeState.off)
  assert again.real_blinker_nudgeless is False
  assert again.min_speed is None


def test_left_without_evidence_falls_back_to_nudge():
  clock = _Clock()
  ctl = _ctl(clock, evidence=False)
  cs = _cs(leftBlinker=True, rightBlinker=False)
  clock.t += WAIT_S + 0.1
  # First call arms the blinker timer; advance past the wait on the next call.
  ctl.update(_sm(cs, dist=None), _model(), LaneChangeState.off)
  clock.t += WAIT_S
  req = ctl.update(_sm(cs, dist=None), _model(), LaneChangeState.off)
  assert req.real_blinker_nudgeless is False
  assert req.min_speed == MIN_SPEED_MS


def test_blocks_near_turn_curve_bsm_and_aborts_angle():
  clock = _Clock()
  ctl = _ctl(clock)
  cs = _cs()
  near = ctl.update(_sm(cs, dist=80.0), _model(), LaneChangeState.off)
  assert near.min_speed is None
  curved = _ctl(_Clock())
  assert curved.update(_sm(cs), _model(0.007), LaneChangeState.off).min_speed is None
  blind = _ctl(_Clock())
  assert blind.update(_sm(_cs(rightBlindspot=True)), _model(), LaneChangeState.off) == LaneChangeRequest()
  aborting = _ctl(_Clock())
  aborting.update(_sm(cs), _model(), LaneChangeState.preLaneChange)
  abort = aborting.update(_sm(_cs(steeringAngleDeg=26.0)), _model(), LaneChangeState.laneChangeStarting)
  assert abort.abort is True
  close = _ctl(_Clock())
  close.update(_sm(cs, dist=200.0), _model(), LaneChangeState.preLaneChange)
  assert close.update(_sm(cs, dist=50.0), _model(), LaneChangeState.laneChangeStarting).abort is True


def test_switch_off_returns_no_request():
  ctl = _ctl(_Clock(), on=False)
  assert ctl.update(_sm(_cs()), _model(), LaneChangeState.off) == LaneChangeRequest()


def test_turn_distance_and_curve_helpers():
  instr = SimpleNamespace(maneuverType='turn', maneuverModifier='right', maneuverDistance=90.0)
  assert same_direction_turn_distance(instr, 10.0, 10.0, 10.0, 1) == 90.0
  assert same_direction_turn_distance(instr, 10.0, 10.0, 10.0, -1) is None
  assert curving_toward_blinker(0.006, 1)
  assert not curving_toward_blinker(0.005, 1)


def test_alc_abort_wins_even_with_blinker_switches_off():
  class Alc:
    def update(self, sm, model, state):
      return LaneChangeRequest(abort=True)

  class Blink:
    def update(self, sm, model, state):
      return LaneChangeRequest()

  combo = CombinedLaneChangeController(Alc(), Blink())
  # Opposite real blinker used to hide the ALC abort.
  req = combo.update({'carState': _cs(leftBlinker=True, rightBlinker=False)}, _model(), LaneChangeState.laneChangeStarting)
  assert req.abort is True
  req = combo.update({'carState': _cs(leftBlinker=False, rightBlinker=False)}, _model(), LaneChangeState.laneChangeStarting)
  assert req.abort is True


def test_real_blinker_wins_over_alc():
  class Alc:
    def update(self, sm, model, state):
      return LaneChangeRequest(log.LaneChangeDirection.left, nudgeless=True)

  class Blink:
    def update(self, sm, model, state):
      return LaneChangeRequest(real_blinker_nudgeless=True, min_speed=MIN_SPEED_MS)

  combo = CombinedLaneChangeController(Alc(), Blink())
  req = combo.update({'carState': _cs()}, _model(), LaneChangeState.off)
  assert req.real_blinker_nudgeless is True
  req = combo.update({'carState': _cs(rightBlinker=False)}, _model(), LaneChangeState.off)
  assert req.nudgeless is True
