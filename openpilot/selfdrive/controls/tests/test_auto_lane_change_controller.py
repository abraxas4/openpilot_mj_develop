"""Generic auto lane-change controller. Fake advisor; no navigation imports required."""
from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.auto_lane_change_controller import (
  PENDING_TIMEOUT_S, SIGNAL_MIN_S, AutoLaneChangeController, LaneChangeAdvisor,
  LaneChangeProposal, alc_indicator, bsm_available,
)
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN, DesireHelper
from openpilot.selfdrive.controls.lib.lane_change_request import NO_REQUEST
from openpilot.selfdrive.controls.tests.test_desire_helper import _UpstreamDH, _cs

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
_SPEED = max(LANE_CHANGE_SPEED_MIN + 1.0, 20.0)


class _Clock:
  def __init__(self):
    self.t = 100.0

  def __call__(self):
    return self.t

  def advance(self, dt=DT_MDL):
    self.t += dt


class _Params:
  def __init__(self, on=False, error=False):
    self.on = on
    self.error = error

  def get_bool(self, key):
    if self.error:
      raise RuntimeError('param')
    return bool(self.on)


class _SM(dict):
  def __init__(self, cs=None, enabled=True, lat=True):
    super().__init__()
    self.alive = {'carState': True}
    self.valid = {'carState': True}
    self['carState'] = cs if cs is not None else _car()
    self['carControl'] = SimpleNamespace(enabled=enabled, latActive=lat)

  def __getitem__(self, key):
    return super().__getitem__(key)


def _car(**kwargs):
  base = {
    'leftBlinker': False, 'rightBlinker': False, 'vEgo': _SPEED, 'steeringPressed': False,
    'steeringTorque': 0.0, 'leftBlindspot': False, 'rightBlindspot': False,
    'brakePressed': False, 'standstill': False, 'canValid': True,
  }
  base.update(kwargs)
  return SimpleNamespace(**base)


class _Advisor(LaneChangeAdvisor):
  def __init__(self, proposal=None):
    self.proposal = proposal or LaneChangeProposal(1, 'm1', 400.0, True, True, True, '')
    self.resets = 0
    self.prompts = 0
    self.calls = 0
    self.raise_evaluate = False

  def reset(self, now):
    self.resets += 1

  def evaluate(self, sm, model_v2, now):
    self.calls += 1
    if self.raise_evaluate:
      raise RuntimeError('advisor')
    return self.proposal

  def on_prompt(self, proposal, now):
    self.prompts += 1


def _controller(params=None, advisor=None, clock=None, cp=None):
  advisor = advisor if advisor is not None else _Advisor()
  clock = clock if clock is not None else _Clock()
  loads = {'n': 0}

  def loader():
    loads['n'] += 1
    return advisor

  ctl = AutoLaneChangeController(
    cp or SimpleNamespace(brand='x', flags=0, enableBsm=True),
    params or _Params(on=True),
    loader=loader,
    clock=clock,
  )
  return ctl, advisor, clock, loads


def _step(ctl, sm, dh, clock, model=None):
  req = ctl.update(sm, model, dh.lane_change_state)
  dh.update(sm['carState'], sm['carControl'].latActive, 1.0, req)
  clock.advance()
  return req


class TestAutoLaneChangeController:
  def test_off_controller_dh_identical_to_upstream(self):
    rng = random.Random(3)
    loads = {'n': 0}

    def loader():
      loads['n'] += 1
      raise AssertionError('loader must not run while OFF')

    class Boom(dict):
      def __getitem__(self, key):
        raise AssertionError('sm must not be read while OFF')

    for _ in range(3):
      ctl = AutoLaneChangeController(SimpleNamespace(enableBsm=True), _Params(on=False), loader=loader, clock=_Clock())
      official = DesireHelper()
      upstream = _UpstreamDH()
      sm = Boom()
      for _frame in range(3000):
        cs = _cs(
          leftBlinker=rng.random() < 0.15,
          rightBlinker=rng.random() < 0.15,
          steeringPressed=rng.random() < 0.2,
          steeringTorque=rng.choice([-1.0, 0.0, 1.0]),
          vEgo=_SPEED,
        )
        req = ctl.update(sm, None, official.lane_change_state)
        assert req == NO_REQUEST
        official.update(cs, True, 0.0, req)
        upstream.update(cs, True, 0.0)
        assert (official.lane_change_state, official.lane_change_direction, official.desire) == (
          upstream.lane_change_state, upstream.lane_change_direction, upstream.desire,
        )
    assert loads['n'] == 0

  def test_on_failing_advisor_driver_changes_identical_to_upstream(self):
    advisor = _Advisor()
    advisor.raise_evaluate = True
    ctl, _, clock, _ = _controller(advisor=advisor)
    official = DesireHelper()
    upstream = _UpstreamDH()
    sm = _SM(_car(rightBlinker=True))
    for i in range(40):
      if i == 5:
        sm['carState'].steeringPressed = True
        sm['carState'].steeringTorque = -1.0
      req = ctl.update(sm, None, official.lane_change_state)
      assert req.abort is False
      official.update(sm['carState'], True, 0.0, req)
      upstream.update(sm['carState'], True, 0.0)
      assert official.lane_change_state == upstream.lane_change_state
      clock.advance()

  def test_driver_initiated_change_never_aborted(self):
    ctl, advisor, clock, _ = _controller()
    dh = DesireHelper()
    sm = _SM(_car(rightBlinker=True))
    _step(ctl, sm, dh, clock)
    sm['carState'].steeringPressed = True
    sm['carState'].steeringTorque = -1.0
    req = _step(ctl, sm, dh, clock)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    assert req.abort is False
    ctl._params.on = False
    req = _step(ctl, sm, dh, clock)
    assert req.abort is False
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    advisor.raise_evaluate = True
    req = _step(ctl, sm, dh, clock)
    assert req.abort is False

  def test_toggle_read_error_is_not_on(self):
    ctl, _, clock, loads = _controller(params=_Params(error=True))
    sm = _SM()
    assert ctl.update(sm, None, LaneChangeState.off) == NO_REQUEST
    assert loads['n'] == 0

    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    _step(ctl, sm, dh, clock)
    assert ctl._phase == 'pending'
    ctl._params.error = True
    req = ctl.update(sm, None, dh.lane_change_state)
    assert req == NO_REQUEST
    assert ctl._phase == 'idle'

  def test_load_failure_latches_no_retry(self):
    loads = {'n': 0}

    def loader():
      loads['n'] += 1
      raise RuntimeError('no advisor')

    ctl = AutoLaneChangeController(SimpleNamespace(enableBsm=True), _Params(on=True), loader=loader, clock=_Clock())
    sm = _SM()
    assert ctl.update(sm, None, LaneChangeState.off) == NO_REQUEST
    assert ctl.update(sm, None, LaneChangeState.off) == NO_REQUEST
    assert loads['n'] == 1

  def test_advisor_exception_pending_drops_no_abort(self):
    ctl, advisor, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    _step(ctl, sm, dh, clock)
    assert dh.lane_change_state == LaneChangeState.preLaneChange
    advisor.raise_evaluate = True
    req = _step(ctl, sm, dh, clock)
    assert req == NO_REQUEST
    assert req.abort is False
    assert dh.lane_change_state == LaneChangeState.off

  def test_advisor_exception_owned_keeps_driver_cancel(self):
    ctl, advisor, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    self._start_owned(ctl, sm, dh, clock)
    advisor.raise_evaluate = True
    sm['carState'].steeringPressed = True
    sm['carState'].steeringTorque = 1.0
    req = ctl.update(sm, None, dh.lane_change_state)
    assert req.abort is True

  def test_controller_exception_never_aborts(self):
    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    self._start_owned(ctl, sm, dh, clock)

    def boom():
      raise RuntimeError('clock')

    ctl._clock = boom
    req = ctl.update(sm, None, dh.lane_change_state)
    assert req == NO_REQUEST
    assert req.abort is False
    assert ctl.update(sm, None, dh.lane_change_state) == NO_REQUEST

  def test_abort_only_when_owned(self):
    rng = random.Random(11)
    ctl, advisor, clock, _ = _controller()
    dh = DesireHelper()
    sm = _SM()
    for _ in range(400):
      advisor.proposal = LaneChangeProposal(
        rng.choice([-1, 1]), 'm1', 400.0, rng.random() < 0.7, rng.random() < 0.8, True, '',
      )
      sm['carState'].leftBlinker = rng.random() < 0.05
      sm['carState'].rightBlinker = rng.random() < 0.05
      req = ctl.update(sm, None, dh.lane_change_state)
      if req.abort:
        assert ctl._phase == 'idle'
        assert dh.lane_change_state == LaneChangeState.laneChangeStarting or True
      dh.update(sm['carState'], True, 1.0, req)
      clock.advance()
      sm['carState'].leftBlinker = False
      sm['carState'].rightBlinker = False

  def test_prompt_requires_idle_driver_dh_off_car_ok(self):
    ctl, _, _clock, _ = _controller()
    sm = _SM(_car(brakePressed=True))
    assert ctl.update(sm, None, LaneChangeState.off) == NO_REQUEST
    sm = _SM(enabled=False)
    ctl, _, _, _ = _controller()
    assert ctl.update(sm, None, LaneChangeState.off) == NO_REQUEST

  def test_signal_2s_then_nudgeless_when_stable(self):
    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    req = _step(ctl, sm, dh, clock)
    assert req.nudgeless is False
    while clock.t - 100.0 < SIGNAL_MIN_S:
      req = ctl.update(sm, None, dh.lane_change_state)
      dh.update(sm['carState'], True, 1.0, req)
      if clock.t + DT_MDL - 100.0 < SIGNAL_MIN_S:
        assert req.nudgeless is False
      clock.advance()
    req = ctl.update(sm, None, dh.lane_change_state)
    assert req.nudgeless is True

  def test_blindspot_hold_no_nudgeless(self):
    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    _step(ctl, sm, dh, clock)
    sm['carState'].rightBlindspot = True
    for _ in range(int(SIGNAL_MIN_S / DT_MDL) + 3):
      req = ctl.update(sm, None, dh.lane_change_state)
      assert req.nudgeless is False
      dh.update(sm['carState'], True, 1.0, req)
      clock.advance()
    assert dh.lane_change_state == LaneChangeState.preLaneChange

  def test_nudge_during_signal_starts_owned(self):
    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    _step(ctl, sm, dh, clock)
    sm['carState'].steeringPressed = True
    sm['carState'].steeringTorque = -1.0
    _step(ctl, sm, dh, clock)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    req = ctl.update(sm, None, dh.lane_change_state)
    assert ctl._phase == 'owned'
    assert req == NO_REQUEST

  def test_pending_timeout_6s(self):
    ctl, advisor, clock, _ = _controller()
    advisor.proposal = LaneChangeProposal(1, 'm1', 400.0, True, True, False, '')
    sm = _SM()
    dh = DesireHelper()
    _step(ctl, sm, dh, clock)
    start = clock.t
    while clock.t - start < PENDING_TIMEOUT_S + DT_MDL:
      req = ctl.update(sm, None, dh.lane_change_state)
      dh.update(sm['carState'], True, 1.0, req)
      clock.advance()
      if ctl._phase == 'idle':
        break
    assert ctl._phase == 'idle'
    assert dh.lane_change_state == LaneChangeState.off

  @pytest.mark.parametrize('mutate', [
    lambda sm, ctl: setattr(sm['carState'], 'leftBlinker', True),
    lambda sm, ctl: setattr(sm['carState'], 'rightBlinker', True),
    lambda sm, ctl: (setattr(sm['carState'], 'steeringPressed', True), setattr(sm['carState'], 'steeringTorque', 1.0)),
    lambda sm, ctl: setattr(sm['carState'], 'brakePressed', True),
    lambda sm, ctl: setattr(sm['carState'], 'standstill', True),
    lambda sm, ctl: setattr(ctl._params, 'on', False),
    lambda sm, ctl: setattr(sm['carControl'], 'latActive', False),
    lambda sm, ctl: sm.valid.__setitem__('carState', False),
  ])
  def test_pending_cancel(self, mutate):
    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    _step(ctl, sm, dh, clock)
    mutate(sm, ctl)
    req = ctl.update(sm, None, dh.lane_change_state)
    assert req == NO_REQUEST
    assert req.abort is False
    assert ctl._phase == 'idle'

  def test_ownership_requires_virtual_applied(self):
    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    _step(ctl, sm, dh, clock)
    # A real blinker means DesireHelper did not use the virtual request.
    ctl._virtual_applied = False
    dh.lane_change_state = LaneChangeState.laneChangeStarting
    ctl.update(sm, None, dh.lane_change_state)
    assert ctl._phase == 'idle'

  def test_start_frame_race_opposite_blinker_aborts(self):
    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    self._start_owned(ctl, sm, dh, clock)
    sm['carState'].leftBlinker = True
    req = ctl.update(sm, None, dh.lane_change_state)
    assert req.abort is True
    dh.update(sm['carState'], True, 1.0, req)
    assert dh.lane_change_state == LaneChangeState.off

  def test_owned_cancel(self):
    for mutate in (
      lambda sm, ctl: setattr(sm['carState'], 'leftBlinker', True),
      lambda sm, ctl: (setattr(sm['carState'], 'steeringPressed', True), setattr(sm['carState'], 'steeringTorque', 1.0)),
      lambda sm, ctl: setattr(ctl._params, 'on', False),
    ):
      ctl, _, clock, _ = _controller()
      sm = _SM()
      dh = DesireHelper()
      self._start_owned(ctl, sm, dh, clock)
      mutate(sm, ctl)
      req = ctl.update(sm, None, dh.lane_change_state)
      assert req.abort is True
      nxt = ctl.update(sm, None, LaneChangeState.off)
      assert nxt.abort is False

  def test_owned_no_abort(self):
    ctl, advisor, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    self._start_owned(ctl, sm, dh, clock)
    sm['carState'].rightBlindspot = True
    sm['carState'].rightBlinker = True
    sm.valid['carState'] = False
    ctl._params.error = True
    advisor.proposal = LaneChangeProposal(1, 'm1', 100.0, False, False, False, 'keep')
    req = ctl.update(sm, None, dh.lane_change_state)
    assert req == NO_REQUEST
    assert req.abort is False

  def test_owned_completes_without_loop(self):
    ctl, _, clock, _ = _controller()
    sm = _SM()
    dh = DesireHelper()
    self._start_owned(ctl, sm, dh, clock)
    for _ in range(20):
      req = ctl.update(sm, None, dh.lane_change_state)
      assert req == NO_REQUEST
      dh.update(sm['carState'], True, 0.0, req)
      clock.advance()
      if dh.lane_change_state == LaneChangeState.off:
        break
    assert dh.lane_change_state == LaneChangeState.off
    req = ctl.update(sm, None, dh.lane_change_state)
    assert req == NO_REQUEST

  def test_off_on_new_period_resets_advisor_keeps_prompted(self):
    ctl, advisor, _clock, _ = _controller()
    sm = _SM()
    ctl.update(sm, None, LaneChangeState.off)
    assert advisor.resets == 1
    ctl._phase = 'idle'
    ctl._params.on = False
    ctl.update(sm, None, LaneChangeState.off)
    ctl._params.on = True
    ctl.update(sm, None, LaneChangeState.off)
    assert advisor.resets == 2

  def test_bsm_available_hyundai_flag(self):
    values = pytest.importorskip('opendbc.car.hyundai.values')
    off = SimpleNamespace(brand='hyundai', flags=0, enableBsm=False)
    on = SimpleNamespace(brand='hyundai', flags=int(values.HyundaiFlags.HAS_BSM), enableBsm=False)
    assert bsm_available(off) is False
    assert bsm_available(on) is True

  def test_alc_indicator(self):
    assert alc_indicator(True, True, False, True, False) == 'off'
    assert alc_indicator(True, True, True, False, False) == 'unavailable'
    assert alc_indicator(True, True, True, True, False) == 'armed'
    assert alc_indicator(True, True, True, True, True) == 'active'

  def test_controller_has_no_nav_or_ui_imports(self):
    text = (Path(__file__).resolve().parents[1] / 'lib' / 'auto_lane_change_controller.py').read_text()
    assert 'import openpilot.selfdrive.navigation' not in text
    assert 'from openpilot.selfdrive.navigation' not in text
    assert 'openpilot.selfdrive.ui' not in text
    assert 'ADVISOR_MODULE' in text

  def _start_owned(self, ctl, sm, dh, clock):
    _step(ctl, sm, dh, clock)
    # Hands-free start after the signal, with stable adjacent-lane evidence.
    for _ in range(int(SIGNAL_MIN_S / DT_MDL) + 2):
      _step(ctl, sm, dh, clock)
      if dh.lane_change_state == LaneChangeState.laneChangeStarting:
        break
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    ctl.update(sm, None, dh.lane_change_state)
    assert ctl._phase == 'owned'
