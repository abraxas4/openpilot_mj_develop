"""Opt-in auto lane change gates. Synthetic data only; no real coordinates or place names."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN
from openpilot.selfdrive.controls.lib.lane_change_request import NO_REQUEST
from openpilot.selfdrive.navigation.auto_lane_change import (
  AUTO_LC_SIGNAL_S, AUTO_LC_START_TIMEOUT_S, NavAutoLaneChange, adjacent_lane_available,
  alc_indicator, bsm_available, model_stub,
)
from openpilot.selfdrive.ui.onroad.lane_change_hint import HintStage

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

_MID = '0.010000,0.000000:off ramp'


class _Man:
  def __init__(self, mtype, modifier, distance):
    self.type = mtype
    self.modifier = modifier
    self.distance = distance


class _Params:
  def __init__(self, **store):
    self.store = {
      'AutoLaneChangeEnabled': True,
      'NavLateralAssistEnabled': True,
      'NavigationEnabled': True,
      'NavDestination': {'latitude': 0.0, 'longitude': 0.02},
      'NavLaneHintManual': None,
    }
    self.store.update(store)

  def get(self, key):
    return self.store.get(key)

  def get_bool(self, key):
    return bool(self.store.get(key, False))

  def put(self, key, value, block=True):
    self.store[key] = value


class _SM:
  def __init__(self):
    self.valid = {
      'navInstruction': True, 'navLaneHintContext': True, 'carState': True, 'carControl': True,
    }
    self.alive = {'navInstruction': True}
    self.updated = {'navInstruction': False}
    self.instruction = SimpleNamespace(allManeuvers=[_Man('off ramp', 'right', 450.0)])
    self.hint = SimpleNamespace(maneuverId=_MID, isMotorway=True)
    self.car = SimpleNamespace(
      leftBlinker=False, rightBlinker=False, vEgo=25.0, steeringPressed=False,
      steeringTorque=0.0, brakePressed=False, standstill=False,
      leftBlindspot=False, rightBlindspot=False,
    )
    self.control = SimpleNamespace(enabled=True, latActive=True)

  def __getitem__(self, key):
    return {
      'navInstruction': self.instruction,
      'navLaneHintContext': self.hint,
      'carState': self.car,
      'carControl': self.control,
    }[key]


def _cp(**kwargs):
  base = {'brand': 'x', 'flags': 0, 'enableBsm': True}
  base.update(kwargs)
  return SimpleNamespace(**base)


def _source(params=None, cp=None):
  return NavAutoLaneChange(cp or _cp(), params or _Params())


def _prime(src, sm, model=None, dh=LaneChangeState.off):
  """Two decreasing nav samples so the progress gate can pass, then one idle frame."""
  model = model if model is not None else model_stub()
  sm.updated['navInstruction'] = True
  src.update(sm, model, dh)
  sm.instruction.allManeuvers[0].distance -= 5.0
  src.update(sm, model, dh)
  sm.updated['navInstruction'] = False
  return src.update(sm, model, dh)


def _frames(n):
  return int(round(n / DT_MDL))


class TestAutoLaneChange:
  def test_param_off_never_requests(self):
    src = _source(_Params(AutoLaneChangeEnabled=False))
    sm = _SM()
    req = _prime(src, sm)
    assert req == NO_REQUEST
    for _ in range(10):
      assert src.update(sm, model_stub(), LaneChangeState.off) == NO_REQUEST

  def test_bsm_unavailable_never_requests(self):
    src = _source(cp=_cp(enableBsm=False, brand='x'))
    assert _prime(src, _SM()) == NO_REQUEST

  def test_bsm_available_hyundai_flag(self):
    values = pytest.importorskip('opendbc.car.hyundai.values')
    off = SimpleNamespace(brand='hyundai', flags=0, enableBsm=False)
    on = SimpleNamespace(brand='hyundai', flags=int(values.HyundaiFlags.HAS_BSM), enableBsm=False)
    assert bsm_available(off) is False
    assert bsm_available(on) is True

  def test_fires_motorway_right_large(self):
    src = _source()
    sm = _SM()
    first = _prime(src, sm)
    assert first.direction == LaneChangeDirection.right
    assert first.nudgeless is False
    t_fire = src._t0
    while src._t + DT_MDL - t_fire < AUTO_LC_SIGNAL_S - 1e-9:
      req = src.update(sm, model_stub(), LaneChangeState.preLaneChange)
      assert req.direction == LaneChangeDirection.right
      assert req.nudgeless is False
    seen_nudgeless = False
    for _ in range(3):
      req = src.update(sm, model_stub(), LaneChangeState.preLaneChange)
      seen_nudgeless = seen_nudgeless or req.nudgeless
    assert seen_nudgeless

  def test_surface_never_fires(self):
    sm = _SM()
    sm.hint.isMotorway = False
    assert _prime(_source(), sm) == NO_REQUEST

  def test_mapbox_never_fires(self):
    # Mapbox routes never set isMotorway, so the motorway-only gate blocks them.
    sm = _SM()
    sm.hint.isMotorway = False
    sm.instruction.allManeuvers = [_Man('fork', 'right', 450.0)]
    assert _prime(_source(), sm) == NO_REQUEST

  @pytest.mark.parametrize('mtype,modifier', [
    ('turn', 'left'), ('turn', 'right'), ('turn', 'slight left'), ('turn', 'slight right'),
    ('turn', 'sharp left'), ('turn', 'sharp right'), ('turn', 'uturn'),
    ('end of road', 'left'), ('end of road', 'right'),
  ])
  def test_turns_never_fire(self, mtype, modifier):
    sm = _SM()
    sm.instruction.allManeuvers = [_Man(mtype, modifier, 100.0)]
    assert _prime(_source(), sm) == NO_REQUEST

  def test_direction_mapping(self):
    right = _prime(_source(), _SM())
    assert right.direction == LaneChangeDirection.right
    sm = _SM()
    sm.instruction.allManeuvers = [_Man('off ramp', 'left', 450.0)]
    left = _prime(_source(), sm)
    assert left.direction == LaneChangeDirection.left
    # Recomputed target direction must match the hint state.
    src = _source()
    sm2 = _SM()
    _prime(src, sm2)
    src._phase = 'idle'
    src._done.clear()
    advisor = src._get_advisor(sm2)
    real = advisor.state

    def _flipped():
      st = real()
      return st.__class__(-1, st.stage, st.text, st.distance_m, st.maneuver_id, st.kind)

    advisor.state = _flipped
    sm2.updated['navInstruction'] = True
    sm2.instruction.allManeuvers[0].distance -= 5.0
    assert src.update(sm2, model_stub(), LaneChangeState.off) == NO_REQUEST

  def test_distance_window(self):
    sm = _SM()
    sm.car.vEgo = 27.8
    sm.instruction.allManeuvers[0].distance = 200.0
    assert _prime(_source(), sm) == NO_REQUEST
    sm = _SM()
    sm.instruction.allManeuvers[0].distance = 700.0
    assert _prime(_source(), sm) == NO_REQUEST

  @pytest.mark.parametrize('mutate', [
    lambda sm: setattr(sm.car, 'leftBlinker', True),
    lambda sm: setattr(sm.car, 'rightBlinker', True),
    lambda sm: setattr(sm.car, 'steeringPressed', True),
    lambda sm: setattr(sm.car, 'brakePressed', True),
    lambda sm: setattr(sm.car, 'standstill', True),
    lambda sm: setattr(sm.control, 'enabled', False),
    lambda sm: setattr(sm.control, 'latActive', False),
    lambda sm: setattr(sm.car, 'vEgo', 8.0),
  ])
  def test_blocked_by_driver_state(self, mutate):
    sm = _SM()
    mutate(sm)
    assert _prime(_source(), sm) == NO_REQUEST

  def test_blindspot_target_side_blocks_other_side_ok(self):
    sm = _SM()
    sm.car.rightBlindspot = True
    assert _prime(_source(), sm) == NO_REQUEST
    sm = _SM()
    sm.car.leftBlindspot = True
    req = _prime(_source(), sm)
    assert req.direction == LaneChangeDirection.right

  def test_adjacent_lane_check(self):
    assert adjacent_lane_available(model_stub(), 1) is True
    assert adjacent_lane_available(model_stub(probs=(0.9, 0.9, 0.9, 0.3)), 1) is False
    wide = model_stub(lane_y=(-5.25, -1.75, 1.75, 6.75))
    assert adjacent_lane_available(wide, 1) is False
    # Outer line at 5.25; an edge 1.0 m beyond it is the shoulder case and must fail.
    shoulder = model_stub(edge_y=(-9.0, 6.20))
    assert adjacent_lane_available(shoulder, 1) is False

  def test_one_per_id(self):
    src = _source()
    sm = _SM()
    assert _prime(src, sm).direction == LaneChangeDirection.right
    # Cancel with the opposite blinker, then try the same id again.
    sm.car.leftBlinker = True
    assert src.update(sm, model_stub(), LaneChangeState.preLaneChange) == NO_REQUEST
    sm.car.leftBlinker = False
    sm.updated['navInstruction'] = True
    sm.instruction.allManeuvers[0].distance -= 5.0
    assert src.update(sm, model_stub(), LaneChangeState.off) == NO_REQUEST
    sm.hint.maneuverId = '0.020000,0.000000:off ramp'
    sm.instruction.allManeuvers[0].distance = 450.0
    req = _prime(src, sm)
    assert req.direction == LaneChangeDirection.right

  def test_start_timeout(self):
    src = _source()
    sm = _SM()
    assert _prime(src, sm).direction == LaneChangeDirection.right
    last = None
    for _ in range(_frames(AUTO_LC_START_TIMEOUT_S) + 2):
      last = src.update(sm, model_stub(), LaneChangeState.preLaneChange)
    assert last == NO_REQUEST
    sm.updated['navInstruction'] = True
    sm.instruction.allManeuvers[0].distance -= 5.0
    assert src.update(sm, model_stub(), LaneChangeState.off) == NO_REQUEST

  def test_cancel_in_signaling(self):
    def _started():
      src = _source()
      sm = _SM()
      assert _prime(src, sm).direction == LaneChangeDirection.right
      return src, sm

    src, sm = _started()
    sm.car.steeringPressed = True
    sm.car.steeringTorque = 1.0  # opposite a right change
    req = src.update(sm, model_stub(), LaneChangeState.preLaneChange)
    assert req == NO_REQUEST
    assert req.abort is False

    src, sm = _started()
    sm.car.leftBlinker = True
    req = src.update(sm, model_stub(), LaneChangeState.preLaneChange)
    assert req == NO_REQUEST and req.abort is False

    src, sm = _started()
    sm.hint.maneuverId = 'changed'
    req = src.update(sm, model_stub(), LaneChangeState.preLaneChange)
    assert req == NO_REQUEST and req.abort is False

    src, sm = _started()
    src._last_nav_t = src._t - 2.6
    req = src.update(sm, model_stub(), LaneChangeState.preLaneChange)
    assert req == NO_REQUEST and req.abort is False

  def _enter_changing(self):
    src = _source()
    sm = _SM()
    assert _prime(src, sm).direction == LaneChangeDirection.right
    for _ in range(_frames(AUTO_LC_SIGNAL_S) + 2):
      src.update(sm, model_stub(), LaneChangeState.preLaneChange)
    req = src.update(sm, model_stub(), LaneChangeState.laneChangeStarting)
    assert req == NO_REQUEST
    assert src._phase == 'changing'
    return src, sm

  @pytest.mark.parametrize('mutate', [
    lambda sm, params: setattr(sm.car, 'leftBlinker', True),
    lambda sm, params: (setattr(sm.car, 'steeringPressed', True), setattr(sm.car, 'steeringTorque', 1.0)),
    lambda sm, params: setattr(sm.car, 'rightBlindspot', True),
    lambda sm, params: setattr(sm.control, 'enabled', False),
    lambda sm, params: params.store.__setitem__('AutoLaneChangeEnabled', False),
  ])
  def test_abort_in_changing(self, mutate):
    src, sm = self._enter_changing()
    mutate(sm, src._params._params)
    req = src.update(sm, model_stub(), LaneChangeState.laneChangeStarting)
    assert req.abort is True
    nxt = src.update(sm, model_stub(), LaneChangeState.off)
    assert nxt == NO_REQUEST
    assert nxt.abort is False

  def test_changing_drops_virtual_and_completes(self):
    src, sm = self._enter_changing()
    assert src.update(sm, model_stub(), LaneChangeState.laneChangeStarting) == NO_REQUEST
    assert src.update(sm, model_stub(), LaneChangeState.off) == NO_REQUEST
    assert src._phase == 'idle'

  def test_source_exception_aborts_changing(self):
    src, sm = self._enter_changing()
    with patch.object(src, '_update', side_effect=RuntimeError('boom')):
      req = src.update(sm, model_stub(), LaneChangeState.laneChangeStarting)
    assert req.abort is True

  def test_alc_indicator(self):
    assert alc_indicator(True, True, False, True, False) == 'off'
    assert alc_indicator(False, True, True, True, False) == 'unavailable'
    assert alc_indicator(True, False, True, True, False) == 'unavailable'
    assert alc_indicator(True, True, True, False, False) == 'unavailable'
    assert alc_indicator(True, True, True, True, False) == 'armed'
    assert alc_indicator(True, True, True, True, True) == 'active'

  def test_import_has_no_raylib(self):
    code = "import sys\nimport openpilot.selfdrive.navigation.auto_lane_change\nassert 'raylib_nb' not in sys.modules\n"
    subprocess.check_call([sys.executable, '-c', code])

  def test_shadow_log_no_coordinates(self):
    src = _source(_Params(AutoLaneChangeEnabled=False))
    sm = _SM()
    events = []

    def _capture(event, *args, **kwargs):
      events.append((event, kwargs))

    with patch('openpilot.selfdrive.navigation.auto_lane_change.cloudlog.event', side_effect=_capture):
      _prime(src, sm)
      src.update(sm, model_stub(), LaneChangeState.off)
    fires = [kw for name, kw in events if name == 'nav_alc' and kw.get('kind') == 'shadow_fire']
    assert len(fires) == 1
    blob = repr(events)
    assert _MID not in blob
    assert 'latitude' not in blob and 'longitude' not in blob
    assert fires[0].get('d_m') is not None


def test_hint_stage_large_is_required():
  assert HintStage.large != HintStage.small
  assert LANE_CHANGE_SPEED_MIN > 8.0
