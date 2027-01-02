"""Lane-center guard. Default off leaves curvature unchanged and still measures."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.selfdrive.nav_assist.lane_center_guard import (
  DEADBAND_M, LaneCenterGuard, correction_cap, curvature_correction, lane_center_error,
)

_KEYS = Path(__file__).resolve().parents[3] / 'common' / 'params_keys.h'


class _Params:
  def __init__(self, on=False):
    self.on = on

  def get_bool(self, key):
    return self.on if key == 'NavLaneCenterEnabled' else False


def _line(y, x_max=40.0):
  xs = [0.0, 10.0, 20.0, 30.0, x_max]
  return SimpleNamespace(x=xs, y=[y] * len(xs))


def _model(left=-2.2, right=1.3, prob=0.9):
  # Model y is right-positive: left line is negative, right line is positive.
  return SimpleNamespace(
    laneLines=[_line(-3.5), _line(left), _line(right), _line(3.0)],
    laneLineProbs=[0.1, prob, prob, 0.1],
    meta=SimpleNamespace(laneChangeState=log.LaneChangeState.off),
  )


def _cs(**kwargs):
  base = dict(
    vEgo=20.0, leftBlinker=False, rightBlinker=False, steeringTorque=0.0,
    leftBlindspot=False, rightBlindspot=False,
  )
  base.update(kwargs)
  return SimpleNamespace(**base)


def test_params_key_default_off():
  line = next(ln for ln in _KEYS.read_text().splitlines() if 'NavLaneCenterEnabled' in ln)
  assert '"0"' in line and 'BOOL' in line


def test_error_uses_right_positive_model_frame():
  # Center is right of the car. Zero command predicts y=0, so error is positive.
  sample = lane_center_error(_model(left=-1.3, right=2.2), 20.0, 0.0)
  assert sample is not None
  error, width = sample
  assert abs(width - 3.5) < 1e-6
  assert error > 0.3
  # Right curvature predicts a rightward path, so the same center is closer to it.
  curved = lane_center_error(_model(left=-1.3, right=2.2), 20.0, 0.01)
  assert curved is not None and curved[0] < error


def test_left_positive_fixture_is_rejected():
  # The old left-positive fixture makes width negative in the model frame.
  assert lane_center_error(_model(left=2.2, right=-1.3), 20.0, 0.0) is None


def test_cap_shrinks_with_speed():
  assert correction_cap(12.0) == 0.0008
  assert correction_cap(20.0) < 0.0008
  assert abs(correction_cap(20.0) - 0.25 / 400.0) < 1e-12


def test_correction_sign_gain_and_deadband():
  assert curvature_correction(DEADBAND_M, 20.0) == 0.0
  corr = curvature_correction(0.5, 20.0)
  assert corr > 0.0
  assert abs(corr - 0.0008 * 0.5) < 1e-12
  assert abs(corr) <= correction_cap(20.0)


def test_default_off_logs_and_does_not_change_curvature():
  guard = LaneCenterGuard(_Params(False))
  k = guard.apply(0.0, _cs(), {'modelV2': _model(left=-1.3, right=2.2)}, 0.01, True)
  assert k == 0.0
  assert guard.debug['logged_only'] is True
  assert guard.debug['error_m'] > 0.3
  assert guard.debug['width_m'] > 3.0
  assert guard.debug['reason'] == 'ok'


def test_enabled_applies_limited_correction():
  guard = LaneCenterGuard(_Params(True))
  k = 0.0
  out = k
  for _ in range(40):
    out = guard.apply(k, _cs(), {'modelV2': _model(left=-1.3, right=2.2)}, 0.0, True)
  # Center is to the right, so curvature increases.
  assert out > k
  assert abs(out - k) <= correction_cap(20.0) + 1e-9


def test_gates_block_blinker_slow_and_weak_lines():
  guard = LaneCenterGuard(_Params(True))
  model = _model(left=-1.3, right=2.2)
  assert guard.apply(0.0, _cs(rightBlinker=True), {'modelV2': model}, 0.0, True) == 0.0
  slow = LaneCenterGuard(_Params(True))
  assert slow.apply(0.0, _cs(vEgo=5.0), {'modelV2': model}, 0.0, True) == 0.0
  weak = LaneCenterGuard(_Params(True))
  assert weak.apply(0.0, _cs(), {'modelV2': _model(prob=0.4)}, 0.0, True) == 0.0
