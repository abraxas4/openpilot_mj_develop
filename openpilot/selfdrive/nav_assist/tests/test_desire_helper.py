"""DesireHelper virtual-blinker hook. Default request matches official behaviour."""
from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace

from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import (
  LANE_CHANGE_SPEED_MIN, DesireHelper,
)
from openpilot.selfdrive.nav_assist.alc.request import NO_REQUEST, LaneChangeRequest

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
_SPEED = LANE_CHANGE_SPEED_MIN + 1.0


class _UpstreamDH:
  """Verbatim copy of DesireHelper at a5507f1fb, before the optional request argument."""

  def __init__(self):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self.prev_steering_pressed = False
    self.steering_pressed = False
    self.desire = log.Desire.none

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def update(self, carstate, lateral_active, lane_change_prob):
    v_ego = carstate.vEgo
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN

    # only count steering presses that start after engaging
    self.steering_pressed = lateral_active and carstate.steeringPressed and (self.steering_pressed or not self.prev_steering_pressed)
    self.prev_steering_pressed = carstate.steeringPressed

    if not lateral_active or self.lane_change_timer > 10.:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
    else:
      if self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and not below_lane_change_speed:
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        # Initialize lane change direction to prevent UI alert flicker
        self.lane_change_direction = self.get_lane_change_direction(carstate)

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        # Update lane change direction
        self.lane_change_direction = self.get_lane_change_direction(carstate)

        torque_applied = self.steering_pressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        blindspot_detected = ((carstate.leftBlindspot and self.lane_change_direction == LaneChangeDirection.left) or
                              (carstate.rightBlindspot and self.lane_change_direction == LaneChangeDirection.right))

        if not one_blinker or below_lane_change_speed:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif torque_applied and not blindspot_detected:
          self.lane_change_state = LaneChangeState.laneChangeStarting
          self.lane_change_timer = 0.0

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL

        if lane_change_prob < 0.02 and self.lane_change_timer >= 0.5:
          self.lane_change_timer = 0.0
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none

    self.prev_one_blinker = one_blinker and lateral_active

    self.desire = log.Desire.none
    if self.lane_change_state == LaneChangeState.laneChangeStarting:
      if self.lane_change_direction == LaneChangeDirection.left:
        self.desire = log.Desire.laneChangeLeft
      elif self.lane_change_direction == LaneChangeDirection.right:
        self.desire = log.Desire.laneChangeRight


def _cs(**kwargs):
  base = {
    'leftBlinker': False, 'rightBlinker': False, 'vEgo': _SPEED, 'steeringPressed': False,
    'steeringTorque': 0.0, 'leftBlindspot': False, 'rightBlindspot': False,
  }
  base.update(kwargs)
  return SimpleNamespace(**base)


def _run(dh, cs, lat=True, prob=0.0, request=None):
  if request is None:
    dh.update(cs, lat, prob)
  else:
    dh.update(cs, lat, prob, request)
  return dh.lane_change_state, dh.lane_change_direction, dh.desire


class TestDesireHelper:
  def test_no_request_identical_to_upstream(self):
    rng = random.Random(7)
    for _seed in range(3):
      official = DesireHelper()
      official_default = DesireHelper()
      upstream = _UpstreamDH()
      for _ in range(3000):
        cs = _cs(
          leftBlinker=rng.random() < 0.2,
          rightBlinker=rng.random() < 0.2,
          vEgo=rng.choice([0.0, LANE_CHANGE_SPEED_MIN - 0.5, _SPEED, 30.0]),
          steeringPressed=rng.random() < 0.3,
          steeringTorque=rng.choice([-1.5, -0.2, 0.0, 0.2, 1.5]),
          leftBlindspot=rng.random() < 0.1,
          rightBlindspot=rng.random() < 0.1,
        )
        lat = rng.random() < 0.85
        prob = rng.choice([0.0, 0.01, 0.5, 1.0])
        a = _run(official, cs, lat, prob)
        b = _run(upstream, cs, lat, prob)
        assert a == b
        assert _run(official_default, cs, lat, prob, NO_REQUEST) == b

  def test_official_flow_needs_nudge(self):
    dh = DesireHelper()
    cs = _cs(rightBlinker=True)
    assert _run(dh, cs)[0] == LaneChangeState.preLaneChange
    assert _run(dh, cs)[0] == LaneChangeState.preLaneChange
    nudged = _cs(rightBlinker=True, steeringPressed=True, steeringTorque=-1.0)
    # Press must start after the blinker is already on, matching official edge logic.
    dh2 = DesireHelper()
    _run(dh2, _cs(rightBlinker=True))
    assert _run(dh2, nudged)[0] == LaneChangeState.laneChangeStarting
    blocked = DesireHelper()
    _run(blocked, _cs(rightBlinker=True, rightBlindspot=True))
    assert _run(blocked, _cs(rightBlinker=True, rightBlindspot=True, steeringPressed=True, steeringTorque=-1.0))[0] == LaneChangeState.preLaneChange
    slow = DesireHelper()
    assert _run(slow, _cs(rightBlinker=True, vEgo=LANE_CHANGE_SPEED_MIN - 0.1))[0] == LaneChangeState.off

  def test_virtual_blinker_pre_without_nudge(self):
    dh = DesireHelper()
    req = LaneChangeRequest(LaneChangeDirection.right, nudgeless=False)
    state, direction, desire = _run(dh, _cs(), request=req)
    assert state == LaneChangeState.preLaneChange
    assert direction == LaneChangeDirection.right
    assert desire == log.Desire.none
    assert _run(dh, _cs(), request=req)[0] == LaneChangeState.preLaneChange

  def test_virtual_nudgeless_starts_right(self):
    dh = DesireHelper()
    _run(dh, _cs(), request=LaneChangeRequest(LaneChangeDirection.right, nudgeless=False))
    state, direction, desire = _run(dh, _cs(), request=LaneChangeRequest(LaneChangeDirection.right, nudgeless=True))
    assert state == LaneChangeState.laneChangeStarting
    assert desire == log.Desire.laneChangeRight
    left = DesireHelper()
    _run(left, _cs(), request=LaneChangeRequest(LaneChangeDirection.left, nudgeless=False))
    state, direction, desire = _run(left, _cs(), request=LaneChangeRequest(LaneChangeDirection.left, nudgeless=True))
    assert desire == log.Desire.laneChangeLeft
    assert direction == LaneChangeDirection.left

  def test_real_blinker_wins(self):
    dh = DesireHelper()
    req = LaneChangeRequest(LaneChangeDirection.right, nudgeless=True)
    state, direction, _ = _run(dh, _cs(leftBlinker=True), request=req)
    assert direction == LaneChangeDirection.left
    assert state == LaneChangeState.preLaneChange
    # Real blinker still needs a nudge; the virtual nudgeless flag is ignored.
    assert _run(dh, _cs(leftBlinker=True), request=req)[0] == LaneChangeState.preLaneChange

  def test_blindspot_blocks_nudgeless(self):
    dh = DesireHelper()
    req = LaneChangeRequest(LaneChangeDirection.right, nudgeless=True)
    _run(dh, _cs(rightBlindspot=True), request=req)
    assert _run(dh, _cs(rightBlindspot=True), request=req)[0] == LaneChangeState.preLaneChange

  def test_abort_resets_from_starting(self):
    dh = DesireHelper()
    _run(dh, _cs(), request=LaneChangeRequest(LaneChangeDirection.right, nudgeless=False))
    _run(dh, _cs(), request=LaneChangeRequest(LaneChangeDirection.right, nudgeless=True))
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    state, direction, desire = _run(dh, _cs(), request=LaneChangeRequest(abort=True))
    assert state == LaneChangeState.off
    assert direction == LaneChangeDirection.none
    assert desire == log.Desire.none

  def test_view_does_not_mutate_carstate(self):
    cs = car.CarState.new_message()
    cs.vEgo = _SPEED
    cs.leftBlinker = False
    cs.rightBlinker = False
    dh = DesireHelper()
    dh.update(cs, True, 0.0, LaneChangeRequest(LaneChangeDirection.right, nudgeless=False))
    assert cs.leftBlinker is False
    assert cs.rightBlinker is False
    assert dh.lane_change_direction == LaneChangeDirection.right

  def test_virtual_below_speed_ignored(self):
    dh = DesireHelper()
    req = LaneChangeRequest(LaneChangeDirection.right, nudgeless=True)
    assert _run(dh, _cs(vEgo=LANE_CHANGE_SPEED_MIN - 0.1), request=req)[0] == LaneChangeState.off

  def test_desire_helper_has_no_nav_imports(self):
    src = Path(__file__).resolve().parents[2] / 'controls' / 'lib' / 'desire_helper.py'
    text = src.read_text()
    assert 'navigation' not in text
    assert 'navInstruction' not in text
    assert 'AutoLaneChange' not in text


def test_speed_constant_matches_mph():
  assert LANE_CHANGE_SPEED_MIN == 20 * CV.MPH_TO_MS
