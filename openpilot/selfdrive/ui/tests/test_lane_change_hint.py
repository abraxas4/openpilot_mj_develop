from pathlib import Path

from openpilot.selfdrive.ui.onroad.lane_change_hint import (
  LANE_HINT_LOOKAHEAD_S, LANE_HINT_MAX_START_M, LANE_HINT_MIN_START_M,
  LaneChangeHint, NavLaneAdvisor, hint_window_start_m, in_hint_window,
  is_lane_change_maneuver, maneuver_direction,
)


class _Instr:
  def __init__(self, mtype='fork', modifier='right', distance=80.0):
    self.maneuverType = mtype
    self.maneuverModifier = modifier
    self.maneuverDistance = distance


class _CarState:
  def __init__(self, v_ego=15.0, left_blinker=False, right_blinker=False):
    self.vEgo = v_ego
    self.leftBlinker = left_blinker
    self.rightBlinker = right_blinker


class _Params:
  def __init__(self, destination=None, assist_enabled=True):
    self._destination = destination
    self._assist_enabled = assist_enabled

  def get(self, key):
    if key == 'NavDestination':
      return self._destination
    return None

  def get_bool(self, key):
    if key == 'NavLateralAssistEnabled':
      return self._assist_enabled
    return False


class _SM:
  def __init__(self, instruction=None, car_state=None, nav_valid=True, nav_alive=True):
    self.valid = {'navInstruction': nav_valid and instruction is not None}
    self.alive = {'navInstruction': nav_alive and instruction is not None}
    self._data = {
      'navInstruction': instruction,
      'carState': car_state if car_state is not None else _CarState(),
    }

  def __getitem__(self, key):
    return self._data[key]


def _advisor(**kwargs) -> NavLaneAdvisor:
  destination = kwargs.pop('destination', {'latitude': 1, 'longitude': 2})
  assist_enabled = kwargs.pop('assist_enabled', True)
  return NavLaneAdvisor(
    params=_Params(destination=destination, assist_enabled=assist_enabled),
    sm=_SM(**kwargs),
  )


class TestTimingConstant:
  def test_lookahead_constant_is_15s(self):
    assert LANE_HINT_LOOKAHEAD_S == 15.0

  def test_window_clamped_to_min_max(self):
    assert hint_window_start_m(1.0) == LANE_HINT_MIN_START_M
    assert hint_window_start_m(100.0) == LANE_HINT_MAX_START_M
    assert hint_window_start_m(20.0) == 20.0 * LANE_HINT_LOOKAHEAD_S

  def test_in_window(self):
    assert in_hint_window(80.0, 15.0)
    assert not in_hint_window(500.0, 15.0)


class TestManeuverMapping:
  def test_fork_merge_directions(self):
    assert maneuver_direction('fork', 'right') == 1
    assert maneuver_direction('merge', 'left') == -1
    assert maneuver_direction('off ramp', 'slight right') == 1
    assert maneuver_direction('fork', 'straight') == 0
    assert maneuver_direction('turn', 'right') == 0
    assert is_lane_change_maneuver('on ramp')
    assert not is_lane_change_maneuver('roundabout')


class TestNavLaneAdvisorExceptions:
  def test_use_switch_off(self):
    assert _advisor(assist_enabled=False, instruction=_Instr()).direction() == 0

  def test_no_destination(self):
    assert _advisor(destination=None, instruction=_Instr()).direction() == 0

  def test_missing_instruction(self):
    assert _advisor(instruction=None).direction() == 0

  def test_invalid_instruction(self):
    assert _advisor(instruction=_Instr(), nav_valid=False).direction() == 0

  def test_stale_instruction(self):
    assert _advisor(instruction=_Instr(), nav_alive=False).direction() == 0

  def test_unknown_or_non_lane_maneuver(self):
    assert _advisor(instruction=_Instr(mtype='turn', modifier='right')).direction() == 0
    assert _advisor(instruction=_Instr(mtype='notification', modifier='')).direction() == 0
    assert _advisor(instruction=_Instr(mtype='fork', modifier='straight')).direction() == 0

  def test_outside_window(self):
    assert _advisor(instruction=_Instr(distance=2000.0), car_state=_CarState(v_ego=15.0)).direction() == 0

  def test_driver_blinker_on_clears_hint(self):
    assert _advisor(
      instruction=_Instr(mtype='fork', modifier='right', distance=80.0),
      car_state=_CarState(v_ego=15.0, right_blinker=True),
    ).direction() == 0
    assert _advisor(
      instruction=_Instr(mtype='merge', modifier='left', distance=80.0),
      car_state=_CarState(v_ego=15.0, left_blinker=True),
    ).direction() == 0


class TestNavLaneAdvisorActive:
  def test_fork_right_in_window(self):
    assert _advisor(
      instruction=_Instr(mtype='fork', modifier='right', distance=80.0),
      car_state=_CarState(v_ego=15.0),
    ).direction() == 1

  def test_merge_left_in_window(self):
    assert _advisor(
      instruction=_Instr(mtype='merge', modifier='left', distance=100.0),
      car_state=_CarState(v_ego=20.0),
    ).direction() == -1

  def test_off_ramp_right_in_window(self):
    assert _advisor(
      instruction=_Instr(mtype='off ramp', modifier='slight right', distance=70.0),
      car_state=_CarState(v_ego=12.0),
    ).direction() == 1


class TestControlsHasNoNav:
  def test_controlsd_source_has_no_nav_references(self):
    path = Path(__file__).resolve().parents[2] / 'controls' / 'controlsd.py'
    text = path.read_text()
    for needle in (
      'nav_assist', 'NavLateralAssist', 'navLateralAssistState', 'navInstruction',
      'nav_lateral_assist', 'NavLaneAdvisor', 'LaneChangeHint',
    ):
      assert needle not in text, f'controlsd still references {needle}'


class _FixedHint(LaneChangeHint):
  def __init__(self, direction: int):
    self._direction = direction

  def direction(self) -> int:
    return self._direction


class TestArrowUsesOnlyInterface:
  def test_hint_interface_contract(self):
    assert _FixedHint(1).direction() == 1
    assert _FixedHint(-1).direction() == -1
    assert _FixedHint(0).direction() == 0

  def test_widget_source_uses_only_hint_interface(self):
    # Avoid importing raylib: assert the widget module wires through LaneChangeHint only.
    path = Path(__file__).resolve().parents[1] / 'onroad' / 'nav_lane_change_arrow.py'
    src = path.read_text()
    assert 'LaneChangeHint' in src
    assert 'self._hint.direction()' in src
    assert 'navInstruction' not in src
    assert 'navLateralAssistState' not in src
    assert 'NavDestination' not in src
