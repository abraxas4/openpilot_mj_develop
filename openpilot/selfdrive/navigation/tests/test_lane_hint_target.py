"""Pure lookahead classification for lane-hint target selection."""
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.navigation.kakao_directions import KAKAO_GUIDE_TYPE_MAP, map_kakao_guide_type
from openpilot.selfdrive.navigation.lane_hint_target import (
  ManeuverKind, hint_direction, is_lane_change_maneuver, maneuver_direction,
  maneuver_kind, select_lane_hint_index,
)


def _m(mtype, modifier, distance=100.0):
  return SimpleNamespace(type=mtype, modifier=modifier, distance=distance)


def _class_of(mtype, modifier) -> str:
  """TARGET / STOP / PASS using a following fork so PASS and STOP differ."""
  fork = _m('fork', 'right', 400.0)
  idx = select_lane_hint_index([_m(mtype, modifier, 100.0), fork])
  if idx == 0:
    return 'TARGET'
  if idx is None:
    return 'STOP'
  if idx == 1:
    return 'PASS'
  raise AssertionError(f'unexpected index {idx}')


# §1 rule table, keyed by Kakao guide type (mapped type/modifier, no side text).
_EXPECTED = {
  0: 'PASS',
  1: 'TARGET', 2: 'TARGET', 3: 'TARGET',
  5: 'TARGET', 6: 'TARGET',
  7: 'STOP',  # off ramp, side unknown
  8: 'TARGET', 9: 'TARGET',
  10: 'STOP',  # on ramp, side unknown
  11: 'TARGET', 12: 'TARGET',
  14: 'PASS', 15: 'PASS', 16: 'PASS', 17: 'PASS',
  18: 'TARGET', 19: 'TARGET', 20: 'TARGET', 21: 'TARGET', 22: 'TARGET', 23: 'TARGET',
  24: 'TARGET', 25: 'TARGET', 26: 'TARGET', 27: 'TARGET', 28: 'TARGET', 29: 'PASS',
  30: 'STOP', 31: 'STOP', 32: 'STOP', 33: 'STOP', 34: 'STOP', 35: 'STOP',
  36: 'STOP', 37: 'STOP', 38: 'STOP', 39: 'STOP', 40: 'STOP', 41: 'STOP',
  42: 'STOP',
  43: 'TARGET', 44: 'TARGET',
  45: 'STOP',
  46: 'TARGET', 47: 'TARGET',
  48: 'TARGET', 49: 'TARGET',
  61: 'PASS', 62: 'PASS',
  70: 'STOP', 71: 'STOP', 72: 'STOP', 73: 'STOP', 74: 'STOP', 75: 'STOP',
  76: 'STOP', 77: 'STOP', 78: 'STOP', 79: 'STOP', 80: 'STOP', 81: 'STOP',
  82: 'STOP', 83: 'STOP',
  84: 'PASS', 85: 'PASS',
  86: 'PASS',  # merge/straight
  100: 'PASS',
  101: 'STOP',
  1000: 'PASS',
  300: 'PASS', 301: 'PASS',
}


class TestKakaoTypeTable:
  @pytest.mark.parametrize('guide_type', sorted(KAKAO_GUIDE_TYPE_MAP))
  def test_kakao_type_table_classification(self, guide_type):
    mtype, modifier = map_kakao_guide_type(guide_type)
    assert guide_type in _EXPECTED
    assert _class_of(mtype, modifier) == _EXPECTED[guide_type]

  @pytest.mark.parametrize('guide_type', [7, 10, 42, 45])
  def test_undirected_without_side_is_stop(self, guide_type):
    mtype, modifier = map_kakao_guide_type(guide_type, '출구')
    assert modifier == ''
    assert _class_of(mtype, modifier) == 'STOP'

  @pytest.mark.parametrize('guide_type,text,side', [
    (7, '오른쪽에 고속도로 출구', 'right'),
    (10, '왼쪽에 고속도로 입구', 'left'),
    (42, '오른쪽에 도시고속도로 출구', 'right'),
    (45, '왼쪽에 도시고속도로 입구', 'left'),
  ])
  def test_undirected_with_side_is_target(self, guide_type, text, side):
    mtype, modifier = map_kakao_guide_type(guide_type, text)
    assert modifier == side
    assert _class_of(mtype, modifier) == 'TARGET'


class TestSelectIndex:
  def test_pass_through_then_target(self):
    mans = [
      _m('continue', 'straight', 300),
      _m('notification', 'straight', 500),
      _m('off ramp', 'right', 627),
    ]
    assert select_lane_hint_index(mans) == 2

  @pytest.mark.parametrize('blocker', [
    _m('roundabout', 'right'),
    _m('arrive', ''),
    _m('continue', 'uturn'),
    _m('turn', 'straight'),
    _m('turn', ''),
    _m('end of road', ''),
  ])
  def test_stop_on_roundabout_arrive_sided_and_unsided_turn(self, blocker):
    assert select_lane_hint_index([blocker, _m('fork', 'right', 300)]) is None

  def test_unknown_side_stops(self):
    assert select_lane_hint_index([_m('on ramp', ''), _m('fork', 'right')]) is None

  def test_straight_merge_passes(self):
    assert select_lane_hint_index([_m('merge', 'straight'), _m('fork', 'right')]) == 1

  def test_current_step_kept_when_slightly_passed(self):
    mans = [_m('fork', 'right', -9), _m('fork', 'left', 300)]
    assert select_lane_hint_index(mans) == 0

  def test_helpers_still_exported(self):
    assert is_lane_change_maneuver('off ramp')
    assert maneuver_direction('fork', 'left') == -1

  @pytest.mark.parametrize('mtype,modifier', [
    ('continue', 'slight right'),
    ('continue', 'slight left'),
    ('continue', 'right'),
    ('new name', 'slight left'),
    ('notification', 'left'),
    ('use lane', 'right'),
  ])
  def test_sided_non_lane_guide_stops(self, mtype, modifier):
    assert select_lane_hint_index([_m(mtype, modifier), _m('fork', 'left', 300)]) is None

  @pytest.mark.parametrize('mtype,modifier', [
    ('continue', 'straight'),
    ('continue', ''),
    ('new name', ''),
    ('notification', 'straight'),
    ('depart', ''),
    ('', ''),
  ])
  def test_unsided_non_lane_guide_passes(self, mtype, modifier):
    assert select_lane_hint_index([_m(mtype, modifier), _m('fork', 'right', 300)]) == 1

  def test_keep_right_then_left_fork(self):
    assert select_lane_hint_index([
      _m('continue', 'slight right', 400),
      _m('fork', 'slight left', 900),
    ]) is None
    assert select_lane_hint_index([_m('fork', 'slight left', 490)]) == 0

  def test_target_before_sided_guide_still_selected(self):
    assert select_lane_hint_index([
      _m('fork', 'right', 300),
      _m('continue', 'slight left', 700),
    ]) == 0

  @pytest.mark.parametrize('mtype,modifier,direction', [
    ('turn', 'left', -1),
    ('turn', 'right', 1),
    ('turn', 'slight left', -1),
    ('turn', 'slight right', 1),
    ('turn', 'sharp left', -1),
    ('turn', 'sharp right', 1),
    ('turn', 'uturn', -1),
    ('end of road', 'left', -1),
    ('end of road', 'right', 1),
  ])
  def test_turn_is_target(self, mtype, modifier, direction):
    assert select_lane_hint_index([_m(mtype, modifier), _m('fork', 'right', 300)]) == 0
    assert maneuver_kind(mtype, modifier) is ManeuverKind.turn
    assert hint_direction(mtype, modifier) == direction
    assert maneuver_direction(mtype, modifier) == 0

  def test_turn_before_fork_selects_turn(self):
    assert select_lane_hint_index([
      _m('continue', 'straight', 200),
      _m('turn', 'left', 300),
      _m('fork', 'right', 700),
    ]) == 1

  @pytest.mark.parametrize('mtype,modifier,kind', [
    ('fork', 'right', ManeuverKind.lane),
    ('off ramp', 'left', ManeuverKind.lane),
    ('turn', 'left', ManeuverKind.turn),
    ('end of road', 'right', ManeuverKind.turn),
    ('roundabout', 'right', ManeuverKind.none),
    ('continue', 'straight', ManeuverKind.none),
    ('turn', '', ManeuverKind.none),
  ])
  def test_maneuver_kind_table(self, mtype, modifier, kind):
    assert maneuver_kind(mtype, modifier) is kind
