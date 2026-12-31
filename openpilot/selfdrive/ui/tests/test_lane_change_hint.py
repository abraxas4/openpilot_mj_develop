from pathlib import Path

import pytest

from openpilot.selfdrive.nav_assist.common.maneuver import ManeuverKind
from openpilot.selfdrive.ui.onroad.lane_change_hint import (
  HINT_LARGE_WITHIN_M, HINT_START_MOTORWAY_M, HINT_START_NO_DATA_M, HintStage,
  LaneChangeHint, LaneChangeHintState, NavLaneAdvisor, TURN_ARROW_START_M,
  TURN_LARGE_WITHIN_M, TURN_TEXT_START_M, maneuver_direction,
  prepare_lane_text, resolve_arrow_start_m,
)


class _Man:
  def __init__(self, mtype, modifier, distance):
    self.type = mtype
    self.modifier = modifier
    self.distance = distance


class _Instr:
  def __init__(self, mtype='fork', modifier='right', distance=800.0, all_maneuvers=None):
    self.maneuverType = mtype
    self.maneuverModifier = modifier
    self.maneuverDistance = distance
    self.allManeuvers = all_maneuvers or []


class _HintCtx:
  def __init__(
    self,
    is_motorway=False,
    has_last=False,
    last_to_maneuver=0.0,
    maneuver_id='',
    has_location=False,
    latitude=0.0,
    longitude=0.0,
    heading=90.0,
    motorway_segment_length_m=0.0,
  ):
    self.isMotorway = is_motorway
    self.hasLastIntersection = has_last
    self.lastIntersectionToManeuverM = last_to_maneuver
    self.maneuverId = maneuver_id
    self.hasManeuverLocation = has_location
    self.maneuverLatitude = latitude
    self.maneuverLongitude = longitude
    self.approachHeadingDeg = heading
    self.motorwaySegmentLengthM = motorway_segment_length_m


class _CarState:
  def __init__(self, left_blinker=False, right_blinker=False):
    self.leftBlinker = left_blinker
    self.rightBlinker = right_blinker


class _Gps:
  def __init__(self, lat=0.0, lon=0.0, bearing=90.0):
    self.latitude = lat
    self.longitude = lon
    self.bearingDeg = bearing
    self.hasFix = True


class _Params:
  def __init__(self, destination=None, assist_enabled=True, manual=None):
    self._destination = destination
    self._assist_enabled = assist_enabled
    self._manual = manual
    self._store = {}

  def get(self, key):
    if key == 'NavDestination':
      return self._destination
    if key == 'NavLaneHintManual':
      return self._manual if self._manual is not None else self._store.get(key)
    return self._store.get(key)

  def get_bool(self, key):
    if key == 'NavLateralAssistEnabled':
      return self._assist_enabled
    return False

  def put(self, key, value, block=True):
    self._store[key] = value


class _SM:
  def __init__(self, instruction=None, hint_ctx=None, car_state=None, gps=None,
               nav_valid=True, nav_alive=True, hint_valid=True):
    self.valid = {
      'navInstruction': nav_valid and instruction is not None,
      'navLaneHintContext': hint_valid and hint_ctx is not None,
      'gpsLocationExternal': gps is not None,
      'gpsLocation': False,
      'carState': car_state is not None,
    }
    self.alive = {
      'navInstruction': nav_alive and instruction is not None,
    }
    self._data = {
      'navInstruction': instruction,
      'navLaneHintContext': hint_ctx,
      'carState': car_state if car_state is not None else _CarState(),
      'gpsLocationExternal': gps,
      'gpsLocation': None,
    }

  def __getitem__(self, key):
    return self._data[key]


def _advisor(**kwargs) -> NavLaneAdvisor:
  destination = kwargs.pop('destination', {'latitude': 1, 'longitude': 2})
  assist_enabled = kwargs.pop('assist_enabled', True)
  manual = kwargs.pop('manual', None)
  return NavLaneAdvisor(
    params=_Params(destination=destination, assist_enabled=assist_enabled, manual=manual),
    sm=_SM(**kwargs),
  )


class TestConstants:
  def test_named_constants(self):
    assert HINT_START_MOTORWAY_M == 1000.0
    assert HINT_LARGE_WITHIN_M == 500.0
    assert HINT_START_NO_DATA_M == 300.0
    assert TURN_TEXT_START_M == 500.0
    assert TURN_ARROW_START_M == 300.0
    assert TURN_LARGE_WITHIN_M == 150.0


class TestResolveStart:
  def test_priority_manual_over_mapbox_over_default(self):
    assert resolve_arrow_start_m(
      is_motorway=False, has_last_intersection=True, last_intersection_to_maneuver_m=800.0,
      manual_distance_m=220.0,
    ) == 220.0
    assert resolve_arrow_start_m(
      is_motorway=True, has_last_intersection=False, last_intersection_to_maneuver_m=0.0,
      manual_distance_m=None,
    ) == HINT_START_MOTORWAY_M
    assert resolve_arrow_start_m(
      is_motorway=True, has_last_intersection=False, last_intersection_to_maneuver_m=0.0,
      manual_distance_m=None, motorway_segment_length_m=600.0,
    ) == 600.0
    assert resolve_arrow_start_m(
      is_motorway=False, has_last_intersection=True, last_intersection_to_maneuver_m=1500.0,
      manual_distance_m=None,
    ) == HINT_START_MOTORWAY_M
    assert resolve_arrow_start_m(
      is_motorway=False, has_last_intersection=False, last_intersection_to_maneuver_m=0.0,
      manual_distance_m=None,
    ) == HINT_START_NO_DATA_M


class TestExceptions:
  def test_use_off_destination_missing_invalid(self):
    assert _advisor(assist_enabled=False, instruction=_Instr()).state().direction == 0
    assert _advisor(destination=None, instruction=_Instr()).state().direction == 0
    assert _advisor(instruction=None).state().direction == 0
    assert _advisor(instruction=_Instr(), nav_valid=False).state().direction == 0
    assert _advisor(instruction=_Instr(mtype='roundabout', modifier='right')).state().direction == 0


class TestStartAndStages:
  def test_surface_unknown_text_then_arrow(self):
    # Kakao / no intersection: text 1000→300, arrow from 300.
    ctx = _HintCtx(has_last=False)
    st = _advisor(instruction=_Instr(distance=1100.0), hint_ctx=ctx).state()
    assert st.stage == HintStage.none
    assert st.text == ""

    st = _advisor(instruction=_Instr(distance=800.0), hint_ctx=ctx).state()
    assert st.direction == 1
    assert st.stage == HintStage.none
    assert st.text == "직진 차로 중 가장 오른쪽으로"

    st = _advisor(instruction=_Instr(distance=250.0), hint_ctx=ctx).state()
    assert st.direction == 1
    assert st.stage == HintStage.large
    assert st.text == ""

  def test_motorway_small_then_large(self):
    ctx = _HintCtx(is_motorway=True)
    st = _advisor(instruction=_Instr(distance=1100.0), hint_ctx=ctx).state()
    assert st.stage == HintStage.none
    st = _advisor(instruction=_Instr(distance=900.0), hint_ctx=ctx).state()
    assert st.stage == HintStage.small
    st = _advisor(instruction=_Instr(distance=400.0), hint_ctx=ctx).state()
    assert st.stage == HintStage.large

  def test_motorway_segment_caps_start(self):
    ctx = _HintCtx(is_motorway=True, motorway_segment_length_m=600.0)
    st = _advisor(instruction=_Instr(distance=800.0), hint_ctx=ctx).state()
    assert st.stage == HintStage.none  # outside 600 m segment
    st = _advisor(instruction=_Instr(distance=550.0), hint_ctx=ctx).state()
    assert st.stage == HintStage.small

  def test_text_only_while_intersection_remains(self):
    # Mapbox last intersection 200 m before maneuver; ego still 600 m out.
    ctx = _HintCtx(has_last=True, last_to_maneuver=200.0)
    st = _advisor(instruction=_Instr(modifier='right', distance=600.0), hint_ctx=ctx).state()
    assert st.direction == 1
    assert st.stage == HintStage.none
    assert st.text == "직진 차로 중 가장 오른쪽으로"

    st = _advisor(instruction=_Instr(modifier='left', distance=600.0), hint_ctx=ctx).state()
    assert st.text == "직진 차로 중 가장 왼쪽으로"

  def test_arrow_after_last_intersection(self):
    ctx = _HintCtx(has_last=True, last_to_maneuver=200.0)
    st = _advisor(instruction=_Instr(distance=150.0), hint_ctx=ctx).state()
    assert st.stage == HintStage.large
    assert st.text == ""

  def test_manual_overrides_by_fork_coords(self):
    manual = [{
      'latitude': 1.0, 'longitude': 2.0, 'approachHeadingDeg': 90.0, 'direction': 'right',
      'distanceFromLastIntersectionM': 700.0, 'targetLane': 3,
    }]
    # Car is elsewhere; fork coords in context match the manual entry.
    ctx = _HintCtx(has_last=False, has_location=True, latitude=1.0, longitude=2.0, heading=90.0)
    st = _advisor(
      instruction=_Instr(distance=650.0),
      hint_ctx=ctx,
      manual=manual,
      gps=_Gps(0.0, 0.0, 90.0),
    ).state()
    assert st.stage == HintStage.small

  def test_manual_200_and_text_band(self):
    manual = [{
      'latitude': 0.0, 'longitude': 0.0, 'approachHeadingDeg': 90.0, 'direction': 'right',
      'distanceFromLastIntersectionM': 200.0, 'targetLane': 2,
    }]
    ctx = _HintCtx(has_last=False, has_location=True, latitude=0.0, longitude=0.0, heading=90.0)
    st = _advisor(
      instruction=_Instr(distance=600.0),
      hint_ctx=ctx,
      manual=manual,
    ).state()
    assert st.stage == HintStage.none
    assert st.text == "2차로로"
    st = _advisor(
      instruction=_Instr(distance=180.0),
      hint_ctx=ctx,
      manual=manual,
    ).state()
    assert st.stage == HintStage.large
    assert st.text == ""


class TestBlinkerStateMachine:
  def test_same_direction_blinker_hides_then_small_only(self):
    ctx = _HintCtx(has_last=False, maneuver_id='fork-a')
    advisor = _advisor(
      instruction=_Instr(distance=200.0),
      hint_ctx=ctx,
      car_state=_CarState(right_blinker=True),
    )
    assert advisor.state().stage == HintStage.none
    assert advisor.state().direction == 0

    advisor._sm = _SM(
      instruction=_Instr(distance=200.0),
      hint_ctx=ctx,
      car_state=_CarState(right_blinker=False),
    )
    st = advisor.state()
    assert st.direction == 1
    assert st.stage == HintStage.small  # even within 500 m, stay small after blinker

  def test_maneuver_id_change_resets_even_same_type(self):
    ctx1 = _HintCtx(has_last=False, maneuver_id='fork-1')
    advisor = _advisor(
      instruction=_Instr(mtype='fork', modifier='right', distance=200.0),
      hint_ctx=ctx1,
      car_state=_CarState(right_blinker=True),
    )
    assert advisor.state().direction == 0
    # Same type/modifier, new maneuver id → large allowed again.
    ctx2 = _HintCtx(has_last=False, maneuver_id='fork-2')
    advisor._sm = _SM(
      instruction=_Instr(mtype='fork', modifier='right', distance=200.0),
      hint_ctx=ctx2,
      car_state=_CarState(),
    )
    st = advisor.state()
    assert st.direction == 1
    assert st.stage == HintStage.large


class TestLookaheadAndBlink:
  def test_all_maneuvers_lookahead(self):
    mans = [
      _Man('continue', 'straight', 200.0),
      _Man('off ramp', 'right', 900.0),
    ]
    motorway = _HintCtx(is_motorway=True, maneuver_id='exit-a')
    st = _advisor(
      instruction=_Instr(mtype='continue', modifier='straight', distance=200.0, all_maneuvers=mans),
      hint_ctx=motorway,
    ).state()
    assert st.stage == HintStage.small
    assert st.distance_m == 900.0

    surface = _HintCtx(is_motorway=False, maneuver_id='fork-a')
    st = _advisor(
      instruction=_Instr(mtype='continue', modifier='straight', distance=200.0, all_maneuvers=mans),
      hint_ctx=surface,
    ).state()
    assert st.stage == HintStage.none
    assert st.text == "직진 차로 중 가장 오른쪽으로"
    assert st.distance_m == 900.0

  def test_all_maneuvers_turn_first_shows_turn(self):
    mans = [
      _Man('turn', 'left', 100.0),
      _Man('fork', 'right', 400.0),
    ]
    st = _advisor(
      instruction=_Instr(mtype='turn', modifier='left', distance=100.0, all_maneuvers=mans),
      hint_ctx=_HintCtx(),
    ).state()
    assert st.direction == -1
    assert st.stage == HintStage.large
    assert st.text == ''
    assert st.distance_m == 100.0
    assert st.kind is ManeuverKind.turn

  def test_state_carries_maneuver_id(self):
    st = _advisor(
      instruction=_Instr(distance=200.0),
      hint_ctx=_HintCtx(maneuver_id='fork-xyz'),
    ).state()
    assert st.maneuver_id == 'fork-xyz'

  def test_all_maneuvers_keep_first_inactive(self):
    mans = [
      _Man('continue', 'slight right', 400.0),
      _Man('fork', 'slight left', 900.0),
    ]
    st = _advisor(
      instruction=_Instr(mtype='continue', modifier='slight right', distance=400.0, all_maneuvers=mans),
      hint_ctx=_HintCtx(is_motorway=True),
    ).state()
    assert st.direction == 0
    assert st.stage == HintStage.none
    assert st.text == ''

  def test_blink_resets_on_id_change(self):
    pytest.importorskip('raylib_nb')
    import raylib_nb as rl
    from types import SimpleNamespace
    from unittest.mock import patch
    from openpilot.selfdrive.nav_assist.ui import arrow as mod

    class _Fixed:
      def __init__(self):
        self.st = LaneChangeHintState(1, HintStage.large, "", 200.0, "id-a")

      def state(self):
        return self.st

    hint = _Fixed()
    now = [10.0]
    arrow = mod.NavLaneChangeArrow(hint=hint)
    rect = rl.Rectangle(0, 0, 800, 480)
    with patch.object(mod, 'time', SimpleNamespace(monotonic=lambda: now[0])), \
         patch.object(mod.NavLaneChangeArrow, '_draw_overlay'), \
         patch.object(mod.NavLaneChangeArrow, '_draw_chevron'), \
         patch.object(mod.NavLaneChangeArrow, '_draw_distance'), \
         patch.object(mod.NavLaneChangeArrow, '_draw_text_banner'):
      arrow._render(rect)
      assert arrow._blink_t0 == 10.0
      now[0] = 15.0
      arrow._render(rect)
      assert arrow._blink_t0 == 10.0
      hint.st = LaneChangeHintState(1, HintStage.large, "", 180.0, "id-b")
      now[0] = 20.0
      arrow._render(rect)
      assert arrow._blink_t0 == 20.0
      hint.st = LaneChangeHintState(1, HintStage.small, "", 180.0, "id-b")
      now[0] = 25.0
      arrow._render(rect)
      assert arrow._blink_key is None
      hint.st = LaneChangeHintState(1, HintStage.large, "", 160.0, "id-b")
      now[0] = 30.0
      arrow._render(rect)
      assert arrow._blink_t0 == 30.0


def _turn_advisor(distance, modifier='right', **ctx_kw):
  return _advisor(
    instruction=_Instr(mtype='turn', modifier=modifier, distance=distance),
    hint_ctx=_HintCtx(**ctx_kw),
  )


class TestTurnHints:
  def test_turn_stages(self):
    st = _turn_advisor(600.0).state()
    assert st.direction == 0
    st = _turn_advisor(450.0).state()
    assert st.stage == HintStage.none
    assert st.text == "우회전 차로로"
    assert st.kind is ManeuverKind.turn
    st = _turn_advisor(250.0).state()
    assert st.stage == HintStage.small
    assert st.distance_m == 250.0
    st = _turn_advisor(100.0).state()
    assert st.stage == HintStage.large
    st = _turn_advisor(-9.0).state()
    assert st.direction == 0

  def test_turn_texts(self):
    assert _turn_advisor(450.0, 'left').state().text == "좌회전 차로로"
    assert _turn_advisor(450.0, 'slight left').state().text == "왼쪽 차로로"
    assert _turn_advisor(450.0, 'slight right').state().text == "오른쪽 차로로"
    assert _turn_advisor(450.0, 'sharp left').state().text == "좌회전 차로로"
    assert _turn_advisor(450.0, 'sharp right').state().text == "우회전 차로로"
    assert _turn_advisor(450.0, 'uturn').state().text == "유턴 차로로"

  def test_turn_not_auto_recorded(self):
    advisor = _advisor(
      instruction=_Instr(mtype='turn', modifier='right', distance=-9.0),
      hint_ctx=_HintCtx(has_location=True, latitude=1.0, longitude=2.0, maneuver_id='turn-a'),
    )
    assert advisor.state().direction == 0
    assert advisor._params.get('NavLaneHintManual') in (None, [])

  def test_turn_ignores_manual_and_motorway(self):
    manual = [{
      'latitude': 1.0, 'longitude': 2.0, 'approachHeadingDeg': 90.0, 'direction': 'right',
      'distanceFromLastIntersectionM': 900.0,
    }]
    ctx = {
      'is_motorway': True, 'motorway_segment_length_m': 900.0, 'has_location': True,
      'latitude': 1.0, 'longitude': 2.0, 'maneuver_id': 'turn-m',
    }
    st = _advisor(
      instruction=_Instr(mtype='turn', modifier='right', distance=800.0),
      hint_ctx=_HintCtx(**ctx), manual=manual,
    ).state()
    assert st.direction == 0
    st = _advisor(
      instruction=_Instr(mtype='turn', modifier='right', distance=450.0),
      hint_ctx=_HintCtx(**ctx), manual=manual,
    ).state()
    assert st.text == "우회전 차로로"
    st = _advisor(
      instruction=_Instr(mtype='turn', modifier='right', distance=250.0),
      hint_ctx=_HintCtx(**ctx), manual=manual,
    ).state()
    assert st.stage == HintStage.small

  def test_turn_blinker_hides_then_small(self):
    ctx = _HintCtx(maneuver_id='turn-b')
    advisor = _advisor(
      instruction=_Instr(mtype='turn', modifier='right', distance=100.0),
      hint_ctx=ctx,
      car_state=_CarState(right_blinker=True),
    )
    assert advisor.state().direction == 0
    advisor._sm = _SM(
      instruction=_Instr(mtype='turn', modifier='right', distance=100.0),
      hint_ctx=ctx,
      car_state=_CarState(),
    )
    st = advisor.state()
    assert st.direction == 1
    assert st.stage == HintStage.small

  def test_lane_states_carry_lane_kind(self):
    st = _advisor(instruction=_Instr(distance=200.0), hint_ctx=_HintCtx(is_motorway=True)).state()
    assert st.kind is ManeuverKind.lane

  def test_auto_record_false_disables_record(self):
    advisor = NavLaneAdvisor(
      params=_Params(destination={'latitude': 1, 'longitude': 2}),
      sm=_SM(
        instruction=_Instr(distance=-9.0),
        hint_ctx=_HintCtx(has_location=True, latitude=1.0, longitude=2.0, maneuver_id='fork-ar'),
      ),
      auto_record=False,
    )
    assert advisor.state().direction == 0
    assert advisor._params.get('NavLaneHintManual') in (None, [])


class TestControlsHasNoNav:
  def test_controlsd_source_has_no_nav_references(self):
    path = Path(__file__).resolve().parents[2] / 'controls' / 'controlsd.py'
    text = path.read_text()
    for needle in (
      'NavLateralAssist', 'navLateralAssistState', 'NavLaneAdvisor', 'LaneChangeHint', 'navLaneHintContext',
    ):
      assert needle not in text, f'controlsd still references {needle}'
    assert 'nav_assist.controlsd_hook' in text
    hook = (Path(__file__).resolve().parents[2] / 'nav_assist' / 'controlsd_hook.py').read_text()
    assert 'navInstruction' in hook


class _FixedHint(LaneChangeHint):
  def __init__(self, state: LaneChangeHintState):
    self._state = state

  def state(self) -> LaneChangeHintState:
    return self._state


class TestAdvisorMove:
  def test_ui_shim_subclasses_core(self):
    from openpilot.selfdrive.nav_assist.hint.advisor import NavLaneAdvisor as CoreAdvisor
    assert issubclass(NavLaneAdvisor, CoreAdvisor)

  def test_core_advisor_has_no_ui_import(self):
    path = Path(__file__).resolve().parents[2] / 'nav_assist' / 'hint' / 'advisor.py'
    text = path.read_text()
    assert 'ui_state' not in text
    assert 'openpilot.selfdrive.ui' not in text


class TestArrowUsesOnlyInterface:
  def test_hint_contract(self):
    assert maneuver_direction('fork', 'right') == 1
    assert prepare_lane_text(1) == "직진 차로 중 가장 오른쪽으로"
    st = _FixedHint(LaneChangeHintState(1, HintStage.large, "", 100.0)).state()
    assert st.stage == HintStage.large

  def test_widget_source_uses_only_hint_interface(self):
    path = Path(__file__).resolve().parents[1] / '..' / 'nav_assist' / 'ui' / 'arrow.py'
    src = path.read_text()
    assert 'LaneChangeHint' in src
    assert 'self._hint.state()' in src
    assert 'navInstruction' not in src
    assert 'navLaneHintContext' not in src
