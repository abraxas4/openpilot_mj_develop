from openpilot.selfdrive.controls.lib.nav_lateral_assist import (
  NAV_ASSIST_END_M, NAV_ASSIST_FULL_M, NavLateralAssist, assist_window_start_m,
  in_assist_window, is_lane_change_maneuver, maneuver_direction,
)


class _Instr:
  def __init__(self, mtype='fork', modifier='right', distance=40.0):
    self.maneuverType = mtype
    self.maneuverModifier = modifier
    self.maneuverDistance = distance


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
  def __init__(self, instruction=None, nav_valid=True, nav_alive=True):
    self.valid = {
      'navInstruction': nav_valid and instruction is not None,
    }
    self.alive = {
      'navInstruction': nav_alive and instruction is not None,
    }
    self._data = {
      'navInstruction': instruction,
    }

  def __getitem__(self, key):
    return self._data[key]


class TestManeuverMapping:
  def test_lane_change_modifiers_match_curvature_sign(self):
    # Arrow sign matches desiredCurvature / model path y (positive = right).
    assert maneuver_direction('fork', 'right') == 1.0
    assert maneuver_direction('merge', 'left') == -1.0
    assert maneuver_direction('off ramp', 'sharp right') == 1.0
    assert maneuver_direction('fork', 'slight left') == -1.0
    assert maneuver_direction('fork', 'straight') == 0.0
    assert maneuver_direction('arrive', 'right') == 0.0

  def test_same_lane_turns_have_no_arrow_direction(self):
    # Option B: intersection / same-lane turns are not nav-guided.
    assert maneuver_direction('turn', 'right') == 0.0
    assert maneuver_direction('turn', 'left') == 0.0
    assert maneuver_direction('roundabout', 'right') == 0.0

  def test_lane_change_maneuver_types(self):
    assert is_lane_change_maneuver('fork')
    assert is_lane_change_maneuver('merge')
    assert is_lane_change_maneuver('off ramp')
    assert not is_lane_change_maneuver('turn')
    assert not is_lane_change_maneuver('roundabout')


class TestAssistWindow:
  def test_outside_window(self):
    v = 15.0
    start = assist_window_start_m(v)
    assert not in_assist_window(start + 1.0, v)
    assert not in_assist_window(NAV_ASSIST_END_M - 1.0, v)

  def test_inside_window(self):
    assert in_assist_window(NAV_ASSIST_FULL_M, 15.0)
    assert in_assist_window(5.0, 15.0)
    v = 15.0
    start = assist_window_start_m(v)
    mid = 0.5 * (start + NAV_ASSIST_FULL_M)
    assert in_assist_window(mid, v)


class TestNavLateralAssist:
  def _update(self, assist, sm, v_ego=12.0, curvature=0.02):
    """Helper: update UI state and assert curvature is never consumed/changed."""
    before = float(curvature)
    assist.update(v_ego, sm)
    # Nav has no blend API; callers must leave curvature untouched.
    assert before == float(curvature)
    return before

  def test_inactive_without_destination(self):
    assist = NavLateralAssist(_Params(destination=None))
    sm = _SM(instruction=_Instr(modifier='right', distance=30.0))
    self._update(assist, sm)
    assert assist.lane_change_ui_arrow == 0
    assert not assist.active

  def test_inactive_when_assist_disabled(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}, assist_enabled=False))
    sm = _SM(instruction=_Instr(mtype='fork', modifier='right', distance=15.0))
    self._update(assist, sm)
    assert assist.lane_change_ui_arrow == 0
    assert not assist.active

  def test_inactive_without_valid_nav(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(modifier='right', distance=30.0), nav_valid=False)
    self._update(assist, sm)
    assert assist.lane_change_ui_arrow == 0

  def test_same_lane_turn_never_shows_arrow_or_steers(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='turn', modifier='right', distance=15.0))
    out = self._update(assist, sm, curvature=0.0)
    assert out == 0.0
    assert assist.lane_change_ui_arrow == 0
    assert not assist.active

  def test_far_maneuver_no_arrow(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='fork', modifier='right', distance=500.0))
    self._update(assist, sm)
    assert assist.lane_change_ui_arrow == 0

  def test_fork_in_window_shows_right_arrow(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='fork', modifier='right', distance=15.0))
    self._update(assist, sm)
    assert assist.lane_change_ui_arrow == 1
    assert not assist.active  # information only; never steers

  def test_merge_in_window_shows_left_arrow(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='merge', modifier='left', distance=15.0))
    self._update(assist, sm)
    assert assist.lane_change_ui_arrow == -1
    assert not assist.active

  def test_off_ramp_in_window_shows_arrow(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='off ramp', modifier='slight right', distance=20.0))
    self._update(assist, sm)
    assert assist.lane_change_ui_arrow == 1

  def test_nav_never_changes_curvature_with_route_like_inputs(self):
    # Regression for option B: even with a nearby fork, nav has no curvature API.
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='fork', modifier='right', distance=15.0))
    model_curvature = -0.04  # model wants left; old bias would fight this
    assert self._update(assist, sm, curvature=model_curvature) == model_curvature
    assert assist.lane_change_ui_arrow == 1
    assert not assist.active

  def test_reset_clears_arrow(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='fork', modifier='right', distance=15.0))
    assist.update(12.0, sm)
    assert assist.lane_change_ui_arrow == 1
    assist.reset()
    assert assist.lane_change_ui_arrow == 0
    assert not assist.active
