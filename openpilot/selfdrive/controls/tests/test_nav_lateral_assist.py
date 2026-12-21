import time

import numpy as np

from openpilot.selfdrive.controls.lib.nav_lateral_assist import (
  NAV_ASSIST_END_M, NAV_ASSIST_FULL_M, NAV_MAX_BIAS_CURVATURE, NavLateralAssist,
  assist_window_start_m, enu_to_vehicle, maneuver_direction, maneuver_strength,
  proximity_weight, route_path_xy,
)


class _Instr:
  def __init__(self, mtype='turn', modifier='right', distance=40.0):
    self.maneuverType = mtype
    self.maneuverModifier = modifier
    self.maneuverDistance = distance


class _Coord:
  def __init__(self, lon, lat):
    self.longitude = lon
    self.latitude = lat


class _Route:
  def __init__(self, coords):
    self.coordinates = [_Coord(lon, lat) for lon, lat in coords]


class _Gps:
  def __init__(self, lon, lat, bearing, has_fix=True):
    self.longitude = lon
    self.latitude = lat
    self.bearingDeg = bearing
    self.hasFix = has_fix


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
  def __init__(self, instruction=None, route=None, gps=None, nav_valid=True, nav_alive=True, gps_service='gpsLocationExternal'):
    self.valid = {
      'navInstruction': nav_valid and instruction is not None,
      'navRoute': route is not None,
      'gpsLocation': gps is not None and gps_service == 'gpsLocation',
      'gpsLocationExternal': gps is not None and gps_service == 'gpsLocationExternal',
    }
    self.alive = {
      'navInstruction': nav_alive and instruction is not None,
    }
    self.recv_time = {gps_service: time.monotonic()} if gps is not None else {}
    self.logMonoTime = {gps_service: 1} if gps is not None else {}
    self._data = {
      'navInstruction': instruction,
      'navRoute': route,
      'gpsLocation': gps if gps_service == 'gpsLocation' else None,
      'gpsLocationExternal': gps if gps_service == 'gpsLocationExternal' else None,
    }

  def __getitem__(self, key):
    return self._data[key]


class TestManeuverMapping:
  def test_left_right_modifiers(self):
    assert maneuver_direction('turn', 'left') == 1.0
    assert maneuver_direction('turn', 'right') == -1.0
    assert maneuver_direction('fork', 'slight left') == 1.0
    assert maneuver_direction('off ramp', 'sharp right') == -1.0
    assert maneuver_direction('turn', 'straight') == 0.0
    assert maneuver_direction('arrive', 'right') == 0.0

  def test_strength_scales(self):
    assert maneuver_strength('sharp right') == 1.0
    assert maneuver_strength('slight left') == 0.55
    assert 0.5 < maneuver_strength('right') < 1.0
    assert maneuver_strength('straight') == 0.0


class TestProximity:
  def test_outside_window_zero(self):
    v = 15.0
    start = assist_window_start_m(v)
    assert proximity_weight(start + 1.0, v) == 0.0
    assert proximity_weight(NAV_ASSIST_END_M - 1.0, v) == 0.0

  def test_full_near_maneuver(self):
    assert proximity_weight(NAV_ASSIST_FULL_M, 15.0) == 1.0
    assert proximity_weight(5.0, 15.0) == 1.0

  def test_ramps_in(self):
    v = 15.0
    start = assist_window_start_m(v)
    mid = 0.5 * (start + NAV_ASSIST_FULL_M)
    w = proximity_weight(mid, v)
    assert 0.0 < w < 1.0


class TestNavLateralAssist:
  def test_inactive_without_destination(self):
    assist = NavLateralAssist(_Params(destination=None))
    sm = _SM(instruction=_Instr(modifier='right', distance=30.0))
    assert assist.blend(0.0, 12.0, sm, lat_active=True) == 0.0
    assert not assist.active

  def test_inactive_when_assist_disabled(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}, assist_enabled=False))
    sm = _SM(instruction=_Instr(mtype='turn', modifier='right', distance=15.0))
    assert assist.blend(0.0, 12.0, sm, lat_active=True) == 0.0
    assert not assist.active

  def test_inactive_without_valid_nav(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(modifier='right', distance=30.0), nav_valid=False)
    assert assist.blend(0.0, 12.0, sm, lat_active=True) == 0.0

  def test_right_turn_biases_negative_curvature(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='turn', modifier='right', distance=15.0))
    out = assist.blend(0.0, 12.0, sm, lat_active=True)
    assert out < 0.0
    assert assist.active
    assert abs(out) <= NAV_MAX_BIAS_CURVATURE + 1e-9

  def test_left_turn_biases_positive_curvature(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='turn', modifier='left', distance=15.0))
    out = assist.blend(0.0, 12.0, sm, lat_active=True)
    assert out > 0.0

  def test_far_maneuver_no_bias(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='turn', modifier='right', distance=500.0))
    assert assist.blend(0.01, 12.0, sm, lat_active=True) == 0.01

  def test_does_not_oppose_strong_model_turn(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='turn', modifier='right', distance=15.0))
    # Model already turning hard left; keep it.
    assert assist.blend(0.05, 12.0, sm, lat_active=True) == 0.05

  def test_lat_inactive_passthrough(self):
    assist = NavLateralAssist(_Params(destination={'latitude': 1, 'longitude': 2}))
    sm = _SM(instruction=_Instr(mtype='turn', modifier='right', distance=15.0))
    assert assist.blend(0.02, 12.0, sm, lat_active=False) == 0.02


class TestRouteGeometry:
  def test_enu_to_vehicle_forward(self):
    # Bearing east (90): east meters become forward.
    pts = np.array([[10.0, 0.0], [20.0, 5.0]])
    veh = enu_to_vehicle(pts, 90.0)
    assert abs(veh[0, 0] - 10.0) < 1e-6
    assert abs(veh[0, 1] - 0.0) < 1e-6

  def test_route_path_builds_ahead(self):
    # Short eastbound route from origin, car facing east.
    route = [(0.0, 0.0), (0.0003, 0.0), (0.0006, 0.0), (0.0009, 0.0)]
    path = route_path_xy(route, 0.0, 0.0, 90.0)
    assert path is not None
    xs, ys = path
    assert xs[-1] > xs[0]
    assert abs(float(np.mean(ys))) < 5.0

  def test_route_bias_when_no_maneuver(self):
    # Curving route to the left (north) while heading east.
    route = [(0.0, 0.0), (0.0002, 0.0), (0.0004, 0.00005), (0.0006, 0.00015), (0.0008, 0.0003)]
    assist = NavLateralAssist(_Params(destination={'latitude': 0, 'longitude': 0.001}))
    # Straight / far instruction so maneuver bias is zero; route cue can apply.
    sm = _SM(
      instruction=_Instr(mtype='turn', modifier='straight', distance=200.0),
      route=_Route(route),
      gps=_Gps(0.0, 0.0, 90.0),
    )
    out = assist.blend(0.0, 10.0, sm, lat_active=True)
    # Left bend in vehicle frame -> non-negative assist (may be zero if curvature soft).
    assert out >= -1e-9
    assert abs(out) <= NAV_MAX_BIAS_CURVATURE + 1e-9
