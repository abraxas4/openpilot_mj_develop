import numpy as np

from openpilot.selfdrive.nav_assist.navd.lane_hint_context import (
  IntersectionDistanceProvider, LaneHintRouteInfo, MapboxIntersectionDistanceProvider,
  mapbox_last_intersection_to_maneuver_m,
)


def _east_geometry(length_m: float = 200.0, n: int = 5):
  # Synthetic path along +east from origin (not a real place).
  xs = np.linspace(0.0, length_m / 111320.0, n)
  return np.column_stack((xs, np.zeros(n)))


class TestMapboxMinimal:
  def test_no_intersections_returns_none(self):
    step = {'distance': 200.0, 'intersections': []}
    assert mapbox_last_intersection_to_maneuver_m(step, _east_geometry()) is None

  def test_missing_traffic_signal_returns_none(self):
    geom = _east_geometry(200.0)
    step = {
      'distance': 200.0,
      'intersections': [
        {'location': [geom[1, 0], geom[1, 1]], 'classes': ['motorway']},
      ],
    }
    assert mapbox_last_intersection_to_maneuver_m(step, geom) is None

  def test_traffic_signal_yields_distance(self):
    geom = _east_geometry(200.0)
    # Signal near the middle of the step (~100 m from start) => ~100 m to maneuver.
    mid = geom[len(geom) // 2]
    step = {
      'distance': 200.0,
      'intersections': [
        {'location': [float(mid[0]), float(mid[1])], 'traffic_signal': True},
      ],
    }
    d = mapbox_last_intersection_to_maneuver_m(step, geom)
    assert d is not None
    assert 50.0 < d < 150.0

  def test_provider_interface_and_no_motorway_inference(self):
    provider: IntersectionDistanceProvider = MapboxIntersectionDistanceProvider()
    geom = _east_geometry(200.0)
    info = provider.route_info({'step': {'distance': 200.0, 'intersections': []}, 'geometry': geom})
    assert isinstance(info, LaneHintRouteInfo)
    assert info.last_intersection_to_maneuver_m is None
    assert info.is_motorway is False
