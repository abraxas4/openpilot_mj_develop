"""Provider-agnostic last-intersection distance for lane-change hints.

Korean Mapbox Directions rarely include useful intersection/signal coverage
(traffic_signal ~3% on a sample Seoul route; IC entry/exit often missing).
Do not invest in Mapbox class/lanes parsing. A future Kakao (or other)
provider can implement the same interface.

Interface output for the UI (via navLaneHintContext):
  last_intersection_to_maneuver_m: meters from the last known intersection
    before the maneuver to the maneuver itself, or None if unknown.
  is_motorway: True only when the provider is confident; Mapbox always False.

When None: UI falls back to manual Params value, else the 300 m default.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np

from openpilot.selfdrive.navigation.route import along_path


@dataclass(frozen=True)
class LaneHintRouteInfo:
  """Provider-agnostic snapshot for one approach to a lane-intent maneuver."""
  last_intersection_to_maneuver_m: float | None
  is_motorway: bool = False


class IntersectionDistanceProvider(abc.ABC):
  """Compute optional meters from last intersection to the upcoming maneuver."""

  @abc.abstractmethod
  def route_info(self, maneuver_data) -> LaneHintRouteInfo:
    """maneuver_data is provider-specific (e.g. Mapbox step + geometry)."""


class MapboxIntersectionDistanceProvider(IntersectionDistanceProvider):
  """Minimal Mapbox: traffic_signal when present, else unknown (None)."""

  def route_info(self, maneuver_data) -> LaneHintRouteInfo:
    step = (maneuver_data or {}).get('step') or {}
    geometry = (maneuver_data or {}).get('geometry')
    last_m = mapbox_last_intersection_to_maneuver_m(step, geometry)
    # Do not infer motorway from sparse Mapbox classes — leave False.
    return LaneHintRouteInfo(last_intersection_to_maneuver_m=last_m, is_motorway=False)


def mapbox_last_intersection_to_maneuver_m(step: dict, geometry_coords) -> float | None:
  """Distance from the last traffic_signal intersection to step end, or None.

  Ignores classes/lanes/motorway. Missing or empty signals => None.
  """
  ixs = step.get('intersections') if isinstance(step, dict) else None
  if not isinstance(ixs, list) or not ixs:
    return None
  path = np.asarray(geometry_coords, dtype=np.float64).reshape((-1, 2)) if geometry_coords is not None else None
  if path is None or len(path) < 2:
    return None

  step_len = float(step.get('distance') or 0.0)
  if step_len <= 0.0:
    return None

  signal_dists: list[float] = []
  for ix in ixs:
    if not isinstance(ix, dict) or ix.get('traffic_signal') is not True:
      continue
    loc = ix.get('location')
    if loc is None or len(loc) < 2:
      continue
    try:
      d0, _ = along_path(path, (float(loc[0]), float(loc[1])))
    except Exception:
      continue
    if 0.0 <= d0 <= step_len + 5.0:
      signal_dists.append(float(d0))

  if not signal_dists:
    return None
  last_from_start = max(signal_dists)
  return float(max(0.0, step_len - last_from_start))


def apply_lane_hint_route_info(msg_builder, info: LaneHintRouteInfo) -> None:
  """Fill cereal navLaneHintContext from LaneHintRouteInfo."""
  ctx = msg_builder.navLaneHintContext
  ctx.isMotorway = bool(info.is_motorway)
  if info.last_intersection_to_maneuver_m is None:
    ctx.hasLastIntersection = False
    ctx.lastIntersectionToManeuverM = 0.0
  else:
    ctx.hasLastIntersection = True
    ctx.lastIntersectionToManeuverM = float(info.last_intersection_to_maneuver_m)
