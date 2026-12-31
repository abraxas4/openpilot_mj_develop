"""Provider-agnostic last-intersection distance for lane-change hints.

Interface output for the UI (via navLaneHintContext):
  last_intersection_to_maneuver_m: meters from the last known intersection
    before the maneuver to the maneuver itself, or None if unknown.
  is_motorway: True only when the provider is confident.

When None: UI falls back to manual Params value, else the 300 m default.

Kakao: use guide name/guidance keywords (사거리/교차로/…) and road-name /
guide-type hints for motorway/city-expressway. Does NOT invent signal timing.
Mapbox: traffic_signal only (sparse in Korea); never infers motorway from classes.
"""
from __future__ import annotations

import abc
import re
from dataclasses import dataclass

import numpy as np

from openpilot.selfdrive.navigation.route import along_path

# Guide / road text that suggests a named intersection (Korean).
_INTERSECTION_RE = re.compile(
  r'(사거리|삼거리|오거리|교차로|네거리|로터리|회전교차로)'
)
# Road / guidance text that suggests motorway or city expressway.
_MOTORWAY_RE = re.compile(
  r'(고속도로|도시고속도로|고속화도로|도시고속|자동차전용)'
)

# Kakao guide types that imply motorway / city-expressway context.
_KAKAO_MOTORWAY_TYPES = {
  7, 8, 9, 10, 11, 12,  # highway in/out
  42, 43, 44, 45, 46, 47,  # city expressway IC
  48, 49,  # highway fork
}


@dataclass(frozen=True)
class LaneHintRouteInfo:
  """Provider-agnostic snapshot for one approach to a lane-intent maneuver."""
  last_intersection_to_maneuver_m: float | None
  is_motorway: bool = False


class IntersectionDistanceProvider(abc.ABC):
  """Compute optional meters from last intersection to the upcoming maneuver."""

  @abc.abstractmethod
  def route_info(self, maneuver_data) -> LaneHintRouteInfo:
    """maneuver_data is provider-specific (normalized step + optional meta)."""


class MapboxIntersectionDistanceProvider(IntersectionDistanceProvider):
  """Minimal Mapbox: traffic_signal when present, else unknown (None)."""

  def route_info(self, maneuver_data) -> LaneHintRouteInfo:
    step = (maneuver_data or {}).get('step') or {}
    geometry = (maneuver_data or {}).get('geometry')
    last_m = mapbox_last_intersection_to_maneuver_m(step, geometry)
    return LaneHintRouteInfo(last_intersection_to_maneuver_m=last_m, is_motorway=False)


class KakaoIntersectionDistanceProvider(IntersectionDistanceProvider):
  """Kakao guide-based last intersection + motorway hints.

  Can detect:
    - Named intersections in prior guide name/guidance (사거리, 교차로, …)
    - Motorway/city-expressway when approach road names or guide types say so

  Cannot detect:
    - Traffic-signal state (Kakao has no per-intersection signal list)
    - Unnamed minor junctions without 사거리/교차로-style labels
    - Precise stop-line geometry (uses cumulative guide distances only)
  """

  def route_info(self, maneuver_data) -> LaneHintRouteInfo:
    step = (maneuver_data or {}).get('step') or {}
    meta = step.get('_provider') if isinstance(step, dict) else None
    if not isinstance(meta, dict) or meta.get('name') != 'kakao':
      meta = (maneuver_data or {}).get('kakao') or {}
    return kakao_route_info(step, meta)


class AutoIntersectionDistanceProvider(IntersectionDistanceProvider):
  """Dispatch by step._provider.name (kakao vs mapbox)."""

  def __init__(self):
    self._kakao = KakaoIntersectionDistanceProvider()
    self._mapbox = MapboxIntersectionDistanceProvider()

  def route_info(self, maneuver_data) -> LaneHintRouteInfo:
    step = (maneuver_data or {}).get('step') or {}
    meta = step.get('_provider') if isinstance(step, dict) else None
    name = meta.get('name') if isinstance(meta, dict) else None
    if name == 'kakao':
      return self._kakao.route_info(maneuver_data)
    return self._mapbox.route_info(maneuver_data)


def mapbox_last_intersection_to_maneuver_m(step: dict, geometry_coords) -> float | None:
  """Distance from the last traffic_signal intersection to step end, or None."""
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


def _is_intersection_guide(guide: dict) -> bool:
  text = f"{guide.get('name') or ''} {guide.get('guidance') or ''}"
  return bool(_INTERSECTION_RE.search(text))


def _is_motorway_context(meta: dict, maneuver_guide: dict) -> bool:
  mtype = int(maneuver_guide.get('type') or 0)
  if mtype in _KAKAO_MOTORWAY_TYPES:
    return True
  for name in meta.get('approach_road_names') or []:
    if _MOTORWAY_RE.search(str(name)):
      return True
  text = f"{maneuver_guide.get('name') or ''} {maneuver_guide.get('guidance') or ''}"
  if _MOTORWAY_RE.search(text):
    return True
  # Prior guides on this approach may already be on the expressway.
  for g in meta.get('prior_guides') or []:
    if int(g.get('type') or 0) in _KAKAO_MOTORWAY_TYPES:
      return True
    if _MOTORWAY_RE.search(f"{g.get('name') or ''} {g.get('guidance') or ''}"):
      return True
  return False


def kakao_route_info(step: dict, meta: dict) -> LaneHintRouteInfo:
  """Meters from last named intersection guide to this step's maneuver, if any.

  prior_guides distances are Kakao's per-leg distances (from previous guide).
  Cumulative sum from start of the section to each prior guide; the last
  intersection's distance-to-maneuver is (sum of distances from that guide
  through the current maneuver distance).
  """
  meta = meta or {}
  maneuver_guide = meta.get('maneuver_guide') or {}
  prior = meta.get('prior_guides') or []
  is_motorway = _is_motorway_context(meta, maneuver_guide)

  # Build cumulative distance from section start to each prior guide.
  cum = 0.0
  last_ix_cum = None
  for g in prior:
    cum += float(g.get('distance') or 0.0)
    if _is_intersection_guide(g):
      last_ix_cum = cum

  if last_ix_cum is None:
    return LaneHintRouteInfo(last_intersection_to_maneuver_m=None, is_motorway=is_motorway)

  # Distance along remaining approach: from last intersection to maneuver end.
  # = (total to maneuver) - (cum to last intersection).
  # total to maneuver ≈ cum_to_end_of_prior + current step distance.
  # After processing prior guides, cum is distance to the start of this step
  # (i.e. previous guide). Maneuver is at end of this step.
  step_dist = float(step.get('distance') or maneuver_guide.get('distance') or 0.0)
  total_to_maneuver = cum + step_dist
  last_m = total_to_maneuver - last_ix_cum
  if last_m < 0.0:
    last_m = 0.0
  return LaneHintRouteInfo(last_intersection_to_maneuver_m=float(last_m), is_motorway=is_motorway)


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
