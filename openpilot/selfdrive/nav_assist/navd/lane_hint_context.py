"""Provider-agnostic last-intersection / motorway info for lane-change hints.

Interface output for the UI (via navLaneHintContext):
  last_intersection_to_maneuver_m: meters from the last known intersection
    before the maneuver to the maneuver itself, or None if unknown.
  is_motorway: True only when the provider is confident.
  motorway_segment_length_m: continuous expressway length before the maneuver
    (arrow start = min(1000, this) when known).

When last intersection is None: UI uses text from 1000→arrow_start, then arrow
(arrow_start = manual or 300 m default).

Kakao limitations (honest):
  - Does NOT treat named prior guides as last intersection —
    Kakao omits pass-through intersections, so that would over-trigger 1000 m.
  - Entry is Kakao type only (10-12, 45-49). No name/guidance text matching.
  - Motorway segment runs from the latest prior ENTRY to the maneuver, and
    ends at an EXIT or a surface-only guide (turn / rotary / side road).
  - An EXIT maneuver is motorway even without a found entry (driver is on MW);
    length unknown then starts the arrow at 1000 m.
  - An ENTRY maneuver reached from surface roads is not motorway.
  - Kakao roads[] have no road class. An expressway that ends with no exit,
    turn, or side-road guide cannot be detected.
  - The motorway walk is per Kakao section. A reroute that starts already on
    the expressway sees no entry, so forks get the surface treatment.
Mapbox: traffic_signal only; never infers motorway from classes.
  Last intersection is computed only inside the target step.
"""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass

import numpy as np

from openpilot.selfdrive.navigation.route import along_path

# Kakao guide types: expressway / city-expressway ENTRY (type only; no text).
_KAKAO_ENTRY_TYPES = {10, 11, 12, 45, 46, 47, 48, 49}
# EXIT at the maneuver itself ⇒ driver is on the expressway.
_KAKAO_EXIT_TYPES = {7, 8, 9, 42, 43, 44}
# Surface-only guides: cannot occur on an expressway, so they end the segment.
_KAKAO_SURFACE_TYPES = {1, 2, 3, 16, 17, *range(30, 42), *range(70, 82)}


@dataclass(frozen=True)
class LaneHintRouteInfo:
  """Provider-agnostic snapshot for one approach to a lane-intent maneuver."""
  last_intersection_to_maneuver_m: float | None
  is_motorway: bool = False
  motorway_segment_length_m: float | None = None
  maneuver_id: str = ""
  has_maneuver_location: bool = False
  maneuver_latitude: float = 0.0
  maneuver_longitude: float = 0.0
  approach_heading_deg: float = 0.0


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
    pose = maneuver_pose_from_geometry(geometry)
    step_idx = (maneuver_data or {}).get('step_idx')
    mid = _maneuver_id(step_idx, pose, step)
    return LaneHintRouteInfo(
      last_intersection_to_maneuver_m=last_m,
      is_motorway=False,
      motorway_segment_length_m=None,
      maneuver_id=mid,
      has_maneuver_location=pose is not None,
      maneuver_latitude=0.0 if pose is None else pose[0],
      maneuver_longitude=0.0 if pose is None else pose[1],
      approach_heading_deg=0.0 if pose is None else pose[2],
    )


class KakaoIntersectionDistanceProvider(IntersectionDistanceProvider):
  """Kakao motorway-segment hints; last intersection always unknown.

  Can detect:
    - Motorway when a prior ENTRY type starts a continuous segment ending at
      the fork; segment length = entry→fork.
    - Motorway for EXIT maneuvers (7-9/42-44) even without a found entry
      (driver is on the expressway); segment length when a prior entry exists.
    - Surface types (turns, rotaries, side roads) end the segment.

  Cannot detect:
    - Last intersection distance (Kakao skips pass-through junctions)
    - Traffic-signal state
    - Road class on roads[] (Kakao does not provide it)
  """

  def route_info(self, maneuver_data) -> LaneHintRouteInfo:
    step = (maneuver_data or {}).get('step') or {}
    meta = step.get('_provider') if isinstance(step, dict) else None
    if not isinstance(meta, dict) or meta.get('name') != 'kakao':
      meta = (maneuver_data or {}).get('kakao') or {}
    geometry = (maneuver_data or {}).get('geometry')
    info = kakao_route_info(step, meta)
    pose = maneuver_pose_from_geometry(geometry)
    if pose is None:
      # Fall back to Kakao guide x/y when geometry is thin.
      mg = (meta or {}).get('maneuver_guide') or {}
      try:
        lon = float(mg.get('x'))
        lat = float(mg.get('y'))
        pose = (lat, lon, 0.0)
      except (TypeError, ValueError):
        pose = None
    step_idx = (maneuver_data or {}).get('step_idx')
    mid = _maneuver_id(step_idx, pose, step)
    return LaneHintRouteInfo(
      last_intersection_to_maneuver_m=None,  # always unknown for Kakao
      is_motorway=info.is_motorway,
      motorway_segment_length_m=info.motorway_segment_length_m,
      maneuver_id=mid,
      has_maneuver_location=pose is not None,
      maneuver_latitude=0.0 if pose is None else pose[0],
      maneuver_longitude=0.0 if pose is None else pose[1],
      approach_heading_deg=0.0 if pose is None else pose[2],
    )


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


def maneuver_pose_from_geometry(geometry_coords) -> tuple[float, float, float] | None:
  """(latitude, longitude, approach_heading_deg) at step end, or None."""
  if geometry_coords is None:
    return None
  path = np.asarray(geometry_coords, dtype=np.float64).reshape((-1, 2))
  if len(path) < 1:
    return None
  lon1, lat1 = float(path[-1, 0]), float(path[-1, 1])
  if len(path) < 2:
    return lat1, lon1, 0.0
  lon0, lat0 = float(path[-2, 0]), float(path[-2, 1])
  heading = float(np.degrees(np.arctan2(
    (lon1 - lon0) * math.cos(math.radians(lat0)),
    lat1 - lat0,
  )) % 360.0)
  return lat1, lon1, heading


def _maneuver_id(step_idx, pose: tuple[float, float, float] | None, step: dict) -> str:
  mtype = ''
  if isinstance(step, dict):
    man = step.get('maneuver') if isinstance(step.get('maneuver'), dict) else {}
    banners = step.get('bannerInstructions') or []
    primary = banners[0].get('primary') if banners and isinstance(banners[0], dict) else {}
    mtype = str((primary or {}).get('type') or man.get('type') or '')
  idx = -1 if step_idx is None else int(step_idx)
  if pose is None:
    return f"{idx}:{mtype}"
  lat, lon, _ = pose
  # Coordinate-based so a reroute toward the same fork keeps the id.
  return f"{lon:.5f},{lat:.5f}:{mtype}"


def kakao_motorway_segment(step: dict, meta: dict) -> tuple[bool, float | None]:
  """Return (is_motorway, segment_length_m_or_None).

  Walk prior guides by Kakao type only:
    ENTRY  10-12, 45-49 → start/refresh the segment
    EXIT   7-9, 42-44   → end the segment
    SURFACE 1,2,3,16,17,30-41,70-81 → end the segment
    else neutral
  At the maneuver: EXIT is motorway (seg if still on MW, else None);
  otherwise motorway only while on_mw.
  """
  meta = meta or {}
  maneuver_guide = meta.get('maneuver_guide') or {}
  prior = meta.get('prior_guides') or []
  mtype = int(maneuver_guide.get('type') or 0)
  step_dist = float(step.get('distance') or maneuver_guide.get('distance') or 0.0)

  cum = 0.0
  last_entry_cum: float | None = None
  on_mw = False
  for g in prior:
    cum += float(g.get('distance') or 0.0)
    gt = int(g.get('type') or 0)
    if gt in _KAKAO_ENTRY_TYPES:
      last_entry_cum = cum
      on_mw = True
    elif gt in _KAKAO_EXIT_TYPES or gt in _KAKAO_SURFACE_TYPES:
      on_mw = False
      last_entry_cum = None

  total_to_maneuver = cum + step_dist
  seg = None
  if last_entry_cum is not None:
    seg = float(max(0.0, total_to_maneuver - last_entry_cum))

  if mtype in _KAKAO_EXIT_TYPES:
    return True, seg if on_mw else None
  if on_mw:
    return True, seg
  return False, None


def kakao_route_info(step: dict, meta: dict) -> LaneHintRouteInfo:
  """Kakao: never invent last-intersection; motorway from entry→fork segment only."""
  is_mw, seg = kakao_motorway_segment(step, meta or {})
  return LaneHintRouteInfo(
    last_intersection_to_maneuver_m=None,
    is_motorway=is_mw,
    motorway_segment_length_m=seg,
  )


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
  ctx.maneuverId = str(info.maneuver_id or '')
  ctx.hasManeuverLocation = bool(info.has_maneuver_location)
  ctx.maneuverLatitude = float(info.maneuver_latitude)
  ctx.maneuverLongitude = float(info.maneuver_longitude)
  ctx.approachHeadingDeg = float(info.approach_heading_deg)
  ctx.motorwaySegmentLengthM = float(info.motorway_segment_length_m or 0.0)
