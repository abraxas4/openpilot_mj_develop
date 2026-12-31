"""Manual lane-hint supplements stored in the NavLaneHintManual Params JSON.

Priority for hint start distance: manual match > Mapbox/provider > 300 m default.
Params flag: PERSISTENT | DONT_LOG (coordinates must not enter route logs).

How to fill the list (no on-device editor yet)
--------------------------------------------
Params key: NavLaneHintManual (JSON array), same persistence style as NavFavorites.

Each entry stores the FORK / ramp location (not a car pose):
  {
    "latitude": <float>,                   # fork coordinates
    "longitude": <float>,
    "approachHeadingDeg": <float 0-360>,   # approach heading into the fork
    "direction": "left" | "right",
    "distanceFromLastIntersectionM": <float>,  # meters; used as arrow start
    "targetLane": <int>,                   # optional 1-based; shows "N차로로"
    "motorway": <bool>                     # optional; if true start at 1000 m
  }

Match rule (from up to 1000 m before the maneuver): fork coordinates from
navLaneHintContext within POSITION_MATCH_M of the entry AND approach heading
within HEADING_MATCH_DEG.

Auto-record: when a fork/ramp is passed without provider motorway/intersection
info, nav UI appends {fork lat/lon, approachHeadingDeg, direction} once per
maneuver id (deduped). Add distanceFromLastIntersectionM / targetLane later.

Do NOT commit real location data — this repo is public. Tests use synthetic
coordinates only.
"""
from __future__ import annotations

import math
from typing import Any

from openpilot.selfdrive.navigation.route import local_meters

MAX_MANUAL = 200
POSITION_MATCH_M = 40.0
HEADING_MATCH_DEG = 25.0


def _finite(x: float) -> bool:
  return math.isfinite(x)


def _valid_coords(latitude: float, longitude: float) -> bool:
  return _finite(latitude) and _finite(longitude) and -90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0


def _heading_delta_deg(a: float, b: float) -> float:
  return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def parse_manual_entry(entry: Any) -> dict[str, Any] | None:
  if not isinstance(entry, dict):
    return None
  direction = str(entry.get('direction') or '').strip().lower()
  if direction not in ('left', 'right'):
    return None
  try:
    latitude = float(entry['latitude'])
    longitude = float(entry['longitude'])
    heading = float(entry['approachHeadingDeg'])
  except (KeyError, TypeError, ValueError):
    return None
  if not _valid_coords(latitude, longitude) or not _finite(heading):
    return None
  out: dict[str, Any] = {
    'latitude': latitude,
    'longitude': longitude,
    'approachHeadingDeg': heading % 360.0,
    'direction': direction,
  }
  dist = entry.get('distanceFromLastIntersectionM')
  if dist is not None:
    try:
      d = float(dist)
    except (TypeError, ValueError):
      return None
    if not _finite(d) or d < 0.0:
      return None
    out['distanceFromLastIntersectionM'] = d
  lane = entry.get('targetLane')
  if lane is not None:
    try:
      n = int(lane)
    except (TypeError, ValueError):
      return None
    if n < 1 or n > 20:
      return None
    out['targetLane'] = n
  if 'motorway' in entry:
    out['motorway'] = bool(entry.get('motorway'))
  return out


def load_manual(params) -> list[dict[str, Any]]:
  raw = params.get('NavLaneHintManual')
  if not isinstance(raw, list):
    return []
  out: list[dict[str, Any]] = []
  for entry in raw:
    parsed = parse_manual_entry(entry)
    if parsed is not None:
      out.append(parsed)
  return out


def save_manual(params, entries: list[dict[str, Any]]) -> None:
  cleaned: list[dict[str, Any]] = []
  for entry in entries:
    parsed = parse_manual_entry(entry)
    if parsed is not None:
      cleaned.append(parsed)
  params.put('NavLaneHintManual', cleaned[:MAX_MANUAL], block=True)


def match_manual(
  entries: list[dict[str, Any]],
  *,
  latitude: float,
  longitude: float,
  bearing_deg: float,
  direction: str,
) -> dict[str, Any] | None:
  """Return the best matching manual entry for this approach, or None."""
  direction = (direction or '').strip().lower()
  if direction not in ('left', 'right'):
    return None
  best = None
  best_dist = POSITION_MATCH_M + 1.0
  for entry in entries:
    if entry.get('direction') != direction:
      continue
    if _heading_delta_deg(entry['approachHeadingDeg'], bearing_deg) > HEADING_MATCH_DEG:
      continue
    en = local_meters(
      [(entry['longitude'], entry['latitude'])],
      (longitude, latitude),
    )[0]
    dist = float(math.hypot(en[0], en[1]))
    if dist <= POSITION_MATCH_M and dist < best_dist:
      best = entry
      best_dist = dist
  return best


def _near_duplicate(a: dict[str, Any], b: dict[str, Any]) -> bool:
  if a.get('direction') != b.get('direction'):
    return False
  if _heading_delta_deg(a['approachHeadingDeg'], b['approachHeadingDeg']) > HEADING_MATCH_DEG:
    return False
  en = local_meters(
    [(b['longitude'], b['latitude'])],
    (a['longitude'], a['latitude']),
  )[0]
  return float(math.hypot(en[0], en[1])) <= POSITION_MATCH_M


def auto_record_passage(
  params,
  *,
  latitude: float,
  longitude: float,
  bearing_deg: float,
  direction: str,
) -> bool:
  """Append a deduped auto stub when passing a fork without intersection info."""
  stub = parse_manual_entry({
    'latitude': latitude,
    'longitude': longitude,
    'approachHeadingDeg': bearing_deg,
    'direction': direction,
  })
  if stub is None:
    return False
  entries = load_manual(params)
  for existing in entries:
    if _near_duplicate(existing, stub):
      return False
  entries.insert(0, stub)
  save_manual(params, entries)
  return True
