"""Kakao Mobility Directions → internal Mapbox-shaped nav steps.

API: GET https://apis-navi.kakaomobility.com/v1/directions
Auth: Authorization: KakaoAK <key>  (KAKAO_REST_API_KEY / KakaoRestApiKey)

Guide type codes from developers.kakaomobility.com (길찾기 API reference).
Korean `guidance` text is passed through as maneuverPrimaryText.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import requests

from openpilot.selfdrive.nav_assist.routing.geocode import resolve_kakao_rest_api_key

KAKAO_DIRECTIONS_URL = "https://apis-navi.kakaomobility.com/v1/directions"
DEFAULT_TIMEOUT_S = 10.0

# Kakao guide type → (maneuverType, maneuverModifier) for official NavInstruction /
# NavLaneAdvisor. Source: developers.kakaomobility.com 길찾기 API 안내 타입 table.
# Unknown codes → continue/straight (advisor treats as none / no lane hint).
# Lane-intent types used by NavLaneAdvisor: fork, merge, off ramp, on ramp, ramp.
KAKAO_GUIDE_TYPE_MAP: dict[int, tuple[str, str]] = {
  0: ('continue', 'straight'),       # 직진
  1: ('turn', 'left'),               # 좌회전
  2: ('turn', 'right'),              # 우회전
  3: ('turn', 'uturn'),              # 유턴
  5: ('fork', 'slight left'),        # 왼쪽 방향 (분기)
  6: ('fork', 'slight right'),       # 오른쪽 방향 (분기)
  7: ('off ramp', ''),               # 고속 도로 출구
  8: ('off ramp', 'left'),           # 왼쪽에 고속 도로 출구
  9: ('off ramp', 'right'),          # 오른쪽에 고속 도로 출구
  10: ('on ramp', ''),               # 고속 도로 입구
  11: ('on ramp', 'left'),           # 왼쪽에 고속 도로 입구
  12: ('on ramp', 'right'),          # 오른쪽에 고속 도로 입구
  14: ('notification', 'straight'),  # 고가 도로 진입
  15: ('notification', 'straight'),  # 지하 차도 진입
  16: ('notification', 'straight'),  # 고가 도로 옆길
  17: ('notification', 'straight'),  # 지하 차도 옆길
  # Clock directions → turn with side (12시 = straight).
  18: ('turn', 'slight right'),      # 오른쪽 1시
  19: ('turn', 'right'),             # 오른쪽 2시
  20: ('turn', 'right'),             # 오른쪽 3시
  21: ('turn', 'sharp right'),       # 오른쪽 4시
  22: ('turn', 'sharp right'),       # 오른쪽 5시
  23: ('turn', 'uturn'),             # 6시
  24: ('turn', 'sharp left'),        # 왼쪽 7시
  25: ('turn', 'sharp left'),        # 왼쪽 8시
  26: ('turn', 'left'),              # 왼쪽 9시
  27: ('turn', 'left'),              # 왼쪽 10시
  28: ('turn', 'slight left'),       # 왼쪽 11시
  29: ('continue', 'straight'),      # 12시 방향
  # Rotary (로터리)
  30: ('roundabout', 'slight right'),
  31: ('roundabout', 'slight right'),
  32: ('roundabout', 'right'),
  33: ('roundabout', 'right'),
  34: ('roundabout', 'sharp right'),
  35: ('roundabout', 'uturn'),
  36: ('roundabout', 'sharp left'),
  37: ('roundabout', 'left'),
  38: ('roundabout', 'left'),
  39: ('roundabout', 'slight left'),
  40: ('roundabout', 'slight left'),
  41: ('roundabout', 'straight'),
  # City expressway IC (도시고속)
  42: ('off ramp', ''),              # 도시 고속 도로 출구
  43: ('off ramp', 'left'),          # 왼쪽에 도시 고속 도로 출구
  44: ('off ramp', 'right'),         # 오른쪽에 도시 고속 도로 출구
  45: ('on ramp', ''),               # 도시 고속 도로 입구
  46: ('on ramp', 'left'),           # 왼쪽에 도시 고속 도로 입구
  47: ('on ramp', 'right'),          # 오른쪽에 도시 고속 도로 입구
  # Highway side-branch entry (treated as fork for NavLaneAdvisor)
  48: ('fork', 'left'),              # 왼쪽 고속 도로 진입
  49: ('fork', 'right'),             # 오른쪽 고속 도로 진입
  61: ('notification', 'straight'),  # 페리 항로 진입
  62: ('notification', 'straight'),  # 페리 항로 진출
  # Roundabout (회전교차로)
  70: ('roundabout', 'slight right'),
  71: ('roundabout', 'slight right'),
  72: ('roundabout', 'right'),
  73: ('roundabout', 'right'),
  74: ('roundabout', 'sharp right'),
  75: ('roundabout', 'uturn'),
  76: ('roundabout', 'sharp left'),
  77: ('roundabout', 'left'),
  78: ('roundabout', 'left'),
  79: ('roundabout', 'slight left'),
  80: ('roundabout', 'slight left'),
  81: ('roundabout', 'straight'),
  82: ('continue', 'slight left'),    # 왼쪽 직진
  83: ('continue', 'slight right'),   # 오른쪽 직진
  84: ('notification', 'straight'),  # 톨게이트 진입
  85: ('notification', 'straight'),  # 원톨링 진입
  86: ('merge', 'straight'),         # 분기 후 합류 구간 진입
  100: ('depart', ''),               # 출발지
  101: ('arrive', ''),               # 목적지
  1000: ('notification', 'straight'),  # 경유지
  300: ('notification', 'straight'),   # 톨게이트
  301: ('notification', 'straight'),   # 휴게소
}


# Undirected exit/entry types: side comes from Korean guidance when present.
_UNDIRECTED_SIDE_TYPES = {7, 10, 42, 45}


def map_kakao_guide_type(guide_type: int, guidance: str = '') -> tuple[str, str]:
  mtype, mmod = KAKAO_GUIDE_TYPE_MAP.get(int(guide_type), ('continue', 'straight'))
  if int(guide_type) in _UNDIRECTED_SIDE_TYPES and not mmod:
    text = guidance or ''
    # Last side word wins: Korean places 왼쪽/오른쪽 just before 출구/입구.
    ri, li = text.rfind('오른쪽'), text.rfind('왼쪽')
    if ri < 0 and li < 0:
      pass
    elif ri > li:
      mmod = 'right'
    else:
      mmod = 'left'
  return mtype, mmod


def decode_vertexes(vertexes) -> np.ndarray:
  """Flat [lon, lat, lon, lat, ...] → (N, 2) float64."""
  arr = np.asarray(vertexes, dtype=np.float64).reshape(-1)
  if len(arr) < 4 or len(arr) % 2 != 0:
    return np.zeros((0, 2), dtype=np.float64)
  return arr.reshape((-1, 2))


def _roads_between(roads: list[dict], start_idx: int, end_idx: int) -> list[dict]:
  if start_idx < 0:
    start_idx = 0
  if end_idx < 0 or end_idx > len(roads):
    end_idx = len(roads)
  if end_idx <= start_idx:
    # Destination guide often has road_index=-1: take the remaining road.
    return roads[start_idx:] if start_idx < len(roads) else []
  return roads[start_idx:end_idx]


def _coords_from_roads(road_slice: list[dict]) -> list[list[float]]:
  coords: list[list[float]] = []
  for road in road_slice:
    pts = decode_vertexes(road.get('vertexes') or [])
    for lon, lat in pts.tolist():
      if coords and abs(coords[-1][0] - lon) < 1e-12 and abs(coords[-1][1] - lat) < 1e-12:
        continue
      coords.append([float(lon), float(lat)])
  return coords


def kakao_response_to_steps(payload: dict[str, Any]) -> list[dict[str, Any]]:
  """Convert a Kakao directions JSON body into Mapbox-shaped steps for navd."""
  routes = payload.get('routes')
  if not isinstance(routes, list) or not routes:
    return []
  route0 = routes[0]
  if not isinstance(route0, dict):
    return []
  sections = route0.get('sections')
  if not isinstance(sections, list) or not sections:
    return []

  steps: list[dict[str, Any]] = []
  for section in sections:
    if not isinstance(section, dict):
      continue
    roads = section.get('roads') if isinstance(section.get('roads'), list) else []
    guides = section.get('guides') if isinstance(section.get('guides'), list) else []
    if len(guides) < 2:
      continue

    for i in range(len(guides) - 1):
      g0, g1 = guides[i], guides[i + 1]
      if not isinstance(g0, dict) or not isinstance(g1, dict):
        continue
      start_ri = int(g0.get('road_index') if g0.get('road_index') is not None else 0)
      end_ri = int(g1.get('road_index') if g1.get('road_index') is not None else -1)
      road_slice = _roads_between(roads, start_ri, end_ri)
      coords = _coords_from_roads(road_slice)
      if len(coords) < 2:
        # Degenerate: invent a tiny segment from guide points.
        coords = [
          [float(g0.get('x') or 0.0), float(g0.get('y') or 0.0)],
          [float(g1.get('x') or 0.0), float(g1.get('y') or 0.0)],
        ]

      distance = float(g1.get('distance') or 0.0)
      duration = float(g1.get('duration') or 0.0)
      guidance = str(g1.get('guidance') or g1.get('name') or '')
      name = str(g1.get('name') or '')
      mtype, mmod = map_kakao_guide_type(int(g1.get('type') or 0), guidance)

      # Banner for the maneuver at the end of this step (Kakao guidance text).
      banners = [{
        'distanceAlongGeometry': max(distance, 1.0),
        'primary': {
          'text': guidance,
          'type': mtype,
          'modifier': mmod,
        },
      }]
      if name and name not in (guidance, '출발지', '목적지'):
        banners[0]['secondary'] = {'text': name}

      step = {
        'geometry': {'coordinates': coords},
        'distance': distance,
        'duration': duration,
        'name': name,
        'bannerInstructions': banners,
        'maneuver': {'type': mtype, 'modifier': mmod},
        # Provider metadata for KakaoIntersectionDistanceProvider (not logged as coords of interest).
        '_provider': {
          'name': 'kakao',
          'maneuver_guide': {
            'type': int(g1.get('type') or 0),
            'guidance': guidance,
            'name': name,
            'distance': distance,
            'x': float(g1.get('x') or 0.0),
            'y': float(g1.get('y') or 0.0),
          },
          # Guides from section start through the step start (for motorway-segment calc).
          'prior_guides': [
            {
              'type': int(g.get('type') or 0),
              'guidance': str(g.get('guidance') or ''),
              'name': str(g.get('name') or ''),
              'distance': float(g.get('distance') or 0.0),
            }
            for g in guides[: i + 1]
            if isinstance(g, dict)
          ],
        },
      }
      steps.append(step)

  return steps


class KakaoRoutingProvider:
  """Fetch driving directions from Kakao Mobility."""

  def __init__(self, params=None):
    self.params = params

  @property
  def name(self) -> str:
    return 'kakao'

  def available(self) -> bool:
    return resolve_kakao_rest_api_key(self.params) is not None

  def fetch(
    self,
    origin: tuple[float, float],
    destination: tuple[float, float],
    *,
    bearing_deg: float | None = None,
    language: str | None = None,
  ) -> list[dict[str, Any]] | None:
    key = resolve_kakao_rest_api_key(self.params)
    if key is None:
      return None

    origin_s = f"{origin[0]},{origin[1]}"
    if bearing_deg is not None:
      origin_s += f",angle={int((bearing_deg + 360) % 360)}"
    dest_s = f"{destination[0]},{destination[1]}"
    query = {
      'origin': origin_s,
      'destination': dest_s,
      'summary': 'false',
      'priority': 'RECOMMEND',
    }
    headers = {'Authorization': f'KakaoAK {key}'}
    try:
      resp = requests.get(KAKAO_DIRECTIONS_URL, params=query, headers=headers, timeout=DEFAULT_TIMEOUT_S)
      if resp.status_code != 200:
        # Status only — never log the key or coordinates (public repo / DONT_LOG hygiene).
        _log_kakao_failure(status_code=resp.status_code)
        return None
      payload = resp.json()
    except (requests.exceptions.RequestException, ValueError) as e:
      status = getattr(getattr(e, 'response', None), 'status_code', None)
      _log_kakao_failure(status_code=status)
      return None

    routes = payload.get('routes') if isinstance(payload, dict) else None
    if not isinstance(routes, list) or not routes:
      _log_kakao_failure(status_code=200, result='empty_routes')
      return None
    result_code = routes[0].get('result_code') if isinstance(routes[0], dict) else None
    if result_code not in (None, 0, '0'):
      _log_kakao_failure(status_code=200, result_code=result_code)
      return None

    steps = kakao_response_to_steps(payload)
    return steps or None


def _log_kakao_failure(**kwargs) -> None:
  """Log HTTP/result failure without key or coordinates. Soft-fail if swaglog unavailable."""
  try:
    from openpilot.common.swaglog import cloudlog
    cloudlog.event("kakao directions failed", error=True, **kwargs)
  except Exception:
    pass
