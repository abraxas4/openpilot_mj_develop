"""Forward geocoding for navigation destinations.

Prefers Kakao Local API (keyword, then address) when a REST key is available
(KAKAO_REST_API_KEY env, else KakaoRestApiKey param). Falls back to Mapbox
Geocoding v5 (MAPBOX_TOKEN env, else MapboxToken param) so existing setups
keep working. Routing (navd) prefers Kakao Mobility Directions with Mapbox
Directions as fallback.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import requests

if TYPE_CHECKING:
  from openpilot.common.params import Params

MAPBOX_GEOCODE_URL = "https://api.mapbox.com/geocoding/v5/mapbox.places/{query}.json"
KAKAO_KEYWORD_URL = "https://dapi.kakao.com/v2/local/search/keyword.json"
KAKAO_ADDRESS_URL = "https://dapi.kakao.com/v2/local/search/address.json"
DEFAULT_TIMEOUT_S = 10.0
DEFAULT_LIMIT = 5


@dataclass(frozen=True)
class GeocodePlace:
  name: str
  latitude: float
  longitude: float
  place_name: str


@dataclass(frozen=True)
class GeocodeResult:
  ok: bool
  error: str = ""
  places: tuple[GeocodePlace, ...] = ()


def _default_params() -> Params:
  from openpilot.common.params import Params
  return Params()


def resolve_mapbox_token(params: Params | None = None) -> str | None:
  env = os.environ.get("MAPBOX_TOKEN")
  if env is not None and env.strip():
    return env.strip()
  if params is None:
    params = _default_params()
  token = params.get("MapboxToken")
  if isinstance(token, str) and token.strip():
    return token.strip()
  return None


def resolve_kakao_rest_api_key(params: Params | None = None) -> str | None:
  env = os.environ.get("KAKAO_REST_API_KEY")
  if env is not None and env.strip():
    return env.strip()
  if params is None:
    params = _default_params()
  key = params.get("KakaoRestApiKey")
  if isinstance(key, str) and key.strip():
    return key.strip()
  return None


def parse_geocode_response(payload: dict[str, Any], limit: int = DEFAULT_LIMIT) -> list[GeocodePlace]:
  """Parse a Mapbox Geocoding JSON body into places (testable without network)."""
  features = payload.get("features")
  if not isinstance(features, list):
    return []

  places: list[GeocodePlace] = []
  for feature in features:
    if not isinstance(feature, dict):
      continue
    center = feature.get("center")
    if not (isinstance(center, (list, tuple)) and len(center) >= 2):
      continue
    try:
      longitude = float(center[0])
      latitude = float(center[1])
    except (TypeError, ValueError):
      continue
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
      continue
    place_name = str(feature.get("place_name") or feature.get("text") or "").strip()
    text = str(feature.get("text") or place_name).strip()
    if not place_name and not text:
      continue
    places.append(GeocodePlace(
      name=text or place_name,
      latitude=latitude,
      longitude=longitude,
      place_name=place_name or text,
    ))
    if len(places) >= limit:
      break
  return places


def _kakao_display_name(doc: dict[str, Any]) -> tuple[str, str]:
  """Return (short_name, display_place_name) from a Kakao document."""
  place = str(doc.get("place_name") or "").strip()
  road = str(doc.get("road_address_name") or "").strip()
  addr = str(doc.get("address_name") or "").strip()

  # Address search nests road/jibun under road_address / address objects.
  if not road and isinstance(doc.get("road_address"), dict):
    road = str(doc["road_address"].get("address_name") or "").strip()
  if not addr and isinstance(doc.get("address"), dict):
    addr = str(doc["address"].get("address_name") or "").strip()

  short = place or road or addr
  if place and road:
    display = f"{place}, {road}"
  elif place and addr:
    display = f"{place}, {addr}"
  else:
    display = short
  return short, display


def parse_kakao_response(payload: dict[str, Any], limit: int = DEFAULT_LIMIT) -> list[GeocodePlace]:
  """Parse a Kakao Local keyword/address JSON body into places."""
  documents = payload.get("documents")
  if not isinstance(documents, list):
    return []

  places: list[GeocodePlace] = []
  for doc in documents:
    if not isinstance(doc, dict):
      continue
    try:
      longitude = float(doc.get("x"))
      latitude = float(doc.get("y"))
    except (TypeError, ValueError):
      continue
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
      continue
    name, place_name = _kakao_display_name(doc)
    if not name:
      continue
    places.append(GeocodePlace(
      name=name,
      latitude=latitude,
      longitude=longitude,
      place_name=place_name or name,
    ))
    if len(places) >= limit:
      break
  return places


def _http_get(http, url: str, *, params: dict[str, str] | None = None,
              headers: dict[str, str] | None = None, timeout: float = DEFAULT_TIMEOUT_S):
  return http.get(url, params=params, headers=headers, timeout=timeout)


def _geocode_mapbox(query: str, token: str, *, country: str, language: str,
                    limit: int, timeout: float, session) -> GeocodeResult:
  url = MAPBOX_GEOCODE_URL.format(query=quote(query))
  params = {
    "access_token": token,
    "country": country,
    "language": language,
    "limit": str(limit),
    "types": "address,poi,place,locality,neighborhood,district,region",
  }
  http = session or requests
  try:
    response = _http_get(http, url, params=params, timeout=timeout)
  except requests.exceptions.Timeout:
    return GeocodeResult(ok=False, error="Search timed out\nCheck internet connection")
  except requests.exceptions.RequestException:
    return GeocodeResult(ok=False, error="No internet\nCheck network connection")

  if response.status_code in (401, 403):
    return GeocodeResult(ok=False, error="Mapbox token rejected\nCheck MapboxToken")
  if response.status_code != 200:
    return GeocodeResult(ok=False, error=f"Search failed ({response.status_code})")

  try:
    payload = response.json()
  except ValueError:
    return GeocodeResult(ok=False, error="Invalid search response")

  places = parse_geocode_response(payload, limit=limit)
  if not places:
    return GeocodeResult(ok=False, error="No results found")
  return GeocodeResult(ok=True, places=tuple(places))


def _kakao_search(url: str, query: str, api_key: str, *, limit: int,
                  timeout: float, session) -> GeocodeResult:
  headers = {"Authorization": f"KakaoAK {api_key}"}
  params = {"query": query, "size": str(limit)}
  http = session or requests
  try:
    response = _http_get(http, url, params=params, headers=headers, timeout=timeout)
  except requests.exceptions.Timeout:
    return GeocodeResult(ok=False, error="Search timed out\nCheck internet connection")
  except requests.exceptions.RequestException:
    return GeocodeResult(ok=False, error="No internet\nCheck network connection")

  if response.status_code in (401, 403):
    return GeocodeResult(ok=False, error="Kakao key rejected\nCheck KakaoRestApiKey")
  if response.status_code != 200:
    return GeocodeResult(ok=False, error=f"Search failed ({response.status_code})")

  try:
    payload = response.json()
  except ValueError:
    return GeocodeResult(ok=False, error="Invalid search response")

  places = parse_kakao_response(payload, limit=limit)
  if not places:
    return GeocodeResult(ok=False, error="No results found")
  return GeocodeResult(ok=True, places=tuple(places))


def _geocode_kakao(query: str, api_key: str, *, limit: int, timeout: float, session) -> GeocodeResult:
  """Keyword search first; if empty, try address search."""
  keyword = _kakao_search(KAKAO_KEYWORD_URL, query, api_key, limit=limit, timeout=timeout, session=session)
  if keyword.ok or keyword.error != "No results found":
    return keyword
  return _kakao_search(KAKAO_ADDRESS_URL, query, api_key, limit=limit, timeout=timeout, session=session)


def geocode_address(query: str, token: str | None = None, *,
                    country: str = "kr", language: str = "ko",
                    limit: int = DEFAULT_LIMIT, timeout: float = DEFAULT_TIMEOUT_S,
                    session: requests.Session | None = None,
                    kakao_key: str | None = None) -> GeocodeResult:
  """Synchronous forward geocode. Prefer GeocodeJob for UI use.

  Tries Kakao Local when a key is available, then Mapbox. `token` is the Mapbox
  token (optional); `kakao_key` overrides env/param for tests.
  """
  text = (query or "").strip()
  if not text:
    return GeocodeResult(ok=False, error="Enter an address")

  if kakao_key is None:
    kakao_key = resolve_kakao_rest_api_key()
  if token is None:
    token = resolve_mapbox_token()

  kakao_result: GeocodeResult | None = None
  if kakao_key:
    kakao_result = _geocode_kakao(text, kakao_key, limit=limit, timeout=timeout, session=session)
    if kakao_result.ok:
      return kakao_result

  if token:
    mapbox_result = _geocode_mapbox(
      text, token, country=country, language=language, limit=limit, timeout=timeout, session=session
    )
    if mapbox_result.ok:
      return mapbox_result
    # Prefer Mapbox outcome when we attempted it (keeps prior Mapbox error strings).
    return mapbox_result

  if kakao_result is not None:
    return kakao_result

  return GeocodeResult(
    ok=False,
    error="Search key not set\nSet KakaoRestApiKey or MapboxToken in params",
  )


class GeocodeJob:
  """Background geocode so the UI thread is never blocked on network I/O."""

  def __init__(self):
    self._lock = threading.Lock()
    self._thread: threading.Thread | None = None
    self._result: GeocodeResult | None = None
    self._generation = 0

  @property
  def busy(self) -> bool:
    with self._lock:
      return self._thread is not None and self._thread.is_alive()

  def start(self, query: str, token: str | None = None):
    with self._lock:
      self._generation += 1
      generation = self._generation
      self._result = None

      def worker():
        result = geocode_address(query, token)
        with self._lock:
          if generation == self._generation:
            self._result = result

      self._thread = threading.Thread(target=worker, name="nav-geocode", daemon=True)
      self._thread.start()

  def poll(self) -> GeocodeResult | None:
    """Return the finished result once, or None while still running / idle."""
    with self._lock:
      if self._thread is not None and self._thread.is_alive():
        return None
      result = self._result
      self._result = None
      self._thread = None
      return result
