"""Forward geocoding for navigation destinations via Mapbox Geocoding API.

Uses the same Mapbox public token as navd Directions (MAPBOX_TOKEN env, else
MapboxToken param). Results are biased to South Korea (country=kr, language=ko).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import requests

from openpilot.common.params import Params

MAPBOX_GEOCODE_URL = "https://api.mapbox.com/geocoding/v5/mapbox.places/{query}.json"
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


def resolve_mapbox_token(params: Params | None = None) -> str | None:
  env = os.environ.get("MAPBOX_TOKEN")
  if env is not None and env.strip():
    return env.strip()
  if params is None:
    params = Params()
  token = params.get("MapboxToken")
  if isinstance(token, str) and token.strip():
    return token.strip()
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


def geocode_address(query: str, token: str | None = None, *,
                    country: str = "kr", language: str = "ko",
                    limit: int = DEFAULT_LIMIT, timeout: float = DEFAULT_TIMEOUT_S,
                    session: requests.Session | None = None) -> GeocodeResult:
  """Synchronous forward geocode. Prefer GeocodeJob for UI use."""
  text = (query or "").strip()
  if not text:
    return GeocodeResult(ok=False, error="Enter an address")
  if token is None:
    token = resolve_mapbox_token()
  if not token:
    return GeocodeResult(ok=False, error="Mapbox token not set\nSet MapboxToken in params")

  url = MAPBOX_GEOCODE_URL.format(query=quote(text))
  params = {
    "access_token": token,
    "country": country,
    "language": language,
    "limit": str(limit),
    "types": "address,poi,place,locality,neighborhood,district,region",
  }
  http = session or requests
  try:
    response = http.get(url, params=params, timeout=timeout)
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
