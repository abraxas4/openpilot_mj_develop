"""Mapbox Directions (and comma proxy) → internal nav steps.

Used as fallback when Kakao is unavailable or fails.
"""
from __future__ import annotations

from typing import Any

import requests

from openpilot.selfdrive.nav_assist.routing.geocode import resolve_mapbox_token

DEFAULT_TIMEOUT_S = 10.0


class MapboxRoutingProvider:
  def __init__(self, params=None):
    self.params = params
    self.api = None

  @property
  def name(self) -> str:
    return 'mapbox'

  def available(self) -> bool:
    # Always available: Mapbox token or comma proxy.
    return True

  def _endpoint(self) -> tuple[str, str]:
    token = resolve_mapbox_token(self.params)
    if token is not None:
      return "https://api.mapbox.com", token
    from openpilot.common.api import API_HOST, Api
    if self.api is None:
      dongle = self.params.get("DongleId") if self.params is not None else None
      self.api = Api(dongle)
    return API_HOST.rstrip('/') + '/v1/nav', self.api.get_token()

  def fetch(
    self,
    origin: tuple[float, float],
    destination: tuple[float, float],
    *,
    bearing_deg: float | None = None,
    language: str | None = None,
  ) -> list[dict[str, Any]] | None:
    host, token = self._endpoint()
    params = {
      'access_token': token,
      'geometries': 'geojson',
      'overview': 'full',
      'steps': 'true',
      'banner_instructions': 'true',
      'alternatives': 'false',
      'language': language,
    }
    if bearing_deg is not None:
      params['bearings'] = f"{(bearing_deg + 360) % 360:.0f},90;"

    coords_str = ';'.join(f'{lon},{lat}' for lon, lat in (origin, destination))
    url = host + '/directions/v5/mapbox/driving-traffic/' + coords_str
    try:
      resp = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT_S)
      resp.raise_for_status()
      payload = resp.json()
    except (requests.exceptions.RequestException, ValueError):
      return None

    routes = payload.get('routes') if isinstance(payload, dict) else None
    if not isinstance(routes, list) or not routes:
      return None
    legs = routes[0].get('legs') if isinstance(routes[0], dict) else None
    if not isinstance(legs, list) or not legs:
      return None
    steps = legs[0].get('steps')
    if not isinstance(steps, list) or not steps:
      return None
    # Tag steps so intersection provider can stay Mapbox-minimal.
    out = []
    for step in steps:
      if not isinstance(step, dict):
        continue
      tagged = dict(step)
      tagged['_provider'] = {'name': 'mapbox'}
      if not tagged.get('bannerInstructions'):
        tagged['bannerInstructions'] = []
      out.append(tagged)
    return out or None
