"""Routing provider Strategy: Kakao first, Mapbox fallback.

navd selects a provider once and calls fetch(); rate limiting stays in navd
(RECOMPUTE_HOLD). Both providers return the same Mapbox-shaped step list
navd already consumes for navInstruction / navRoute / banners.
"""
from __future__ import annotations

from typing import Any, Protocol

from openpilot.selfdrive.navigation.kakao_directions import KakaoRoutingProvider
from openpilot.selfdrive.navigation.mapbox_directions import MapboxRoutingProvider


class RoutingProvider(Protocol):
  name: str

  def available(self) -> bool: ...

  def fetch(
    self,
    origin: tuple[float, float],
    destination: tuple[float, float],
    *,
    bearing_deg: float | None = None,
    language: str | None = None,
  ) -> list[dict[str, Any]] | None: ...


class FallbackRoutingProvider:
  """Try primary, then secondary on None / failure."""

  def __init__(self, primary: RoutingProvider, secondary: RoutingProvider):
    self.primary = primary
    self.secondary = secondary
    self.last_provider_name: str | None = None

  @property
  def name(self) -> str:
    return f"{self.primary.name}|{self.secondary.name}"

  def available(self) -> bool:
    return self.primary.available() or self.secondary.available()

  def fetch(
    self,
    origin: tuple[float, float],
    destination: tuple[float, float],
    *,
    bearing_deg: float | None = None,
    language: str | None = None,
  ) -> list[dict[str, Any]] | None:
    if self.primary.available():
      steps = self.primary.fetch(
        origin, destination, bearing_deg=bearing_deg, language=language,
      )
      if steps:
        self.last_provider_name = self.primary.name
        return steps
    steps = self.secondary.fetch(
      origin, destination, bearing_deg=bearing_deg, language=language,
    )
    if steps:
      self.last_provider_name = self.secondary.name
    return steps


def select_routing_provider(params) -> FallbackRoutingProvider:
  """Kakao when a REST key is configured; Mapbox (or comma proxy) always as fallback."""
  kakao = KakaoRoutingProvider(params=params)
  mapbox = MapboxRoutingProvider(params=params)
  return FallbackRoutingProvider(kakao, mapbox)
