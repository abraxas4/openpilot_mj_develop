"""Helpers for the NavDestination param used by navd / athena."""
from __future__ import annotations

import math
import re
from typing import Any

# Same shape athena setNavDestination and navd recompute_route expect.
_COORD_RE = re.compile(
  r'^\s*'
  r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
  r'(?:\s*[,;\s]\s*|\s+)'
  r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
  r'\s*$'
)


def parse_destination_text(text: str) -> dict[str, float] | None:
  """Parse touch-keyboard 'latitude, longitude' text into a NavDestination dict.

  Returns None when the text is not two finite coordinates in range.
  """
  match = _COORD_RE.match(text or '')
  if match is None:
    return None

  try:
    latitude = float(match.group(1))
    longitude = float(match.group(2))
  except (TypeError, ValueError):
    return None

  if not (math.isfinite(latitude) and math.isfinite(longitude)):
    return None
  if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
    return None

  return {"latitude": latitude, "longitude": longitude}


def format_destination(destination: dict[str, Any] | None) -> str:
  """Short display string for a stored NavDestination, or empty if unset/invalid."""
  if not isinstance(destination, dict):
    return ""
  try:
    latitude = float(destination["latitude"])
    longitude = float(destination["longitude"])
  except (KeyError, TypeError, ValueError):
    return ""
  if not (math.isfinite(latitude) and math.isfinite(longitude)):
    return ""
  name = str(destination.get("name") or "").strip()
  if name:
    return f"{name} ({latitude:.5f}, {longitude:.5f})"
  return f"{latitude:.5f}, {longitude:.5f}"


def set_nav_destination(params, latitude: float, longitude: float,
                        name: str = "", address: str = "") -> None:
  payload: dict[str, Any] = {"latitude": float(latitude), "longitude": float(longitude)}
  name = (name or "").strip()
  address = (address or "").strip()
  if name:
    payload["name"] = name
  if address:
    payload["address"] = address
  params.put("NavDestination", payload, block=True)


def clear_nav_destination(params) -> None:
  params.remove("NavDestination")
