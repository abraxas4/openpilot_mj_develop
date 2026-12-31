"""Saved navigation destinations (favorites), persisted in the NavFavorites param."""
from __future__ import annotations

import math
import re
from typing import Any

from openpilot.selfdrive.nav_assist.routing.destination import set_nav_destination

MAX_FAVORITES = 30
_NAME_RE = re.compile(r"\s+")


def _valid_coords(latitude: float, longitude: float) -> bool:
  return (
    math.isfinite(latitude) and math.isfinite(longitude) and
    -90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0
  )


def normalize_favorite_name(name: str) -> str:
  return _NAME_RE.sub(" ", (name or "").strip())


def parse_favorite(entry: Any) -> dict[str, Any] | None:
  if not isinstance(entry, dict):
    return None
  name = normalize_favorite_name(str(entry.get("name") or ""))
  if not name:
    return None
  try:
    latitude = float(entry["latitude"])
    longitude = float(entry["longitude"])
  except (KeyError, TypeError, ValueError):
    return None
  if not _valid_coords(latitude, longitude):
    return None
  out: dict[str, Any] = {"name": name, "latitude": latitude, "longitude": longitude}
  address = str(entry.get("address") or "").strip()
  if address:
    out["address"] = address
  return out


def load_favorites(params) -> list[dict[str, Any]]:
  raw = params.get("NavFavorites")
  if raw is None:
    return []
  if not isinstance(raw, list):
    return []
  favorites: list[dict[str, Any]] = []
  for entry in raw:
    parsed = parse_favorite(entry)
    if parsed is not None:
      favorites.append(parsed)
  return favorites


def save_favorites(params, favorites: list[dict[str, Any]]) -> None:
  cleaned: list[dict[str, Any]] = []
  for entry in favorites:
    parsed = parse_favorite(entry)
    if parsed is not None:
      cleaned.append(parsed)
  params.put("NavFavorites", cleaned[:MAX_FAVORITES], block=True)


def add_favorite(params, name: str, latitude: float, longitude: float, address: str = "") -> dict[str, Any] | None:
  favorite = parse_favorite({
    "name": name,
    "latitude": latitude,
    "longitude": longitude,
    "address": address,
  })
  if favorite is None:
    return None
  favorites = load_favorites(params)
  # Replace same-name entry so re-saving updates coordinates.
  favorites = [f for f in favorites if f["name"] != favorite["name"]]
  favorites.insert(0, favorite)
  save_favorites(params, favorites)
  return favorite


def remove_favorite(params, name: str) -> bool:
  target = normalize_favorite_name(name)
  favorites = load_favorites(params)
  kept = [f for f in favorites if f["name"] != target]
  if len(kept) == len(favorites):
    return False
  save_favorites(params, kept)
  return True


def load_favorite_as_destination(params, favorite: dict[str, Any]) -> bool:
  parsed = parse_favorite(favorite)
  if parsed is None:
    return False
  set_nav_destination(
    params,
    parsed["latitude"],
    parsed["longitude"],
    name=parsed["name"],
    address=parsed.get("address", ""),
  )
  return True
