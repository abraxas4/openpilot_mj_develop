"""Display-only wide road camera override. Does not change modeld or steering."""
from __future__ import annotations

from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.params import Params

WIDE_ROAD = VisionStreamType.VISION_STREAM_WIDE_ROAD


def always_wide_road_cam_enabled(params: Params | None = None) -> bool:
  """True only when AlwaysWideRoadCam reads as on. Any read error is official behavior."""
  try:
    reader = params if params is not None else Params()
    return bool(reader.get_bool("AlwaysWideRoadCam"))
  except Exception:
    return False


def road_stream_override(available_streams) -> VisionStreamType | None:
  if not always_wide_road_cam_enabled():
    return None
  if WIDE_ROAD in available_streams:
    return WIDE_ROAD
  return None
