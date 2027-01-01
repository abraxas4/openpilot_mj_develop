"""Always-wide road camera is display only."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("SCALE", "1")

from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.params import Params
from openpilot.selfdrive.nav_assist.ui import road_stream
from openpilot.selfdrive.nav_assist.ui.road_stream import road_stream_override

NARROW = VisionStreamType.VISION_STREAM_NARROW_ROAD
WIDE = VisionStreamType.VISION_STREAM_WIDE_ROAD


def _display_available() -> bool:
  return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _set_always_wide(enabled: bool) -> None:
  Params().put_bool("AlwaysWideRoadCam", enabled, block=True)


def test_override_on_with_wide_returns_wide():
  _set_always_wide(True)
  assert road_stream_override({NARROW, WIDE}) == WIDE


def test_override_off_returns_none():
  _set_always_wide(False)
  assert road_stream_override({NARROW, WIDE}) is None


def test_override_wide_missing_or_empty_returns_none():
  _set_always_wide(True)
  assert road_stream_override({NARROW}) is None
  assert road_stream_override(set()) is None
  assert road_stream_override([]) is None


def test_override_read_exception_returns_none(monkeypatch):
  def boom(*_args, **_kwargs):
    raise RuntimeError("AlwaysWideRoadCam missing")

  monkeypatch.setattr(road_stream.Params, "get_bool", boom)
  assert road_stream_override({NARROW, WIDE}) is None


def _sm(longitudinal: bool, v_ego: float):
  return {
    "carParams": SimpleNamespace(openpilotLongitudinalControl=longitudinal),
    "carState": SimpleNamespace(vEgo=v_ego),
  }


def _requested(view) -> VisionStreamType:
  if view._switching:
    return view._target_stream_type
  return view.stream_type


def _official_target(view, sm) -> VisionStreamType:
  if sm["carParams"].openpilotLongitudinalControl and WIDE in view.available_streams:
    v_ego = sm["carState"].vEgo
    if v_ego < 5.0:
      return WIDE
    if v_ego > 10.0:
      return NARROW
    return view.stream_type
  return NARROW


@pytest.mark.skipif(not _display_available(), reason="no display")
def test_switch_stream_override_and_official_fallback():
  from openpilot.selfdrive.ui.onroad.augmented_road_view import AugmentedRoadView
  from openpilot.system.ui.lib.application import gui_app

  gui_app.init_window("nav-assist-road-stream")

  def run(enabled: bool, longitudinal: bool, v_ego: float, streams: set) -> VisionStreamType:
    _set_always_wide(enabled)
    view = AugmentedRoadView(NARROW)
    view.available_streams = set(streams)
    view._switch_stream_if_needed(_sm(longitudinal, v_ego))
    got = _requested(view)
    if hasattr(view, "close"):
      view.close()
    return got

  both = {NARROW, WIDE}
  assert run(True, False, 20.0, both) == WIDE
  assert run(True, True, 20.0, both) == WIDE

  for longitudinal, v_ego in ((False, 20.0), (True, 2.0), (True, 20.0), (True, 7.0)):
    _set_always_wide(False)
    view = AugmentedRoadView(NARROW)
    view.available_streams = set(both)
    sm = _sm(longitudinal, v_ego)
    expected = _official_target(view, sm)
    view._switch_stream_if_needed(sm)
    assert _requested(view) == expected
    if hasattr(view, "close"):
      view.close()

  assert run(True, False, 20.0, {NARROW}) == NARROW
