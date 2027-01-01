"""nav_assist UI widgets must be concrete Widget subclasses."""
from __future__ import annotations

import importlib
import inspect
import os
import pkgutil
import shutil

os.environ.setdefault("SCALE", "1")

import pytest

import openpilot.selfdrive.nav_assist.ui as ui_pkg
from openpilot.system.ui.widgets import Widget


def _widget_subclasses() -> list[type]:
  found: list[type] = []
  for modinfo in pkgutil.iter_modules(ui_pkg.__path__):
    module = importlib.import_module(f"{ui_pkg.__name__}.{modinfo.name}")
    for _, obj in inspect.getmembers(module, inspect.isclass):
      if obj is Widget or not issubclass(obj, Widget):
        continue
      if obj.__module__ != module.__name__:
        continue
      found.append(obj)
  return found


def _display_available() -> bool:
  if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
    return True
  return shutil.which("xvfb-run") is not None


def test_nav_assist_widgets_are_concrete():
  widgets = _widget_subclasses()
  assert widgets, "no Widget subclasses found under nav_assist.ui"
  abstract = [cls.__name__ for cls in widgets if inspect.isabstract(cls)]
  assert abstract == []


@pytest.mark.skipif(not _display_available(), reason="no display or xvfb")
def test_construct_overlay_and_road_view():
  from openpilot.selfdrive.nav_assist.ui.overlay import NavOnroadOverlay
  from openpilot.selfdrive.ui.onroad.augmented_road_view import AugmentedRoadView
  from openpilot.system.ui.lib.application import gui_app

  gui_app.init_window("nav-assist-ui-widgets")
  overlay = NavOnroadOverlay()
  view = AugmentedRoadView()
  overlay.close()
  if hasattr(view, "close"):
    view.close()
