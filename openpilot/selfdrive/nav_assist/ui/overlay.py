"""Composite onroad navigation overlay."""
from __future__ import annotations

from openpilot.selfdrive.nav_assist.ui.arrow import NavLaneChangeArrow
from openpilot.selfdrive.nav_assist.ui.destination_button import NavDestinationButton
from openpilot.selfdrive.nav_assist.ui.panel import NavigationPanel
from openpilot.selfdrive.nav_assist.ui.switches import NavControlSwitches
from openpilot.selfdrive.ui.onroad.alert_renderer import get_alert
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.widgets import Widget


class NavOnroadOverlay(Widget):
  def __init__(self):
    super().__init__()
    self._arrow = self._child(NavLaneChangeArrow())
    self._navigation = self._child(NavigationPanel())
    self._switches = self._child(NavControlSwitches())
    self._destination = self._child(NavDestinationButton())

  def _render(self, rect) -> None:
    """No-op: AugmentedRoadView calls render_hint and render_controls to keep draw order."""

  def _show_navigation(self) -> bool:
    return bool(ui_state.navigation_enabled and ui_state.nav_destination_set and get_alert(ui_state.sm) is None)

  def render_hint(self, rect) -> None:
    self._arrow.render(rect)

  def render_controls(self, rect) -> None:
    show_navigation = self._show_navigation()
    self._navigation.set_visible(show_navigation)
    if show_navigation:
      self._navigation.layout_in(rect)
      self._navigation.render(self._navigation.rect)
    self._destination.layout_in(rect)
    self._switches.layout_in(rect)
    self._switches.render(self._switches.rect)
    self._destination.render(self._destination.rect)

  def contains_point(self, mouse_pos) -> bool:
    return (self._destination.contains_point(mouse_pos)
            or self._switches.contains_point(mouse_pos)
            or self._navigation.contains_point(mouse_pos))

  def close(self) -> None:
    self._navigation.close()
