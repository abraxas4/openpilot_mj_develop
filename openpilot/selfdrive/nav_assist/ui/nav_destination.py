"""On-device NavDestination control for the big (tici/3X) settings UI."""
from __future__ import annotations

from collections.abc import Callable
from enum import Enum

import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.selfdrive.nav_assist.routing.destination import format_destination
from openpilot.selfdrive.nav_assist.ui.destination_button import NavDestinationMenu
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets.button import Button, ButtonStyle
from openpilot.system.ui.widgets.list_view import (
  ItemAction,
  ListItem,
  BUTTON_HEIGHT,
  BUTTON_BORDER_RADIUS,
  BUTTON_FONT_SIZE,
  BUTTON_WIDTH,
)

VALUE_FONT_SIZE = 40


class NavDestinationActionState(Enum):
  OPEN = tr_noop("OPEN")


class NavDestinationAction(ItemAction):
  MAX_WIDTH = 700

  def __init__(self, params: Params | None = None):
    super().__init__(self.MAX_WIDTH, True)
    self._params = params if params is not None else Params()
    self._menu = NavDestinationMenu(self._params)
    self._text_font = gui_app.font(FontWeight.NORMAL)
    self._button = Button("", click_callback=self._handle_button_click, button_style=ButtonStyle.LIST_ACTION,
                          border_radius=BUTTON_BORDER_RADIUS, font_size=BUTTON_FONT_SIZE)
    self._destination_text = ""
    self.refresh()

  def set_touch_valid_callback(self, touch_callback: Callable[[], bool]) -> None:
    super().set_touch_valid_callback(touch_callback)
    self._button.set_touch_valid_callback(touch_callback)

  def refresh(self):
    destination = self._params.get("NavDestination")
    self._destination_text = format_destination(destination)

  def _render(self, rect: rl.Rectangle) -> bool:
    if self._destination_text:
      text_size = measure_text_cached(self._text_font, self._destination_text, VALUE_FONT_SIZE)
      rl.draw_text_ex(
        self._text_font,
        self._destination_text,
        rl.Vector2(rect.x + rect.width - BUTTON_WIDTH - text_size.x - 30, rect.y + (rect.height - text_size.y) / 2),
        VALUE_FONT_SIZE,
        1.0,
        rl.Color(170, 170, 170, 255),
      )

    button_rect = rl.Rectangle(rect.x + rect.width - BUTTON_WIDTH, rect.y + (rect.height - BUTTON_HEIGHT) / 2,
                               BUTTON_WIDTH, BUTTON_HEIGHT)
    self._button.set_rect(button_rect)
    self._button.set_text(tr(NavDestinationActionState.OPEN.value))
    self._button.render(button_rect)
    return False

  def _handle_button_click(self):
    # Same onroad destination menu: search, lat/lon, favorites, save/clear.
    self._menu = NavDestinationMenu(self._params)
    gui_app.push_widget(self._menu)


def nav_destination_item(title: str | Callable[[], str], description: str | Callable[[], str]) -> ListItem:
  return ListItem(title=title, description=description, action_item=NavDestinationAction())
