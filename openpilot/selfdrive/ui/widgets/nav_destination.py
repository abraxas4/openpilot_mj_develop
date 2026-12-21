"""On-device NavDestination set/clear control for the big (tici/3X) settings UI."""
from __future__ import annotations

from collections.abc import Callable
from enum import Enum

import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.selfdrive.navigation.destination import (
  clear_nav_destination,
  format_destination,
  parse_destination_text,
  set_nav_destination,
)
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import DialogResult
from openpilot.system.ui.widgets.button import Button, ButtonStyle
from openpilot.system.ui.widgets.confirm_dialog import alert_dialog
from openpilot.system.ui.widgets.keyboard import NUMERIC_KEY, Keyboard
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
  SET = tr_noop("SET")
  CLEAR = tr_noop("CLEAR")


class NavDestinationAction(ItemAction):
  MAX_WIDTH = 700

  def __init__(self, params: Params | None = None):
    super().__init__(self.MAX_WIDTH, True)
    self._params = params if params is not None else Params()
    self._keyboard = Keyboard(min_text_size=3)
    self._text_font = gui_app.font(FontWeight.NORMAL)
    self._button = Button("", click_callback=self._handle_button_click, button_style=ButtonStyle.LIST_ACTION,
                          border_radius=BUTTON_BORDER_RADIUS, font_size=BUTTON_FONT_SIZE)
    self._destination_text = ""
    self._state = NavDestinationActionState.SET
    self.refresh()

  def set_touch_valid_callback(self, touch_callback: Callable[[], bool]) -> None:
    super().set_touch_valid_callback(touch_callback)
    self._button.set_touch_valid_callback(touch_callback)

  def refresh(self):
    destination = self._params.get("NavDestination")
    self._destination_text = format_destination(destination)
    self._state = NavDestinationActionState.CLEAR if destination is not None else NavDestinationActionState.SET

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
    self._button.set_text(tr(self._state.value))
    self._button.render(button_rect)
    return False

  def _handle_button_click(self):
    if self._state == NavDestinationActionState.SET:
      self._keyboard.reset(min_text_size=3)
      # Numbers layout is easier for lat/lon entry on a finger-operated screen.
      self._keyboard.handle_key_press(NUMERIC_KEY)
      self._keyboard.set_title(tr("Enter destination"), tr("latitude, longitude"))
      self._keyboard.set_callback(self._on_destination_submit)
      gui_app.push_widget(self._keyboard)
    else:
      clear_nav_destination(self._params)
      self.refresh()

  def _on_destination_submit(self, result: DialogResult):
    if result != DialogResult.CONFIRM:
      return

    parsed = parse_destination_text(self._keyboard.text)
    if parsed is None:
      gui_app.push_widget(alert_dialog(tr("Enter latitude, longitude\nExample: 37.7749, -122.4194")))
      return

    set_nav_destination(self._params, parsed["latitude"], parsed["longitude"])
    self.refresh()


def nav_destination_item(title: str | Callable[[], str], description: str | Callable[[], str]) -> ListItem:
  return ListItem(title=title, description=description, action_item=NavDestinationAction())
