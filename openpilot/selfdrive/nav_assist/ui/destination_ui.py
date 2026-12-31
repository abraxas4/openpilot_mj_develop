"""Destination search results and favorites lists for the 3X onroad NAV menu."""
from __future__ import annotations

from collections.abc import Callable

import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.selfdrive.nav_assist.routing.destination import set_nav_destination
from openpilot.selfdrive.nav_assist.routing.favorites import (
  add_favorite,
  load_favorite_as_destination,
  load_favorites,
  remove_favorite,
)
from openpilot.selfdrive.nav_assist.routing.geocode import GeocodePlace
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.button import Button, ButtonStyle
from openpilot.system.ui.widgets.label import Label
from openpilot.system.ui.widgets.scroller_tici import Scroller

ROW_HEIGHT = 160
MARGIN = 50
OUTER_MARGIN = 120
BG = rl.Color(27, 27, 27, 255)


class _ResultRow(Widget):
  def __init__(self, place: GeocodePlace, on_select: Callable[[GeocodePlace], None]):
    super().__init__()
    self._place = place
    title = place.place_name or place.name
    self._button = Button(title, lambda: on_select(place), button_style=ButtonStyle.LIST_ACTION, font_size=48)
    self.set_rect(rl.Rectangle(0, 0, 0, ROW_HEIGHT))

  def set_parent_rect(self, parent_rect: rl.Rectangle) -> None:
    super().set_parent_rect(parent_rect)
    self._rect.width = parent_rect.width
    self._rect.height = ROW_HEIGHT

  def _render(self, rect: rl.Rectangle):
    self._button.render(rect)


class GeocodeResultsMenu(Widget):
  """Touch list of geocode matches; tap one to set NavDestination."""

  def __init__(self, places: list[GeocodePlace], on_picked: Callable[[GeocodePlace], None] | None = None):
    super().__init__()
    self._on_picked = on_picked
    self._title = Label(lambda: tr("Search results"), 70, FontWeight.BOLD, text_color=rl.Color(201, 201, 201, 255))
    self._close = Button(lambda: tr("Close"), self._on_close)
    rows = [_ResultRow(place, self._select) for place in places]
    self._scroller = Scroller(rows, spacing=20, line_separator=False)

  def _select(self, place: GeocodePlace):
    if self._on_picked is not None:
      self._on_picked(place)
    gui_app.pop_widget()

  def _on_close(self):
    gui_app.pop_widget()

  def _render(self, rect: rl.Rectangle):
    dialog = rl.Rectangle(OUTER_MARGIN, OUTER_MARGIN, gui_app.width - 2 * OUTER_MARGIN, gui_app.height - 2 * OUTER_MARGIN)
    rl.draw_rectangle_rec(dialog, BG)
    content = rl.Rectangle(dialog.x + MARGIN, dialog.y + MARGIN, dialog.width - 2 * MARGIN, dialog.height - 2 * MARGIN)
    self._title.render(rl.Rectangle(content.x, content.y, content.width, 80))
    button_h = 140
    list_rect = rl.Rectangle(content.x, content.y + 100, content.width, content.height - 100 - button_h - 20)
    self._scroller.render(list_rect)
    self._close.render(rl.Rectangle(content.x, content.y + content.height - button_h, content.width, button_h))


class _FavoriteRow(Widget):
  def __init__(self, favorite: dict, on_load: Callable[[dict], None], on_delete: Callable[[dict], None]):
    super().__init__()
    self._favorite = favorite
    name = favorite.get("name", "")
    self._load = Button(name, lambda: on_load(favorite), button_style=ButtonStyle.LIST_ACTION, font_size=48)
    self._delete = Button(lambda: tr("DEL"), lambda: on_delete(favorite), button_style=ButtonStyle.DANGER, font_size=44)
    self.set_rect(rl.Rectangle(0, 0, 0, ROW_HEIGHT))

  def set_parent_rect(self, parent_rect: rl.Rectangle) -> None:
    super().set_parent_rect(parent_rect)
    self._rect.width = parent_rect.width
    self._rect.height = ROW_HEIGHT

  def _render(self, rect: rl.Rectangle):
    gap = 20
    del_w = 180
    self._load.render(rl.Rectangle(rect.x, rect.y, rect.width - del_w - gap, rect.height))
    self._delete.render(rl.Rectangle(rect.x + rect.width - del_w, rect.y, del_w, rect.height))


class FavoritesMenu(Widget):
  """List saved destinations: tap name to load, DEL to remove."""

  def __init__(self, params: Params | None = None, on_changed: Callable[[], None] | None = None):
    super().__init__()
    self._params = params if params is not None else Params()
    self._on_changed = on_changed
    self._title = Label(lambda: tr("Favorites"), 70, FontWeight.BOLD, text_color=rl.Color(201, 201, 201, 255))
    self._empty = Label(lambda: tr("No saved destinations"), 48, FontWeight.NORMAL, text_color=rl.Color(170, 170, 170, 255))
    self._close = Button(lambda: tr("Close"), self._on_close)
    self._scroller = Scroller([], spacing=20, line_separator=False)
    self._rebuild()

  def show_event(self):
    super().show_event()
    self._rebuild()

  def _rebuild(self):
    favorites = load_favorites(self._params)
    rows = [_FavoriteRow(fav, self._load, self._delete) for fav in favorites]
    self._scroller = Scroller(rows, spacing=20, line_separator=False)
    self._empty.set_visible(len(favorites) == 0)

  def _load(self, favorite: dict):
    if load_favorite_as_destination(self._params, favorite):
      if self._on_changed is not None:
        self._on_changed()
      gui_app.pop_widget()

  def _delete(self, favorite: dict):
    remove_favorite(self._params, favorite.get("name", ""))
    self._rebuild()
    if self._on_changed is not None:
      self._on_changed()

  def _on_close(self):
    gui_app.pop_widget()

  def _render(self, rect: rl.Rectangle):
    dialog = rl.Rectangle(OUTER_MARGIN, OUTER_MARGIN, gui_app.width - 2 * OUTER_MARGIN, gui_app.height - 2 * OUTER_MARGIN)
    rl.draw_rectangle_rec(dialog, BG)
    content = rl.Rectangle(dialog.x + MARGIN, dialog.y + MARGIN, dialog.width - 2 * MARGIN, dialog.height - 2 * MARGIN)
    self._title.render(rl.Rectangle(content.x, content.y, content.width, 80))
    button_h = 140
    list_rect = rl.Rectangle(content.x, content.y + 100, content.width, content.height - 100 - button_h - 20)
    if self._empty.is_visible:
      self._empty.render(list_rect)
    else:
      self._scroller.render(list_rect)
    self._close.render(rl.Rectangle(content.x, content.y + content.height - button_h, content.width, button_h))


def apply_geocode_place(params: Params, place: GeocodePlace) -> None:
  set_nav_destination(params, place.latitude, place.longitude, name=place.name, address=place.place_name)


def save_current_destination(params: Params, name: str) -> bool:
  destination = params.get("NavDestination")
  if not isinstance(destination, dict):
    return False
  try:
    latitude = float(destination["latitude"])
    longitude = float(destination["longitude"])
  except (KeyError, TypeError, ValueError):
    return False
  address = str(destination.get("address") or destination.get("name") or "")
  return add_favorite(params, name, latitude, longitude, address=address) is not None
