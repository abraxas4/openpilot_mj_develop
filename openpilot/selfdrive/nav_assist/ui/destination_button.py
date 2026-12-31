"""Onroad destination icon for the comma 3X / tici driving screen."""
from __future__ import annotations

import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.selfdrive.nav_assist.routing.destination import (
  clear_nav_destination,
  format_destination,
  parse_destination_text,
  set_nav_destination,
)
from openpilot.selfdrive.nav_assist.routing.geocode import (
  GeocodeJob,
  resolve_kakao_rest_api_key,
  resolve_mapbox_token,
)
from openpilot.selfdrive.ui import UI_BORDER_SIZE
from openpilot.selfdrive.nav_assist.ui.destination_ui import (
  FavoritesMenu,
  GeocodeResultsMenu,
  apply_geocode_place,
  save_current_destination,
)
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, MousePos, gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import DialogResult, Widget
from openpilot.system.ui.widgets.button import Button, ButtonStyle
from openpilot.system.ui.widgets.confirm_dialog import alert_dialog
from openpilot.system.ui.widgets.keyboard import NUMERIC_KEY, Keyboard
from openpilot.system.ui.widgets.label import Label

# Match driver-monitoring button size so the icon is easy to hit while driving.
BTN_SIZE = 192
MARGIN = 20

ACTIVE_COLOR = rl.Color(128, 216, 166, 255)
INACTIVE_COLOR = rl.Color(200, 200, 200, 255)
BG_COLOR = rl.Color(0, 0, 0, 160)
BG_PRESSED = rl.Color(40, 40, 40, 200)


class NavDestinationMenu(Widget):
  """Touch menu: Korean address search, lat/lon, favorites, save/clear."""

  def __init__(self, params: Params | None = None):
    super().__init__()
    self._params = params if params is not None else Params()
    self._keyboard = Keyboard(min_text_size=1, max_text_size=120)
    self._title = Label(lambda: tr("Destination"), 70, FontWeight.BOLD, text_color=rl.Color(201, 201, 201, 255))
    self._status = Label("", 46, FontWeight.NORMAL, text_color=rl.Color(170, 170, 170, 255))
    self._search_status = Label("", 40, FontWeight.NORMAL, text_color=rl.Color(200, 180, 100, 255))
    self._search_button = Button(lambda: tr("Search address"), self._on_search, button_style=ButtonStyle.PRIMARY)
    self._latlon_button = Button(lambda: tr("Lat / Lon"), self._on_latlon)
    self._favorites_button = Button(lambda: tr("Favorites"), self._on_favorites)
    self._save_button = Button(lambda: tr("Save"), self._on_save)
    self._clear_button = Button(lambda: tr("CLEAR"), self._on_clear, button_style=ButtonStyle.DANGER)
    self._close_button = Button(lambda: tr("Close"), self._on_close)
    self._geocode = GeocodeJob()
    self._pending_search = False
    self._refresh_status()

  def show_event(self):
    super().show_event()
    self._refresh_status()

  def _refresh_status(self):
    destination = self._params.get("NavDestination")
    text = format_destination(destination)
    if text:
      self._status.set_text(text)
      self._clear_button.set_enabled(True)
      self._save_button.set_enabled(True)
    else:
      self._status.set_text(tr("Not set"))
      self._clear_button.set_enabled(False)
      self._save_button.set_enabled(False)
    ui_state.nav_destination_set = destination is not None

  def _on_close(self):
    gui_app.pop_widget()

  def _on_clear(self):
    clear_nav_destination(self._params)
    self._refresh_status()

  def _on_latlon(self):
    self._keyboard.reset(min_text_size=3)
    self._keyboard.handle_key_press(NUMERIC_KEY)
    self._keyboard.set_title(tr("Enter destination"), tr("latitude, longitude"))
    self._keyboard.set_callback(self._on_latlon_submit)
    gui_app.push_widget(self._keyboard)

  def _on_latlon_submit(self, result: DialogResult):
    if result != DialogResult.CONFIRM:
      return
    parsed = parse_destination_text(self._keyboard.text)
    if parsed is None:
      gui_app.push_widget(alert_dialog(tr("Enter latitude, longitude\nExample: 37.7749, -122.4194")))
      return
    set_nav_destination(self._params, parsed["latitude"], parsed["longitude"])
    self._refresh_status()

  def _on_search(self):
    if self._geocode.busy or self._pending_search:
      return
    self._keyboard.reset(min_text_size=1)
    self._keyboard.set_hangul_mode(True)
    self._keyboard.set_title(tr("Search address"), tr("Korean address or place name"))
    self._keyboard.set_callback(self._on_search_submit)
    gui_app.push_widget(self._keyboard)

  def _on_search_submit(self, result: DialogResult):
    if result != DialogResult.CONFIRM:
      return
    query = self._keyboard.text.strip()
    if not query:
      gui_app.push_widget(alert_dialog(tr("Enter an address")))
      return
    kakao_key = resolve_kakao_rest_api_key(self._params)
    token = resolve_mapbox_token(self._params)
    if kakao_key is None and token is None:
      gui_app.push_widget(alert_dialog(
        tr("Search key not set\nSet KakaoRestApiKey or MapboxToken in params")))
      return
    self._pending_search = True
    self._search_status.set_text(tr("Searching..."))
    self._geocode.start(query, token)

  def _on_favorites(self):
    gui_app.push_widget(FavoritesMenu(self._params, on_changed=self._refresh_status))

  def _on_save(self):
    if self._params.get("NavDestination") is None:
      return
    self._keyboard.reset(min_text_size=1)
    self._keyboard.set_hangul_mode(True)
    self._keyboard.set_title(tr("Save favorite"), tr("Name for this destination"))
    self._keyboard.set_callback(self._on_save_submit)
    gui_app.push_widget(self._keyboard)

  def _on_save_submit(self, result: DialogResult):
    if result != DialogResult.CONFIRM:
      return
    name = self._keyboard.text.strip()
    if not name:
      gui_app.push_widget(alert_dialog(tr("Enter a name")))
      return
    if not save_current_destination(self._params, name):
      gui_app.push_widget(alert_dialog(tr("Could not save destination")))
      return
    gui_app.push_widget(alert_dialog(tr("Saved")))

  def _poll_geocode(self):
    if not self._pending_search:
      return
    result = self._geocode.poll()
    if result is None:
      if not self._geocode.busy:
        self._pending_search = False
        self._search_status.set_text("")
      return
    self._pending_search = False
    self._search_status.set_text("")
    if not result.ok:
      gui_app.push_widget(alert_dialog(result.error or tr("Search failed")))
      return
    places = list(result.places)
    gui_app.push_widget(GeocodeResultsMenu(places, on_picked=self._on_place_picked))

  def _on_place_picked(self, place):
    apply_geocode_place(self._params, place)
    self._refresh_status()

  def _render(self, rect: rl.Rectangle):
    self._poll_geocode()

    dialog_margin = 120
    dialog_rect = rl.Rectangle(dialog_margin, dialog_margin, gui_app.width - 2 * dialog_margin, gui_app.height - 2 * dialog_margin)
    rl.draw_rectangle_rec(dialog_rect, rl.Color(27, 27, 27, 255))

    pad = 40
    content = rl.Rectangle(dialog_rect.x + pad, dialog_rect.y + pad,
                           dialog_rect.width - 2 * pad, dialog_rect.height - 2 * pad)

    self._title.render(rl.Rectangle(content.x, content.y, content.width, 70))
    self._status.render(rl.Rectangle(content.x, content.y + 80, content.width, 60))
    self._search_status.render(rl.Rectangle(content.x, content.y + 140, content.width, 50))

    button_h = 130
    gap = 24
    # Four primary actions in a 2x2 grid, then CLEAR / Close.
    grid_top = content.y + 200
    col_w = (content.width - gap) / 2
    self._search_button.set_enabled(not self._pending_search)
    self._search_button.render(rl.Rectangle(content.x, grid_top, col_w, button_h))
    self._latlon_button.render(rl.Rectangle(content.x + col_w + gap, grid_top, col_w, button_h))
    self._favorites_button.render(rl.Rectangle(content.x, grid_top + button_h + gap, col_w, button_h))
    self._save_button.render(rl.Rectangle(content.x + col_w + gap, grid_top + button_h + gap, col_w, button_h))

    bottom_y = content.y + content.height - button_h
    half = (content.width - gap) / 2
    self._clear_button.render(rl.Rectangle(content.x, bottom_y, half, button_h))
    self._close_button.render(rl.Rectangle(content.x + half + gap, bottom_y, half, button_h))


class NavDestinationButton(Widget):
  """Circular NAV icon on the driving screen; opens set/clear destination menu."""

  def __init__(self):
    super().__init__()
    self._params = Params()
    self._menu = NavDestinationMenu(self._params)
    self._font = gui_app.font(FontWeight.BOLD)
    self.set_rect(rl.Rectangle(0, 0, BTN_SIZE, BTN_SIZE))
    self.set_click_callback(self._on_click)

  def contains_point(self, mouse_pos: MousePos) -> bool:
    return bool(rl.check_collision_point_rec(rl.Vector2(mouse_pos.x, mouse_pos.y), self._rect))

  def layout_in(self, content_rect: rl.Rectangle) -> None:
    # Bottom-right: clears top-right HUD debug text; LHD DM sits bottom-left.
    x = content_rect.x + content_rect.width - BTN_SIZE - MARGIN
    y = content_rect.y + content_rect.height - BTN_SIZE - MARGIN - UI_BORDER_SIZE
    self.set_rect(rl.Rectangle(x, y, BTN_SIZE, BTN_SIZE))

  def _on_click(self):
    gui_app.push_widget(self._menu)

  def _render(self, rect: rl.Rectangle):
    cx = int(rect.x + rect.width / 2)
    cy = int(rect.y + rect.height / 2)
    radius = BTN_SIZE // 2
    bg = BG_PRESSED if self.is_pressed else BG_COLOR
    rl.draw_circle(cx, cy, radius, bg)

    active = ui_state.nav_destination_set or self._params.get("NavDestination") is not None
    color = ACTIVE_COLOR if active else INACTIVE_COLOR
    rl.draw_ring(rl.Vector2(cx, cy), radius - 6, radius - 2, 0, 360, 36, color)

    # Simple destination pin so we do not depend on LFS icon assets.
    pin_top = cy - 34
    rl.draw_circle(cx, pin_top + 18, 18, color)
    rl.draw_triangle_fan([
      rl.Vector2(cx - 16, pin_top + 28),
      rl.Vector2(cx + 16, pin_top + 28),
      rl.Vector2(cx, pin_top + 58),
    ], 3, color)
    rl.draw_circle(cx, pin_top + 18, 7, rl.Color(0, 0, 0, 220))

    label = "NAV"
    size = 28
    text_size = measure_text_cached(self._font, label, size)
    rl.draw_text_ex(
      self._font,
      label,
      rl.Vector2(cx - text_size.x / 2, cy + 42),
      size,
      0,
      color,
    )
