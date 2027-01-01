"""Onroad navigation map + turn guidance for the comma 3X / tici driving screen."""
from __future__ import annotations

import itertools
import numpy as np
import raylib_nb as rl

from msgq.visionipc import VisionIpcClient
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.constants import CV
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.renderer import EGO, ROUTE_INTENSITY, SIZE
from openpilot.selfdrive.ui import UI_BORDER_SIZE
from openpilot.selfdrive.ui.onroad.cameraview import CONNECTION_RETRY_INTERVAL
from openpilot.selfdrive.nav_assist.ui.destination_button import BTN_SIZE, MARGIN
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, MousePos, TextAlignmentVertical
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.label import UnifiedLabel, gui_label

def maneuver_arrow_flip(direction: str) -> int:
  text = (direction or '').strip().lower()
  if 'uturn' in text or 'left' in text:
    return -1
  return 1


def maneuver_arrow_shape(direction: str) -> list[tuple[float, float]]:
  text = (direction or '').strip().lower()
  if text in ('straight', ''):
    return [(0, 14), (0, -12), (-6, -5), (0, -12), (6, -5)]
  flip = maneuver_arrow_flip(text)
  if 'uturn' in text:
    # Left U-turn: up the right stem, across, then down into a left-side arrow head.
    return [(-flip * 8, 14), (-flip * 8, -8), (flip * 8, -8), (flip * 8, 6),
            (flip * 3, 1), (flip * 8, 6), (flip * 13, 1)]
  return [(-flip * 9, 14), (-flip * 9, -4), (-flip * 2, -9), (flip * 9, -9),
          (flip * 3, -15), (flip * 9, -9), (flip * 3, -3)]


# Sized for the 2160x1080 3X screen: large enough to read while driving, small enough to leave
# the bottom-right NAV controls free and clear of top-right HUD debug text (BRK/TPMS).
PANEL_WIDTH = 380
PANEL_HEIGHT = 500
STALE_SECONDS = 3
MARKER_MARGIN = 18  # pixels kept below the ego so its marker stays visible
HEADER_H = 110
FOOTER_H = 56
MAP_PAD = 12
# Match hud_renderer._draw_debug_info: y = rect.y + 185, two lines at +38.
DEBUG_INFO_TOP = 185
DEBUG_INFO_LINE_H = 38
DEBUG_INFO_LINES = 2

# Recolor the model's grayscale frame for people: dim the white roads and make the grey route pop.
MAP_COLORS = np.repeat(np.round(np.arange(256) * 0.45).astype(np.uint8)[:, None], 3, axis=1)
MAP_COLORS[ROUTE_INTENSITY - 1:ROUTE_INTENSITY + 2] = (72, 235, 132)


def format_distance(meters: float) -> str:
  """m / ft under 1000 m / 300 m, km / mi beyond."""
  if ui_state.is_metric:
    return f'{round(meters / 10) * 10} m' if meters < 1000 else f'{meters / 1000:.1f} km'
  return f'{round(meters * CV.METER_TO_FOOT / 50) * 50} ft' if meters < 300 else f'{meters * CV.METER_TO_MILE:.1f} mi'


class NavigationPanel(Widget):
  """Turn instructions around the map frames mapsd publishes for the model."""

  def __init__(self):
    super().__init__()
    self._client = VisionIpcClient('mapsd', VisionStreamType.VISION_STREAM_MAP, True)
    self._last_connect = 0.0
    self._frame_time = 0.0
    self._texture = None
    self._eta_label = UnifiedLabel('', 40, FontWeight.BOLD, rl.WHITE, scroll=True)
    self._accent = rl.Color(155, 230, 185, 255)
    self._muted = rl.Color(162, 175, 185, 255)
    self.set_rect(rl.Rectangle(0, 0, PANEL_WIDTH, PANEL_HEIGHT))

  def contains_point(self, mouse_pos: MousePos) -> bool:
    if not self.is_visible:
      return False
    return bool(rl.check_collision_point_rec(rl.Vector2(mouse_pos.x, mouse_pos.y), self._rect))

  def layout_in(self, content_rect: rl.Rectangle) -> None:
    """Place above the bottom-right NAV controls, clear of top-right debug text."""
    debug_clearance = DEBUG_INFO_TOP + DEBUG_INFO_LINES * DEBUG_INFO_LINE_H + MARGIN
    nav_clearance = MARGIN + UI_BORDER_SIZE + BTN_SIZE + MARGIN
    max_h = max(220.0, content_rect.height - debug_clearance - nav_clearance)
    height = min(PANEL_HEIGHT, max_h)
    x = content_rect.x + content_rect.width - PANEL_WIDTH - MARGIN
    y = content_rect.y + content_rect.height - nav_clearance - height
    self.set_rect(rl.Rectangle(x, y, PANEL_WIDTH, height))

  def _update_state(self):
    if not self.is_visible:
      return

    if not self._client.is_connected():
      if rl.get_time() - self._last_connect < CONNECTION_RETRY_INTERVAL:
        return
      self._last_connect = rl.get_time()
      if not self._client.connect(False) or not self._client.num_buffers:
        return
      self._unload_texture()
      self._texture = rl.load_texture_from_image(rl.Image(None, SIZE, SIZE, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8))
    frame = self._client.recv(timeout_ms=0)
    if frame is not None and self._texture is not None:
      gray = np.frombuffer(frame.data, dtype=np.uint8, count=SIZE * SIZE)
      rl.update_texture(self._texture, MAP_COLORS[gray])
      # Without a usable map, mapsd publishes black frames with a zero timestamp.
      self._frame_time = rl.get_time() if self._client.timestamp_sof else 0.0

  @property
  def routing(self) -> bool:
    return bool(ui_state.sm.valid['navInstruction'] and ui_state.sm.alive['navInstruction'])

  @property
  def map_ready(self) -> bool:
    return self._texture is not None and 0 <= rl.get_time() - self._frame_time < STALE_SECONDS

  def _draw_status(self, rect: rl.Rectangle):
    """What the map is waiting on, in place of a missing/stale map frame."""
    statuses = (
      ('GPS fix', latest_gps_source(ui_state.sm) is not None),
      ('Route', self.routing),
      ('Map frames', self.map_ready),
    )
    for i, (name, ok) in enumerate(statuses):
      gui_label(rl.Rectangle(rect.x + 14, rect.y + 16 + i * 36, rect.width - 28, 32),
                f'{name}: {"yes" if ok else "no"}', 30,
                self._accent if ok else self._muted, FontWeight.MEDIUM,
                alignment_vertical=TextAlignmentVertical.TOP)

  def _draw_maneuver_arrow(self, x: float, y: float, direction: str):
    scale = 1.8
    shape = maneuver_arrow_shape(direction)
    points = [rl.Vector2(x + 40 + scale * px, y + 38 + scale * py) for px, py in shape]
    for a, b in itertools.pairwise(points):
      rl.draw_line_ex(a, b, 8, self._accent)
    for point in points:
      rl.draw_circle_v(point, 4.0, self._accent)

  def _render(self, rect: rl.Rectangle):
    x, y = rect.x, rect.y
    rl.draw_rectangle_rounded(rect, 0.06, 10, rl.Color(7, 13, 18, 230))
    rl.draw_rectangle_rounded_lines_ex(rect, 0.06, 10, 2, rl.Color(40, 55, 65, 200))

    header_h = min(HEADER_H, rect.height * 0.28)
    if self.routing:
      instruction = ui_state.sm['navInstruction']
      direction = instruction.maneuverModifier or ''
      self._draw_maneuver_arrow(x, y, direction)
      gui_label(rl.Rectangle(x + 86, y + 12, rect.width - 98, 44),
                format_distance(max(0, instruction.maneuverDistance)), 48, rl.WHITE, FontWeight.BOLD,
                alignment_vertical=TextAlignmentVertical.TOP)
      primary = (instruction.maneuverPrimaryText or '').strip()
      if not primary:
        primary = direction.replace('-', ' ').strip().title() if direction else 'Continue'
      gui_label(rl.Rectangle(x + 86, y + 58, rect.width - 98, 40), primary, 34, rl.WHITE, FontWeight.MEDIUM,
                alignment_vertical=TextAlignmentVertical.TOP)
    else:
      gui_label(rl.Rectangle(x + 16, y + 28, rect.width - 32, 40), 'Waiting for route', 36, rl.WHITE, FontWeight.BOLD,
                alignment_vertical=TextAlignmentVertical.TOP)

    footer_h = min(FOOTER_H, rect.height * 0.16)
    map_top = y + header_h
    map_bottom = y + rect.height - footer_h
    map_rect = rl.Rectangle(x + MAP_PAD, map_top, rect.width - 2 * MAP_PAD, max(0, map_bottom - map_top - 4))
    rl.draw_rectangle_rec(map_rect, rl.BLACK)
    if self._texture is not None and self.map_ready and map_rect.width > 0 and map_rect.height > 0:
      # A 1:1 crop of the model's frame, centered horizontally with the ego near the bottom.
      width, height = min(map_rect.width, SIZE), min(map_rect.height, SIZE)
      source = rl.Rectangle((SIZE - width) // 2, min(SIZE - height, max(0, EGO[1] + MARKER_MARGIN - height)), width, height)
      target = rl.Rectangle(map_rect.x + (map_rect.width - width) / 2, map_rect.y + map_rect.height - height, width, height)
      rl.draw_texture_pro(self._texture, source, target, rl.Vector2(0, 0), 0, rl.WHITE)
    else:
      self._draw_status(map_rect)

    if self.routing:
      instruction = ui_state.sm['navInstruction']
      seconds = max(0, instruction.timeRemaining)
      remaining = max(0, instruction.distanceRemaining)
      self._eta_label.set_text(f'{max(1, round(seconds / 60))} min / {format_distance(remaining)}')
      self._eta_label.render(rl.Rectangle(x + 14, y + rect.height - footer_h + 6, rect.width - 28, footer_h - 10))

  def _unload_texture(self):
    if self._texture:
      rl.unload_texture(self._texture)
      self._texture = None

  def close(self):
    self._unload_texture()
