"""Optional virtual-blinker input for DesireHelper. Default matches official behaviour."""
from __future__ import annotations

from dataclasses import dataclass

from openpilot.cereal import log

LaneChangeDirection = log.LaneChangeDirection


@dataclass(frozen=True)
class LaneChangeRequest:
  """direction is the virtual blinker side. The carState view stays inside DesireHelper."""
  direction: int = LaneChangeDirection.none
  nudgeless: bool = False
  abort: bool = False
  # Real blinker stays the blinker source. This flag only skips the torque nudge.
  real_blinker_nudgeless: bool = False
  # None keeps LANE_CHANGE_SPEED_MIN. A value lowers the start speed for this request.
  min_speed: float | None = None

  def resolve(self, carstate):
    """(carstate_view, nudgeless). Real blinkers always win. The view is never published."""
    if carstate.leftBlinker or carstate.rightBlinker:
      return carstate, bool(self.real_blinker_nudgeless)
    if self.direction == LaneChangeDirection.none:
      return carstate, False
    return _VirtualBlinkerView(carstate, self.direction), self.nudgeless


NO_REQUEST = LaneChangeRequest()


class _VirtualBlinkerView:
  __slots__ = ('_cs', 'leftBlinker', 'rightBlinker')

  def __init__(self, cs, direction):
    self._cs = cs
    self.leftBlinker = direction == LaneChangeDirection.left
    self.rightBlinker = direction == LaneChangeDirection.right

  def __getattr__(self, name):
    return getattr(self._cs, name)
