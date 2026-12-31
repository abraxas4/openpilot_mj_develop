"""Optional virtual-blinker input for DesireHelper. Default matches official behaviour."""
from __future__ import annotations

import abc
from dataclasses import dataclass

from openpilot.cereal import log

LaneChangeDirection = log.LaneChangeDirection


@dataclass(frozen=True)
class LaneChangeRequest:
  """direction is the virtual blinker side. The carState view stays inside DesireHelper."""
  direction: int = LaneChangeDirection.none
  nudgeless: bool = False
  abort: bool = False

  def resolve(self, carstate):
    """(carstate_view, nudgeless). Real blinkers always win. The view is never published."""
    if self.direction == LaneChangeDirection.none or carstate.leftBlinker or carstate.rightBlinker:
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


class LaneChangeRequestSource(abc.ABC):
  @abc.abstractmethod
  def update(self, sm, model_v2, lane_change_state) -> LaneChangeRequest:
    ...
