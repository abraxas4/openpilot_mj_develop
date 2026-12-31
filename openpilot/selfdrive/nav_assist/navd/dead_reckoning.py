"""Advance a stale GPS fix along the route using car speed.

No messaging imports. navd owns when a fix is stale (latest_gps_source's 2 s rule).
"""
from __future__ import annotations

import math

import numpy as np

from openpilot.selfdrive.navigation.route import RouteTracker, along_path, cumulative_distance

# navd tick jitter observed up to 1.665 s. A larger gap means travel is unknown.
SPEED_MAX_GAP_S = 2.5
# About 3x the longest observed stall. Error grows with distance, not time.
MAX_DISTANCE_M = 2500.0


def car_speed_sample(sm) -> tuple[float, float] | None:
  """(t_s, vEgo) from a fresh valid carState, or None. Safe on MagicMock fixtures."""
  try:
    if not (sm.updated['carState'] and sm.valid['carState']):
      return None
    t = float(sm.logMonoTime['carState']) * 1e-9
    v = sm['carState'].vEgo
    if isinstance(v, bool) or not isinstance(v, (int, float)):
      return None
    v = float(v)
    if not math.isfinite(t) or not math.isfinite(v):
      return None
    return t, v
  except (KeyError, AttributeError, TypeError, ValueError):
    return None


class RouteDeadReckoning:
  def __init__(self, max_lateral_m: float):
    self.max_lateral_m = float(max_lateral_m)
    self._geometry = None
    self._step_start = np.zeros(0)
    self._final_step_start = 0.0
    self._tracker: RouteTracker | None = None
    self._anchor: float | None = None
    self._fix_t: float | None = None
    self._traveled = 0.0
    self._speed: tuple[float, float] | None = None

  @property
  def traveled_m(self) -> float:
    return self._traveled

  def set_route(self, geometry) -> None:
    self._anchor = None
    self._traveled = 0.0
    self._fix_t = None
    self._speed = None
    self._tracker = None
    self._geometry = None
    self._step_start = np.zeros(0)
    self._final_step_start = 0.0
    if not geometry:
      return
    starts = [0.0]
    for g in geometry:
      starts.append(starts[-1] + float(cumulative_distance(g)[-1]))
    self._geometry = geometry
    self._step_start = np.asarray(starts[:-1], dtype=np.float64)
    self._final_step_start = float(starts[-2]) if len(starts) >= 2 else 0.0
    self._tracker = RouteTracker(np.concatenate(geometry))

  def on_fix(self, t, position, step_idx) -> float | None:
    corr = (self._anchor + self._traveled) if self._anchor is not None else None
    self._traveled = 0.0
    t = float(t)
    if self._speed is not None and abs(t - self._speed[0]) > SPEED_MAX_GAP_S:
      self._fix_t = self._speed[0]
    else:
      self._fix_t = t
    if self._geometry is None or step_idx is None or not (0 <= int(step_idx) < len(self._geometry)):
      self._anchor = None
      return None
    along, lateral = along_path(self._geometry[int(step_idx)], position)
    if lateral > self.max_lateral_m:
      self._anchor = None
    else:
      self._anchor = float(self._step_start[int(step_idx)] + along)
    if corr is None or self._anchor is None:
      return None
    return float(self._anchor - corr)

  def on_speed(self, t, v) -> None:
    t = float(t)
    v = max(0.0, float(v))
    if self._speed is not None and (t - self._speed[0]) > SPEED_MAX_GAP_S:
      self._anchor = None
    elif (
      self._speed is not None
      and self._anchor is not None
      and self._fix_t is not None
      and t > self._speed[0]
    ):
      t_prev, v_prev = self._speed
      start = max(t_prev, self._fix_t)
      if t > start:
        frac = (start - t_prev) / (t - t_prev)
        v_start = v_prev + frac * (v - v_prev)
        self._traveled += 0.5 * (v_start + v) * (t - start)
    self._speed = (t, v)

  def estimate(self) -> tuple[float, float, float] | None:
    if self._anchor is None or self._tracker is None:
      return None
    if self._anchor >= self._final_step_start:
      return None
    if self._traveled > MAX_DISTANCE_M:
      return None
    progress = min(self._anchor + self._traveled, self._final_step_start)
    return self._tracker.pose(progress)
