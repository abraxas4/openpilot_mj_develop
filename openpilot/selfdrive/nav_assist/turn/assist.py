"""Low-speed navigation turn and ramp assist.

Positive curvature is a right turn, matching controlsd:
drive 00000400, a right turn, logged negative steering angle and positive
measured curvature. This module returns a curvature only. It never commands
blinkers and it never pulls the car sideways toward the route line.

The assist follows the route's own bend. Curvature is sampled at the true
lookahead on a 1 m resampled polyline. At or below 12 km/h the full vehicle
curvature allowance is available, easing back to the normal blend by 18 km/h.
The driver keeps the wheel: same-direction driver input is never opposed.
"""
from __future__ import annotations

import bisect
import math
import time
from dataclasses import dataclass

import numpy as np

from openpilot.common.realtime import DT_CTRL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.common.gps import fresh_gps_external_first as fresh_gps
from openpilot.selfdrive.nav_assist.common.maneuver import hint_direction, is_lane_change_maneuver, turn_direction
from openpilot.selfdrive.navigation.route import local_meters, nearest_segment

DS = 1.0
HEADING_HALF_M = 5.0
CURV_HALF_M = 5.0
K_FEATURE = 0.010
FEATURE_GAP_M = 8.0
DPSI_MIN_DEG = 12.0
RIGHT_TURN_SHIFT_M = 0.0
KAPPA_VEHICLE_MAX = 0.22
NAV_BLEND = 0.85
NAV_MODEL_OPPOSE = 0.05
GPS_LATENCY_S = 0.2
GPS_MAX_AGE_S = 1.5
GPS_ACC_MAX_M = 25.0
XTRACK_OFF_M = 15.0
XTRACK_ON_M = 10.0
BEARING_OFF_DEG = 50.0
BEARING_ON_DEG = 30.0
DR_MAX_M = 100.0
SNAP_M = 25.0
MAX_BACK_M = 5.0
T_INTENT_ON = 80.0
T_INTENT_OFF = 40.0
T_CANCEL = 120.0
INTENT_ON_S = 0.1
INTENT_OFF_S = 0.3
CANCEL_S = 0.5
RAMP_UP_S = 0.5
RAMP_DOWN_S = 0.3
PARAM_CACHE_FRAMES = 100
ROUTE_CHUNK = 256
BUILD_BUDGET_S = 0.00045
DEDUPE_CHUNK = 512
SAMPLE_CHUNK = 800
FEATURE_CHUNK = 800
MERGE_CHUNK = 256
PACK_CHUNK = 800
COARSE_STEP = 20
COARSE_SCAN = 256
COARSE_CANDIDATES = 16
CANDIDATE_SLACK_M = 15.0
REFINE_HALF_M = 30.0
HEADING_AGREE_DEG = 50.0
HEADING_MATCH_MIN_MS = 2.0
OPPOSITE_TANGENT_DEG = 90.0
OFF_ROUTE_RESEARCH = 3
RESEARCH_BACKOFF_S = 2.0
RESEARCH_BACKOFF_MAX_S = 8.0
WINDOW_AHEAD_M = 3000.0
WINDOW_BEHIND_M = 200.0
WINDOW_READY_CYCLES = 100
FULL_READY_CYCLES = 1000
HEADING_SCALE_LAG_RAD = 0.02
MAX_CYCLE_WORK = 8000
MAX_CYCLE_WORK_PEAK = 10000  # one slice may finish after the cap is reached
V_ASSIST_MIN = 0.5
K_FB_MAX = 0.05
K_DRV_BAND = 0.05
LOW_SPEED_FULL_KPH = 12.0
LOW_SPEED_BLEND_KPH = 18.0
LOW_SPEED_SCALE = 1.18
GUARD_KPH = 25.0
PASSED_INSTRUCTION_M = -3.0
NAV_CONFIRM_BEFORE_M = 25.0
NAV_CONFIRM_AFTER_M = 15.0
RAMP_LOOP_DPSI_DEG = 60.0
RAMP_LOOP_K_IN = 0.004
NEW_ENGAGE_FRAC = 0.25
NEW_ENGAGE_ACCEL = 2.7
FEATURE_TAIL_M = 10.0
EXIT_TAIL_M = 2.0
EXIT_HEADING_RAD = math.radians(2.0)
FEATURE_HANDOVER_M = 10.0
EXIT_K_IN = 0.005
EXIT_FADE_S = 0.15
MODEL_TURNED_K = 0.03
COMMIT_TORQUE = 150.0
COMMIT_HOLD_S = 0.2
INTENT_MAX_KPH = 35.0
NAV_INHERIT_GAP_M = 20.0
NAV_POINT_KEEP_M = 60.0
NAV_POINT_REACHED_M = 10.0
# The map corner lies on the road centre line, often ahead of or beside the path of the car's own lane.
# Above walking pace the camera decides where the turn is. The map only strengthens what it sees.
_VISION_KPH = np.array([12.0, 15.0, 18.0, 22.0])
_VISION_MARGIN = np.array([0.22, 0.015, 0.008, 0.005])
_VISION_OPPOSE = np.array([0.05, 0.03, 0.01, 0.005])
VISION_GAIN = 1.3
VISION_TURN_K = 0.02
BLIND_SEEN_K = 0.008  # the camera shows essentially no turn yet
PLAN_AHEAD_S = 3.0
PLAN_TURN_DEG = 8.0  # the camera's own path already bends this much within PLAN_AHEAD_S
BLIND_CORNER_DEG = 35.0  # a smaller bend on the map can be a lane offset, not a corner
OPPOSE_MEAN_K = 0.001  # of the camera curvature averaged over OPPOSE_MEAN_S, so frame noise does not count
OPPOSE_MEAN_S = 0.2
BLIND_END_K = 0.008  # held this long, the camera has the corner and the map never leads it again
BLIND_END_S = 0.2
BLIND_OPPOSE_K = 0.004
SEEN_NO_ADD_KPH = 15.0
VISION_RESUME_K = 0.015
VISION_DONE_KPH = 18.0
COMMIT_MARGIN = 0.05  # the driver is turning in too
HEADING_LEAD_MIN_DEG = 10.0  # below this it is GPS and map noise
# A corner the camera never saw: the map may lead once the car is this far behind the route heading.
_BLIND_LAG_DEG = np.array([10.0, 25.0])
_BLIND_KPH = np.array([14.0, 16.0])
_BLIND_MAX = np.array([0.22, 0.085])  # enough for a 12 m radius; more only steers further when the map is early

_A_ALLOW_KPH = np.array([0.0, 20.0, 40.0, 60.0, 80.0])
_A_ALLOW = np.array([4.0, 4.0, 3.5, 3.0, 2.5])
_W_SPEED_KPH = np.array([0.0, 40.0, 60.0, 75.0])
_W_SPEED = np.array([1.0, 1.0, 0.6, 0.0])


def curvature_allowance(v_ego: float) -> float:
  v = max(float(v_ego), 1.0)
  accel = float(np.interp(v * 3.6, _A_ALLOW_KPH, _A_ALLOW))
  return float(min(KAPPA_VEHICLE_MAX, accel / (v * v)))


def speed_weight(v_ego: float) -> float:
  return float(np.interp(float(v_ego) * 3.6, _W_SPEED_KPH, _W_SPEED))


def low_speed_blend(v_ego: float) -> float:
  """1.0 at or below 12 km/h, NAV_BLEND at or above 18 km/h."""
  kph = float(v_ego) * 3.6
  if kph <= LOW_SPEED_FULL_KPH:
    return 1.0
  if kph >= LOW_SPEED_BLEND_KPH:
    return NAV_BLEND
  t = (kph - LOW_SPEED_FULL_KPH) / (LOW_SPEED_BLEND_KPH - LOW_SPEED_FULL_KPH)
  return 1.0 + t * (NAV_BLEND - 1.0)


def low_speed_scale(v_ego: float) -> float:
  """1.18 at or below 12 km/h, 1.0 at or above 18 km/h."""
  kph = float(v_ego) * 3.6
  if kph <= LOW_SPEED_FULL_KPH:
    return LOW_SPEED_SCALE
  if kph >= LOW_SPEED_BLEND_KPH:
    return 1.0
  t = (kph - LOW_SPEED_FULL_KPH) / (LOW_SPEED_BLEND_KPH - LOW_SPEED_FULL_KPH)
  return LOW_SPEED_SCALE + t * (1.0 - LOW_SPEED_SCALE)


def lookahead_m(v_ego: float, lat_delay: float, lead_s: float = 0.3, cap_m: float = 15.0) -> float:
  return float(np.clip(float(v_ego) * (float(lat_delay) + float(lead_s)), 2.0, float(cap_m)))


def entry_lookahead_m(v_ego: float, lat_delay: float, nav_confirmed: bool) -> float:
  """Longer lead only after the same-direction nav turn is confirmed."""
  if not nav_confirmed:
    return lookahead_m(v_ego, lat_delay)
  lead = float(np.interp(float(v_ego) * 3.6, [20.0, GUARD_KPH], [0.3, 0.65]))
  return lookahead_m(v_ego, lat_delay, lead, 18.0)


def above_guard_speed(v_ego: float) -> bool:
  return float(v_ego) * 3.6 > GUARD_KPH


def instruction_passed(distance_m: float) -> bool:
  return float(distance_m) < PASSED_INSTRUCTION_M


def instruction_distance_m(CS, sm) -> float | None:
  try:
    dist = float(sm['navInstruction'].maneuverDistance)
  except (KeyError, TypeError, AttributeError, ValueError):
    return None
  try:
    now = int(sm.logMonoTime['carState']) * 1e-9
    sent = int(sm.logMonoTime['navInstruction']) * 1e-9
    dist -= float(CS.vEgo) * max(0.0, now - sent)
  except (KeyError, TypeError, AttributeError, ValueError):
    pass
  return dist


def ramp_loop_allows(dpsi: float, sign: int, k_in: float) -> bool:
  return abs(math.degrees(float(dpsi))) >= RAMP_LOOP_DPSI_DEG and int(sign) * float(k_in) >= RAMP_LOOP_K_IN


def feature_peak_kappa(profile: RouteCurvatureProfile, start: float, end: float) -> float:
  if len(profile.s) == 0:
    return 0.0
  i0 = int(np.searchsorted(profile.s, float(start), side='left'))
  i1 = int(np.searchsorted(profile.s, float(end), side='right'))
  if i0 >= i1:
    return 0.0
  return float(np.max(np.abs(profile.kappa[i0:i1])))


def new_engagement_floor(v_ego: float, peak_kappa: float) -> float:
  v = max(float(v_ego), 0.1)
  return NEW_ENGAGE_FRAC * min(float(peak_kappa), NEW_ENGAGE_ACCEL / (v * v))


def heading_taper_scale(v_ego: float, sign: int, heading_err: float) -> float:
  """Full low-speed scale while the car lags the route, tapering to 1.0 as heading catches up."""
  base = low_speed_scale(v_ego)
  lag = float(sign) * float(heading_err)
  if lag <= 0.0 or base <= 1.0:
    return 1.0
  if lag >= HEADING_SCALE_LAG_RAD:
    return base
  return 1.0 + (lag / HEADING_SCALE_LAG_RAD) * (base - 1.0)


def _wrap_deg(delta: float) -> float:
  return (delta + 180.0) % 360.0 - 180.0


_CYCLE_WORK = 0


def reset_cycle_work() -> None:
  global _CYCLE_WORK
  _CYCLE_WORK = 0


def note_work(units: int) -> None:
  global _CYCLE_WORK
  _CYCLE_WORK += max(0, int(units))


def cycle_work() -> int:
  return _CYCLE_WORK


def _finite(value) -> bool:
  try:
    return math.isfinite(float(value))
  except (TypeError, ValueError):
    return False


class RouteCurvatureProfile:
  def __init__(self):
    self.x = np.zeros(0)
    self.y = np.zeros(0)
    self.s = np.zeros(0)
    self.psi = np.zeros(0)
    self.kappa = np.zeros(0)
    self.features: list[tuple[float, float, int, float]] = []
    self.feature_ends = np.zeros(0)
    self.coarse_s = np.zeros(0)
    self.coarse_x = np.zeros(0)
    self.coarse_y = np.zeros(0)
    self.origin = (0.0, 0.0)
    self.ready = False
    self.complete = False
    self.built_lo = 0.0
    self.built_hi = 0.0

  @classmethod
  def from_local_xy(cls, x, y) -> RouteCurvatureProfile:
    profile = cls()
    profile._build(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return profile

  def _build(self, x: np.ndarray, y: np.ndarray) -> None:
    builder = _ProfileBuilder(x, y)
    while not builder.done:
      reset_cycle_work()
      builder.step(1.0)
    if builder.profile is not None:
      self.s = builder.profile.s
      self.x = builder.profile.x
      self.y = builder.profile.y
      self.psi = builder.profile.psi
      self.kappa = builder.profile.kappa
      self.features = builder.profile.features
      self.feature_ends = builder.profile.feature_ends
      self.coarse_s = builder.profile.coarse_s
      self.coarse_x = builder.profile.coarse_x
      self.coarse_y = builder.profile.coarse_y
      self.ready = builder.profile.ready
      self.complete = builder.profile.complete
      self.built_lo = builder.profile.built_lo
      self.built_hi = builder.profile.built_hi

  def _heading(self) -> np.ndarray:
    return _heading_array(self.s, self.x, self.y)

  def _curvature(self) -> np.ndarray:
    return _curvature_array(self.s, self.psi)

  def _features(self) -> list[tuple[float, float, int, float]]:
    active = np.abs(self.kappa) >= K_FEATURE
    raw = []
    i = 0
    n = len(self.s)
    while i < n:
      if not active[i]:
        i += 1
        continue
      sign = 1 if self.kappa[i] > 0 else -1
      j = i
      while j + 1 < n and active[j + 1] and (1 if self.kappa[j + 1] > 0 else -1) == sign:
        j += 1
      raw.append([float(self.s[i]), float(self.s[j]), sign])
      i = j + 1
    merged = []
    for start, end, sign in raw:
      if merged and sign == merged[-1][2] and start - merged[-1][1] < FEATURE_GAP_M:
        merged[-1][1] = end
      else:
        merged.append([start, end, sign])
    features = []
    for start, end, sign in merged:
      dpsi = float(np.interp(end, self.s, self.psi) - np.interp(start, self.s, self.psi))
      if abs(math.degrees(dpsi)) < DPSI_MIN_DEG:
        continue
      if sign > 0 and RIGHT_TURN_SHIFT_M:
        start = max(0.0, start - RIGHT_TURN_SHIFT_M)
      features.append((start, end, sign, dpsi))
    return features

  def kappa_at(self, s: float) -> float:
    if not self.ready:
      return 0.0
    return float(np.interp(s, self.s, self.kappa))

  def psi_at(self, s: float) -> float:
    if not self.ready:
      return 0.0
    return float(np.interp(s, self.s, self.psi))

  def project(self, point, s_lo: float, s_hi: float) -> tuple[float, float]:
    if not self.ready or len(self.s) < 2:
      return 0.0, 1e9
    base = float(self.s[0])
    lo = int(np.clip(math.floor((s_lo - base) / DS), 0, len(self.s) - 2))
    hi = int(np.clip(math.ceil((s_hi - base) / DS), lo + 1, len(self.s) - 1))
    starts = np.c_[self.x[lo:hi], self.y[lo:hi]]
    ends = np.c_[self.x[lo + 1:hi + 1], self.y[lo + 1:hi + 1]]
    idx, frac, dist = nearest_segment(starts, ends, np.asarray(point, dtype=np.float64))
    note_work(max(1, hi - lo))
    return float(self.s[lo + idx] + frac * DS), float(dist)

  def coarse_window(self, point) -> tuple[float, float]:
    """Nearest coarse sample, then a short local window. Does not scan the full route."""
    if len(self.coarse_s) == 0:
      return 0.0, min(REFINE_HALF_M, float(self.s[-1]) if len(self.s) else 0.0)
    dx = self.coarse_x - float(point[0])
    dy = self.coarse_y - float(point[1])
    note_work(len(self.coarse_s))
    i = int(np.argmin(dx * dx + dy * dy))
    s_best = float(self.coarse_s[i])
    return max(0.0, s_best - REFINE_HALF_M), s_best + REFINE_HALF_M

  def xy_at(self, s: float) -> tuple[float, float]:
    return float(np.interp(s, self.s, self.x)), float(np.interp(s, self.s, self.y))


def _heading_array(s, x, y) -> np.ndarray:
  s0 = np.maximum(0.0, s - HEADING_HALF_M)
  s1 = np.minimum(float(s[-1]), s + HEADING_HALF_M)
  x0 = np.interp(s0, s, x)
  y0 = np.interp(s0, s, y)
  x1 = np.interp(s1, s, x)
  y1 = np.interp(s1, s, y)
  psi = np.arctan2(x1 - x0, y1 - y0)
  # End chords are clipped, so use the local tangent there.
  psi[0] = math.atan2(float(x[1] - x[0]), float(y[1] - y[0]))
  psi[-1] = math.atan2(float(x[-1] - x[-2]), float(y[-1] - y[-2]))
  return np.unwrap(psi)


def _curvature_array(s, psi) -> np.ndarray:
  s0 = np.maximum(0.0, s - CURV_HALF_M)
  s1 = np.minimum(float(s[-1]), s + CURV_HALF_M)
  span = np.maximum(s1 - s0, 1e-3)
  return (np.interp(s1, s, psi) - np.interp(s0, s, psi)) / span


class _ProfileBuilder:
  """Builds a curvature profile in bounded slices so one control cycle stays short."""

  def __init__(self, x, y, s_offset: float = 0.0):
    # Keep the caller's sequences. Copying a long route into arrays in one cycle is too slow.
    self.x_in = x
    self.y_in = y
    self.s_offset = float(s_offset)
    self.cursor = 1
    n_in = len(self.x_in)
    self.keep_x = np.empty(n_in, dtype=np.float64)
    self.keep_y = np.empty(n_in, dtype=np.float64)
    self.keep_n = 0
    if n_in:
      self.keep_x[0] = float(self.x_in[0])
      self.keep_y[0] = float(self.y_in[0])
      self.keep_n = 1
    self.stage = 'dedupe'
    self.profile = None
    self.done = len(self.x_in) < 2
    self._sample_i = 0
    self._raw_prev = None
    self._psi_prev = None
    self._feat_i = 0
    self._feat_raw = []
    self._feat_run = None
    self._feat_start = np.empty(0)
    self._feat_stop = np.empty(0)
    self._feat_sign = np.empty(0, dtype=np.int8)
    self._feat_count = 0
    self._pack_i = 0
    self._len_i = 1
    self._coarse_n = 0
    self._run_s = 0.0
    self._feature_ends = []

  def step(self, budget_s: float) -> None:
    if self.done:
      return
    deadline = time.perf_counter() + max(float(budget_s), 0.0)
    try:
      # Several slices may run, but the cycle stops at the time and work budgets.
      while not self.done and time.perf_counter() < deadline and cycle_work() < MAX_CYCLE_WORK:
        if self.stage == 'dedupe':
          self._dedupe_slice()
        elif self.stage == 'resample':
          self._resample_slice()
        elif self.stage == 'heading':
          self._heading_slice()
        elif self.stage == 'curvature':
          self._curvature_slice()
        elif self.stage == 'pack':
          self._pack_slice()
        elif self.stage == 'lengths':
          self._lengths_slice()
        elif self.stage == 'stamps':
          self._stamps_slice()
        elif self.stage == 'coarse':
          self._coarse_slice()
        elif self.stage == 'features':
          self._features_slice()
        elif self.stage == 'merge':
          self._merge_slice()
        elif self.stage == 'dpsi':
          self._dpsi_slice()
        else:
          self.done = True
    except (ValueError, FloatingPointError, OverflowError):
      self.profile = None
      self.done = True

  def _dedupe_slice(self) -> None:
    n = len(self.x_in)
    end = min(n, self.cursor + DEDUPE_CHUNK)
    for i in range(self.cursor, end):
      x = float(self.x_in[i])
      y = float(self.y_in[i])
      if math.hypot(x - self.keep_x[self.keep_n - 1], y - self.keep_y[self.keep_n - 1]) >= 1.0:
        self.keep_x[self.keep_n] = x
        self.keep_y[self.keep_n] = y
        self.keep_n += 1
    note_work(end - self.cursor)
    self.cursor = end
    if self.cursor >= n:
      self._pack_i = 0
      self.stage = 'pack'

  def _pack_slice(self) -> None:
    n = self.keep_n
    if n < 2:
      self.done = True
      return
    if self._pack_i == 0:
      self._px = np.empty(n)
      self._py = np.empty(n)
    end = min(n, self._pack_i + PACK_CHUNK)
    self._px[self._pack_i:end] = self.keep_x[self._pack_i:end]
    self._py[self._pack_i:end] = self.keep_y[self._pack_i:end]
    note_work(end - self._pack_i)
    self._pack_i = end
    if self._pack_i >= n:
      self._len_i = 1
      self._raw_s = np.empty(n)
      self._raw_s[0] = 0.0
      self._run_s = 0.0
      self.stage = 'lengths'

  def _lengths_slice(self) -> None:
    n = len(self._px)
    end = min(n, self._len_i + PACK_CHUNK)
    seg = np.hypot(np.diff(self._px[self._len_i - 1:end]), np.diff(self._py[self._len_i - 1:end]))
    if len(seg):
      self._raw_s[self._len_i:end] = self._run_s + np.cumsum(seg)
      self._run_s = float(self._raw_s[end - 1])
      self._len_i = end
    note_work(len(seg))
    if self._len_i >= n:
      self._begin_resample()

  def _begin_resample(self) -> None:
    total = float(self._raw_s[-1])
    if not math.isfinite(total) or total < 2.0:
      self.done = True
      return
    count = int(math.floor((total + 0.5 * DS) / DS)) + 1
    profile = RouteCurvatureProfile()
    profile.s = np.empty(count)
    profile.x = np.empty(count)
    profile.y = np.empty(count)
    profile.psi = np.empty(count)
    profile.kappa = np.empty(count)
    self.profile = profile
    self._sample_n = count
    self._sample_i = 0
    self.stage = 'stamps'

  def _stamps_slice(self) -> None:
    end = min(self._sample_n, self._sample_i + SAMPLE_CHUNK)
    self.profile.s[self._sample_i:end] = self.s_offset + np.arange(self._sample_i, end, dtype=np.float64) * DS
    # Last sample must land on the route end, matching the previous arange grid.
    if end == self._sample_n:
      self.profile.s[-1] = min(float(self.profile.s[-1]), self.s_offset + float(self._raw_s[-1]))
    note_work(end - self._sample_i)
    self._sample_i = end
    if self._sample_i >= self._sample_n:
      self._sample_i = 0
      self.stage = 'resample'

  def _resample_slice(self) -> None:
    n = len(self.profile.s)
    end = min(n, self._sample_i + SAMPLE_CHUNK)
    sl = slice(self._sample_i, end)
    samples = self.profile.s[sl] - self.s_offset
    self.profile.x[sl] = np.interp(samples, self._raw_s, self._px)
    self.profile.y[sl] = np.interp(samples, self._raw_s, self._py)
    note_work(end - self._sample_i)
    self._sample_i = end
    if self._sample_i >= n:
      self._sample_i = 0
      self.stage = 'heading'

  def _heading_slice(self) -> None:
    profile = self.profile
    n = len(profile.s)
    end = min(n, self._sample_i + SAMPLE_CHUNK)
    s = profile.s[self._sample_i:end]
    s0 = np.maximum(float(profile.s[0]), s - HEADING_HALF_M)
    s1 = np.minimum(float(profile.s[-1]), s + HEADING_HALF_M)
    x0 = np.interp(s0, profile.s, profile.x)
    y0 = np.interp(s0, profile.s, profile.y)
    x1 = np.interp(s1, profile.s, profile.x)
    y1 = np.interp(s1, profile.s, profile.y)
    raw = np.arctan2(x1 - x0, y1 - y0)
    if self._sample_i == 0:
      raw[0] = math.atan2(float(profile.x[1] - profile.x[0]), float(profile.y[1] - profile.y[0]))
    if end == n:
      raw[-1] = math.atan2(float(profile.x[-1] - profile.x[-2]), float(profile.y[-1] - profile.y[-2]))
    if self._raw_prev is None:
      out = np.unwrap(raw)
    else:
      deltas = np.diff(np.concatenate(([self._raw_prev], raw)))
      deltas = (deltas + math.pi) % (2.0 * math.pi) - math.pi
      out = self._psi_prev + np.cumsum(deltas)
    self._raw_prev = float(raw[-1])
    self._psi_prev = float(out[-1])
    profile.psi[self._sample_i:end] = out
    note_work(end - self._sample_i)
    self._sample_i = end
    if self._sample_i >= n:
      self._sample_i = 0
      self.stage = 'curvature'

  def _curvature_slice(self) -> None:
    profile = self.profile
    n = len(profile.s)
    end = min(n, self._sample_i + SAMPLE_CHUNK)
    s = profile.s[self._sample_i:end]
    s0 = np.maximum(float(profile.s[0]), s - CURV_HALF_M)
    s1 = np.minimum(float(profile.s[-1]), s + CURV_HALF_M)
    span = np.maximum(s1 - s0, 1e-3)
    profile.kappa[self._sample_i:end] = (np.interp(s1, profile.s, profile.psi) - np.interp(s0, profile.s, profile.psi)) / span
    note_work(end - self._sample_i)
    self._sample_i = end
    if self._sample_i >= n:
      self._sample_i = 0
      self.stage = 'coarse'

  def _features_slice(self) -> None:
    profile = self.profile
    n = len(profile.s)
    end = min(n, self._feat_i + FEATURE_CHUNK)
    kappa = profile.kappa[self._feat_i:end]
    active = np.abs(kappa) >= K_FEATURE
    signs = np.where(kappa > 0.0, 1, -1)
    for offset in range(end - self._feat_i):
      i = self._feat_i + offset
      if not bool(active[offset]):
        if self._feat_run is not None:
          self._feat_raw.append(self._feat_run)
          self._feat_run = None
        continue
      sign = int(signs[offset])
      s_i = float(profile.s[i])
      if self._feat_run is None:
        self._feat_run = [s_i, s_i, sign]
      elif self._feat_run[2] == sign:
        self._feat_run[1] = s_i
      else:
        self._feat_raw.append(self._feat_run)
        self._feat_run = [s_i, s_i, sign]
    note_work(end - self._feat_i)
    self._feat_i = end
    if self._feat_i < n:
      return
    if self._feat_run is not None:
      self._feat_raw.append(self._feat_run)
      self._feat_run = None
    self._merge_i = 0
    self._merged = []
    self.stage = 'merge'

  def _coarse_slice(self) -> None:
    profile = self.profile
    if self._sample_i == 0:
      span = max(0.0, float(profile.s[-1]) - float(profile.s[0]))
      count = int(math.floor(span / COARSE_STEP)) + 1
      profile.coarse_s = np.empty(count)
      profile.coarse_x = np.empty(count)
      profile.coarse_y = np.empty(count)
      self._coarse_n = count
    end = min(self._coarse_n, self._sample_i + COARSE_SCAN)
    idx = np.arange(self._sample_i, end)
    ss = np.minimum(float(profile.s[0]) + idx * COARSE_STEP, float(profile.s[-1]))
    profile.coarse_s[self._sample_i:end] = ss
    profile.coarse_x[self._sample_i:end] = np.interp(ss, profile.s, profile.x)
    profile.coarse_y[self._sample_i:end] = np.interp(ss, profile.s, profile.y)
    note_work(end - self._sample_i)
    self._sample_i = end
    if self._sample_i >= self._coarse_n:
      self._feat_i = 0
      self._feat_raw = []
      self._feat_run = None
      self.stage = 'features'

  def _merge_slice(self) -> None:
    n = len(self._feat_raw)
    end = min(n, self._merge_i + MERGE_CHUNK)
    for start, stop, sign in self._feat_raw[self._merge_i:end]:
      if self._merged and sign == self._merged[-1][2] and start - self._merged[-1][1] < FEATURE_GAP_M:
        self._merged[-1][1] = stop
      else:
        self._merged.append([start, stop, sign])
    note_work(max(1, end - self._merge_i))
    self._merge_i = end
    if self._merge_i >= n:
      self._dpsi_i = 0
      self._features_out = []
      self._feature_ends = []
      self.stage = 'dpsi'

  def _dpsi_slice(self) -> None:
    profile = self.profile
    n = len(self._merged)
    end = min(n, self._dpsi_i + MERGE_CHUNK)
    if end > self._dpsi_i:
      starts = np.array([row[0] for row in self._merged[self._dpsi_i:end]])
      stops = np.array([row[1] for row in self._merged[self._dpsi_i:end]])
      dpsis = np.interp(stops, profile.s, profile.psi) - np.interp(starts, profile.s, profile.psi)
      for (start, stop, sign), dpsi in zip(self._merged[self._dpsi_i:end], dpsis, strict=False):
        if abs(math.degrees(float(dpsi))) < DPSI_MIN_DEG:
          continue
        if sign > 0 and RIGHT_TURN_SHIFT_M:
          start = max(0.0, start - RIGHT_TURN_SHIFT_M)
        self._features_out.append((start, stop, sign, float(dpsi)))
        self._feature_ends.append(float(stop))
    note_work(max(1, end - self._dpsi_i))
    self._dpsi_i = end
    if self._dpsi_i >= n:
      profile.features = self._features_out
      profile.feature_ends = np.asarray(self._feature_ends, dtype=np.float64) if self._feature_ends else np.zeros(0)
      profile.ready = True
      profile.complete = True
      profile.built_lo = float(profile.s[0]) if len(profile.s) else 0.0
      profile.built_hi = float(profile.s[-1]) if len(profile.s) else 0.0
      self.done = True


class AlongTrackEstimator:
  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.s_est = 0.0
    self.dr_since_fix = 0.0
    self.xtrack = 0.0
    self.on_route = False
    self._off_count = 0
    self._on_count = 0
    self._have_fix = False
    self._last_fix_mono = None
    self.available = False
    self.search_pending = False
    self._scan_i = 0
    self._scan_best_i = 0
    self._scan_best_d = 1e18
    self._scan_cands = []
    self._scan_buckets = {}
    self._pending_fix = None
    self._pending_sent = None
    self._fresh_route = True
    self._heading_ambiguous = False
    self._research_backoff_s = RESEARCH_BACKOFF_S
    self._next_research_mono = 0.0
    self._now_mono = 0.0

  def predict(self, v_ego: float) -> None:
    step = max(float(v_ego), 0.0) * DT_CTRL
    self.s_est += step
    self.dr_since_fix += step
    if self.search_pending or self.dr_since_fix > DR_MAX_M:
      self.available = False

  def correct(self, profile: RouteCurvatureProfile, fix_xy, bearing_deg, speed: float,
              bearing_acc_deg, t_now: float, t_fix: float, full_search: bool) -> None:
    if not profile.ready:
      return
    self._now_mono = float(t_now)
    want_search = full_search or not self._have_fix
    if self._heading_ambiguous and self._heading_usable(bearing_deg, speed, bearing_acc_deg):
      want_search = True
    if want_search and float(t_now) < self._next_research_mono and not self.search_pending:
      want_search = False
    if want_search:
      if not self._advance_coarse(profile, fix_xy):
        self.search_pending = True
        self.available = False
        self._pending_fix = (fix_xy, bearing_deg, speed, bearing_acc_deg, t_now, t_fix)
        return
      s_fix, xtrack = self._choose_match(profile, fix_xy, bearing_deg, speed, bearing_acc_deg)
      self._clear_search()
    else:
      s_lo, s_hi = self.s_est - 15.0, self.s_est + 30.0
      s_fix, xtrack = profile.project(fix_xy, s_lo, s_hi)
    latency = max(0.0, float(t_now) - float(t_fix)) + GPS_LATENCY_S
    s_fix_now = s_fix + max(float(speed), 0.0) * latency
    innovation = s_fix_now - self.s_est
    if abs(innovation) > SNAP_M or not self._have_fix:
      self.s_est = s_fix_now
    else:
      gain = 0.2 if self._in_feature(profile) else 0.5
      step = gain * innovation
      if step < -MAX_BACK_M:
        step = -MAX_BACK_M
      self.s_est += step
    self.s_est = float(np.clip(self.s_est, 0.0, float(profile.s[-1])))
    self.xtrack = xtrack
    self.dr_since_fix = 0.0
    self._have_fix = True
    heading_err = None
    if bearing_deg is not None and _finite(bearing_deg) and speed >= HEADING_MATCH_MIN_MS:
      if bearing_acc_deg is None or not _finite(bearing_acc_deg) or float(bearing_acc_deg) < 20.0:
        tangent = math.degrees(profile.psi_at(self.s_est)) % 360.0
        heading_err = abs(_wrap_deg(float(bearing_deg) - tangent))
    off = xtrack > XTRACK_OFF_M or (heading_err is not None and heading_err > BEARING_OFF_DEG)
    on = xtrack < XTRACK_ON_M and (heading_err is None or heading_err < BEARING_ON_DEG)
    if off:
      self._off_count += 1
      self._on_count = 0
      if self._off_count >= 2:
        self.on_route = False
      if self._off_count >= OFF_ROUTE_RESEARCH:
        # A bad branch match must not pin the rest of the route. Search again, then back off.
        self._have_fix = False
        self.on_route = False
        self._fresh_route = False
        self._next_research_mono = self._now_mono + self._research_backoff_s
        self._research_backoff_s = min(RESEARCH_BACKOFF_MAX_S, self._research_backoff_s * 2.0)
    elif on:
      self._on_count += 1
      self._off_count = 0
      if self._on_count >= 2:
        self.on_route = True
        self._fresh_route = False
        self._research_backoff_s = RESEARCH_BACKOFF_S
        self._next_research_mono = 0.0
    self.available = (
      (not self.search_pending) and (not self._heading_ambiguous) and self.on_route and self.dr_since_fix <= DR_MAX_M
    )

  def _clear_search(self) -> None:
    self.search_pending = False
    self._pending_fix = None
    self._scan_i = 0
    self._scan_best_i = 0
    self._scan_best_d = 1e18
    self._scan_cands = []

  def _advance_coarse(self, profile: RouteCurvatureProfile, fix_xy) -> bool:
    n = len(profile.coarse_s)
    if n == 0:
      self._scan_best_i = 0
      self._scan_cands = []
      return True
    if self._scan_i == 0:
      self._scan_cands = []
      self._scan_buckets = {}
      self._scan_best_d = 1e18
      self._scan_best_i = 0
    end = min(n, self._scan_i + COARSE_SCAN)
    dx = profile.coarse_x[self._scan_i:end] - float(fix_xy[0])
    dy = profile.coarse_y[self._scan_i:end] - float(fix_xy[1])
    d2 = dx * dx + dy * dy
    note_work(end - self._scan_i)
    # Keep the nearest sample in each 100 m bucket so a parallel branch is not
    # dropped just because the closer branch has many nearby samples.
    for local_i, dist2 in enumerate(d2):
      index = self._scan_i + local_i
      bucket = index // 5
      prev = self._scan_buckets.get(bucket)
      if prev is None or float(dist2) < prev[0]:
        self._scan_buckets[bucket] = (float(dist2), index)
      if float(dist2) < self._scan_best_d:
        self._scan_best_d = float(dist2)
        self._scan_best_i = index
    self._scan_i = end
    if self._scan_i < n:
      return False
    self._scan_i = 0
    return True

  def _note_candidate(self, index: int, dist2: float) -> None:
    if dist2 < self._scan_best_d:
      self._scan_best_d = dist2
      self._scan_best_i = index
    cands = self._scan_cands
    if len(cands) < COARSE_CANDIDATES:
      cands.append((dist2, index))
      return
    worst_i = max(range(len(cands)), key=lambda i: cands[i][0])
    if dist2 < cands[worst_i][0]:
      cands[worst_i] = (dist2, index)

  def _choose_match(self, profile: RouteCurvatureProfile, fix_xy, bearing_deg, speed, bearing_acc_deg):
    if len(profile.coarse_s) == 0:
      return profile.project(fix_xy, 0.0, min(float(profile.s[-1]), 2.0 * REFINE_HALF_M))
    slack2 = (math.sqrt(max(self._scan_best_d, 0.0)) + CANDIDATE_SLACK_M) ** 2
    indexes = [idx for dist2, idx in self._scan_buckets.values() if dist2 <= slack2]
    if self._scan_best_i not in indexes:
      indexes.append(self._scan_best_i)
    heading_known = self._heading_usable(bearing_deg, speed, bearing_acc_deg)
    refined = []
    for idx in indexes:
      s_best = float(profile.coarse_s[idx])
      s_lo, s_hi = max(0.0, s_best - REFINE_HALF_M), s_best + REFINE_HALF_M
      s_fix, xtrack = profile.project(fix_xy, s_lo, s_hi)
      heading_err = self._heading_error(profile, s_fix, bearing_deg) if heading_known else None
      refined.append((s_fix, xtrack, heading_err))
    agreed = [row for row in refined if row[2] is None or row[2] <= HEADING_AGREE_DEG]
    pool = agreed or refined
    self._heading_ambiguous = False
    if heading_known and not agreed:
      # A usable heading that matches no nearby leg must not pick a side.
      self._heading_ambiguous = True
    elif not heading_known:
      tangents = [math.degrees(profile.psi_at(row[0])) % 360.0 for row in pool]
      for i, a in enumerate(tangents):
        for b in tangents[i + 1:]:
          if abs(_wrap_deg(a - b)) > OPPOSITE_TANGENT_DEG:
            self._heading_ambiguous = True
    if not self._fresh_route:
      # Stay with the odometry prediction unless another branch is clearly closer.
      pool.sort(key=lambda row: (abs(row[0] - self.s_est) > 40.0, row[1], abs(row[0] - self.s_est)))
      return pool[0][0], pool[0][1]
    best_x = min(row[1] for row in pool)
    close = [row for row in pool if row[1] <= best_x + 3.0]
    close.sort(key=lambda row: (row[0], row[1]))
    return close[0][0], close[0][1]

  def _heading_usable(self, bearing_deg, speed, bearing_acc_deg) -> bool:
    if bearing_deg is None or not _finite(bearing_deg) or float(speed) < HEADING_MATCH_MIN_MS:
      return False
    if bearing_acc_deg is not None and _finite(bearing_acc_deg) and float(bearing_acc_deg) >= 20.0:
      return False
    return True

  def _heading_error(self, profile: RouteCurvatureProfile, s_fix: float, bearing_deg) -> float:
    tangent = math.degrees(profile.psi_at(s_fix)) % 360.0
    return abs(_wrap_deg(float(bearing_deg) - tangent))

  def continue_search(self, profile: RouteCurvatureProfile, t_now: float | None = None) -> None:
    if not self.search_pending or self._pending_fix is None or not profile.ready:
      return
    fix_xy, bearing, speed, bacc, _t_now, t_fix = self._pending_fix
    now = float(_t_now if t_now is None else t_now)
    self.correct(profile, fix_xy, bearing, speed, bacc, now, t_fix, full_search=True)

  def sync_onset(self, profile: RouteCurvatureProfile, kappa_meas: float) -> None:
    feature = _next_feature(profile, self.s_est)
    if feature is None:
      return
    start, _end, sign, _dpsi = feature
    if start - 12.0 <= self.s_est < start and sign * kappa_meas >= 0.04:
      self.s_est = start

  def _in_feature(self, profile: RouteCurvatureProfile) -> bool:
    feature = _next_feature(profile, self.s_est)
    if feature is None:
      return False
    start, end, _sign, _dpsi = feature
    return start - 12.0 <= self.s_est <= end + FEATURE_TAIL_M


def _next_feature(profile: RouteCurvatureProfile, s_est: float):
  ends = profile.feature_ends
  if len(ends) == 0:
    return None
  i = bisect.bisect_left(ends, s_est - FEATURE_TAIL_M)
  note_work(1)
  if i >= len(profile.features):
    return None
  feature = profile.features[i]
  if i + 1 < len(profile.features) and s_est >= feature[1] and s_est >= profile.features[i + 1][0] - FEATURE_HANDOVER_M:
    return profile.features[i + 1]
  return feature


class DriverIntent:
  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.active = False
    self.direction = 0
    self._on_s = 0.0
    self._off_s = 0.0
    self._cancel_s = 0.0

  def update(self, torque: float, pressed: bool, hyundai: bool) -> None:
    mag = abs(float(torque))
    if hyundai:
      strong = mag >= T_INTENT_ON
      weak = mag < T_INTENT_OFF
    else:
      strong = bool(pressed) and mag >= T_INTENT_ON
      weak = (not pressed) or mag < T_INTENT_OFF
    if strong:
      self._on_s += DT_CTRL
      self._off_s = 0.0
      if self._on_s >= INTENT_ON_S:
        self.active = True
        self.direction = -1 if torque > 0 else 1
    elif weak:
      self._off_s += DT_CTRL
      self._on_s = 0.0
      if self._off_s >= INTENT_OFF_S:
        self.active = False
        self.direction = 0
    else:
      self._on_s = 0.0
      self._off_s = 0.0

  def opposite_cancel(self, feature_sign: int, torque: float) -> bool:
    if feature_sign == 0 or not self.active or self.direction != -feature_sign:
      self._cancel_s = 0.0
      return False
    if abs(float(torque)) >= T_CANCEL:
      self._cancel_s += DT_CTRL
    else:
      self._cancel_s = 0.0
    return self._cancel_s >= CANCEL_S


def driver_intent_curvature(vm, angle_deg, rate_deg, angle_offset_deg, roll, v_ego,
                            lat_delay, torque, direction, measured) -> float:
  t_p = min(float(lat_delay), 0.3)
  predicted_angle = float(angle_deg) + float(np.clip(float(rate_deg) * t_p, -60.0, 60.0)) - float(angle_offset_deg)
  k_pred = -float(vm.calc_curvature(math.radians(predicted_angle), float(v_ego), float(roll)))
  lead_acc = float(np.clip(0.002 * (abs(float(torque)) - T_INTENT_ON), 0.0, 0.3))
  k_lead = direction * min(lead_acc / max(float(v_ego), 2.0) ** 2, 0.03)
  return float(np.clip(k_pred + k_lead, float(measured) - K_DRV_BAND, float(measured) + K_DRV_BAND))


@dataclass
class NavTurnDebug:
  mode: str = 'pass'
  k_nav: float = 0.0
  k_out: float = 0.0
  w: float = 0.0
  s_est: float = 0.0
  xtrack: float = 0.0
  feature: int = 0


class _RouteBuild:
  def __init__(self):
    self.key = None
    self.coords = []
    self.cursor = 0
    self.local_x = np.zeros(0)
    self.local_y = np.zeros(0)
    self.local_n = 0
    self.profile = RouteCurvatureProfile()
    self.changed = False
    self._builder = None
    self._full_builder = None
    self._raw_s = None
    self._len_i = 1
    self._run_s = 0.0
    self._fix_xy = None
    self._scan_i = 0
    self._scan_best_i = 0
    self._scan_best_d = 1e18
    self._window_i0 = 0
    self._window_i1 = 0
    self.last_step_s = 0.0
    self._prev_coords = []

  def set_fix(self, lon: float, lat: float) -> None:
    if self.key is None or len(self.coords) < 1:
      return
    origin = (float(self.coords[0].longitude), float(self.coords[0].latitude))
    self._fix_xy = local_meters([[float(lon), float(lat)]], origin)[0]

  def observe(self, route_msg) -> None:
    try:
      coords = route_msg.coordinates
      n = len(coords)
    except (AttributeError, TypeError):
      return
    if n < 2:
      return
    first = (float(coords[0].longitude), float(coords[0].latitude))
    last = (float(coords[-1].longitude), float(coords[-1].latitude))
    key = (n, first, last)
    if key == self.key:
      return
    prefix = self._common_prefix(coords)
    keep_profile = (
      prefix >= 2 and self.profile.ready and self.local_n >= prefix
      and self._prefix_covers_window(prefix)
    )
    self._prev_coords = list(self.coords) if self.coords is not None else []
    self.key = key
    self.coords = coords
    self.changed = True
    self._full_builder = None
    if keep_profile:
      # Unchanged prefix: keep the converted points and the ready window.
      self.local_x = np.resize(self.local_x[:prefix], n)
      self.local_y = np.resize(self.local_y[:prefix], n)
      self.local_n = prefix
      self.cursor = prefix
      self._builder = None
      self._raw_s = None
      self._reset_window_scan()
      self.profile.complete = prefix >= n and self.profile.complete
      return
    self.cursor = 0
    self.local_x = np.empty(n)
    self.local_y = np.empty(n)
    self.local_n = 0
    self.profile = RouteCurvatureProfile()
    self._builder = None
    self._raw_s = None
    self._len_i = 1
    self._run_s = 0.0
    self._reset_window_scan()

  def _common_prefix(self, coords) -> int:
    old = self.coords
    if old is None or len(old) < 2:
      return 0
    n = min(len(old), len(coords))
    i = 0
    while i < n:
      try:
        if abs(float(old[i].longitude) - float(coords[i].longitude)) > 1e-7:
          break
        if abs(float(old[i].latitude) - float(coords[i].latitude)) > 1e-7:
          break
      except (AttributeError, TypeError, ValueError):
        break
      i += 1
    return i

  def _prefix_covers_window(self, prefix: int) -> bool:
    if self._raw_s is None or prefix < 2 or len(self._raw_s) < prefix:
      return False
    return float(self._raw_s[prefix - 1]) >= min(WINDOW_AHEAD_M, float(self.profile.built_hi))

  def step(self, budget_s: float = BUILD_BUDGET_S) -> None:
    started = time.perf_counter()
    self.last_step_s = 0.0
    if self.key is None or (self.profile.ready and self.profile.complete):
      return
    deadline = started + max(float(budget_s), 0.0)
    try:
      n = len(self.coords)
      origin = (float(self.coords[0].longitude), float(self.coords[0].latitude))
      while self.cursor < n and time.perf_counter() < deadline and cycle_work() < MAX_CYCLE_WORK:
        end = min(n, self.cursor + ROUTE_CHUNK)
        chunk = [(float(self.coords[i].longitude), float(self.coords[i].latitude)) for i in range(self.cursor, end)]
        local = local_meters(chunk, origin)
        count = end - self.cursor
        self.local_x[self.local_n:self.local_n + count] = local[:, 0]
        self.local_y[self.local_n:self.local_n + count] = local[:, 1]
        self.local_n += count
        note_work(count)
        self.cursor = end
      if self.cursor >= n and self._raw_s is None and self.local_n >= 2:
        self._raw_s = np.empty(self.local_n)
        self._raw_s[0] = 0.0
        self._len_i = 1
        self._run_s = 0.0
      if self._raw_s is not None and self._len_i < self.local_n and time.perf_counter() < deadline:
        end = min(self.local_n, self._len_i + PACK_CHUNK)
        seg = np.hypot(np.diff(self.local_x[self._len_i - 1:end]), np.diff(self.local_y[self._len_i - 1:end]))
        if len(seg):
          self._raw_s[self._len_i:end] = self._run_s + np.cumsum(seg)
          self._run_s = float(self._raw_s[end - 1])
          self._len_i = end
        note_work(len(seg))
      lengths_done = self._raw_s is not None and self._len_i >= self.local_n and self.cursor >= n
      if lengths_done and not self.profile.ready and self._builder is None:
        if not self._advance_window_scan(deadline):
          self.last_step_s = time.perf_counter() - started
          return
        i0, i1, s0 = self._window_span()
        self._window_i0 = i0
        self._window_i1 = i1
        self._builder = _ProfileBuilder(self.local_x[i0:i1], self.local_y[i0:i1], s_offset=s0)
      if self._builder is not None and not self._builder.done:
        remain = deadline - time.perf_counter()
        if remain > 0.0:
          self._builder.step(remain)
      if self._builder is not None and self._builder.done and self._builder.profile is not None and self._builder.profile.ready:
        if not self.profile.ready:
          self.profile = self._builder.profile
          self.profile.origin = origin
          self.profile.complete = self._window_is_full()
      if self.profile.ready and not self.profile.complete and lengths_done:
        if self._full_builder is None:
          self._full_builder = _ProfileBuilder(self.local_x[:self.local_n], self.local_y[:self.local_n])
        if not self._full_builder.done:
          remain = deadline - time.perf_counter()
          if remain > 0.0:
            self._full_builder.step(remain)
        if self._full_builder.done and self._full_builder.profile is not None and self._full_builder.profile.ready:
          self.profile = self._full_builder.profile
          self.profile.origin = origin
          self.profile.complete = True
    except (TypeError, ValueError, AttributeError, IndexError):
      self.profile = RouteCurvatureProfile()
      self._builder = None
      self._full_builder = None
    self.last_step_s = time.perf_counter() - started

  def _reset_window_scan(self) -> None:
    self._scan_i = 0
    self._scan_best_i = 0
    self._scan_best_d = 1e18
    self._fix_xy = None
    self._window_i0 = 0
    self._window_i1 = 0

  def _window_is_full(self) -> bool:
    if self._raw_s is None or self._len_i < self.local_n:
      return False
    return self._window_i0 == 0 and self._window_i1 >= self.local_n

  def _advance_window_scan(self, deadline: float) -> bool:
    if self._fix_xy is None or self._raw_s is None:
      return True
    n = self.local_n
    while self._scan_i < n and time.perf_counter() < deadline and cycle_work() < MAX_CYCLE_WORK:
      end = min(n, self._scan_i + 2048)
      dx = self.local_x[self._scan_i:end] - float(self._fix_xy[0])
      dy = self.local_y[self._scan_i:end] - float(self._fix_xy[1])
      d2 = dx * dx + dy * dy
      j = int(np.argmin(d2))
      if float(d2[j]) < self._scan_best_d:
        self._scan_best_d = float(d2[j])
        self._scan_best_i = self._scan_i + j
      note_work(end - self._scan_i)
      self._scan_i = end
    return self._scan_i >= n

  def _window_span(self) -> tuple[int, int, float]:
    n = self.local_n
    if self._fix_xy is None or self._raw_s is None:
      s_hi = WINDOW_AHEAD_M
      i1 = int(np.searchsorted(self._raw_s, s_hi, side='right'))
      return 0, max(2, min(n, i1 + 1)), 0.0
    i_near = min(int(self._scan_best_i), n - 1)
    s_near = float(self._raw_s[i_near])
    s_lo = max(0.0, s_near - WINDOW_BEHIND_M)
    s_hi = s_near + WINDOW_AHEAD_M
    i0 = int(np.searchsorted(self._raw_s, s_lo, side='left'))
    i1 = int(np.searchsorted(self._raw_s, s_hi, side='right'))
    i0 = max(0, min(i0, n - 2))
    i1 = max(i0 + 2, min(n, i1 + 1))
    return i0, i1, float(self._raw_s[i0])


class NavTurnAssist:
  def __init__(self, params, CP):
    self._params = params
    self._CP = CP
    self._route = _RouteBuild()
    self._est = AlongTrackEstimator()
    self._intent = DriverIntent()
    self.debug = NavTurnDebug()
    self.reset()

  def reset(self) -> None:
    self._est.reset()
    self._intent.reset()
    self._w = 0.0
    self._psi_ego = 0.0
    self._psi_entry = None
    self._heading_deg = None
    self._heading_valid = False
    self._feature_key = None
    self._cancelled = set()
    self._ramp_latched = set()
    self._nav_confirmed_key = None
    self._model_turned_key = None
    self._vision_turn_key = None
    self._vision_done_key = None
    self._blind_lag_key = None
    self._camera_has_key = None
    self._camera_seen_s = 0.0
    self._seen_mean = 0.0
    self._camera_away_s = 0.0
    self._sm = None
    self._commit_s = 0.0
    self._commit_dir = 0
    self._nav_inherited_key = None
    self._assisting = False
    self._assist_key = None
    self._nav_points = []
    self._frames = 0
    self._enabled = True
    self._dest = None
    self._last_mode = 'pass'
    self._fade = 0.0
    self._fade_delta = 0.0
    self._fade_span = RAMP_DOWN_S
    self._lat_delay = 0.3
    self._cancel_logged = set()
    self.debug = NavTurnDebug()

  def update(self, k_in, CS, sm, curvature, VM, lp, lat_delay, active) -> float:
    k_in = float(k_in)
    self._frames += 1
    if self._frames == 1 or self._frames % PARAM_CACHE_FRAMES == 0:
      self._read_params()
    reset_cycle_work()
    # Toggle off: fade the last assist delta, then do no route, GPS, or profile work.
    if not self._enabled:
      if self._fade > 0.0:
        return self._fade_out(k_in)
      self._w = 0.0
      return k_in
    self._lat_delay = float(lat_delay)
    ready_before = self._route.profile.ready
    self._observe_route(sm)
    # Do not start the first GPS search in the same cycle the profile becomes ready.
    self._track(CS, sm, curvature, allow_search=ready_before and self._route.profile.ready)
    tq = float(CS.steeringTorque)
    d = 0 if abs(tq) < COMMIT_TORQUE else (-1 if tq > 0 else 1)
    self._commit_s = self._commit_s + DT_CTRL if d != 0 and d == self._commit_dir else 0.0
    self._commit_dir = d
    if not self._can_assist(CS, sm, active):
      return self._release(k_in, 'pass')
    self._sm = sm
    feature = self._active_feature(CS, sm, k_in)
    if feature is not None and self._exit_ready(feature, k_in, CS):
      feature = None
      self._fade_span = EXIT_FADE_S
    self._assisting = feature is not None
    if feature is not None:
      self._assist_key = (round(feature[0], 1), round(feature[1], 1), feature[2])
    maneuver_dir = self._maneuver_direction(CS, sm)
    k_out = k_in
    k_nav = 0.0
    sign = 0
    if feature is not None:
      _start, _end, sign, _dpsi = feature
      k_nav = self._limit_nav(self._nav_target(sign, CS, lat_delay), k_in, feature, float(CS.vEgo))
      k_out = self._blend(k_in, k_nav, sign, CS)
      self._fade = 1.0
      self._fade_delta = k_out - k_in
      self._fade_span = RAMP_DOWN_S
    else:
      # No active feature: ramp the blend weight down so the next curve ramps in again.
      self._w = max(0.0, self._w - DT_CTRL / RAMP_DOWN_S)
      if maneuver_dir != 0:
        sign = maneuver_dir
      k_out = self._fade_out(k_in)
    k_out = self._apply_intent(k_out, k_in, sign, CS, VM, lp, lat_delay, curvature, feature is not None or maneuver_dir != 0)
    self.debug = NavTurnDebug('assist' if self._w > 0 else 'idle', k_nav, k_out, self._w,
                              self._est.s_est, self._est.xtrack, sign)
    self._note_mode(self.debug.mode, sign)
    return float(k_out)

  def _read_params(self) -> None:
    was_enabled = self._enabled
    try:
      self._enabled = bool(self._params.get_bool('NavTurnAssistEnabled'))
      self._dest = self._params.get('NavDestination')
    except Exception:
      # Match the UI default: a failed read leaves turn assist on.
      self._enabled = True
      self._dest = self._dest
    if self._enabled and not was_enabled:
      self._reset_localization()

  def _reset_localization(self) -> None:
    self._est.reset()
    self._leave_feature()
    self._w = 0.0
    self._fade = 0.0
    self._cancelled.clear()
    self._ramp_latched.clear()
    self._nav_confirmed_key = None
    self._nav_points = []
    self._assist_key = None
    self._cancel_logged.clear()
    self._fade_span = RAMP_DOWN_S

  def fail_fade(self, k_in: float) -> float:
    """Used after an exception: keep fading the last assist delta."""
    if self._fade > 0.0:
      return self._fade_out(float(k_in))
    return float(k_in)

  def _observe_route(self, sm) -> None:
    try:
      if sm.valid['navRoute']:
        before = self._route.key
        self._route.observe(sm['navRoute'])
        if self._route.changed and self._route.key != before:
          self._route.changed = False
          self._reset_localization()
        fix = fresh_gps(sm, int(sm.logMonoTime.get('carState', 0)) if hasattr(sm.logMonoTime, 'get') else 0)
        if fix is not None:
          _service, msg, _sent = fix
          if _finite(msg.longitude) and _finite(msg.latitude):
            self._route.set_fix(float(msg.longitude), float(msg.latitude))
        self._route.step()
    except (KeyError, TypeError, AttributeError, ValueError):
      return

  def _track(self, CS, sm, curvature, allow_search=True) -> None:
    try:
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      return
    self._est.predict(v_ego)
    self._integrate_match_heading(CS, curvature, v_ego)
    if not self._route.profile.ready:
      return
    try:
      now_ns = int(sm.logMonoTime['carState'])
    except (KeyError, TypeError, AttributeError):
      now_ns = 0
    now_s = now_ns * 1e-9 if now_ns else 0.0
    if allow_search and self._est.search_pending:
      self._est.continue_search(self._route.profile, now_s)
      if not self._est.search_pending and self._est._pending_sent is not None:
        # The finished search consumed this fix. Do not count it again.
        self._est._last_fix_mono = self._est._pending_sent
        self._est._pending_sent = None
    fix = fresh_gps(sm, now_ns if now_ns else 0) if allow_search else None
    if fix is not None:
      _service, msg, sent = fix
      if sent != self._est._last_fix_mono and not self._est.search_pending:
        acc = getattr(msg, 'horizontalAccuracy', 0.0)
        if _finite(msg.longitude) and _finite(msg.latitude) and (not _finite(acc) or float(acc) <= GPS_ACC_MAX_M):
          local = local_meters([[float(msg.longitude), float(msg.latitude)]], self._route.profile.origin)[0]
          bearing = getattr(msg, 'bearingDeg', None)
          bacc = getattr(msg, 'bearingAccuracyDeg', getattr(msg, 'bearingAccuracy', None))
          if self._heading_usable_gps(bearing, bacc, v_ego):
            self._heading_deg = float(bearing) % 360.0
            self._heading_valid = True
          elif self._heading_valid:
            bearing = self._heading_deg
            bacc = 5.0
          self._est._pending_sent = sent
          self._est.correct(
            self._route.profile, local, bearing, v_ego, bacc,
            now_s, sent * 1e-9, full_search=not self._est._have_fix,
          )
          if not self._est.search_pending:
            self._est._last_fix_mono = sent
            self._est._pending_sent = None
    self._est.sync_onset(self._route.profile, float(curvature))
    self._integrate_heading(CS, curvature)

  def _window_feature(self, v_ego: float):
    if not self._route.profile.ready:
      return None
    feature = _next_feature(self._route.profile, self._est.s_est)
    if feature is None:
      return None
    start, end, _sign, _dpsi = feature
    la = self._lookahead(v_ego, key=(round(start, 1), round(end, 1), _sign))
    if start - max(la, 5.0) - 5.0 <= self._est.s_est <= end + FEATURE_TAIL_M:
      return feature
    return None

  def _heading_usable_gps(self, bearing, bacc, speed) -> bool:
    if bearing is None or not _finite(bearing) or float(speed) < HEADING_MATCH_MIN_MS:
      return False
    if bacc is not None and _finite(bacc) and float(bacc) >= 20.0:
      return False
    return True

  def _integrate_match_heading(self, CS, curvature, v_ego: float) -> None:
    """Carry heading forward from yaw when the GPS bearing is not usable."""
    if not self._heading_valid:
      return
    self._heading_deg = (float(self._heading_deg) + math.degrees(float(curvature) * float(v_ego) * DT_CTRL)) % 360.0

  def _integrate_heading(self, CS, curvature) -> None:
    """Keep ego heading current while a feature window is open, even if assist is paused."""
    try:
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      return
    feature = self._window_feature(v_ego)
    if feature is None:
      if self._feature_key is not None:
        self._leave_feature()
      return
    start, end, sign, _dpsi = feature
    key = (round(start, 1), round(end, 1), sign)
    if self._feature_key != key:
      prev = self._feature_key
      self._feature_key = key
      # A split corner continues the same turn: keep the heading counted since its entry.
      cont = prev is not None and prev[2] == sign and start <= prev[1] + NAV_INHERIT_GAP_M
      if not cont:
        self._psi_entry = self._route.profile.psi_at(self._est.s_est)
        self._psi_ego = self._heading_lead(sign)
      else:
        if self._vision_turn_key == prev:
          self._vision_turn_key = key
        if self._camera_has_key == prev:
          self._camera_has_key = key
    self._psi_ego += float(curvature) * v_ego * DT_CTRL

  def _heading_lead(self, sign: int) -> float:
    """Turn already made when a corner opens. A lag is not counted: it would only add steering."""
    if not self._heading_valid:
      return 0.0
    lead = _wrap_deg(float(self._heading_deg) - math.degrees(self._psi_entry))
    return math.radians(lead) if HEADING_LEAD_MIN_DEG < sign * lead < 90.0 else 0.0

  def _can_assist(self, CS, sm, active) -> bool:
    if not active or not self._enabled or not self._dest:
      return False
    if not self._route.profile.ready or not self._est.available or self._est.search_pending:
      return False
    try:
      if not (sm.valid['navInstruction'] and sm.alive['navInstruction']):
        return False
    except (KeyError, TypeError, AttributeError):
      return False
    try:
      state = sm['modelV2'].meta.laneChangeState
      if str(state) not in ('off', '0') and not str(state).endswith('.off'):
        return False
    except (KeyError, TypeError, AttributeError):
      return False
    try:
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      return False
    return v_ego >= V_ASSIST_MIN and speed_weight(v_ego) > 0.0

  def _active_feature(self, CS, sm, k_in: float = 0.0):
    profile = self._route.profile
    feature = _next_feature(profile, self._est.s_est)
    if feature is None:
      self._leave_feature()
      return None
    start, end, sign, dpsi = feature
    try:
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      return None
    key = (round(start, 1), round(end, 1), sign)
    self._note_nav_point(sm, CS)
    self._nav_turn_confirmed(sm, CS, feature, key)
    la = self._lookahead(v_ego, key=key)
    if not (start - max(la, 5.0) - 5.0 <= self._est.s_est <= end + FEATURE_TAIL_M):
      self._leave_feature()
      return None
    if key in self._cancelled:
      return None
    if self._direction_conflict(sm, CS, sign):
      self._cancelled.add(key)
      self._log('disable', 'direction', dpsi, CS)
      return None
    if not self._ramp_confirmed(sm, CS, start, end, sign, key):
      return None
    if not self._speed_guard_allows(sm, CS, feature, key, k_in, v_ego):
      return None
    return feature

  def _lookahead(self, v_ego: float, lat_delay: float | None = None, key=None) -> float:
    delay = self._lat_delay if lat_delay is None else float(lat_delay)
    confirmed = self._nav_confirmed_key is not None and (key is None or self._nav_confirmed_key == key)
    return entry_lookahead_m(v_ego, delay, confirmed)

  def _speed_guard_allows(self, sm, CS, feature, key, k_in: float, v_ego: float) -> bool:
    if not above_guard_speed(v_ego):
      return True
    _start, _end, sign, dpsi = feature
    confirmed = self._nav_turn_confirmed(sm, CS, feature, key)
    if not confirmed:
      pk = self._nav_confirmed_key
      peak = feature_peak_kappa(self._route.profile, feature[0], feature[1])
      if pk is not None and pk != key and pk != self._nav_inherited_key \
         and pk not in self._cancelled and pk[2] == sign \
         and 0.0 <= feature[0] - pk[1] <= NAV_INHERIT_GAP_M \
         and sign * float(k_in) >= new_engagement_floor(v_ego, peak):
        self._nav_confirmed_key = key
        self._nav_inherited_key = key
        confirmed = True
    if not confirmed and not ramp_loop_allows(dpsi, sign, k_in):
      return False
    if self._w > 0.0 and self._assist_key == key:
      return True
    if self._intent.active and self._intent.direction == -sign:
      return False
    peak = feature_peak_kappa(self._route.profile, feature[0], feature[1])
    if sign * float(k_in) >= new_engagement_floor(v_ego, peak):
      return True
    left = bool(getattr(CS, 'leftBlinker', False))
    right = bool(getattr(CS, 'rightBlinker', False))
    if (sign < 0 and left and not right) or (sign > 0 and right and not left):
      return True
    return float(v_ego) * 3.6 <= INTENT_MAX_KPH and self._commit_s >= COMMIT_HOLD_S and self._commit_dir == sign

  def _note_nav_point(self, sm, CS) -> None:
    """Remember where a guided turn is, so a corner selected after the guide point still counts."""
    s_est = self._est.s_est
    self._nav_points = [p for p in self._nav_points if s_est <= p[0] + NAV_POINT_KEEP_M]
    try:
      instr = sm['navInstruction']
      direction = hint_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
    except (KeyError, TypeError, AttributeError):
      return
    dist = instruction_distance_m(CS, sm)
    if dist is None or instruction_passed(dist):
      return
    point = s_est + dist
    kept = []
    for p, d in self._nav_points:
      if d == direction and abs(p - point) < NAV_CONFIRM_BEFORE_M:
        continue  # the same guide, refreshed below
      if s_est >= p - NAV_POINT_REACHED_M:
        kept.append((p, d))
      elif not self._assisting:
        # Withdrawn well before the car reached it: it must not confirm a corner.
        self._nav_confirmed_key = None
    self._nav_points = kept
    if direction != 0:
      self._nav_points.append((point, direction))

  def _nav_turn_confirmed(self, sm, CS, feature, key) -> bool:
    if self._nav_confirmed_key == key:
      return True
    start, end, sign, _dpsi = feature
    if any(d == sign and start - NAV_CONFIRM_BEFORE_M <= p <= end + NAV_CONFIRM_AFTER_M for p, d in self._nav_points):
      self._nav_confirmed_key = key
      return True
    return False

  def _leave_feature(self) -> None:
    self._feature_key = None
    self._psi_entry = None
    self._psi_ego = 0.0

  def _direction_conflict(self, sm, CS, sign: int) -> bool:
    try:
      instr = sm['navInstruction']
      direction = turn_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
      dist = float(instr.maneuverDistance)
    except (KeyError, TypeError, AttributeError, ValueError):
      return False
    if direction == 0:
      return False
    corrected = instruction_distance_m(CS, sm)
    if corrected is None:
      return False
    dist = corrected
    if instruction_passed(dist):
      return False
    point = self._est.s_est + dist
    feature = _next_feature(self._route.profile, self._est.s_est)
    if feature is None:
      return False
    start, _end, fsign, _ = feature
    # Only an opposite turn at this feature's entry is a conflict.
    # A later fork or the next turn must not cancel a loop or an S-curve.
    near = (start - 25.0) <= point <= (start + 25.0)
    return near and direction == -fsign

  def _ramp_confirmed(self, sm, CS, start, end, sign, key) -> bool:
    try:
      instr = sm['navInstruction']
      mtype = getattr(instr, 'maneuverType', '')
      if not is_lane_change_maneuver(mtype):
        return True
      point = self._est.s_est + float(instr.maneuverDistance)
    except (KeyError, TypeError, AttributeError, ValueError):
      return True
    if not (start - 40.0 <= point <= end + 15.0):
      return True
    if not (point - 40.0 <= self._est.s_est <= point + 15.0):
      return True
    if key in self._ramp_latched or self._est.s_est > point + 15.0:
      return True
    try:
      torque = float(CS.steeringTorque)
    except (TypeError, ValueError, AttributeError):
      torque = 0.0
    toward = (sign > 0 and torque < 0) or (sign < 0 and torque > 0)
    if toward and abs(torque) >= T_INTENT_ON:
      self._ramp_latched.add(key)
      return True
    try:
      meta = sm['modelV2'].meta
      state = str(meta.laneChangeState)
      direction = str(meta.laneChangeDirection)
      finishing = state.endswith(('laneChangeFinishing', '.off')) or state in ('off', '0')
      same = (sign > 0 and 'right' in direction) or (sign < 0 and 'left' in direction)
      if finishing and same and not state.endswith('preLaneChange'):
        # A completed change in this direction confirms the diverge.
        if state.endswith('laneChangeFinishing'):
          self._ramp_latched.add(key)
          return True
    except (KeyError, TypeError, AttributeError):
      pass
    return False

  def _maneuver_direction(self, CS, sm) -> int:
    try:
      instr = sm['navInstruction']
      direction = hint_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
      v_ego = float(CS.vEgo)
      dist = float(instr.maneuverDistance)
      now = int(sm.logMonoTime['carState']) * 1e-9
      sent = int(sm.logMonoTime['navInstruction']) * 1e-9
      dist -= v_ego * max(0.0, now - sent)
    except (KeyError, TypeError, AttributeError, ValueError):
      return 0
    if direction == 0 or not (-15.0 <= dist <= 40.0) or v_ego > 60.0 / 3.6:
      return 0
    return direction

  def _nav_target(self, sign, CS, lat_delay) -> float:
    v_ego = float(CS.vEgo)
    la = self._lookahead(v_ego, lat_delay, key=self._feature_key)
    profile = self._route.profile
    k_ff = profile.kappa_at(self._est.s_est + la)
    if self._psi_entry is None:
      self._psi_entry = profile.psi_at(self._est.s_est)
    psi_route = profile.psi_at(self._est.s_est) - self._psi_entry
    length = max(10.0, 2.0 * v_ego)
    heading_err = psi_route - self._psi_ego
    k_fb = float(np.clip(heading_err / length, -K_FB_MAX, K_FB_MAX))
    allow = curvature_allowance(v_ego)
    # Compare with the lookahead heading the command is aiming at, not the heading already passed.
    psi_aim = profile.psi_at(self._est.s_est + la) - self._psi_entry
    target = (k_ff + k_fb) * heading_taper_scale(v_ego, sign, psi_aim - self._psi_ego)
    return float(np.clip(target, -allow, allow))

  def _plan_turns(self, sign: int) -> bool:
    """The camera's own path bends into this corner further ahead: it is not blind, only later than the map says."""
    try:
      plan = self._sm['modelV2'].orientation
      return any(float(t) <= PLAN_AHEAD_S and math.degrees(sign * float(z)) >= PLAN_TURN_DEG
                 for t, z in zip(plan.t, plan.z, strict=False))
    except (KeyError, TypeError, AttributeError, ValueError):
      return False

  def _limit_nav(self, k_nav: float, k_in: float, feature, v_ego: float) -> float:
    """Keep the map's curvature within what the camera sees and the heading still to turn. 0.0 adds nothing."""
    start, end, sign, _dpsi = feature
    key = (round(start, 1), round(end, 1), sign)
    kph = float(v_ego) * 3.6
    seen = sign * float(k_in)
    if seen >= VISION_TURN_K:
      self._vision_turn_key = key
    saw_turn = self._vision_turn_key == key
    # Once the camera has shown the turn, or a turn the other way, or its path bends into the corner, the map never
    # leads this corner again. While the map steers, the camera sees less of the turn, so waiting for a stronger
    # camera would only steer further.
    self._camera_seen_s = self._camera_seen_s + DT_CTRL if seen >= BLIND_END_K else 0.0
    self._camera_away_s = self._camera_away_s + DT_CTRL if seen <= -BLIND_OPPOSE_K else 0.0
    if kph >= SEEN_NO_ADD_KPH and (saw_turn or max(self._camera_seen_s, self._camera_away_s) >= BLIND_END_S or self._plan_turns(sign)):
      self._camera_has_key = key
    self._seen_mean += (seen - self._seen_mean) * DT_CTRL / OPPOSE_MEAN_S
    profile = self._route.profile
    entry = self._psi_entry if self._psi_entry is not None else profile.psi_at(self._est.s_est)
    if sign * (profile.psi_at(end) - entry - self._psi_ego) <= EXIT_HEADING_RAD:
      return 0.0
    oppose = float(np.interp(kph, _VISION_KPH, _VISION_OPPOSE))
    if kph >= VISION_DONE_KPH:
      oppose = BLIND_OPPOSE_K
    if seen < -oppose or (kph >= VISION_DONE_KPH and self._seen_mean < -OPPOSE_MEAN_K):
      return 0.0
    if saw_turn and kph >= VISION_DONE_KPH and seen <= EXIT_K_IN:
      self._vision_done_key = key
    elif seen >= VISION_RESUME_K or kph < VISION_DONE_KPH:
      self._vision_done_key = None
    if self._vision_done_key == key:
      return 0.0
    margin = float(np.interp(kph, _VISION_KPH, _VISION_MARGIN))
    # A corner the camera does not see: the map leads.
    blind = False
    if kph <= GUARD_KPH and abs(math.degrees(_dpsi)) >= BLIND_CORNER_DEG and not saw_turn and self._camera_has_key != key:
      lag = math.degrees(sign * (profile.psi_at(self._est.s_est) - entry - self._psi_ego))
      if lag >= _BLIND_LAG_DEG[0]:
        self._blind_lag_key = key
      blind = self._blind_lag_key == key
      if blind:
        blind_max = float(np.interp(kph, _BLIND_KPH, _BLIND_MAX))
        margin = max(margin, float(np.interp(lag, _BLIND_LAG_DEG, [0.0, blind_max])))
        # Finish the last degrees before the window ends.
        if self._est.s_est >= end and lag > 2.0:
          margin = max(margin, 0.02)
    committed = kph <= INTENT_MAX_KPH and self._commit_s >= COMMIT_HOLD_S and self._commit_dir == sign
    if committed:
      margin = max(margin, COMMIT_MARGIN)
    limit = VISION_GAIN * max(0.0, seen) + margin
    small = abs(math.degrees(_dpsi)) < BLIND_CORNER_DEG
    # Once the camera is already drawing the turn, the map may not add more curvature above walking pace.
    if kph >= SEEN_NO_ADD_KPH and (seen >= BLIND_SEEN_K or small) and not committed:
      limit = min(limit, max(0.0, seen))
    return sign * min(sign * float(k_nav), limit)

  def _blend(self, k_in, k_nav, sign, CS) -> float:
    v_ego = float(CS.vEgo)
    target_w = low_speed_blend(v_ego) * speed_weight(v_ego)
    if target_w > self._w:
      self._w = min(target_w, self._w + DT_CTRL / RAMP_UP_S)
    else:
      self._w = max(target_w, self._w - DT_CTRL / RAMP_DOWN_S)
    if sign * k_in <= -NAV_MODEL_OPPOSE or sign * k_nav <= 0.0:
      return k_in
    if sign * k_nav > sign * k_in:
      return k_in + self._w * (k_nav - k_in)
    return k_in

  def _apply_intent(self, k_out, k_in, sign, CS, VM, lp, lat_delay, curvature, in_window) -> float:
    try:
      torque = float(CS.steeringTorque)
      pressed = bool(CS.steeringPressed)
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      return k_out
    hyundai = getattr(self._CP, 'brand', '') == 'hyundai'
    self._intent.update(torque, pressed, hyundai)
    if not in_window or not self._intent.active or v_ego > 60.0 / 3.6:
      return k_out
    k_drv = driver_intent_curvature(
      VM, CS.steeringAngleDeg, getattr(CS, 'steeringRateDeg', 0.0),
      getattr(lp, 'angleOffsetDeg', 0.0), getattr(lp, 'roll', 0.0),
      v_ego, lat_delay, torque, self._intent.direction, curvature,
    )
    if sign != 0 and self._intent.direction == sign:
      if float(v_ego) * 3.6 > INTENT_MAX_KPH and not self._assisting:
        return k_out
      return sign * max(sign * k_out, sign * k_drv)
    if sign != 0 and self._intent.direction == -sign:
      if not self._assisting:
        self._intent.opposite_cancel(0, torque)
      elif self._intent.opposite_cancel(sign, torque) and self._feature_key is not None:
        self._cancelled.add(self._feature_key)
        if self._feature_key not in self._cancel_logged:
          self._cancel_logged.add(self._feature_key)
          self._log('cancel', 'opposite', 0.0, CS)
      return sign * min(sign * k_out, sign * k_drv)
    if sign == 0:
      return self._intent.direction * max(self._intent.direction * k_in, self._intent.direction * k_drv)
    return k_out

  def _exit_ready(self, feature, k_in: float, CS) -> bool:
    _start, end, sign, _dpsi = feature
    try:
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      return False
    profile = self._route.profile
    entry = self._psi_entry if self._psi_entry is not None else profile.psi_at(self._est.s_est)
    key = (round(feature[0], 1), round(end, 1), sign)
    if sign * float(k_in) >= MODEL_TURNED_K:
      self._model_turned_key = key
    if self._model_turned_key != key and \
       sign * (profile.psi_at(end) - entry - self._psi_ego) > EXIT_HEADING_RAD:
      return False
    if self._est.s_est > end + EXIT_TAIL_M:
      return True
    la = self._lookahead(v_ego, key=(round(feature[0], 1), round(end, 1), sign))
    return self._est.s_est + la >= end and sign * float(k_in) <= EXIT_K_IN

  def _fade_out(self, k_in: float) -> float:
    if self._fade <= 0.0:
      return k_in
    self._fade = max(0.0, self._fade - DT_CTRL / self._fade_span)
    return k_in + self._fade * self._fade_delta

  def _release(self, k_in: float, mode: str) -> float:
    if self._w > 0.0:
      self._w = max(0.0, self._w - DT_CTRL / RAMP_DOWN_S)
    out = self._fade_out(k_in)
    self.debug = NavTurnDebug(mode, 0.0, out, self._w, self._est.s_est, self._est.xtrack, 0)
    self._note_mode(mode, 0)
    return out

  def _note_mode(self, mode: str, sign: int) -> None:
    if mode != self._last_mode:
      self._log('engage' if mode == 'assist' else 'release', mode, 0.0, None)
      self._last_mode = mode

  def _log(self, status, reason, dpsi, CS) -> None:
    v_kph = None
    if CS is not None:
      try:
        v_kph = int(round(float(CS.vEgo) * 3.6))
      except (TypeError, ValueError, AttributeError):
        v_kph = None
    cloudlog.event('nav_turn_assist', status=status, reason=reason,
                   dpsi_deg=int(round(math.degrees(dpsi))) if dpsi else 0, v_kph=v_kph)
