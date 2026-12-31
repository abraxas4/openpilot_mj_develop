"""Low-speed navigation turn and ramp assist.

Positive curvature is a right turn, matching controlsd:
drive 00000400, a right turn, logged negative steering angle and positive
measured curvature. This module returns a curvature only. It never commands
blinkers and it never pulls the car sideways toward the route line.

The assist follows the route's own bend. Curvature is sampled at the true
lookahead on a 1 m resampled polyline. At or below 15 km/h the full vehicle
curvature allowance is available, so a slow car can follow a sharp turn.
The driver keeps the wheel: same-direction driver input is never opposed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openpilot.common.realtime import DT_CTRL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.lane_hint_target import hint_direction, is_lane_change_maneuver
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
ROUTE_CHUNK = 1000
V_ASSIST_MIN = 0.5
K_FB_MAX = 0.05
K_DRV_BAND = 0.05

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


def _wrap_deg(delta: float) -> float:
  return (delta + 180.0) % 360.0 - 180.0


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
    self.origin = (0.0, 0.0)
    self.ready = False

  @classmethod
  def from_local_xy(cls, x, y) -> RouteCurvatureProfile:
    profile = cls()
    profile._build(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return profile

  def _build(self, x: np.ndarray, y: np.ndarray) -> None:
    if len(x) < 2:
      return
    keep_x = [float(x[0])]
    keep_y = [float(y[0])]
    for i in range(1, len(x)):
      if math.hypot(float(x[i]) - keep_x[-1], float(y[i]) - keep_y[-1]) >= 1.0:
        keep_x.append(float(x[i]))
        keep_y.append(float(y[i]))
    if len(keep_x) < 2:
      return
    px = np.asarray(keep_x)
    py = np.asarray(keep_y)
    seg = np.hypot(np.diff(px), np.diff(py))
    raw_s = np.r_[0.0, np.cumsum(seg)]
    total = float(raw_s[-1])
    if total < 2.0:
      return
    samples = np.arange(0.0, total + 0.5 * DS, DS)
    self.s = samples
    self.x = np.interp(samples, raw_s, px)
    self.y = np.interp(samples, raw_s, py)
    self.psi = self._heading()
    self.kappa = self._curvature()
    self.features = self._features()
    self.ready = True

  def _heading(self) -> np.ndarray:
    n = len(self.s)
    psi = np.zeros(n)
    for i in range(n):
      s0 = max(0.0, self.s[i] - HEADING_HALF_M)
      s1 = min(float(self.s[-1]), self.s[i] + HEADING_HALF_M)
      x0 = float(np.interp(s0, self.s, self.x))
      y0 = float(np.interp(s0, self.s, self.y))
      x1 = float(np.interp(s1, self.s, self.x))
      y1 = float(np.interp(s1, self.s, self.y))
      psi[i] = math.atan2(x1 - x0, y1 - y0)
    # End chords are clipped, so use the local tangent there. The heading change
    # of the resampled route is then preserved by the curvature integral.
    psi[0] = math.atan2(self.x[1] - self.x[0], self.y[1] - self.y[0])
    psi[-1] = math.atan2(self.x[-1] - self.x[-2], self.y[-1] - self.y[-2])
    return np.unwrap(psi)

  def _curvature(self) -> np.ndarray:
    n = len(self.s)
    kappa = np.zeros(n)
    for i in range(n):
      s0 = max(0.0, self.s[i] - CURV_HALF_M)
      s1 = min(float(self.s[-1]), self.s[i] + CURV_HALF_M)
      span = s1 - s0
      if span < 1e-3:
        continue
      p0 = float(np.interp(s0, self.s, self.psi))
      p1 = float(np.interp(s1, self.s, self.psi))
      kappa[i] = (p1 - p0) / span
    return kappa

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
    lo = int(np.clip(math.floor(s_lo / DS), 0, len(self.s) - 2))
    hi = int(np.clip(math.ceil(s_hi / DS), lo + 1, len(self.s) - 1))
    starts = np.c_[self.x[lo:hi], self.y[lo:hi]]
    ends = np.c_[self.x[lo + 1:hi + 1], self.y[lo + 1:hi + 1]]
    idx, frac, dist = nearest_segment(starts, ends, np.asarray(point, dtype=np.float64))
    return float(self.s[lo + idx] + frac * DS), float(dist)

  def xy_at(self, s: float) -> tuple[float, float]:
    return float(np.interp(s, self.s, self.x)), float(np.interp(s, self.s, self.y))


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

  def predict(self, v_ego: float) -> None:
    step = max(float(v_ego), 0.0) * DT_CTRL
    self.s_est += step
    self.dr_since_fix += step
    if self.dr_since_fix > DR_MAX_M:
      self.available = False

  def correct(self, profile: RouteCurvatureProfile, fix_xy, bearing_deg, speed: float,
              bearing_acc_deg, t_now: float, t_fix: float, full_search: bool) -> None:
    if not profile.ready:
      return
    if full_search or not self._have_fix:
      s_lo, s_hi = 0.0, float(profile.s[-1])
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
    if bearing_deg is not None and _finite(bearing_deg) and speed > 5.0:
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
    elif on:
      self._on_count += 1
      self._off_count = 0
      if self._on_count >= 2:
        self.on_route = True
    self.available = self.on_route and self.dr_since_fix <= DR_MAX_M

  def sync_onset(self, profile: RouteCurvatureProfile, kappa_meas: float) -> None:
    feature = _next_feature(profile, self.s_est)
    if feature is None:
      return
    start, _end, sign, _dpsi = feature
    if start - 12.0 <= self.s_est < start and sign * kappa_meas >= 0.04:
      self.s_est = start

  def _in_feature(self, profile: RouteCurvatureProfile) -> bool:
    for start, end, _sign, _dpsi in profile.features:
      if start - 12.0 <= self.s_est <= end + 10.0:
        return True
    return False


def _next_feature(profile: RouteCurvatureProfile, s_est: float):
  for feature in profile.features:
    if s_est <= feature[1] + 10.0:
      return feature
  return None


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


def fresh_gps(sm, now_ns: int):
  best = None
  best_t = -1
  for service in ('gpsLocationExternal', 'gpsLocation'):
    try:
      if not sm.valid[service]:
        continue
      msg = sm[service]
      if not bool(getattr(msg, 'hasFix', False)):
        continue
      sent = int(sm.logMonoTime[service])
      age = (int(now_ns) - sent) * 1e-9
      if -1e-3 <= age < GPS_MAX_AGE_S and sent > best_t:
        best = (service, msg, sent)
        best_t = sent
    except (KeyError, TypeError, AttributeError):
      continue
  return best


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
    self.local = []
    self.profile = RouteCurvatureProfile()
    self.changed = False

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
    if key != self.key:
      self.key = key
      self.coords = coords
      self.cursor = 0
      self.local = []
      self.profile = RouteCurvatureProfile()
      self.changed = True
    if self.profile.ready:
      return
    end = min(n, self.cursor + ROUTE_CHUNK)
    origin = (float(self.coords[0].longitude), float(self.coords[0].latitude))
    chunk = [(float(self.coords[i].longitude), float(self.coords[i].latitude)) for i in range(self.cursor, end)]
    if chunk:
      local = local_meters(chunk, origin)
      self.local.extend((float(p[0]), float(p[1])) for p in local)
    self.cursor = end
    if self.cursor >= n and len(self.local) >= 2:
      xs = [p[0] for p in self.local]
      ys = [p[1] for p in self.local]
      self.profile = RouteCurvatureProfile.from_local_xy(xs, ys)
      self.profile.origin = origin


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
    self._feature_key = None
    self._cancelled = set()
    self._ramp_latched = set()
    self._frames = 0
    self._enabled = True
    self._dest = None
    self._last_mode = 'pass'
    self.debug = NavTurnDebug()

  def update(self, k_in, CS, sm, curvature, VM, lp, lat_delay, active) -> float:
    k_in = float(k_in)
    self._frames += 1
    if self._frames == 1 or self._frames % PARAM_CACHE_FRAMES == 0:
      self._read_params()
    self._observe_route(sm)
    self._track(CS, sm, curvature)
    if not self._can_assist(CS, sm, active):
      return self._release(k_in, 'pass')
    feature = self._active_feature(CS, sm)
    maneuver_dir = self._maneuver_direction(CS, sm)
    k_out = k_in
    k_nav = 0.0
    sign = 0
    if feature is not None:
      _start, _end, sign, _dpsi = feature
      k_nav = self._nav_target(sign, CS, curvature, lat_delay)
      k_out = self._blend(k_in, k_nav, sign, CS)
    elif maneuver_dir != 0:
      sign = maneuver_dir
    k_out = self._apply_intent(k_out, k_in, sign, CS, VM, lp, lat_delay, curvature, feature is not None or maneuver_dir != 0)
    self.debug = NavTurnDebug('assist' if self._w > 0 else 'idle', k_nav, k_out, self._w,
                              self._est.s_est, self._est.xtrack, sign)
    self._note_mode(self.debug.mode, sign)
    return float(k_out)

  def _read_params(self) -> None:
    try:
      self._enabled = bool(self._params.get_bool('NavTurnAssistEnabled'))
      self._dest = self._params.get('NavDestination')
    except Exception:
      self._enabled = False
      self._dest = None

  def _observe_route(self, sm) -> None:
    try:
      if sm.valid['navRoute']:
        before = self._route.key
        self._route.observe(sm['navRoute'])
        if self._route.changed and self._route.key != before:
          self._route.changed = False
          self._est.reset()
          self._cancelled.clear()
          self._ramp_latched.clear()
          self._w = 0.0
    except (KeyError, TypeError, AttributeError):
      return

  def _track(self, CS, sm, curvature) -> None:
    try:
      v_ego = float(CS.vEgo)
    except (TypeError, ValueError, AttributeError):
      return
    self._est.predict(v_ego)
    if not self._route.profile.ready:
      return
    try:
      now_ns = int(sm.logMonoTime['carState'])
    except (KeyError, TypeError, AttributeError):
      now_ns = 0
    fix = fresh_gps(sm, now_ns if now_ns else 0)
    if fix is not None:
      _service, msg, sent = fix
      if sent != self._est._last_fix_mono:
        acc = getattr(msg, 'horizontalAccuracy', 0.0)
        if _finite(msg.longitude) and _finite(msg.latitude) and (not _finite(acc) or float(acc) <= GPS_ACC_MAX_M):
          local = local_meters([[float(msg.longitude), float(msg.latitude)]], self._route.profile.origin)[0]
          bearing = getattr(msg, 'bearingDeg', None)
          bacc = getattr(msg, 'bearingAccuracyDeg', getattr(msg, 'bearingAccuracy', None))
          self._est.correct(
            self._route.profile, local, bearing, v_ego, bacc,
            now_ns * 1e-9, sent * 1e-9, full_search=not self._est._have_fix,
          )
          self._est._last_fix_mono = sent
    self._est.sync_onset(self._route.profile, float(curvature))

  def _can_assist(self, CS, sm, active) -> bool:
    if not active or not self._enabled or not self._dest:
      return False
    if not self._route.profile.ready or not self._est.available:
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

  def _active_feature(self, CS, sm):
    profile = self._route.profile
    feature = _next_feature(profile, self._est.s_est)
    if feature is None:
      self._leave_feature()
      return None
    start, end, sign, dpsi = feature
    try:
      v_ego = float(CS.vEgo)
      lat_delay = 0.3
    except (TypeError, ValueError, AttributeError):
      return None
    la = float(np.clip(v_ego * (lat_delay + 0.3), 2.0, 15.0))
    if not (start - max(la, 5.0) - 5.0 <= self._est.s_est <= end + 10.0):
      self._leave_feature()
      return None
    key = (round(start, 1), round(end, 1), sign)
    if key in self._cancelled:
      return None
    if self._feature_key != key:
      self._feature_key = key
      self._psi_entry = profile.psi_at(self._est.s_est)
      self._psi_ego = 0.0
    if self._direction_conflict(sm, sign):
      self._cancelled.add(key)
      self._log('disable', 'direction', dpsi, CS)
      return None
    if not self._ramp_confirmed(sm, CS, start, end, sign, key):
      return None
    return feature

  def _leave_feature(self) -> None:
    self._feature_key = None
    self._psi_entry = None
    self._psi_ego = 0.0

  def _direction_conflict(self, sm, sign: int) -> bool:
    try:
      instr = sm['navInstruction']
      direction = hint_direction(getattr(instr, 'maneuverType', ''), getattr(instr, 'maneuverModifier', ''))
      dist = float(instr.maneuverDistance)
    except (KeyError, TypeError, AttributeError, ValueError):
      return False
    if direction == 0:
      return False
    point = self._est.s_est + dist
    feature = _next_feature(self._route.profile, self._est.s_est)
    if feature is None:
      return False
    start, end, fsign, _ = feature
    mid = 0.5 * (start + end)
    return abs(point - mid) <= 25.0 and direction == -fsign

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

  def _nav_target(self, sign, CS, curvature, lat_delay) -> float:
    v_ego = float(CS.vEgo)
    la = float(np.clip(v_ego * (float(lat_delay) + 0.3), 2.0, 15.0))
    profile = self._route.profile
    k_ff = profile.kappa_at(self._est.s_est + la)
    if self._psi_entry is None:
      self._psi_entry = profile.psi_at(self._est.s_est)
    self._psi_ego += float(curvature) * v_ego * DT_CTRL
    psi_route = profile.psi_at(self._est.s_est) - self._psi_entry
    length = max(10.0, 2.0 * v_ego)
    k_fb = float(np.clip((psi_route - self._psi_ego) / length, -K_FB_MAX, K_FB_MAX))
    allow = curvature_allowance(v_ego)
    target = k_ff + k_fb
    # Steering lag otherwise finishes a sharp low-speed turn past the exit road.
    if v_ego <= 15.0 / 3.6:
      target *= 1.18
    return float(np.clip(target, -allow, allow))

  def _blend(self, k_in, k_nav, sign, CS) -> float:
    v_ego = float(CS.vEgo)
    # At or below 15 km/h, command the route curvature in full so a sharp turn is followed.
    blend = 1.0 if v_ego <= 15.0 / 3.6 else NAV_BLEND
    target_w = blend * speed_weight(v_ego)
    if target_w > self._w:
      self._w = min(target_w, self._w + DT_CTRL / RAMP_UP_S)
    else:
      self._w = max(target_w, self._w - DT_CTRL / RAMP_DOWN_S)
    if sign * k_in <= -NAV_MODEL_OPPOSE:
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
      return sign * max(sign * k_out, sign * k_drv)
    if sign != 0 and self._intent.direction == -sign:
      if self._intent.opposite_cancel(sign, torque) and self._feature_key is not None:
        self._cancelled.add(self._feature_key)
        self._log('cancel', 'opposite', 0.0, CS)
      return k_drv
    if sign == 0:
      return self._intent.direction * max(self._intent.direction * k_in, self._intent.direction * k_drv)
    return k_out

  def _release(self, k_in: float, mode: str) -> float:
    if self._w > 0.0:
      self._w = max(0.0, self._w - DT_CTRL / RAMP_DOWN_S)
    self.debug = NavTurnDebug(mode, 0.0, k_in, self._w, self._est.s_est, self._est.xtrack, 0)
    self._note_mode(mode, 0)
    return k_in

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
