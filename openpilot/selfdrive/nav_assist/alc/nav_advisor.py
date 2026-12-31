"""Nav auto lane change advisor.

Motorway exits and forks may prompt inside 500 m. Left, right and U-turn
maneuvers may prompt only from 300 m to 150 m, one lane toward the turn, and
never when the model shows the car is already in that outer lane.
Roundabouts, arrive, and sided keep guides never prompt.

A prompt requires a fresh real GPS fix, not dead reckoning. Mapbox never sets
isMotorway, so motorway prompts do not fire on Mapbox routes. Turns are not
motorway-only. The advisor never commands the real lamps.
"""
from __future__ import annotations

import collections
import math
from types import SimpleNamespace

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.alc.controller import (
  LaneChangeAdvisor, LaneChangeProposal, NO_PROPOSAL,
)
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN
from openpilot.selfdrive.nav_assist.common.gps import fresh_gps_fix
from openpilot.selfdrive.nav_assist.hint.advisor import HintStage, ManeuverKind, NavLaneAdvisor
from openpilot.selfdrive.nav_assist.common.maneuver import (
  maneuver_direction, select_lane_hint_index, turn_direction,
)
from openpilot.selfdrive.navigation.route import RouteTracker, local_meters

AUTO_LC_TYPES = {'off ramp', 'fork'}
MIN_MOTORWAY_SEG_M = 1000.0
MIN_SPEED_MS = 60.0 / 3.6
FIRST_SEEN_MIN_M = 600.0
TURN_WINDOW_FAR_M = 300.0
TURN_WINDOW_NEAR_M = 150.0
TURN_FIRST_SEEN_MIN_M = 400.0  # turn prompts start at 300 m; 100 m margin, same idea as 600 m
NAV_STALE_S = 2.5
PAIR_MAX_SKEW_S = 0.5
GPS_FRESH_S = 1.5
POST_FIX_GUARD_S = 1.0
MAX_ROUTE_LATERAL_M = 15.0
ROUTE_CHUNK_PTS = 2000
ADJ_IDXS = (5, 9, 13, 17)
ADJ_INNER_PROB_MIN = 0.5
ADJ_OUTER_PROB_MIN = 0.7
ADJ_WIDTH_MIN_M = 2.8
ADJ_WIDTH_MAX_M = 4.2
ADJ_EDGE_GAP_MIN_M = 1.0
ADJ_EDGE_STD_MAX = 1.0
ADJ_STABLE_S = 1.0
# Left and U-turn ALC only when the left road edge sits just beyond the target lane.
# A farther edge means the adjacent space may be an oncoming lane.
LEFT_EDGE_GAP_MAX_M = 2.0
LEFT_EDGE_STD_MAX = 0.5
UTURN_STABLE_S = 2.0
ONCOMING_HOLD_S = 3.0
ONCOMING_SPEED_MPS = -2.0
# Ego left line to left road edge must span the ego lane plus the target lane.
SAME_DIR_SPAN_MIN_M = 4.5
PARAM_CACHE_S = 1.0
PROMPTED_MAX = 256

NAV_SERVICES = ['navInstruction', 'navLaneHintContext', 'navRoute', 'gpsLocation', 'gpsLocationExternal', 'radarState']
# One same-direction lane is not enough for a left or U-turn change.
SAME_DIR_LANE_MIN = 2
ROUTE_LEFT_MIN_M = 0.4
ROUTE_LEFT_MAX_M = 3.5
# GPS noise can move one fix across the band. Require the filtered offset to stay there.
TWO_WAY_HOLD_S = 1.0
TWO_WAY_FILTER = 0.3


def adjacent_lane_evidence(m, direction) -> bool:
  """True only when the adjacent space looks like a lane at several distances."""
  try:
    s = -1.0 if direction < 0 else 1.0
    inner, outer, edge = (1, 0, 0) if direction < 0 else (2, 3, 1)
    inner_p = float(m.laneLineProbs[inner])
    outer_p = float(m.laneLineProbs[outer])
    edge_std = float(m.roadEdgeStds[edge])
    if not (math.isfinite(inner_p) and math.isfinite(outer_p) and math.isfinite(edge_std)):
      return False
    if inner_p < ADJ_INNER_PROB_MIN or outer_p < ADJ_OUTER_PROB_MIN or edge_std > ADJ_EDGE_STD_MAX:
      return False
    for idx in ADJ_IDXS:
      y_in = s * float(m.laneLines[inner].y[idx])
      y_out = s * float(m.laneLines[outer].y[idx])
      y_edge = s * float(m.roadEdges[edge].y[idx])
      if not (math.isfinite(y_in) and math.isfinite(y_out) and math.isfinite(y_edge)):
        return False
      width = y_out - y_in
      if not (ADJ_WIDTH_MIN_M <= width <= ADJ_WIDTH_MAX_M):
        return False
      if not (y_edge - y_out > ADJ_EDGE_GAP_MIN_M):
        return False
    return True
  except (AttributeError, IndexError, TypeError, ValueError):
    return False


def already_in_turn_lane(m, direction) -> bool:
  """True when the model shows no adjacent lane on the turn side."""
  return not adjacent_lane_evidence(m, direction)


def left_edge_gap_m(m) -> float | None:
  """Distance from the left target-lane outer line to the left road edge, or None."""
  try:
    gaps = []
    for idx in ADJ_IDXS:
      y_out = -1.0 * float(m.laneLines[0].y[idx])
      y_edge = -1.0 * float(m.roadEdges[0].y[idx])
      if not (math.isfinite(y_out) and math.isfinite(y_edge)):
        return None
      gaps.append(y_edge - y_out)
    return min(gaps)
  except (AttributeError, IndexError, TypeError, ValueError):
    return None


def same_direction_left_lane(m) -> bool:
  """True only when the left adjacent lane looks like the last same-direction lane.

  A 1-2 m curb gap alone also matches a one-lane two-way road. Require a confident
  left edge and a span from the ego left line to that edge of at least two lanes.
  """
  if not adjacent_lane_evidence(m, -1):
    return False
  try:
    if float(m.roadEdgeStds[0]) > LEFT_EDGE_STD_MAX:
      return False
  except (AttributeError, IndexError, TypeError, ValueError):
    return False
  gap = left_edge_gap_m(m)
  if gap is None or not (ADJ_EDGE_GAP_MIN_M < gap <= LEFT_EDGE_GAP_MAX_M):
    return False
  try:
    spans = []
    for idx in ADJ_IDXS:
      y_ego_left = -1.0 * float(m.laneLines[1].y[idx])
      y_edge = -1.0 * float(m.roadEdges[0].y[idx])
      if not (math.isfinite(y_ego_left) and math.isfinite(y_edge)):
        return False
      spans.append(y_edge - y_ego_left)
    if min(spans) < SAME_DIR_SPAN_MIN_M:
      return False
  except (AttributeError, IndexError, TypeError, ValueError):
    return False
  return True


def oncoming_target_lead(model, sm, direction, v_ego, radar_sm=None) -> bool:
  """True when a lead in the target lane is closing faster than ego speed.

  Model leads use device-frame y (right positive) and absolute speed v.
  Radar leads use yRel (left positive) and vRel. Both are converted to the
  model lane frame before the lane-band check.

  This check is limited on real messages. LeadDataV3.v is an absolute norm
  speed, so a model lead is never slower than zero and cannot look oncoming.
  radarState leadOne and leadTwo are tracks matched to the ego-path lead, so
  they are rarely in the adjacent lane. liveTracks is not read here. Do not
  treat this block as the only two-way-road safeguard.
  """
  if direction == 0:
    return False
  band = _target_lane_band(model, direction)
  if band is None:
    return False
  y_lo, y_hi = band
  leads = []
  try:
    raw = getattr(model, 'leadsV3', None)
    if raw is not None:
      leads.extend(raw[i] for i in range(len(raw)))
  except (TypeError, AttributeError):
    pass
  for source in (sm, radar_sm):
    try:
      if source is None or not source.valid.get('radarState', False):
        continue
      radar = source['radarState']
      for name in ('leadOne', 'leadTwo'):
        lead = getattr(radar, name, None)
        if lead is not None and bool(getattr(lead, 'present', False)):
          leads.append(lead)
    except (AttributeError, KeyError, TypeError):
      continue
  for lead in leads:
    try:
      y = _lead_y(lead)
      v_rel = _lead_v_rel(lead, v_ego)
      prob = _lead_prob(lead)
    except (AttributeError, IndexError, TypeError, ValueError):
      continue
    if y is None or v_rel is None or prob < 0.5:
      continue
    if y_lo <= y <= y_hi and v_rel < -abs(float(v_ego)) and v_rel < ONCOMING_SPEED_MPS:
      return True
  return False


def _target_lane_band(model, direction):
  try:
    if direction < 0:
      y_outer = float(model.laneLines[0].y[0])
      y_inner = float(model.laneLines[1].y[0])
    else:
      y_inner = float(model.laneLines[2].y[0])
      y_outer = float(model.laneLines[3].y[0])
    return (min(y_outer, y_inner), max(y_outer, y_inner))
  except (AttributeError, IndexError, TypeError, ValueError):
    return None


def _seq0(value):
  """First sample of a Python sequence or a cereal list."""
  if value is None or isinstance(value, (str, bytes)):
    return None
  try:
    return float(value[0])
  except (TypeError, IndexError, KeyError, ValueError):
    try:
      return float(value)
    except (TypeError, ValueError):
      return None


def _lead_y(lead):
  # Model LeadDataV3.y is right-positive, same frame as laneLines.y.
  y = _seq0(getattr(lead, 'y', None))
  if y is not None and getattr(lead, 'yRel', None) is None:
    return y
  # Radar LeadData.yRel is left-positive.
  y_rel = getattr(lead, 'yRel', None)
  if y_rel is not None:
    return -float(y_rel)
  return y


def _lead_v_rel(lead, v_ego):
  v_rel = getattr(lead, 'vRel', None)
  if v_rel is not None:
    return float(v_rel)
  # Model LeadDataV3.v is absolute speed.
  v = _seq0(getattr(lead, 'v', None))
  if v is None:
    return None
  return float(v) - float(v_ego)


def _lead_prob(lead) -> float:
  if getattr(lead, 'present', None) is not None and getattr(lead, 'prob', None) is None:
    model_prob = getattr(lead, 'modelProb', 1.0)
    return float(model_prob) if model_prob is not None else 1.0
  prob = getattr(lead, 'prob', 1.0)
  sample = _seq0(prob)
  return 1.0 if sample is None else sample


def lane_guidance_count(instruction) -> int | None:
  lanes = getattr(instruction, 'lanes', None)
  if lanes is None:
    return None
  try:
    count = len(lanes)
  except TypeError:
    return None
  return count if count > 0 else None


class AdjacentLaneStability:
  def __init__(self):
    self._dir = 0
    self._since = None

  def reset(self) -> None:
    self._dir = 0
    self._since = None

  def update(self, evidence: bool, direction: int, now: float) -> bool:
    if not evidence or direction == 0 or direction != self._dir:
      self._dir = direction if evidence else 0
      self._since = now if evidence and direction != 0 else None
      return False
    if self._since is None:
      self._since = now
    return self.stable_for(now, ADJ_STABLE_S)

  def stable_for(self, now: float, need_s: float) -> bool:
    if self._since is None:
      return False
    return (now - self._since) + 1e-9 >= float(need_s)


class _CachedParams:
  def __init__(self, params):
    self._params = params
    self._last = -1e9
    self._assist = False
    self._dest = None
    self._manual = None

  def refresh(self, now: float) -> None:
    if now - self._last < PARAM_CACHE_S:
      return
    try:
      self._assist = bool(self._params.get_bool('NavLateralAssistEnabled'))
      self._dest = self._params.get('NavDestination')
      self._manual = self._params.get('NavLaneHintManual')
    except Exception:
      self._assist = False
      self._dest = None
    self._last = now

  def get(self, key):
    if key == 'NavDestination':
      return self._dest
    if key == 'NavLaneHintManual':
      return self._manual
    return self._params.get(key)

  def get_bool(self, key):
    if key == 'NavLateralAssistEnabled':
      return self._assist
    return bool(self._params.get_bool(key))

  def put(self, key, value, block=True):
    return self._params.put(key, value, block=block)


class _NavView:
  """Hint-advisor view: nav from the ALC subscriber, carState from modeld."""

  def __init__(self, car_sm, params):
    self._car_sm = car_sm
    self._params = params
    self.instruction = None
    self.context = None
    self.valid = {'navInstruction': False, 'navLaneHintContext': False, 'carState': False}
    self.alive = {'navInstruction': False}

  def set_pair(self, instruction, context, alive: bool, car_valid: bool) -> None:
    self.instruction = instruction
    self.context = context
    self.valid['navInstruction'] = instruction is not None and alive
    self.valid['navLaneHintContext'] = context is not None and alive
    self.alive['navInstruction'] = bool(alive)
    self.valid['carState'] = car_valid

  def __getitem__(self, key):
    if key == 'navInstruction':
      return self.instruction
    if key == 'navLaneHintContext':
      return self.context
    if key == 'carState':
      return self._car_sm['carState']
    raise KeyError(key)


class _RouteLoader:
  def __init__(self):
    self.key = None
    self.points = []
    self.cursor = 0
    self.tracker = None
    self.ready = False
    self.last_read = 0

  def reset(self) -> None:
    self.key = None
    self.points = []
    self.cursor = 0
    self.tracker = None
    self.ready = False
    self.last_read = 0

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
      self.points = []
      self.cursor = 0
      self.tracker = None
      self.ready = False
    if self.ready:
      self.last_read = 0
      return
    end = min(n, self.cursor + ROUTE_CHUNK_PTS)
    self.last_read = end - self.cursor
    for i in range(self.cursor, end):
      c = coords[i]
      self.points.append((float(c.longitude), float(c.latitude)))
    self.cursor = end
    if self.cursor >= n:
      self.tracker = RouteTracker(np.asarray(self.points, dtype=np.float64))
      self.ready = True

  def lateral_m(self, lon: float, lat: float) -> float | None:
    if not self.ready or self.tracker is None:
      return None
    progress = self.tracker.project(lon, lat)
    pose_lon, pose_lat, _ = self.tracker.pose(progress)
    delta = local_meters([[lon, lat]], [pose_lon, pose_lat])[0]
    return float(np.hypot(delta[0], delta[1]))

  def signed_left_m(self, lon: float, lat: float) -> float | None:
    """Car offset from the route. Positive means the car is left of the route."""
    if not self.ready or self.tracker is None:
      return None
    progress = self.tracker.project(lon, lat)
    pose_lon, pose_lat, bearing = self.tracker.pose(progress)
    east, north = local_meters([[lon, lat]], [pose_lon, pose_lat])[0]
    heading = math.radians(float(bearing))
    return float(east * (-math.cos(heading)) + north * math.sin(heading))


class NavLaneChangeAdvisor(LaneChangeAdvisor):
  def __init__(self, CP, params, *, nav_sm_factory=None):
    self._CP = CP
    self._params = _CachedParams(params)
    self._nav_sm_factory = nav_sm_factory
    self._nav_sm = None
    self._hint = None
    self._view = None
    self._prompted = collections.deque(maxlen=PROMPTED_MAX)
    self._held_pair = None
    self.reset(0.0)

  def reset(self, now: float) -> None:
    self._t_enable = float(now)
    self._held_pair = None
    self._first_seen = {}
    self._fresh_since = None
    self._fix_was_fresh = False
    self._counted = []
    self._last_pair_t = None
    self._last_pair_id = ''
    self._progress_ok = False
    self._stability = AdjacentLaneStability()
    self._route = _RouteLoader()
    self._last_fix_mono = None
    self._lateral = None
    self._hint = None
    self._evidence_logged = set()
    self._oncoming_until = 0.0
    self._signed_left = None
    self._two_way_since = None
    self._two_way_latched = ''

  def on_prompt(self, proposal: LaneChangeProposal, now: float) -> None:
    if proposal.maneuver_id:
      self._prompted.append(proposal.maneuver_id)

  def evaluate(self, sm, model_v2, now: float) -> LaneChangeProposal:
    self._params.refresh(now)
    nav = self._nav()
    nav.update(0)
    self._update_fix(nav, now)
    self._load_route(nav)
    pair = self._consistent_pair(nav, now)
    self._note_seen(pair)
    self._note_pair(pair, now)
    proposal = self._propose(sm, nav, model_v2, now, pair)
    return proposal

  def _nav(self):
    if self._nav_sm is None:
      if self._nav_sm_factory is not None:
        self._nav_sm = self._nav_sm_factory()
      else:
        import openpilot.cereal.messaging as messaging
        self._nav_sm = messaging.SubMaster(NAV_SERVICES)
    return self._nav_sm

  def _update_fix(self, nav, now: float) -> None:
    source = fresh_gps_fix(nav, now, GPS_FRESH_S)
    fresh = source is not None
    if fresh and not self._fix_was_fresh:
      self._fresh_since = now
      self._counted = []
      self._progress_ok = False
      if self._route.tracker is not None:
        self._route.tracker.progress = -np.inf
    if not fresh:
      self._fresh_since = None
      self._counted = []
      self._progress_ok = False
    self._fix_was_fresh = fresh
    self._fix_source = source

  def _load_route(self, nav) -> None:
    try:
      if nav.valid['navRoute']:
        self._route.observe(nav['navRoute'])
    except (KeyError, TypeError, AttributeError):
      return

  def _consistent_pair(self, nav, now: float):
    try:
      if not (nav.valid['navInstruction'] and nav.valid['navLaneHintContext']):
        return None
      t_i = nav.logMonoTime['navInstruction'] * 1e-9
      t_c = nav.logMonoTime['navLaneHintContext'] * 1e-9
    except (KeyError, TypeError, AttributeError):
      return None
    if abs(t_i - t_c) > PAIR_MAX_SKEW_S:
      return getattr(self, '_held_pair', None)
    if now - t_i > NAV_STALE_S or t_i < self._t_enable:
      return None
    pair = (nav['navInstruction'], nav['navLaneHintContext'], t_i)
    self._held_pair = pair
    return pair

  def _note_seen(self, pair) -> None:
    if pair is None:
      return
    instruction, context, _t = pair
    mid, dist = self._pair_target(instruction, context)
    if mid and dist is not None and mid not in self._first_seen:
      self._first_seen[mid] = dist

  def _note_pair(self, pair, now: float) -> None:
    if pair is None or self._fresh_since is None:
      return
    instruction, context, t_i = pair
    if t_i < self._fresh_since + POST_FIX_GUARD_S or t_i < self._t_enable:
      return
    if self._last_pair_t is not None and t_i == self._last_pair_t:
      self._progress_ok = self._progress_holds(now)
      return
    mid, dist = self._pair_target(instruction, context)
    self._counted.append((t_i, mid, dist))
    self._counted = self._counted[-2:]
    self._last_pair_t = t_i
    self._progress_ok = self._progress_holds(now)

  def _progress_holds(self, now: float) -> bool:
    if len(self._counted) < 2:
      return False
    (_t0, id0, d0), (t1, id1, d1) = self._counted
    if not id0 or id0 != id1 or d0 is None or d1 is None:
      return False
    if not (d1 < d0):
      return False
    return (now - t1) <= NAV_STALE_S

  def _pair_target(self, instruction, context):
    try:
      mans = list(getattr(instruction, 'allManeuvers', None) or [])
      idx = select_lane_hint_index(mans) if mans else None
      dist = float(mans[idx].distance) if idx is not None else None
    except (TypeError, ValueError, IndexError, AttributeError):
      dist = None
    mid = str(getattr(context, 'maneuverId', '') or '')
    return mid, dist

  def _propose(self, sm, nav, model_v2, now, pair) -> LaneChangeProposal:
    fail = LaneChangeProposal(reason='nav')
    if pair is None:
      return fail
    instruction, context, _t = pair
    if self._view is None:
      self._view = _NavView(sm, self._params)
    car_valid = False
    try:
      car_valid = bool(sm.valid['carState'])
    except (KeyError, TypeError, AttributeError):
      car_valid = False
    self._view.set_pair(instruction, context, True, car_valid)
    if self._hint is None:
      self._hint = NavLaneAdvisor(params=self._params, sm=self._view, auto_record=False)
    else:
      self._hint._sm = self._view
      self._hint._params = self._params
    state = self._hint.state()
    mid = str(getattr(context, 'maneuverId', '') or '')
    dist = state.distance_m
    direction = int(state.direction)
    base = {'direction': direction, 'maneuver_id': mid or state.maneuver_id, 'distance_m': dist}

    try:
      mans = list(getattr(instruction, 'allManeuvers', None) or [])
    except (TypeError, AttributeError):
      mans = []
    idx = select_lane_hint_index(mans) if mans else None
    if idx is None:
      return LaneChangeProposal(reason='target', **base)
    target = mans[idx]
    ttype = getattr(target, 'type', '')
    tmod = getattr(target, 'modifier', '')
    lane_dir = maneuver_direction(ttype, tmod)
    turn_dir = turn_direction(ttype, tmod)
    is_turn = state.kind is ManeuverKind.turn and turn_dir != 0
    is_lane = state.kind is ManeuverKind.lane and lane_dir != 0

    if is_turn:
      if state.stage != HintStage.small or direction != turn_dir:
        return LaneChangeProposal(reason='hint', **base)
      if dist is None or not (TURN_WINDOW_NEAR_M < dist <= TURN_WINDOW_FAR_M):
        return LaneChangeProposal(reason='window', **base)
    elif is_lane:
      if state.stage != HintStage.large or direction == 0:
        return LaneChangeProposal(reason='hint', **base)
    else:
      return LaneChangeProposal(reason='hint', **base)

    if is_lane:
      if ttype not in AUTO_LC_TYPES or lane_dir != direction:
        return LaneChangeProposal(reason='target', **base)
    elif turn_dir != direction:
      return LaneChangeProposal(reason='target', **base)

    if not mid or mid != state.maneuver_id or not bool(getattr(context, 'hasManeuverLocation', False)):
      return LaneChangeProposal(reason='context', **base)

    if is_lane:
      seg = float(getattr(context, 'motorwaySegmentLengthM', 0.0) or 0.0)
      if not bool(getattr(context, 'isMotorway', False)) or seg < MIN_MOTORWAY_SEG_M:
        return LaneChangeProposal(reason='motorway', **base)

    try:
      v_ego = float(sm['carState'].vEgo)
    except (KeyError, TypeError, AttributeError, ValueError):
      return LaneChangeProposal(reason='speed', **base)
    if is_lane and v_ego < MIN_SPEED_MS:
      return LaneChangeProposal(reason='speed', **base)
    if is_turn and v_ego < LANE_CHANGE_SPEED_MIN:
      return LaneChangeProposal(reason='speed', **base)

    if is_lane:
      window = max(100.0, v_ego * 8.0)
      if dist is None or not (window <= dist <= 500.0):
        return LaneChangeProposal(reason='window', **base)

    if not self._progress_ok:
      return LaneChangeProposal(reason='nav', **base)
    if self._fresh_since is None:
      return LaneChangeProposal(reason='gps', **base)

    lateral = self._route_lateral(nav, now)
    if lateral is None or lateral > MAX_ROUTE_LATERAL_M:
      return LaneChangeProposal(reason='route', **base)

    keep_ok = True
    seen_min = TURN_FIRST_SEEN_MIN_M if is_turn else FIRST_SEEN_MIN_M
    seen = self._first_seen.get(mid)
    evidence = adjacent_lane_evidence(model_v2, direction)
    uturn = is_turn and str(getattr(target, 'modifier', '') or '').strip().lower() == 'uturn'
    if is_turn and direction < 0:
      evidence = same_direction_left_lane(model_v2)
    self._stability.update(evidence, direction, now)
    need_s = UTURN_STABLE_S if uturn else ADJ_STABLE_S
    stable = bool(evidence) and self._stability.stable_for(now, need_s)
    if is_turn and direction < 0:
      lanes = lane_guidance_count(pair[0])
      if lanes is not None and lanes < SAME_DIR_LANE_MIN:
        evidence = False
      elif lanes is None and self._two_way_consistent(nav, mid, now):
        evidence = False
    if is_turn and direction != 0 and oncoming_target_lead(model_v2, sm, direction, v_ego, nav):
      self._oncoming_until = now + ONCOMING_HOLD_S
    oncoming = is_turn and now < self._oncoming_until
    if oncoming:
      evidence = False
    if is_turn and (already_in_turn_lane(model_v2, direction) or (direction < 0 and not evidence) or oncoming):
      return LaneChangeProposal(reason='oncoming' if oncoming else 'turn_lane', keep_ok=not oncoming, **base)
    start_ok = (
      keep_ok
      and seen is not None and seen >= seen_min
      and mid not in self._prompted
      and evidence
    )
    reason = ''
    if seen is None or seen < seen_min:
      reason = 'seen'
    elif mid in self._prompted:
      reason = 'prompted'
    elif not evidence:
      reason = 'lane'
    if start_ok and stable and mid not in self._evidence_logged:
      self._evidence_logged.add(mid)
      self._log_evidence(model_v2, direction, dist, v_ego)
    return LaneChangeProposal(
      direction=direction, maneuver_id=mid, distance_m=dist,
      start_ok=start_ok, keep_ok=keep_ok, nudgeless_ok=(stable and evidence), reason=reason,
    )

  def _route_lateral(self, nav, now: float) -> float | None:
    source = getattr(self, '_fix_source', None)
    if source is None:
      return None
    try:
      mono = nav.logMonoTime[source]
      if mono != self._last_fix_mono:
        fix = nav[source]
        self._lateral = self._route.lateral_m(float(fix.longitude), float(fix.latitude))
        self._last_fix_mono = mono
    except (KeyError, TypeError, AttributeError, ValueError):
      return None
    return self._lateral

  def _route_left_of_car(self, nav) -> bool:
    """True when the filtered route offset sits within one lane width to the car's left."""
    left = self._filtered_signed_left(nav)
    if left is None:
      return False
    # signed_left_m is positive when the car is left of the route, so the route
    # is to the car's left when this value is negative.
    return -ROUTE_LEFT_MAX_M <= left <= -ROUTE_LEFT_MIN_M

  def _filtered_signed_left(self, nav) -> float | None:
    source = getattr(self, '_fix_source', None)
    if source is None or not self._route.ready:
      return None
    try:
      fix = nav[source]
      left = self._route.signed_left_m(float(fix.longitude), float(fix.latitude))
    except (KeyError, TypeError, AttributeError, ValueError):
      return None
    if left is None:
      return None
    if self._signed_left is None:
      self._signed_left = float(left)
    else:
      self._signed_left = (1.0 - TWO_WAY_FILTER) * self._signed_left + TWO_WAY_FILTER * float(left)
    return self._signed_left

  def _two_way_consistent(self, nav, mid: str, now: float) -> bool:
    """Block a left or U-turn change only after the two-way offset stays consistent."""
    if mid and mid == self._two_way_latched:
      return True
    if not self._route_left_of_car(nav):
      self._two_way_since = None
      return False
    if self._two_way_since is None:
      self._two_way_since = float(now)
      return False
    if float(now) - self._two_way_since < TWO_WAY_HOLD_S:
      return False
    self._two_way_latched = mid
    return True

  def _log_evidence(self, model_v2, direction, dist, v_ego) -> None:
    try:
      s = -1.0 if direction < 0 else 1.0
      inner, outer, edge = (1, 0, 0) if direction < 0 else (2, 3, 1)
      widths = []
      gaps = []
      for idx in ADJ_IDXS:
        y_in = s * float(model_v2.laneLines[inner].y[idx])
        y_out = s * float(model_v2.laneLines[outer].y[idx])
        widths.append(y_out - y_in)
        gaps.append(s * float(model_v2.roadEdges[edge].y[idx]) - y_out)
      cloudlog.event(
        'nav_alc_evidence',
        outer_min=round(float(model_v2.laneLineProbs[outer]), 2),
        width_min=round(min(widths), 2),
        gap_min=round(min(gaps), 2),
        d_m=None if dist is None else int(round(float(dist) / 10.0) * 10),
        v_kph=int(round(v_ego * 3.6)),
        signed_left_m=None if self._signed_left is None else round(float(self._signed_left), 2),
      )
    except (AttributeError, IndexError, TypeError, ValueError):
      return


def create_advisor(CP, params, nav_sm_factory=None):
  return NavLaneChangeAdvisor(CP, params, nav_sm_factory=nav_sm_factory)


_ = (DT_MDL, NO_PROPOSAL, SimpleNamespace)
