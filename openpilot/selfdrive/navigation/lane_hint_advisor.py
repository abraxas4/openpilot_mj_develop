"""Lane-change hint strategy (information only; never steers).

Turns may drive ALC only through navigation/auto_lane_change.py, and only in
the turn window. This module itself never steers.

LaneChangeHint returns (direction, stage) plus optional text / remaining distance.
NavLaneAdvisor implements it from navInstruction + navLaneHintContext + Params.

Lookahead: NavInstruction.allManeuvers is scanned with select_lane_hint_index
so pass-through steps that name no side do not hide a later fork/ramp.
Older navd (empty allManeuvers) falls back to the current banner fields.

Start-position rules (fork/merge/ramp only; same for left and right):
  - motorway: arrow from min(1000, motorway_segment_length) (or 1000 if length unknown)
  - surface with last-intersection (Mapbox): after that intersection, at most 1000 m
  - surface with unknown intersections (Kakao / no data):
      text only from 1000 m → arrow_start; arrow from arrow_start
      arrow_start = manual distance if matched, else 300 m
  - manual match is by FORK coordinates in navLaneHintContext (from 1000 m out)

Turn hints (display only; never auto-record, never manual, ignore motorway):
  - text from 500 m to 300 m, small arrow from 300 m to 150 m, large at or under 150 m
  - turn ALC, when enabled, is decided in navigation/auto_lane_change.py

Display stages: none / small / large. Large is within HINT_LARGE_WITHIN_M.
Blinker same direction hides the hint; after it turns off, stay on small until
the maneuver is passed. Maneuver id change resets blinker state.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum

from openpilot.selfdrive.navigation.lane_hint_target import (
  ManeuverKind, _norm, hint_direction, maneuver_direction, maneuver_kind,
  select_lane_hint_index,
)

__all__ = [
  'HINT_END_M',
  'HINT_LARGE_WITHIN_M',
  'HINT_START_MOTORWAY_M',
  'HINT_START_NO_DATA_M',
  'TEXT_LEFTMOST',
  'TEXT_RIGHTMOST',
  'TURN_ARROW_START_M',
  'TURN_LARGE_WITHIN_M',
  'TURN_TEXT',
  'TURN_TEXT_START_M',
  'HintStage',
  'LaneChangeHint',
  'LaneChangeHintState',
  'ManeuverKind',
  'NavLaneAdvisor',
  'hint_direction',
  'maneuver_direction',
  'maneuver_kind',
  'prepare_lane_text',
  'prepare_turn_text',
  'resolve_arrow_start_m',
  'select_lane_hint_index',
]

# Tunable constants (meters). Keep at top of this file for log-based retuning.
HINT_START_MOTORWAY_M = 1000.0
HINT_LARGE_WITHIN_M = 500.0
HINT_START_NO_DATA_M = 300.0
HINT_END_M = -8.0

# Turn hints: display only, never ALC. Distances from a small set of turn approaches.
TURN_TEXT_START_M = 500.0
TURN_ARROW_START_M = 300.0
TURN_LARGE_WITHIN_M = 150.0
TURN_TEXT = {
  'left': "좌회전 차로로", 'sharp left': "좌회전 차로로", 'slight left': "왼쪽 차로로",
  'right': "우회전 차로로", 'sharp right': "우회전 차로로", 'slight right': "오른쪽 차로로",
  'uturn': "유턴 차로로",
}

TEXT_RIGHTMOST = "직진 차로 중 가장 오른쪽으로"
TEXT_LEFTMOST = "직진 차로 중 가장 왼쪽으로"


class HintStage(Enum):
  none = 0
  small = 1
  large = 2


@dataclass(frozen=True)
class LaneChangeHintState:
  direction: int  # -1 left, 0 none, +1 right
  stage: HintStage
  text: str = ""
  distance_m: float | None = None
  maneuver_id: str = ""
  kind: ManeuverKind = ManeuverKind.none

  @staticmethod
  def inactive() -> LaneChangeHintState:
    return LaneChangeHintState(0, HintStage.none)


def prepare_lane_text(direction: int, target_lane: int | None = None) -> str:
  if target_lane is not None and target_lane >= 1:
    return f"{int(target_lane)}차로로"
  if direction > 0:
    return TEXT_RIGHTMOST
  if direction < 0:
    return TEXT_LEFTMOST
  return ""


def prepare_turn_text(direction: int, modifier: str) -> str:
  text = TURN_TEXT.get(_norm(modifier))
  if text:
    return text
  if direction < 0:
    return "좌회전 차로로"
  if direction > 0:
    return "우회전 차로로"
  return ""


def resolve_arrow_start_m(
  *,
  is_motorway: bool,
  has_last_intersection: bool,
  last_intersection_to_maneuver_m: float,
  manual_distance_m: float | None,
  manual_motorway: bool = False,
  motorway_segment_length_m: float | None = None,
) -> float:
  """Priority: manual > provider motorway segment / last-intersection > 300 m default."""
  if manual_motorway:
    return HINT_START_MOTORWAY_M
  if manual_distance_m is not None:
    return float(min(HINT_START_MOTORWAY_M, max(0.0, manual_distance_m)))
  if is_motorway:
    if motorway_segment_length_m is not None and motorway_segment_length_m > 0.0:
      return float(min(HINT_START_MOTORWAY_M, motorway_segment_length_m))
    return HINT_START_MOTORWAY_M
  if has_last_intersection:
    return float(min(HINT_START_MOTORWAY_M, max(0.0, last_intersection_to_maneuver_m)))
  return HINT_START_NO_DATA_M


class LaneChangeHint(abc.ABC):
  @abc.abstractmethod
  def state(self) -> LaneChangeHintState:
    """Return direction/stage/text/distance. Unknown/errors => inactive."""


class NavLaneAdvisor(LaneChangeHint):
  def __init__(self, params=None, sm=None, auto_record: bool = True):
    self._params = params
    self._sm = sm
    self._auto_record = auto_record
    self._maneuver_id: str | None = None
    self._blinker_seen = False
    self._post_blinker_small_only = False
    self._auto_recorded_ids: set[str] = set()

  def _get_params(self):
    if self._params is None:
      raise RuntimeError('NavLaneAdvisor requires params')
    return self._params

  def _get_sm(self):
    if self._sm is None:
      raise RuntimeError('NavLaneAdvisor requires sm')
    return self._sm

  def _reset_passage_state(self, maneuver_id: str):
    self._maneuver_id = maneuver_id
    self._blinker_seen = False
    self._post_blinker_small_only = False

  def state(self) -> LaneChangeHintState:
    try:
      return self._state_inner()
    except Exception:
      return LaneChangeHintState.inactive()

  def _state_inner(self) -> LaneChangeHintState:
    params = self._get_params()
    if not params.get_bool("NavLateralAssistEnabled"):
      return LaneChangeHintState.inactive()
    if params.get("NavDestination") is None:
      return LaneChangeHintState.inactive()

    sm = self._get_sm()
    try:
      if not (sm.valid['navInstruction'] and sm.alive['navInstruction']):
        self._maneuver_id = None
        return LaneChangeHintState.inactive()
      instruction = sm['navInstruction']
    except (KeyError, TypeError):
      return LaneChangeHintState.inactive()
    if instruction is None:
      return LaneChangeHintState.inactive()

    target = self._target(instruction)
    if target is None:
      return LaneChangeHintState.inactive()

    t = getattr(target, 'type', '')
    mod = getattr(target, 'modifier', '')
    kind = maneuver_kind(t, mod)
    direction = hint_direction(t, mod)
    if direction == 0:
      return LaneChangeHintState.inactive()

    try:
      maneuver_dist = float(getattr(target, 'distance', 0.0))
    except (TypeError, ValueError):
      return LaneChangeHintState.inactive()

    ctx = self._read_hint_context(sm)
    maneuver_id = ctx['maneuver_id'] or (
      f"{getattr(target, 'type', '')}|{getattr(target, 'modifier', '')}"
    )
    if maneuver_id != self._maneuver_id:
      self._reset_passage_state(maneuver_id)

    # Past the maneuver (with a short hold): clear and allow auto-record once per id.
    if maneuver_dist < HINT_END_M:
      if kind is ManeuverKind.lane:
        self._maybe_auto_record(params, sm, direction, maneuver_id, ctx)
      return LaneChangeHintState.inactive()

    try:
      cs = sm['carState']
    except (KeyError, TypeError):
      cs = None

    same_blinker = False
    if cs is not None:
      left = bool(getattr(cs, 'leftBlinker', False))
      right = bool(getattr(cs, 'rightBlinker', False))
      same_blinker = (direction < 0 and left) or (direction > 0 and right)
      # Opposite blinker does not clear; only same-direction hides.
      if same_blinker:
        self._blinker_seen = True
        return LaneChangeHintState.inactive()
      if self._blinker_seen and not same_blinker:
        self._post_blinker_small_only = True

    if kind is ManeuverKind.turn:
      return self._turn_state(direction, _norm(mod), maneuver_dist, maneuver_id)

    manual = self._match_manual(params, direction, ctx)
    manual_dist = None
    manual_motorway = False
    target_lane = None
    if manual is not None:
      manual_dist = manual.get('distanceFromLastIntersectionM')
      manual_motorway = bool(manual.get('motorway'))
      target_lane = manual.get('targetLane')

    arrow_start = resolve_arrow_start_m(
      is_motorway=ctx['is_motorway'] or manual_motorway,
      has_last_intersection=ctx['has_last'],
      last_intersection_to_maneuver_m=ctx['last_to_maneuver'],
      manual_distance_m=manual_dist,
      manual_motorway=manual_motorway,
      motorway_segment_length_m=ctx['motorway_segment_length_m'],
    )

    is_motorway = ctx['is_motorway'] or manual_motorway
    has_last = ctx['has_last']
    last_to_maneuver = ctx['last_to_maneuver']

    # Mapbox-style: still approaching last intersection → text only inside 1000 m.
    signals_remain = has_last and maneuver_dist > last_to_maneuver + 1.0
    if signals_remain and maneuver_dist <= HINT_START_MOTORWAY_M:
      return LaneChangeHintState(
        direction=direction,
        stage=HintStage.none,
        text=prepare_lane_text(direction, target_lane),
        distance_m=maneuver_dist,
        maneuver_id=maneuver_id,
        kind=ManeuverKind.lane,
      )

    # Surface / unknown intersections: text from 1000 m down to arrow_start.
    if (not is_motorway) and (not has_last) and maneuver_dist <= HINT_START_MOTORWAY_M and maneuver_dist > arrow_start:
      return LaneChangeHintState(
        direction=direction,
        stage=HintStage.none,
        text=prepare_lane_text(direction, target_lane),
        distance_m=maneuver_dist,
        maneuver_id=maneuver_id,
        kind=ManeuverKind.lane,
      )

    if maneuver_dist > arrow_start:
      return LaneChangeHintState.inactive()

    # After same-direction blinker was used: stay on small (no nag / no large flash).
    if self._post_blinker_small_only:
      return LaneChangeHintState(
        direction=direction,
        stage=HintStage.small,
        text="",
        distance_m=maneuver_dist,
        maneuver_id=maneuver_id,
        kind=ManeuverKind.lane,
      )

    stage = HintStage.large if maneuver_dist <= HINT_LARGE_WITHIN_M else HintStage.small
    return LaneChangeHintState(
      direction=direction,
      stage=stage,
      text="",
      distance_m=maneuver_dist,
      maneuver_id=maneuver_id,
      kind=ManeuverKind.lane,
    )

  def _turn_state(self, direction, modifier, d, mid):
    if d > TURN_TEXT_START_M:
      return LaneChangeHintState.inactive()
    if d > TURN_ARROW_START_M:
      return LaneChangeHintState(
        direction, HintStage.none, prepare_turn_text(direction, modifier), d, mid, ManeuverKind.turn,
      )
    small = self._post_blinker_small_only or d > TURN_LARGE_WITHIN_M
    return LaneChangeHintState(
      direction, HintStage.small if small else HintStage.large, "", d, mid, ManeuverKind.turn,
    )

  def _target(self, instruction):
    """Maneuver to display: lookahead on allManeuvers, else current banner fields."""
    try:
      mans = list(getattr(instruction, 'allManeuvers', None) or [])
    except Exception:
      mans = []
    if mans:
      i = select_lane_hint_index(mans)
      if i is None:
        return None
      return mans[i]

    class _Fallback:
      type = getattr(instruction, 'maneuverType', '')
      modifier = getattr(instruction, 'maneuverModifier', '')
      distance = getattr(instruction, 'maneuverDistance', 0.0)

    return _Fallback()

  def _read_hint_context(self, sm) -> dict:
    empty = {
      'is_motorway': False,
      'has_last': False,
      'last_to_maneuver': 0.0,
      'maneuver_id': '',
      'has_location': False,
      'latitude': 0.0,
      'longitude': 0.0,
      'heading': 0.0,
      'motorway_segment_length_m': None,
    }
    try:
      valid = bool(sm.valid['navLaneHintContext'])
    except (KeyError, TypeError):
      return empty
    if not valid:
      return empty
    try:
      ctx = sm['navLaneHintContext']
    except (KeyError, TypeError):
      return empty
    if ctx is None:
      return empty
    seg = float(getattr(ctx, 'motorwaySegmentLengthM', 0.0) or 0.0)
    return {
      'is_motorway': bool(getattr(ctx, 'isMotorway', False)),
      'has_last': bool(getattr(ctx, 'hasLastIntersection', False)),
      'last_to_maneuver': float(getattr(ctx, 'lastIntersectionToManeuverM', 0.0) or 0.0),
      'maneuver_id': str(getattr(ctx, 'maneuverId', '') or ''),
      'has_location': bool(getattr(ctx, 'hasManeuverLocation', False)),
      'latitude': float(getattr(ctx, 'maneuverLatitude', 0.0) or 0.0),
      'longitude': float(getattr(ctx, 'maneuverLongitude', 0.0) or 0.0),
      'heading': float(getattr(ctx, 'approachHeadingDeg', 0.0) or 0.0),
      'motorway_segment_length_m': seg if seg > 0.0 else None,
    }

  def _match_manual(self, params, direction: int, ctx: dict):
    """Match manual entries by FORK coordinates (applicable from 1000 m out)."""
    from openpilot.selfdrive.navigation.lane_hint_manual import load_manual, match_manual
    entries = load_manual(params)
    if not entries:
      return None
    if not ctx.get('has_location'):
      return None
    return match_manual(
      entries,
      latitude=ctx['latitude'],
      longitude=ctx['longitude'],
      bearing_deg=ctx['heading'],
      direction='right' if direction > 0 else 'left',
    )

  def _maybe_auto_record(self, params, sm, direction: int, maneuver_id: str, ctx: dict):
    """When passing a fork without intersection/motorway info, auto-record once per id."""
    if not self._auto_record:
      return
    if not maneuver_id or maneuver_id in self._auto_recorded_ids:
      return
    if ctx.get('is_motorway') or ctx.get('has_last'):
      return
    if not ctx.get('has_location'):
      return
    from openpilot.selfdrive.navigation.lane_hint_manual import auto_record_passage
    auto_record_passage(
      params,
      latitude=ctx['latitude'],
      longitude=ctx['longitude'],
      bearing_deg=ctx['heading'],
      direction='right' if direction > 0 else 'left',
    )
    # Mark seen even if deduped against an existing entry, so we don't retry every frame.
    self._auto_recorded_ids.add(maneuver_id)
