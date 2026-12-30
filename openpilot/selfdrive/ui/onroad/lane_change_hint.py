"""Lane-change hint strategy for onroad UI (information only; never steers).

LaneChangeHint returns (direction, stage) plus optional text / remaining distance.
NavLaneAdvisor implements it from navInstruction + navLaneHintContext + Params.

Start-position rules (fork/merge/ramp only; same for left and right):
  - motorway (provider-confident): HINT_START_MOTORWAY_M before the maneuver
  - surface with last-intersection distance: after that intersection, at most
    HINT_START_MOTORWAY_M before the maneuver
  - no intersection info: HINT_START_NO_DATA_M (manual match overrides)
  - within HINT_START_MOTORWAY_M but last intersection not yet passed: text only

Display stages: none / small / large. Large is within HINT_LARGE_WITHIN_M.
Blinker same direction hides the hint; after it turns off, stay on small until
the maneuver is passed. Instruction change resets state.

A future AutoLaneChangeEnabled mode would consume the same LaneChangeHint to
feed a virtual blinker into DesireHelper via a carState adapter plus a
side-lane check. Do not implement that here.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum

# Tunable constants (meters). Keep at top of this file for log-based retuning.
HINT_START_MOTORWAY_M = 1000.0
HINT_LARGE_WITHIN_M = 500.0
HINT_START_NO_DATA_M = 300.0
HINT_END_M = -8.0

TEXT_RIGHTMOST = "직진 차로 중 가장 오른쪽으로"
TEXT_LEFTMOST = "직진 차로 중 가장 왼쪽으로"

_LEFT = {'left', 'slight left', 'sharp left', 'uturn'}
_RIGHT = {'right', 'slight right', 'sharp right'}
_LANE_CHANGE_TYPES = {
  'merge', 'fork', 'off ramp', 'on ramp', 'ramp',
}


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

  @staticmethod
  def inactive() -> LaneChangeHintState:
    return LaneChangeHintState(0, HintStage.none)


def is_lane_change_maneuver(maneuver_type: str) -> bool:
  return (maneuver_type or '').strip().lower() in _LANE_CHANGE_TYPES


def maneuver_direction(maneuver_type: str, maneuver_modifier: str) -> int:
  mtype = (maneuver_type or '').strip().lower()
  mod = (maneuver_modifier or '').strip().lower()
  if mtype in ('arrive', 'depart') or not is_lane_change_maneuver(mtype):
    return 0
  if mod in _RIGHT:
    return 1
  if mod in _LEFT:
    return -1
  return 0


def prepare_lane_text(direction: int, target_lane: int | None = None) -> str:
  if target_lane is not None and target_lane >= 1:
    return f"{int(target_lane)}차로로"
  if direction > 0:
    return TEXT_RIGHTMOST
  if direction < 0:
    return TEXT_LEFTMOST
  return ""


def resolve_arrow_start_m(
  *,
  is_motorway: bool,
  has_last_intersection: bool,
  last_intersection_to_maneuver_m: float,
  manual_distance_m: float | None,
  manual_motorway: bool = False,
) -> float:
  """Priority: manual > provider motorway / last-intersection > 300 m default."""
  if manual_motorway:
    return HINT_START_MOTORWAY_M
  if manual_distance_m is not None:
    return float(min(HINT_START_MOTORWAY_M, max(0.0, manual_distance_m)))
  if is_motorway:
    return HINT_START_MOTORWAY_M
  if has_last_intersection:
    return float(min(HINT_START_MOTORWAY_M, max(0.0, last_intersection_to_maneuver_m)))
  return HINT_START_NO_DATA_M


class LaneChangeHint(abc.ABC):
  @abc.abstractmethod
  def state(self) -> LaneChangeHintState:
    """Return direction/stage/text/distance. Unknown/errors => inactive."""


class NavLaneAdvisor(LaneChangeHint):
  def __init__(self, params=None, sm=None):
    self._params = params
    self._sm = sm
    self._instr_key: tuple | None = None
    self._blinker_seen = False
    self._post_blinker_small_only = False
    self._auto_recorded_key: tuple | None = None

  def _get_params(self):
    if self._params is not None:
      return self._params
    from openpilot.selfdrive.ui.ui_state import ui_state
    return ui_state.params

  def _get_sm(self):
    if self._sm is not None:
      return self._sm
    from openpilot.selfdrive.ui.ui_state import ui_state
    return ui_state.sm

  def _reset_passage_state(self, key: tuple):
    self._instr_key = key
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
        self._instr_key = None
        return LaneChangeHintState.inactive()
      instruction = sm['navInstruction']
    except (KeyError, TypeError):
      return LaneChangeHintState.inactive()
    if instruction is None:
      return LaneChangeHintState.inactive()

    direction = maneuver_direction(instruction.maneuverType, instruction.maneuverModifier)
    if direction == 0:
      return LaneChangeHintState.inactive()

    try:
      maneuver_dist = float(instruction.maneuverDistance)
    except (TypeError, ValueError):
      return LaneChangeHintState.inactive()

    instr_key = (
      str(getattr(instruction, 'maneuverType', '')),
      str(getattr(instruction, 'maneuverModifier', '')),
    )
    if instr_key != self._instr_key:
      self._reset_passage_state(instr_key)

    # Past the maneuver (with a short hold): clear and allow auto-record once.
    if maneuver_dist < HINT_END_M:
      self._maybe_auto_record(params, sm, direction, instr_key)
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

    is_motorway, has_last, last_to_maneuver = self._read_hint_context(sm)
    manual = self._match_manual(params, sm, direction)
    manual_dist = None
    manual_motorway = False
    target_lane = None
    if manual is not None:
      manual_dist = manual.get('distanceFromLastIntersectionM')
      manual_motorway = bool(manual.get('motorway'))
      target_lane = manual.get('targetLane')

    arrow_start = resolve_arrow_start_m(
      is_motorway=is_motorway or manual_motorway,
      has_last_intersection=has_last,
      last_intersection_to_maneuver_m=last_to_maneuver,
      manual_distance_m=manual_dist,
      manual_motorway=manual_motorway,
    )

    # Still approaching last intersection: text only inside the 1000 m envelope.
    signals_remain = has_last and maneuver_dist > last_to_maneuver + 1.0
    if signals_remain and maneuver_dist <= HINT_START_MOTORWAY_M:
      return LaneChangeHintState(
        direction=direction,
        stage=HintStage.none,
        text=prepare_lane_text(direction, target_lane),
        distance_m=maneuver_dist,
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
      )

    stage = HintStage.large if maneuver_dist <= HINT_LARGE_WITHIN_M else HintStage.small
    return LaneChangeHintState(
      direction=direction,
      stage=stage,
      text="",
      distance_m=maneuver_dist,
    )

  def _read_hint_context(self, sm) -> tuple[bool, bool, float]:
    try:
      valid = bool(sm.valid['navLaneHintContext'])
    except (KeyError, TypeError):
      return False, False, 0.0
    if not valid:
      return False, False, 0.0
    try:
      ctx = sm['navLaneHintContext']
    except (KeyError, TypeError):
      return False, False, 0.0
    if ctx is None:
      return False, False, 0.0
    return (
      bool(getattr(ctx, 'isMotorway', False)),
      bool(getattr(ctx, 'hasLastIntersection', False)),
      float(getattr(ctx, 'lastIntersectionToManeuverM', 0.0) or 0.0),
    )

  def _match_manual(self, params, sm, direction: int):
    from openpilot.selfdrive.navigation.lane_hint_manual import load_manual, match_manual
    entries = load_manual(params)
    if not entries:
      return None
    lat, lon, bearing = self._ego_pose(sm)
    if lat is None:
      return None
    return match_manual(
      entries,
      latitude=lat,
      longitude=lon,
      bearing_deg=bearing,
      direction='right' if direction > 0 else 'left',
    )

  def _ego_pose(self, sm) -> tuple[float | None, float | None, float]:
    for key in ('gpsLocationExternal', 'gpsLocation'):
      try:
        if not sm.valid[key]:
          continue
        gps = sm[key]
        if gps is None or not bool(getattr(gps, 'hasFix', True)):
          continue
        return float(gps.latitude), float(gps.longitude), float(getattr(gps, 'bearingDeg', 0.0) or 0.0)
      except (KeyError, TypeError, AttributeError, ValueError):
        continue
    return None, None, 0.0

  def _maybe_auto_record(self, params, sm, direction: int, instr_key: tuple):
    """When passing a fork without intersection info, auto-record a stub entry."""
    if self._auto_recorded_key == instr_key:
      return
    is_motorway, has_last, _ = self._read_hint_context(sm)
    if is_motorway or has_last:
      return
    lat, lon, bearing = self._ego_pose(sm)
    if lat is None:
      return
    from openpilot.selfdrive.navigation.lane_hint_manual import auto_record_passage
    auto_record_passage(
      params,
      latitude=lat,
      longitude=lon,
      bearing_deg=bearing,
      direction='right' if direction > 0 else 'left',
    )
    self._auto_recorded_key = instr_key
