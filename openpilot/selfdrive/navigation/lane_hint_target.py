"""Shared lane-hint target selection (no heavy dependencies).

navd fills official NavInstruction.allManeuvers and uses select_lane_hint_index
to choose which step's navLaneHintContext to publish. NavLaneAdvisor runs the
same function on that list so both agree on the upcoming fork/ramp.
"""
from __future__ import annotations

_LEFT = {'left', 'slight left', 'sharp left', 'uturn'}
_RIGHT = {'right', 'slight right', 'sharp right'}
_LANE_CHANGE_TYPES = {
  'merge', 'fork', 'off ramp', 'on ramp', 'ramp',
}

# Mapped types that block lookahead: a turn/roundabout/arrive before the fork
# means the driver is not yet committed to that fork.
STOP_TYPES = {
  'turn', 'end of road', 'roundabout', 'rotary', 'roundabout turn',
  'exit roundabout', 'exit rotary', 'arrive',
}
# A non-lane guide passes only when it names no side.
_UNSIDED = {'', 'straight'}


def _norm(value) -> str:
  return (value or '').strip().lower()


def is_lane_change_maneuver(maneuver_type: str) -> bool:
  return _norm(maneuver_type) in _LANE_CHANGE_TYPES


def maneuver_direction(maneuver_type: str, maneuver_modifier: str) -> int:
  mtype = _norm(maneuver_type)
  mod = _norm(maneuver_modifier)
  if mtype in ('arrive', 'depart') or not is_lane_change_maneuver(mtype):
    return 0
  if mod in _RIGHT:
    return 1
  if mod in _LEFT:
    return -1
  return 0


def select_lane_hint_index(maneuvers) -> int | None:
  """Pick the upcoming lane-intent maneuver, looking past pass-through steps.

  maneuvers: ordered, first = current step (items with .type/.modifier/.distance).
  A guide that names a side (keep/bear/clock turn) stops lookahead.
  No distance filter: a lane maneuver just passed stays selected so HINT_END_M
  and auto-record still run. Lookahead is not capped; the advisor already
  shows nothing beyond 1000 m.
  """
  for i, m in enumerate(maneuvers):
    t, mod = _norm(getattr(m, 'type', '')), _norm(getattr(m, 'modifier', ''))
    if maneuver_direction(t, mod) != 0:
      return i                      # TARGET: lane maneuver with a side
    if t in STOP_TYPES or mod not in _UNSIDED:
      return None                   # STOP: turn-like, or a guide naming a side
    if is_lane_change_maneuver(t) and mod != 'straight':
      return None                   # STOP: lane maneuver, side unknown
    # PASS: unsided continue/notification/new name/depart, straight merge
  return None
