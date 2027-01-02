"""Maneuver intent window stays 40 m unless the real blinker matches the turn."""
from __future__ import annotations

from types import SimpleNamespace

from openpilot.selfdrive.nav_assist.tests.nta_fixtures import _MapSM
from openpilot.selfdrive.nav_assist.turn.assist import (
  MANEUVER_INTENT_BLINKER_M, MANEUVER_INTENT_M, NavTurnAssist, maneuver_intent_window_m,
)


def _assist():
  params = SimpleNamespace(get_bool=lambda key: True, get=lambda key: None)
  return NavTurnAssist(params, SimpleNamespace(brand='hyundai'))


def _cs(**kwargs):
  base = dict(vEgo=8.0, leftBlinker=False, rightBlinker=False)
  base.update(kwargs)
  return SimpleNamespace(**base)


def test_window_widens_only_when_blinker_matches():
  assert maneuver_intent_window_m(1, False, False) == MANEUVER_INTENT_M
  assert maneuver_intent_window_m(1, False, True) == MANEUVER_INTENT_BLINKER_M
  assert maneuver_intent_window_m(1, True, False) == MANEUVER_INTENT_M
  assert maneuver_intent_window_m(-1, True, False) == MANEUVER_INTENT_BLINKER_M
  assert maneuver_intent_window_m(-1, False, True) == MANEUVER_INTENT_M


def test_matching_blinker_accepts_55_m():
  assist = _assist()
  sm = _MapSM(distance=55.0, modifier='right')
  assert assist._maneuver_direction(_cs(), sm) == 0
  assert assist._maneuver_direction(_cs(rightBlinker=True), sm) == 1


def test_no_blinker_keeps_40_m_window():
  assist = _assist()
  assert assist._maneuver_direction(_cs(), _MapSM(distance=40.0, modifier='right')) == 1
  assert assist._maneuver_direction(_cs(), _MapSM(distance=40.1, modifier='right')) == 0
  assert assist._maneuver_direction(_cs(leftBlinker=True), _MapSM(distance=55.0, modifier='right')) == 0
  assert assist._maneuver_direction(_cs(leftBlinker=True, rightBlinker=True), _MapSM(distance=55.0, modifier='right')) == 0


def test_fork_does_not_widen_the_window():
  assist = _assist()
  sm = _MapSM(distance=55.0, mtype='fork', modifier='right')
  assert assist._maneuver_direction(_cs(rightBlinker=True), sm) == 0
  assert assist._maneuver_direction(_cs(), _MapSM(distance=40.0, mtype='fork', modifier='right')) != 0
