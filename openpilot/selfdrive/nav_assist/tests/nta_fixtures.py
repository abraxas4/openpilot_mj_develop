"""Shared NavTurnAssist test helpers. Local-meter geometry only."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.nav_assist.turn.assist import NavTurnAssist, RouteCurvatureProfile


def _corner(leg=50.0, right=True):
  # Eastbound, then a 90 degree turn. Right turn goes south (negative north).
  xs = list(np.arange(0.0, leg + 1e-6, 2.0))
  ys = [0.0] * len(xs)
  turn = -1.0 if right else 1.0
  for d in np.arange(2.0, leg + 1e-6, 2.0):
    xs.append(leg)
    ys.append(turn * d)
  return RouteCurvatureProfile.from_local_xy(xs, ys)


class _VM:
  sR = 14.5
  l = 2.885

  def calc_curvature(self, sa, u, roll):
    return sa / self.sR / self.l


def _assist_on_corner():
  params = SimpleNamespace(
    get_bool=lambda key: True,
    get=lambda key: {'latitude': 0.0, 'longitude': 0.01} if key == 'NavDestination' else None,
  )
  assist = NavTurnAssist(params, SimpleNamespace(brand='hyundai'))
  profile = _corner(leg=60.0)
  assist._route.profile = profile
  assist._route.profile.ready = True
  assist._est.s_est = 40.0
  assist._est.on_route = True
  assist._est.available = True
  assist._est._have_fix = True
  assist._enabled = True
  assist._dest = {'latitude': 0.0}
  return assist, profile


class _MapSM:
  def __init__(self, distance=20.0, mtype='turn', modifier='right', lc='off'):
    self.valid = {'navInstruction': True, 'navRoute': False, 'modelV2': True, 'gpsLocation': False, 'gpsLocationExternal': False}
    self.alive = {'navInstruction': True}
    self.logMonoTime = {'carState': 2_000_000_000, 'navInstruction': 2_000_000_000}
    self.data = {
      'navInstruction': SimpleNamespace(maneuverType=mtype, maneuverModifier=modifier, maneuverDistance=distance),
      'modelV2': SimpleNamespace(meta=SimpleNamespace(laneChangeState=lc, laneChangeDirection='none')),
      'navRoute': SimpleNamespace(coordinates=[]),
    }

  def __getitem__(self, key):
    return self.data[key]
