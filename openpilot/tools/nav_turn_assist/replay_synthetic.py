"""Synthetic NavTurnAssist replay. No real coordinates or place names.

Checks the low-speed turn, speed cap, and loop-following targets on generated
geometry. Run from the repo root:

  PYTHONPATH=.:opendbc_repo:msgq_repo python3 openpilot/tools/nav_turn_assist/replay_synthetic.py
"""
from __future__ import annotations

import math
import sys

import numpy as np

from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.nav_turn_assist import RouteCurvatureProfile, curvature_allowance
from openpilot.selfdrive.controls.tests.test_nav_turn_assist import _MapSM, _VM, _assist_on_corner, _corner


def _simulate(profile, speed_kph, seconds):
  assist, _ = _assist_on_corner()
  assist._route.profile = profile
  profile.origin = (0.0, 0.0)
  v = speed_kph / 3.6
  x = float(profile.x[0])
  y = float(profile.y[0])
  bearing = math.degrees(math.atan2(profile.x[1] - profile.x[0], profile.y[1] - profile.y[0])) % 360.0
  start_bearing = bearing
  kappa = 0.0
  peak = 0.0
  opposite = 0
  cs_kw = {'steeringTorque': 0.0, 'steeringPressed': False, 'steeringAngleDeg': 0.0, 'steeringRateDeg': 0.0}
  from types import SimpleNamespace
  sm = _MapSM(distance=-20.0, mtype='turn', modifier='right')
  for step in range(int(seconds / DT_CTRL)):
    s_true, _xtrack = profile.project((x, y), 0.0, float(profile.s[-1]))
    assist._est.s_est = s_true
    assist._est.available = True
    assist._est.on_route = True
    # Local metres on the equator, refreshed every second so dead reckoning stays valid.
    if step % 100 == 0:
      lon = x / 111319.49
      lat = y / 111319.49
      sm.valid['gpsLocation'] = True
      sm.logMonoTime['gpsLocation'] = 2_000_000_000 + step * 10_000_000
      sm.logMonoTime['carState'] = sm.logMonoTime['gpsLocation']
      sm.data['gpsLocation'] = SimpleNamespace(
        longitude=lon, latitude=lat, hasFix=True, bearingDeg=bearing, horizontalAccuracy=3.0,
      )
    cs = SimpleNamespace(vEgo=v, **cs_kw)
    cmd = assist.update(0.0, cs, sm, kappa, _VM(),
                        SimpleNamespace(angleOffsetDeg=0.0, roll=0.0), 0.2, True)
    peak = max(peak, abs(cmd))
    if cmd < -1e-3:
      opposite += 1
    kappa += (cmd - kappa) * (DT_CTRL / 0.3)
    bearing = (bearing + math.degrees(v * kappa * DT_CTRL)) % 360.0
    x += v * math.sin(math.radians(bearing)) * DT_CTRL
    y += v * math.cos(math.radians(bearing)) * DT_CTRL
  turned = (bearing - start_bearing) % 360.0
  return turned, peak, opposite


def main() -> int:
  corner = _corner(leg=40.0)
  turned, peak, opposite = _simulate(corner, 10.0, 24.0)
  print(f'corner_10kph heading_deg={turned:.1f} peak_k={peak:.3f} opposite_frames={opposite}')
  ok = 80.0 <= turned <= 100.0 and peak >= 0.11 and opposite == 0

  allow_25 = curvature_allowance(25.0 / 3.6)
  print(f'allowance_25kph={allow_25:.3f}')
  ok = ok and allow_25 <= 0.081

  radius = 45.0
  ang = np.linspace(0.0, 1.5 * math.pi, 160)
  loop = RouteCurvatureProfile.from_local_xy(radius * np.sin(ang), -radius * (1.0 - np.cos(ang)))
  turned_loop, peak_loop, opposite_loop = _simulate(loop, 40.0, 22.0)
  route_k = float(np.median(loop.kappa[10:-10]))
  print(f'loop_40kph heading_deg={turned_loop:.1f} peak_k={peak_loop:.3f} route_k={route_k:.3f} opposite={opposite_loop}')
  ok = ok and peak_loop >= 0.85 * route_k and opposite_loop == 0 and 240.0 <= turned_loop <= 300.0

  print('PASS' if ok else 'FAIL')
  return 0 if ok else 1


if __name__ == '__main__':
  sys.exit(main())
