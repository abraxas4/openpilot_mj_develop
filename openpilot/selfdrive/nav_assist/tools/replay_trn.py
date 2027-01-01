"""Offline TRN replay. Reads rlogs from NAV_REPLAY_DIR. Prints no coordinates.

  NAV_REPLAY_DIR=/path/to/rlogs python3 openpilot/selfdrive/nav_assist/tools/replay_trn.py \\
    --windows windows.json

windows.json is a list of objects:
  {"name": "exit", "route": "segment-id", "start": 12.0, "end": 18.5, "diag": false, "torque": false}

start/end are logMonoTime seconds, or nanoseconds when the value is above 1e12.
A wall time is an ISO-8601 string. The route string only selects files under NAV_REPLAY_DIR.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

OLD_REV = '8c1c161737b9163e4614fc96353b363443ae40b4'
REPO = Path(__file__).resolve().parents[4]


class _Params:
  def get_bool(self, key):
    return key == 'NavTurnAssistEnabled'

  def get(self, key):
    if key == 'NavDestination':
      return {'latitude': 0.0, 'longitude': 0.0}
    return None


class _SM:
  def __init__(self):
    self.valid = {}
    self.alive = {}
    self.logMonoTime = {}
    self.data = {}

  def __getitem__(self, key):
    return self.data[key]

  def put(self, key, msg, mono):
    self.data[key] = msg
    self.valid[key] = True
    self.alive[key] = True
    self.logMonoTime[key] = int(mono)


def _load_old_assist():
  src = subprocess.check_output(
    ['git', 'show', f'{OLD_REV}:openpilot/selfdrive/nav_assist/turn/assist.py'],
    cwd=REPO,
  )
  handle = tempfile.NamedTemporaryFile('wb', suffix='_old_trn_assist.py', delete=False)
  handle.write(src)
  handle.close()
  spec = importlib.util.spec_from_file_location('nav_assist_old_trn_assist', handle.name)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module.NavTurnAssist


def _parse_time(value):
  if isinstance(value, str) and not value.replace('.', '', 1).isdigit():
    from datetime import datetime
    text = value.replace('Z', '+00:00')
    return 'wall', datetime.fromisoformat(text).timestamp()
  number = float(value)
  if number > 1e12:
    number *= 1e-9
  return 'mono', number


def _load_windows(args) -> list[dict]:
  windows = []
  if args.windows:
    windows.extend(json.loads(Path(args.windows).read_text()))
  for item in args.window:
    name, route, start, end = item.split(',', 3)
    windows.append({'name': name, 'route': route, 'start': start, 'end': end})
  if not windows:
    raise SystemExit('no windows: pass --windows JSON or --window name,route,start,end')
  return windows


def _rlogs(root: Path, route: str) -> list[Path]:
  hits = []
  for path in root.rglob('*'):
    if not path.is_file():
      continue
    if route not in str(path):
      continue
    if path.name.startswith('rlog') or path.suffix in {'.bz2', '.zst', '.rlog'}:
      hits.append(path)
  return sorted(hits)


def _torque_bits(controls) -> str:
  try:
    state = controls.lateralControlState
    which = state.which()
    block = getattr(state, which)
    parts = []
    for field in ('p', 'i', 'f', 'error'):
      if hasattr(block, field):
        parts.append(f'{field}={float(getattr(block, field)):.3f}')
    return ' '.join(parts) if parts else 'torque=absent'
  except Exception:
    return 'torque=absent'


def _feature_dpsi(assist) -> float:
  profile = assist._route.profile
  if not getattr(profile, 'ready', False):
    return 0.0
  from openpilot.selfdrive.nav_assist.turn.assist import _next_feature
  feature = _next_feature(profile, assist._est.s_est)
  if feature is None:
    return 0.0
  return abs(math.degrees(float(feature[3])))


def _feature_start(assist):
  profile = assist._route.profile
  if not getattr(profile, 'ready', False):
    return None
  from openpilot.selfdrive.nav_assist.turn.assist import _next_feature
  feature = _next_feature(profile, assist._est.s_est)
  return None if feature is None else float(feature[0])


def _replay_window(paths, window, assist_cls, vm_from_cp):
  from openpilot.tools.lib.logreader import LogReader

  assist = assist_cls(_Params(), SimpleNamespace(brand='hyundai'))
  sm = _SM()
  cp = None
  vm = None
  lp = SimpleNamespace(angleOffsetDeg=0.0, roll=0.0)
  lat_delay = 0.2
  cs = None
  k_in = 0.0
  curvature = 0.0
  active = False
  kind_s, start = _parse_time(window['start'])
  _kind_e, end = _parse_time(window['end'])
  max_delta = 0.0
  engaged = False
  dpsi = 0.0
  release_delay = None
  straight_since = None
  last_torque = 'torque=absent'
  diag = None
  for path in paths:
    for msg in LogReader(str(path)):
      mono = msg.logMonoTime * 1e-9
      stamp = mono
      if kind_s == 'wall':
        stamp = getattr(msg, 'wallTimeNanos', 0) * 1e-9 or mono
      which = msg.which()
      if which == 'carParams':
        cp = msg.carParams
        vm = vm_from_cp(cp)
        assist._CP = cp
      elif which == 'carState':
        cs = msg.carState
        sm.put('carState', cs, msg.logMonoTime)
      elif which == 'carControl':
        active = bool(msg.carControl.latActive)
      elif which == 'controlsState':
        curvature = float(msg.controlsState.curvature)
        last_torque = _torque_bits(msg.controlsState)
        sm.put('controlsState', msg.controlsState, msg.logMonoTime)
      elif which == 'modelV2':
        k_in = float(msg.modelV2.action.desiredCurvature)
        sm.put('modelV2', msg.modelV2, msg.logMonoTime)
      elif which == 'navInstruction':
        sm.put('navInstruction', msg.navInstruction, msg.logMonoTime)
      elif which == 'navRoute':
        sm.put('navRoute', msg.navRoute, msg.logMonoTime)
      elif which in ('gpsLocation', 'gpsLocationExternal'):
        sm.put(which, getattr(msg, which), msg.logMonoTime)
      elif which == 'liveParameters':
        lp = msg.liveParameters
      elif which == 'lateralDelay':
        lat_delay = float(msg.lateralDelay.lateralDelay)
      if which != 'carState' or cs is None or vm is None:
        continue
      if stamp < start or stamp > end:
        if stamp > end:
          break
        # Keep feeding route and GPS before the window so localization can settle.
      k_out = float(assist.update(k_in, cs, sm, curvature, vm, lp, lat_delay, active))
      if stamp < start or stamp > end:
        continue
      max_delta = max(max_delta, abs(k_out - k_in))
      if assist.debug.mode == 'assist' and abs(k_out - k_in) > 1e-4:
        engaged = True
      dpsi = max(dpsi, _feature_dpsi(assist))
      if abs(k_in) <= 0.005:
        if straight_since is None:
          straight_since = stamp
        if release_delay is None and abs(k_out - k_in) <= 1e-3:
          release_delay = max(0.0, stamp - straight_since)
      else:
        straight_since = None
      if window.get('diag'):
        diag = (
          float(assist.debug.s_est),
          float(assist.debug.xtrack),
          _feature_start(assist),
          bool(assist._est.available),
        )
  return {
    'max_delta': max_delta,
    'engaged': engaged,
    'dpsi': dpsi,
    'release_delay': release_delay,
    'diag': diag,
    'torque': last_torque,
  }


def _print_result(label, window, result):
  delay = 'none' if result['release_delay'] is None else f"{result['release_delay']:.3f}"
  line = (
    f"{window['name']} {label} max_dk={result['max_delta']:.4f} "
    f"engaged={'y' if result['engaged'] else 'n'} dpsi={result['dpsi']:.1f} release_s={delay}"
  )
  if window.get('diag') and result['diag'] is not None:
    s_est, xtrack, start, available = result['diag']
    start_s = 'none' if start is None else f'{start:.1f}'
    line += f" s_est={s_est:.1f} xtrack={xtrack:.2f} feature_start={start_s} available={'y' if available else 'n'}"
  if window.get('torque'):
    line += f" {result['torque']}"
  print(line)


def main() -> int:
  parser = argparse.ArgumentParser(description='Replay TRN on local rlogs')
  parser.add_argument('--windows', help='JSON list of window objects')
  parser.add_argument('--window', action='append', default=[], help='name,route,start,end')
  args = parser.parse_args()
  root = os.environ.get('NAV_REPLAY_DIR')
  if not root:
    print('NAV_REPLAY_DIR is not set', file=sys.stderr)
    return 2
  from openpilot.common.realtime import DT_CTRL  # noqa: F401  ensures the package imports
  from openpilot.selfdrive.nav_assist.turn.assist import NavTurnAssist
  from opendbc.car.vehicle_model import VehicleModel

  old_cls = _load_old_assist()
  windows = _load_windows(args)
  for window in windows:
    paths = _rlogs(Path(root), str(window['route']))
    if not paths:
      print(f"{window['name']} missing-log")
      continue
    old = _replay_window(paths, window, old_cls, VehicleModel)
    new = _replay_window(paths, window, NavTurnAssist, VehicleModel)
    _print_result('old', window, old)
    _print_result('new', window, new)
  return 0


if __name__ == '__main__':
  sys.exit(main())
