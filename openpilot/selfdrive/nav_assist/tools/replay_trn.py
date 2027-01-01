"""Offline TRN replay. Reads rlogs from NAV_REPLAY_DIR. Prints no coordinates.

  NAV_REPLAY_DIR=/path/to/rlogs python3 openpilot/selfdrive/nav_assist/tools/replay_trn.py \\
    --windows windows.json

windows.json is a list of objects:
  {"name": "exit", "route": "segment-id", "start": 12.0, "end": 18.5, "diag": false, "torque": false}

start/end are logMonoTime seconds, or nanoseconds when the value is above 1e12.
A wall time is an ISO-8601 string, converted with gpsLocationExternal.unixTimestampMillis,
or gpsLocation.unixTimestampMillis when the external fix is absent.
The route string only selects files under NAV_REPLAY_DIR.

Needs the same packages openpilot.tools.lib.logreader imports: pycapnp, tqdm, zstandard.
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
  sys.modules[spec.name] = module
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


def _segment_number(path: Path) -> int:
  for part in reversed(path.parts):
    if part.isdigit():
      return int(part)
    tail = part.rsplit('--', 1)[-1]
    if tail.isdigit():
      return int(tail)
    stem = part.split('.', 1)[0]
    if stem.isdigit():
      return int(stem)
  return -1


def _rlogs(root: Path, route: str) -> list[Path]:
  hits = []
  for path in root.rglob('*'):
    if not path.is_file():
      continue
    if route not in str(path):
      continue
    if path.name.startswith('rlog') or path.suffix in {'.bz2', '.zst', '.rlog'}:
      hits.append(path)
  def sort_key(path: Path):
    segment = _segment_number(path)
    folder = path.parent.name
    route_name = path.parent.parent.name if folder.isdigit() or '--' in folder else folder
    route_tail = route_name.rsplit('--', 1)[-1]
    route_index = int(route_tail) if route_tail.isdigit() else -1
    route_prefix = route_name.rsplit('--', 1)[0] if route_tail.isdigit() else route_name
    return (route_prefix, route_index, segment, path.name)
  return sorted(hits, key=sort_key)


def _feature_dpsi(assist) -> float:
  profile = assist._route.profile
  if not getattr(profile, 'ready', False):
    return 0.0
  from openpilot.selfdrive.nav_assist.turn.assist import _next_feature
  feature = _next_feature(profile, assist._est.s_est)
  if feature is None:
    return 0.0
  return abs(math.degrees(float(feature[3])))


def _frame_reason(assist, cs, sm, k_in, k_out, active):
  if assist.debug.mode == 'assist' and abs(k_out - k_in) <= 1e-4:
    return 'assisted but model larger'
  if assist.debug.mode == 'assist':
    return 'assisted'
  try:
    if not assist._can_assist(cs, sm, active):
      return 'can_assist failed'
  except Exception:
    return 'can_assist failed'
  from openpilot.selfdrive.nav_assist.turn.assist import _next_feature
  profile = assist._route.profile
  feature = _next_feature(profile, assist._est.s_est) if getattr(profile, 'ready', False) else None
  if feature is None:
    return 'outside window'
  start, end, sign, dpsi = feature
  key = (round(start, 1), round(end, 1), sign)
  try:
    v_ego = float(cs.vEgo)
    la = assist._lookahead(v_ego, key=key)
  except Exception:
    la = 5.0
    v_ego = 0.0
  if not (start - max(la, 5.0) - 5.0 <= assist._est.s_est <= end + 10.0):
    return 'outside window'
  if key in getattr(assist, '_cancelled', ()):
    return 'cancelled'
  try:
    if assist._direction_conflict(sm, cs, sign):
      return 'direction conflict'
  except Exception:
    pass
  try:
    if not assist._ramp_confirmed(sm, cs, start, end, sign, key):
      return 'ramp unconfirmed'
  except Exception:
    pass
  try:
    if hasattr(assist, '_speed_guard_allows') and not assist._speed_guard_allows(sm, cs, feature, key, k_in, v_ego):
      confirmed = assist._nav_confirmed_key == key
      if not confirmed:
        return 'nav unconfirmed'
      return 'model too weak'
  except Exception:
    pass
  if getattr(assist, '_fade_span', None) == 0.15 or assist.debug.mode in ('idle', 'pass'):
    return 'exit released'
  return 'exit released'


def _opposite_added(k_in, k_out, torque):
  if abs(float(torque)) < 1.0:
    return 0.0
  driver_dir = -1 if float(torque) > 0.0 else 1
  return max(0.0, -driver_dir * (float(k_out) - float(k_in)))


def _feature_bounds(assist):
  profile = assist._route.profile
  if not getattr(profile, 'ready', False):
    return None, None
  from openpilot.selfdrive.nav_assist.turn.assist import _next_feature
  feature = _next_feature(profile, assist._est.s_est)
  if feature is None:
    return None, None
  return float(feature[0]), float(feature[1])


def _torque_fields(controls):
  try:
    state = controls.lateralControlState
    block = getattr(state, state.which())
    return tuple(float(getattr(block, field)) if hasattr(block, field) else None for field in ('p', 'i', 'f', 'error'))
  except Exception:
    return (None, None, None, None)


def _wall_unix(msg, which):
  try:
    unix_ms = int(getattr(getattr(msg, which), 'unixTimestampMillis', 0) or 0)
  except (TypeError, ValueError, AttributeError):
    return None
  if unix_ms <= 0:
    return None
  return unix_ms / 1000.0


def _replay_window(paths, window, assist_cls, vm_from_cp, path_steer_cls):
  from openpilot.tools.lib.logreader import LogReader

  assist = assist_cls(_Params(), SimpleNamespace(brand='hyundai'))
  path_steer = path_steer_cls()
  sm = _SM()
  cp = None
  vm = None
  lp = SimpleNamespace(angleOffsetDeg=0.0, roll=0.0)
  lat_delay = 0.2
  cs = None
  model = None
  k_in = 0.0
  curvature = 0.0
  active = False
  wall_offset = None
  kind_s, start = _parse_time(window['start'])
  _kind_e, end = _parse_time(window['end'])
  max_delta = 0.0
  engaged = False
  dpsi = 0.0
  release_delay = None
  release_open = False
  straight_since = None
  prev_abs_kin = None
  last_stamp = None
  samples = []
  reasons = {}
  opposite = 0.0
  next_sample = None
  saw_external_wall = False
  controls = None
  frames = 0
  for path in paths:
    for msg in LogReader(str(path)):
      mono = msg.logMonoTime * 1e-9
      which = msg.which()
      if which == 'gpsLocationExternal':
        unix_s = _wall_unix(msg, 'gpsLocationExternal')
        if unix_s is not None:
          wall_offset = unix_s - mono
          saw_external_wall = True
        sm.put('gpsLocationExternal', msg.gpsLocationExternal, msg.logMonoTime)
      elif which == 'gpsLocation':
        unix_s = _wall_unix(msg, 'gpsLocation')
        if unix_s is not None and not saw_external_wall:
          wall_offset = unix_s - mono
      stamp = mono
      if kind_s == 'wall' and wall_offset is not None:
        stamp = mono + wall_offset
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
        controls = msg.controlsState
        sm.put('controlsState', msg.controlsState, msg.logMonoTime)
      elif which == 'modelV2':
        model = msg.modelV2
        sm.put('modelV2', model, msg.logMonoTime)
        action = float(model.action.desiredCurvature)
        if active and cs is not None:
          k_in = float(path_steer.blend(model, float(cs.vEgo), action, True))
        else:
          k_in = action
      elif which == 'navInstruction':
        sm.put('navInstruction', msg.navInstruction, msg.logMonoTime)
      elif which == 'navRoute':
        sm.put('navRoute', msg.navRoute, msg.logMonoTime)
      elif which == 'gpsLocation':
        sm.put('gpsLocation', msg.gpsLocation, msg.logMonoTime)
      elif which == 'vehicleParameters':
        lp = msg.vehicleParameters
      elif which == 'lateralDelay':
        lat_delay = float(msg.lateralDelay.lateralDelay)
      if which != 'carState' or cs is None or vm is None:
        continue
      if kind_s == 'wall' and wall_offset is None:
        k_out = float(assist.update(k_in, cs, sm, curvature, vm, lp, lat_delay, active))
        continue
      if stamp > end:
        break
      k_out = float(assist.update(k_in, cs, sm, curvature, vm, lp, lat_delay, active))
      abs_kin = abs(k_in)
      crossed_straight = prev_abs_kin is not None and prev_abs_kin > 0.005 and abs_kin <= 0.005
      prev_abs_kin = abs_kin
      if stamp < start:
        continue
      frames += 1
      last_stamp = stamp
      max_delta = max(max_delta, abs(k_out - k_in))
      if assist.debug.mode == 'assist' and abs(k_out - k_in) > 1e-4:
        engaged = True
      reason = _frame_reason(assist, cs, sm, k_in, k_out, active)
      reasons[reason] = reasons.get(reason, 0) + 1
      try:
        opposite = max(opposite, _opposite_added(k_in, k_out, float(cs.steeringTorque)))
      except (TypeError, ValueError, AttributeError):
        pass
      dpsi = max(dpsi, _feature_dpsi(assist))
      if crossed_straight:
        straight_since = stamp
        release_open = True
      if release_open and straight_since is not None and abs(k_out - k_in) <= 1e-3:
        delay = max(0.0, stamp - straight_since)
        release_delay = delay if release_delay is None else max(release_delay, delay)
        release_open = False
      if window.get('diag') or window.get('torque'):
        if next_sample is None:
          next_sample = stamp
        if stamp + 1e-9 >= next_sample:
          start_f, end_f = _feature_bounds(assist)
          nav_minus = None
          try:
            from openpilot.selfdrive.nav_assist.turn.assist import instruction_distance_m
            dist = instruction_distance_m(cs, sm)
            if dist is not None and start_f is not None:
              nav_minus = float(assist._est.s_est) + float(dist) - float(start_f)
          except Exception:
            nav_minus = None
          samples.append({
            't': stamp - start,
            'k_in': k_in,
            'k_out': k_out,
            's_est': float(assist.debug.s_est),
            'xtrack': float(assist.debug.xtrack),
            'feature_start': start_f,
            'feature_end': end_f,
            'available': bool(assist._est.available),
            'speed': float(cs.vEgo) * 3.6,
            'driver_torque': float(getattr(cs, 'steeringTorque', 0.0)),
            'dpsi': _feature_dpsi(assist),
            'nav_minus_start': nav_minus,
            'torque': _torque_fields(controls) if controls is not None else (None, None, None, None),
          })
          next_sample += 0.1
  if release_open and straight_since is not None and last_stamp is not None:
    open_delay = max(0.0, last_stamp - straight_since)
    if release_delay is None or open_delay >= release_delay:
      release_delay = open_delay
      release_open = True
    else:
      release_open = False
  return {
    'frames': frames,
    'max_delta': max_delta,
    'engaged': engaged,
    'dpsi': dpsi,
    'release_delay': release_delay,
    'release_open': release_open,
    'samples': samples,
    'reasons': reasons,
    'opposite': opposite,
  }


def _fmt_opt(value, spec):
  return 'none' if value is None else format(value, spec)


def _print_result(label, window, result):
  if result['release_delay'] is None:
    delay = 'none'
  elif result.get('release_open'):
    delay = f">{result['release_delay']:.2f}"
  else:
    delay = f"{result['release_delay']:.3f}"
  print(
    f"{window['name']} {label} max_dk={result['max_delta']:.4f} "
    f"engaged={'y' if result['engaged'] else 'n'} dpsi={result['dpsi']:.1f} release_s={delay} "
    f"opposite={result.get('opposite', 0.0):.4f} "
    f"wrong_dir={'pass' if result.get('opposite', 0.0) <= 0.002 else 'fail'}"
  )
  reasons = result.get('reasons') or {}
  if reasons:
    bits = ' '.join(f'{name}={reasons[name]}' for name in sorted(reasons))
    print(f"{window['name']} {label} reasons {bits}")
  if not (window.get('diag') or window.get('torque')):
    return
  for row in result['samples']:
    p, i, f, err = row['torque']
    print(
      f"{window['name']} {label} t={row['t']:.2f} k_in={row['k_in']:.4f} k_out={row['k_out']:.4f} "
      f"s_est={row['s_est']:.1f} xtrack={row['xtrack']:.2f} "
      f"feature_start={_fmt_opt(row['feature_start'], '.1f')} feature_end={_fmt_opt(row['feature_end'], '.1f')} "
      f"available={'y' if row['available'] else 'n'} "
      f"speed={row['speed']:.1f} driver_torque={row['driver_torque']:.1f} "
      f"dpsi={row['dpsi']:.1f} nav_minus_start={_fmt_opt(row['nav_minus_start'], '.1f')} "
      f"p={_fmt_opt(p, '.3f')} i={_fmt_opt(i, '.3f')} f={_fmt_opt(f, '.3f')} error={_fmt_opt(err, '.3f')}"
    )


def main() -> int:
  parser = argparse.ArgumentParser(description='Replay TRN on local rlogs')
  parser.add_argument('--windows', help='JSON list of window objects')
  parser.add_argument('--window', action='append', default=[], help='name,route,start,end')
  args = parser.parse_args()
  root = os.environ.get('NAV_REPLAY_DIR')
  if not root:
    print('NAV_REPLAY_DIR is not set', file=sys.stderr)
    return 2
  from openpilot.selfdrive.controls.lib.drive_helpers import PathSteerHelper
  from openpilot.selfdrive.nav_assist.turn.assist import NavTurnAssist
  from opendbc.car.vehicle_model import VehicleModel

  old_cls = _load_old_assist()
  windows = _load_windows(args)
  for window in windows:
    paths = _rlogs(Path(root), str(window['route']))
    if not paths:
      print(f"{window['name']}: no rlog matched", file=sys.stderr)
      return 1
    old = _replay_window(paths, window, old_cls, VehicleModel, PathSteerHelper)
    new = _replay_window(paths, window, NavTurnAssist, VehicleModel, PathSteerHelper)
    if old['frames'] == 0 or new['frames'] == 0:
      print(f"{window['name']}: window has 0 frames", file=sys.stderr)
      return 1
    _print_result('old', window, old)
    _print_result('new', window, new)
  return 0


if __name__ == '__main__':
  sys.exit(main())
