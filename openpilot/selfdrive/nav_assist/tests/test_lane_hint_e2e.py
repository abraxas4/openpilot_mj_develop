"""Real-navd lane-hint drives on synthetic Kakao-format routes.

No real coordinates or place names. Optional real-sample check is local-only
via NAV_KAKAO_SAMPLE and is skipped otherwise.
"""
from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import numpy as np
import pytest

from openpilot.selfdrive.nav_assist.routing.kakao import kakao_response_to_steps
from openpilot.selfdrive.nav_assist.hint.manual import load_manual
from openpilot.selfdrive.nav_assist.common.maneuver import maneuver_kind, select_lane_hint_index
from openpilot.selfdrive.nav_assist.tests.navd_engine import make_engine
from openpilot.selfdrive.navigation.route import cumulative_distance
from openpilot.selfdrive.nav_assist.hint.advisor import HintStage, NavLaneAdvisor

# Equator metres-per-degree used to place synthetic guides (plan: 111195).
_M_PER_DEG = 111195.0
_STEP_M = 20.0
TEXT_RIGHT = "직진 차로 중 가장 오른쪽으로"
TEXT_TURN_LEFT = "좌회전 차로로"
TEXT_TURN_RIGHT = "우회전 차로로"
TEXT_UTURN = "유턴 차로로"
TEXT_SLIGHT_RIGHT = "오른쪽 차로로"


def _guide(name, x, y, distance, duration, gtype, guidance, road_index):
  return {
    'name': name, 'x': x, 'y': y, 'distance': distance, 'duration': duration,
    'type': gtype, 'guidance': guidance, 'road_index': road_index,
  }


def guides_on_line(spec):
  """Place guides on the equator at x = cum_m / 111195. spec items: type, dist, name, guidance."""
  guides = []
  roads = []
  cum = 0.0
  for i, item in enumerate(spec):
    dist = float(item['dist'])
    if i > 0:
      cum += dist
    x = cum / _M_PER_DEG
    road_index = i if i < len(spec) - 1 else -1
    guides.append(_guide(
      item.get('name', ''), x, 0.0, dist if i > 0 else 0.0, max(1, int(dist / 10) or 1),
      item['type'], item.get('guidance', ''), road_index,
    ))
    if i > 0:
      x0 = guides[i - 1]['x']
      roads.append({
        'name': '', 'distance': dist, 'duration': 10,
        'vertexes': [x0, 0.0, (x0 + x) / 2.0, 0.0, x, 0.0],
      })
  return {
    'routes': [{
      'result_code': 0,
      'sections': [{'roads': roads, 'guides': guides}],
    }],
  }


# Same types and order as the reviewed route; distances rounded to 10 m.
# Generic names only.
REVIEWED_ROUTE_SHAPE = [
  {'type': 100, 'dist': 0, 'name': '출발지', 'guidance': '출발지'},
  {'type': 2, 'dist': 80, 'guidance': '우회전'},
  {'type': 1, 'dist': 80, 'guidance': '좌회전'},
  {'type': 2, 'dist': 90, 'guidance': '우회전'},
  {'type': 1, 'dist': 270, 'name': '가상교차', 'guidance': '좌회전'},
  {'type': 15, 'dist': 450, 'name': '가지하', 'guidance': '지하차도 진입'},
  {'type': 45, 'dist': 40, 'guidance': '도시고속도로 입구'},
  {'type': 29, 'dist': 2840, 'guidance': '12시 방향'},
  {'type': 29, 'dist': 570, 'name': '가상IC', 'guidance': '12시 방향'},
  {'type': 15, 'dist': 520, 'name': '가지하', 'guidance': '지하차도 진입'},
  {'type': 29, 'dist': 5300, 'name': '가상IC', 'guidance': '12시 방향'},
  {'type': 29, 'dist': 360, 'name': '가상IC', 'guidance': '12시 방향'},
  {'type': 44, 'dist': 130, 'name': '가상IC', 'guidance': '오른쪽에 도시고속도로 출구'},
  {'type': 15, 'dist': 3240, 'name': '가지하', 'guidance': '지하차도 진입'},
  {'type': 1, 'dist': 3680, 'name': '가상교차', 'guidance': '좌회전'},
  {'type': 2, 'dist': 170, 'guidance': '우회전'},
  {'type': 2, 'dist': 570, 'guidance': '우회전'},
  {'type': 101, 'dist': 200, 'name': '목적지', 'guidance': '목적지'},
]


class _StaticRouting:
  def __init__(self, steps, name='kakao'):
    self._steps = steps
    self.name = name
    self.last_provider_name = name

  def available(self):
    return True

  def fetch(self, origin, destination, *, bearing_deg=None, language=None):
    return self._steps


class _Params:
  def __init__(self, store):
    self.store = store

  def get(self, key):
    return self.store.get(key)

  def get_bool(self, key):
    return key == 'NavLateralAssistEnabled' and bool(self.store.get(key, True))

  def put(self, key, value, block=True):
    self.store[key] = value

  def remove(self, key):
    self.store.pop(key, None)


class _Car:
  def __init__(self):
    self.leftBlinker = False
    self.rightBlinker = False


class _AdvisorSM:
  def __init__(self, car):
    self.car = car
    self.instruction = None
    self.hint = None
    self.valid = {
      'navInstruction': False,
      'navLaneHintContext': False,
      'carState': True,
      'gpsLocationExternal': False,
      'gpsLocation': False,
    }
    self.alive = {'navInstruction': False}

  def set_msgs(self, instruction_builder, hint_builder):
    self.instruction = instruction_builder.navInstruction
    self.hint = hint_builder.navLaneHintContext
    self.valid['navInstruction'] = bool(instruction_builder.valid)
    self.valid['navLaneHintContext'] = bool(hint_builder.valid)
    self.alive['navInstruction'] = bool(instruction_builder.valid)

  def __getitem__(self, key):
    if key == 'navInstruction':
      return self.instruction
    if key == 'navLaneHintContext':
      return self.hint
    if key == 'carState':
      return self.car
    raise KeyError(key)


def _last_builders(pm):
  instr = hint = None
  for call in pm.send.call_args_list:
    if call.args[0] == 'navInstruction':
      instr = call.args[1]
    elif call.args[0] == 'navLaneHintContext':
      hint = call.args[1]
  return instr, hint


def _sample_path(path, step_m=_STEP_M):
  dist = cumulative_distance(path)
  total = float(dist[-1])
  out = []
  s = 0.0
  while s <= total + 1e-6:
    lon = float(np.interp(s, dist, path[:, 0]))
    lat = float(np.interp(s, dist, path[:, 1]))
    out.append((lon, lat, s))
    s += step_m
  if out[-1][2] < total - 1e-6:
    out.append((float(path[-1, 0]), float(path[-1, 1]), total))
  return out


def drive(steps, *, store=None, advisor=None, car=None, blinker_fn=None, dest=None):
  """Walk the route at 20 m and return (samples, store, advisor).

  Each sample: (progress_m, target_distance, stage, direction, text, maneuver_id, is_motorway, kind)
  kind is 'lane', 'turn', or ''.
  """
  store = {} if store is None else store
  store.setdefault('NavDestination', dest or {'latitude': 0.0, 'longitude': 0.01})
  store.setdefault('NavLateralAssistEnabled', True)
  params = _Params(store)
  pm = MagicMock()
  sm_nav = MagicMock()
  engine = make_engine(sm_nav, pm, params=params, routing=_StaticRouting(steps))
  path = None
  engine.last_position = (steps[0]['geometry']['coordinates'][0][0], steps[0]['geometry']['coordinates'][0][1])
  engine.last_bearing = 90.0
  engine.calculate_route((engine.last_position[0] + 0.01, engine.last_position[1]))
  assert engine.route is not None
  path = np.concatenate(engine.route_geometry)
  car = car if car is not None else _Car()
  asm = _AdvisorSM(car)
  advisor = advisor if advisor is not None else NavLaneAdvisor(params=params, sm=asm)
  advisor._params = params
  advisor._sm = asm

  records = []
  for lon, lat, progress in _sample_path(path):
    engine.last_position = (lon, lat)
    if blinker_fn is not None:
      blinker_fn(progress, car, engine)
    engine.send_instruction()
    instr, hint = _last_builders(pm)
    if instr is None or hint is None:
      continue
    asm.set_msgs(instr, hint)
    st = advisor.state()
    target_d = None
    kind_name = ''
    mans = list(instr.navInstruction.allManeuvers)
    if mans:
      idx = select_lane_hint_index(mans)
      if idx is not None:
        target_d = float(mans[idx].distance)
        kind_name = maneuver_kind(mans[idx].type, mans[idx].modifier).name
    records.append((
      progress,
      target_d,
      st.stage,
      st.direction,
      st.text,
      st.maneuver_id or str(getattr(hint.navLaneHintContext, 'maneuverId', '') or ''),
      bool(getattr(hint.navLaneHintContext, 'isMotorway', False)),
      kind_name,
    ))
  return records, store, advisor


def _hinted(records):
  return [r for r in records if r[2] != HintStage.none or r[4]]


def _lane(records):
  return [r for r in records if r[7] == 'lane']


def _assert_exit_shape(records, store, *, entry_progress):
  hinted = _lane(_hinted(records))
  assert hinted, 'expected a hint on the expressway exit'
  first = hinted[0]
  assert first[2] == HintStage.small, f'first stage {first[2]} d={first[1]}'
  assert first[1] is not None and 980.0 < first[1] <= 1000.0, f'first d={first[1]}'
  small = [r for r in hinted if r[2] == HintStage.small]
  assert len(small) >= 20, f'small samples {len(small)}'
  large = [r for r in hinted if r[2] == HintStage.large]
  assert large, 'expected a large stage'
  assert 480.0 < large[0][1] <= 500.0, f'first large d={large[0][1]}'
  assert all(r[4] == '' for r in hinted), 'exit hint must not show text'
  before = [r for r in records if r[0] < entry_progress - 1.0 and r[7] != 'turn']
  assert all(r[2] == HintStage.none and not r[4] for r in before), 'hint before entry'
  turns = [r for r in records if r[0] < entry_progress - 1.0 and r[7] == 'turn' and r[3] in (-1, 1)]
  assert turns, 'expected turn hints before the motorway entry'
  assert store.get('NavLaneHintManual') in (None, []), 'unexpected auto-record'


def _entry_progress(spec):
  cum = 0.0
  for item in spec:
    cum += float(item['dist'])
    if item['type'] in (10, 11, 12, 45, 46, 47):
      return cum
  return 0.0


class TestNavdLaneHintE2E:
  def test_expressway_exit_small_from_1000_large_from_500(self):
    steps = kakao_response_to_steps(guides_on_line(REVIEWED_ROUTE_SHAPE))
    records, store, _ = drive(steps)
    _assert_exit_shape(records, store, entry_progress=_entry_progress(REVIEWED_ROUTE_SHAPE))

  def test_surface_fork_text_band_across_passthrough(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 2, 'dist': 200, 'guidance': '우회전'},
      {'type': 15, 'dist': 400, 'guidance': '지하차도 진입'},
      {'type': 29, 'dist': 600, 'guidance': '12시 방향'},
      {'type': 6, 'dist': 900, 'guidance': '오른쪽 방향'},
      {'type': 101, 'dist': 100, 'guidance': '목적지'},
    ]
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    text_band = [r for r in records if r[7] == 'lane' and r[1] is not None and 300.0 < r[1] <= 1000.0]
    assert text_band, 'expected text band'
    assert all(r[4] == TEXT_RIGHT and r[2] == HintStage.none for r in text_band)
    # Still on the 15/29 steps: those occupy the 900 m before the fork step starts.
    # fork step is 900 m, so d>900 is still on a pass-through step.
    on_pass = [r for r in text_band if r[1] > 900.0]
    assert on_pass, 'text missing while still on pass-through steps'
    arrows = [r for r in records if r[7] == 'lane' and r[1] is not None and 0.0 <= r[1] <= 300.0 and r[2] != HintStage.none]
    assert arrows and all(r[2] == HintStage.large for r in arrows)
    manual = load_manual(_Params(store))
    assert len(manual) == 1

  def test_turn_is_target_and_hides_fork_behind(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 200, 'guidance': '12시 방향'},
      {'type': 1, 'dist': 300, 'guidance': '좌회전'},
      {'type': 6, 'dist': 400, 'guidance': '오른쪽 방향'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    turn_progress = 500.0
    before = [r for r in records if r[0] < turn_progress + 10.0]
    hinted_before = [r for r in before if r[2] != HintStage.none or r[4]]
    assert hinted_before and all(r[7] == 'turn' for r in hinted_before)
    assert all(r[3] == -1 for r in hinted_before)
    text = [r for r in before if r[7] == 'turn' and r[1] is not None and 300.0 < r[1] <= 500.0]
    assert text and all(r[4] == TEXT_TURN_LEFT and r[2] == HintStage.none for r in text)
    small = [r for r in before if r[7] == 'turn' and r[1] is not None and 150.0 < r[1] <= 300.0]
    assert small and all(r[2] == HintStage.small for r in small)
    large = [r for r in before if r[7] == 'turn' and r[1] is not None and r[1] <= 150.0 and r[2] != HintStage.none]
    assert large and all(r[2] == HintStage.large for r in large)
    assert all(r[4] != TEXT_RIGHT for r in before)
    after = [r for r in records if r[0] >= turn_progress + 10.0 and r[7] == 'lane']
    fork_text = [r for r in after if r[1] is not None and 300.0 < r[1] <= 400.0]
    assert fork_text and all(r[4] == TEXT_RIGHT for r in fork_text)
    arrows = [r for r in after if r[1] is not None and 0.0 <= r[1] <= 300.0 and r[2] != HintStage.none]
    assert arrows
    assert len(load_manual(_Params(store))) == 1

  def test_b2_e2e(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 2, 'dist': 200, 'name': '가상고속도로입구사거리', 'guidance': '우회전'},
      {'type': 6, 'dist': 600, 'guidance': '오른쪽 방향'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    hinted = _lane(_hinted(records))
    assert hinted
    assert all(r[2] != HintStage.small for r in hinted)
    text = [r for r in records if r[7] == 'lane' and r[1] is not None and 300.0 < r[1] <= 600.0]
    assert text and all(r[4] == TEXT_RIGHT for r in text)
    large = [r for r in records if r[7] == 'lane' and r[1] is not None and 0.0 <= r[1] <= 300.0 and r[2] == HintStage.large]
    assert large
    assert len(load_manual(_Params(store))) == 1

  def test_b3_e2e(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 45, 'dist': 200, 'guidance': '도시고속도로 입구'},
      {'type': 29, 'dist': 400, 'guidance': '12시 방향'},
      {'type': 2, 'dist': 300, 'name': '가상교차', 'guidance': '우회전'},
      {'type': 6, 'dist': 600, 'guidance': '오른쪽 방향'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    # After the surface turn, the fork is not motorway.
    turn_progress = 200.0 + 400.0 + 300.0
    after = [r for r in records if r[0] >= turn_progress - 1.0]
    hinted = _lane(_hinted(after))
    assert hinted
    assert all(r[2] != HintStage.small for r in hinted)
    assert all(not r[6] for r in _lane(after))
    text = [r for r in after if r[7] == 'lane' and r[1] is not None and 300.0 < r[1] <= 600.0]
    assert text and all(r[4] == TEXT_RIGHT for r in text)
    large = [r for r in after if r[7] == 'lane' and r[1] is not None and 0.0 <= r[1] <= 300.0 and r[2] == HintStage.large]
    assert large
    assert len(load_manual(_Params(store))) == 1

  def test_short_segment_caps_start(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 45, 'dist': 600, 'guidance': '도시고속도로 입구'},
      {'type': 29, 'dist': 200, 'guidance': '12시 방향'},
      {'type': 44, 'dist': 400, 'guidance': '오른쪽에 도시고속도로 출구'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    entry_progress = 600.0
    before = [r for r in records if r[0] < entry_progress - 1.0]
    assert all(r[2] == HintStage.none and not r[4] for r in before)
    hinted = _hinted(records)
    assert hinted
    assert hinted[0][2] == HintStage.small
    assert hinted[0][1] is not None and hinted[0][1] <= 600.0
    large = [r for r in hinted if r[2] == HintStage.large]
    assert large and large[0][1] <= 500.0
    assert store.get('NavLaneHintManual') in (None, [])

  def test_blinker_state_survives_passthrough_steps(self):
    steps = kakao_response_to_steps(guides_on_line(REVIEWED_ROUTE_SHAPE))
    car = _Car()

    def blinker_fn(progress, car_state, engine):
      # Exit is the type-44 step. Use remaining route progress roughly via engine.
      # Blinker on near 800 m before the exit: after entry, before the last 12시 guides.
      # Shape: entry at cum of guides through type 45.
      entry = _entry_progress(REVIEWED_ROUTE_SHAPE)
      exit_at = entry + 2840 + 570 + 520 + 5300 + 360 + 130
      remain = exit_at - progress
      if 780.0 <= remain <= 820.0:
        car_state.rightBlinker = True
      elif remain < 780.0:
        car_state.rightBlinker = False

    records, _store, _advisor = drive(steps, car=car, blinker_fn=blinker_fn)
    entry = _entry_progress(REVIEWED_ROUTE_SHAPE)
    exit_at = entry + 2840 + 570 + 520 + 5300 + 360 + 130
    # During blinker-on window the advisor returns inactive (direction 0).
    hidden = [r for r in records if 780.0 <= (exit_at - r[0]) <= 820.0]
    assert hidden and all(r[3] == 0 for r in hidden)
    after = _lane([r for r in records if r[1] is not None and 0.0 < r[1] < 700.0 and (exit_at - r[0]) < 780.0])
    assert after
    assert all(r[2] == HintStage.small for r in after if r[2] != HintStage.none)
    ids = {r[5] for r in after if r[5]}
    assert len(ids) == 1

  def test_three_forks_one_advisor(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 6, 'dist': 1500, 'guidance': '오른쪽 방향'},
      {'type': 6, 'dist': 1500, 'guidance': '오른쪽 방향'},
      {'type': 6, 'dist': 1500, 'guidance': '오른쪽 방향'},
      {'type': 101, 'dist': 100, 'guidance': '목적지'},
    ]
    steps = kakao_response_to_steps(guides_on_line(spec))
    store = {}
    _, store, advisor = drive(steps, store=store)
    assert len(load_manual(_Params(store))) == 3
    drive(steps, store=store, advisor=advisor)
    assert len(load_manual(_Params(store))) == 3

  def test_mapbox_lookahead(self):
    # Mapbox-shaped steps: continue banners, then fork slight right. Distances in metres.
    def step(coords, distance, mtype, modifier):
      return {
        'geometry': {'coordinates': coords},
        'distance': distance,
        'duration': 10,
        'bannerInstructions': [{
          'distanceAlongGeometry': distance,
          'primary': {'text': mtype, 'type': mtype, 'modifier': modifier},
        }],
        'maneuver': {'type': mtype, 'modifier': modifier},
        '_provider': {'name': 'mapbox'},
      }

    # 400 + 400 + 800 = 1600 m so the text band is reachable while still on continue.
    steps = [
      step([[0.0, 0.0], [400 / _M_PER_DEG, 0.0]], 400.0, 'continue', 'straight'),
      step([[400 / _M_PER_DEG, 0.0], [800 / _M_PER_DEG, 0.0]], 400.0, 'continue', 'straight'),
      step([[800 / _M_PER_DEG, 0.0], [1600 / _M_PER_DEG, 0.0]], 800.0, 'fork', 'slight right'),
    ]
    records, _store, _ = drive(steps, dest={'latitude': 0.0, 'longitude': 1600 / _M_PER_DEG})
    text = [r for r in records if r[1] is not None and 300.0 < r[1] <= 1000.0]
    assert text and all(r[4] == TEXT_RIGHT for r in text)
    assert all(not r[6] for r in records)

  def test_keep_guide_stops_lookahead_motorway(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 45, 'dist': 200, 'guidance': '도시고속도로 입구'},
      {'type': 29, 'dist': 1500, 'guidance': '12시 방향'},
      {'type': 83, 'dist': 400, 'guidance': '오른쪽 직진'},
      {'type': 5, 'dist': 500, 'guidance': '왼쪽 방향'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    keep_at = 2100.0
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    before = [r for r in records if r[0] <= keep_at + 10.0]
    assert all(r[2] == HintStage.none and not r[4] and r[3] == 0 and r[5] == '' for r in before)
    hinted = _hinted(records)
    assert hinted, 'expected a hint after the keep guide'
    first = hinted[0]
    assert first[0] > keep_at, f'first hint progress {first[0]}'
    assert first[3] == -1, f'direction {first[3]}'
    assert first[1] is not None and first[1] <= 500.0, f'd={first[1]}'
    assert first[2] == HintStage.large, f'stage {first[2]}'
    assert first[6], 'expected motorway context'
    assert all(r[4] == '' for r in records)
    assert store.get('NavLaneHintManual') in (None, [])

  def test_keep_guide_stops_lookahead_surface(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 2, 'dist': 200, 'guidance': '우회전'},
      {'type': 82, 'dist': 300, 'guidance': '왼쪽 직진'},
      {'type': 6, 'dist': 700, 'guidance': '오른쪽 방향'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    keep_at = 500.0
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    before = [r for r in records if r[7] != 'turn' and r[0] <= keep_at + 10.0]
    assert all(r[2] == HintStage.none and not r[4] and r[3] == 0 for r in before)
    assert any(r[7] == 'turn' and r[3] == 1 and r[0] < 200.0 for r in records)
    after = [r for r in records if r[0] > keep_at + 10.0 and r[1] is not None]
    text = [r for r in after if 300.0 < r[1] <= 700.0]
    assert text and all(r[4] == TEXT_RIGHT and r[2] == HintStage.none for r in text)
    visible = [r for r in after if r[1] <= 300.0 and r[2] != HintStage.none]
    assert visible and all(r[2] == HintStage.large for r in visible)
    assert len(load_manual(_Params(store))) == 1

  def test_clock_direction_is_turn_target(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 300, 'guidance': '12시 방향'},
      {'type': 19, 'dist': 400, 'guidance': '오른쪽 2시 방향'},
      {'type': 6, 'dist': 500, 'guidance': '오른쪽 방향'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    clock_at = 700.0
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    before = [r for r in records if r[0] <= clock_at + 10.0]
    hinted = [r for r in before if r[7] == 'turn' and (r[2] != HintStage.none or r[4])]
    assert hinted and all(r[3] == 1 for r in hinted)
    text = [r for r in before if r[7] == 'turn' and r[1] is not None and 300.0 < r[1] <= 500.0]
    assert text and all(r[4] == TEXT_TURN_RIGHT and r[2] == HintStage.none for r in text)
    small = [r for r in before if r[7] == 'turn' and r[1] is not None and 150.0 < r[1] <= 300.0]
    assert small and all(r[2] == HintStage.small for r in small)
    large = [r for r in before if r[7] == 'turn' and r[1] is not None and r[1] <= 150.0 and r[2] != HintStage.none]
    assert large and all(r[2] == HintStage.large for r in large)
    assert all(r[4] != TEXT_RIGHT for r in before)
    after = [r for r in records if r[0] > clock_at + 10.0 and r[7] == 'lane']
    fork_text = [r for r in after if r[1] is not None and 300.0 < r[1] <= 500.0]
    assert fork_text and all(r[4] == TEXT_RIGHT for r in fork_text)
    fork_large = [r for r in after if r[1] is not None and r[1] <= 300.0 and r[2] != HintStage.none]
    assert fork_large and all(r[2] == HintStage.large for r in fork_large)
    assert len(load_manual(_Params(store))) == 1

  def test_mapbox_keep_stops_lookahead(self):
    def step(coords, distance, mtype, modifier):
      return {
        'geometry': {'coordinates': coords},
        'distance': distance,
        'duration': 10,
        'bannerInstructions': [{
          'distanceAlongGeometry': distance,
          'primary': {'text': mtype, 'type': mtype, 'modifier': modifier},
        }],
        'maneuver': {'type': mtype, 'modifier': modifier},
        '_provider': {'name': 'mapbox'},
      }

    steps = [
      step([[0.0, 0.0], [400 / _M_PER_DEG, 0.0]], 400.0, 'continue', 'straight'),
      step([[400 / _M_PER_DEG, 0.0], [800 / _M_PER_DEG, 0.0]], 400.0, 'continue', 'slight left'),
      step([[800 / _M_PER_DEG, 0.0], [1600 / _M_PER_DEG, 0.0]], 800.0, 'fork', 'slight right'),
    ]
    records, _, _ = drive(steps, dest={'latitude': 0.0, 'longitude': 1600 / _M_PER_DEG})
    before = [r for r in records if r[0] <= 800.0 + 10.0]
    assert all(not r[4] for r in before)
    after = [r for r in records if r[0] > 800.0 + 10.0 and r[1] is not None]
    text = [r for r in after if 300.0 < r[1] <= 800.0]
    assert text and all(r[4] == TEXT_RIGHT for r in text)
    assert all(not r[6] for r in records)

  def test_turn_stages_kakao_surface(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 800, 'guidance': '12시 방향'},
      {'type': 2, 'dist': 700, 'guidance': '우회전'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    turns = [r for r in records if r[7] == 'turn']
    assert turns
    assert all(r[3] in (0, 1) for r in turns)
    far = [r for r in turns if r[1] is not None and r[1] > 500.0]
    assert far and all(r[2] == HintStage.none and not r[4] and r[3] == 0 for r in far)
    text = [r for r in turns if r[1] is not None and 300.0 < r[1] <= 500.0]
    assert text and all(r[4] == TEXT_TURN_RIGHT and r[2] == HintStage.none and r[3] == 1 for r in text)
    small = [r for r in turns if r[1] is not None and 150.0 < r[1] <= 300.0]
    assert small and all(r[2] == HintStage.small and r[3] == 1 for r in small)
    large = [r for r in turns if r[1] is not None and 0.0 <= r[1] <= 150.0 and r[2] != HintStage.none]
    assert large and all(r[2] == HintStage.large for r in large)
    ids = {r[5] for r in turns if r[5] and r[3] == 1}
    assert len(ids) == 1
    assert store.get('NavLaneHintManual') in (None, [])

  def test_close_consecutive_turns(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 2, 'dist': 400, 'guidance': '우회전'},
      {'type': 1, 'dist': 80, 'guidance': '좌회전'},
      {'type': 101, 'dist': 100, 'guidance': '목적지'},
    ]
    records, _, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    right = [r for r in records if r[7] == 'turn' and r[3] == 1]
    assert right
    right_id = right[0][5]
    left = [r for r in records if r[7] == 'turn' and r[3] == -1 and r[0] > right[-1][0] - 1.0]
    assert left
    first_left = next(r for r in left if r[2] != HintStage.none or r[4])
    assert first_left[2] == HintStage.large
    assert first_left[4] == ''
    assert first_left[5] and first_left[5] != right_id

  @pytest.mark.parametrize('guide_type', [3, 23])
  def test_uturn_turn_target(self, guide_type):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 400, 'guidance': '12시 방향'},
      {'type': guide_type, 'dist': 400, 'guidance': '유턴'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, store, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    text = [r for r in records if r[7] == 'turn' and r[1] is not None and 300.0 < r[1] <= 500.0]
    assert text and all(r[4] == TEXT_UTURN and r[3] == -1 for r in text)
    assert store.get('NavLaneHintManual') in (None, [])

  def test_slight_clock_text(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 400, 'guidance': '12시 방향'},
      {'type': 18, 'dist': 400, 'guidance': '오른쪽 1시 방향'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, _, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    text = [r for r in records if r[7] == 'turn' and r[1] is not None and 300.0 < r[1] <= 500.0]
    assert text and all(r[4] == TEXT_SLIGHT_RIGHT and r[3] == 1 for r in text)

  def test_roundabout_no_hint(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 400, 'guidance': '12시 방향'},
      {'type': 72, 'dist': 400, 'guidance': '회전교차로'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    records, _, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    assert all(r[2] == HintStage.none and not r[4] and r[3] == 0 for r in records)

  def test_turn_blinker_hides_then_small_e2e(self):
    spec = [
      {'type': 100, 'dist': 0, 'guidance': '출발지'},
      {'type': 29, 'dist': 400, 'guidance': '12시 방향'},
      {'type': 2, 'dist': 400, 'guidance': '우회전'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    turn_at = 800.0
    car = _Car()

    def blinker_fn(progress, car_state, engine):
      remain = turn_at - progress
      car_state.rightBlinker = 200.0 <= remain <= 280.0

    records, _, _ = drive(kakao_response_to_steps(guides_on_line(spec)), car=car, blinker_fn=blinker_fn)
    hidden = [r for r in records if 200.0 <= (turn_at - r[0]) <= 280.0]
    assert hidden and all(r[3] == 0 for r in hidden)
    after = [r for r in records if r[7] == 'turn' and r[1] is not None and 0.0 < r[1] < 200.0]
    assert after
    assert all(r[2] != HintStage.large for r in after)
    assert any(r[2] == HintStage.small for r in after)

  def test_mapbox_turn_and_end_of_road(self):
    def step(coords, distance, mtype, modifier):
      return {
        'geometry': {'coordinates': coords},
        'distance': distance,
        'duration': 10,
        'bannerInstructions': [{
          'distanceAlongGeometry': distance,
          'primary': {'text': mtype, 'type': mtype, 'modifier': modifier},
        }],
        'maneuver': {'type': mtype, 'modifier': modifier},
        '_provider': {'name': 'mapbox'},
      }

    steps = [
      step([[0.0, 0.0], [400 / _M_PER_DEG, 0.0]], 400.0, 'continue', 'straight'),
      step([[400 / _M_PER_DEG, 0.0], [1000 / _M_PER_DEG, 0.0]], 600.0, 'turn', 'right'),
      step([[1000 / _M_PER_DEG, 0.0], [1300 / _M_PER_DEG, 0.0]], 300.0, 'end of road', 'left'),
    ]
    records, _, _ = drive(steps, dest={'latitude': 0.0, 'longitude': 1300 / _M_PER_DEG})
    right = [r for r in records if r[7] == 'turn' and r[3] == 1 and r[1] is not None and 300.0 < r[1] <= 500.0]
    assert right and all(r[4] == TEXT_TURN_RIGHT for r in right)
    # The end-of-road step is only 300 m, so its hint starts at the arrow, not the text band.
    left = [r for r in records if r[7] == 'turn' and r[3] == -1]
    assert left and all(r[2] != HintStage.none or r[4] == TEXT_TURN_LEFT for r in left if r[1] is not None and r[1] <= 300.0)
    assert any(r[2] == HintStage.large for r in left)
    assert all(not r[6] for r in records)

  def test_turn_after_motorway_context_ignored(self):
    spec = [
      {'type': 45, 'dist': 200, 'guidance': '도시고속도로 입구'},
      {'type': 29, 'dist': 400, 'guidance': '12시 방향'},
      {'type': 2, 'dist': 300, 'guidance': '우회전'},
      {'type': 101, 'dist': 80, 'guidance': '목적지'},
    ]
    # First guide is the entry; drive() still needs a start. Prepend depart at 0 by shifting.
    spec = [{'type': 100, 'dist': 0, 'guidance': '출발지'}] + spec
    records, _, _ = drive(kakao_response_to_steps(guides_on_line(spec)))
    turns = [r for r in records if r[7] == 'turn' and (r[2] != HintStage.none or r[4])]
    assert turns
    first = turns[0]
    assert first[1] is not None and first[1] <= 500.0
    assert first[4] == TEXT_TURN_RIGHT
    assert first[2] == HintStage.none
    assert all(not (r[7] == 'turn' and r[2] == HintStage.small and r[1] is not None and r[1] > 300.0) for r in records)

  @pytest.mark.skipif(not os.environ.get('NAV_KAKAO_SAMPLE'), reason='local sample only')
  def test_real_sample_local(self):
    path = os.environ['NAV_KAKAO_SAMPLE']
    with open(path, encoding='utf-8') as f:
      payload = json.load(f)
    steps = kakao_response_to_steps(payload)
    assert steps
    records, store, _ = drive(steps)
    hinted = [r for r in _lane(records) if r[2] != HintStage.none]
    assert hinted, 'no hint on sample'
    assert hinted[0][2] == HintStage.small, f'first stage {hinted[0][2]} d={hinted[0][1]}'
    assert hinted[0][1] is not None and 980.0 < hinted[0][1] <= 1000.0, f'first d={hinted[0][1]}'
    small = [r for r in hinted if r[2] == HintStage.small]
    assert len(small) >= 20, f'small samples {len(small)}'
    large = [r for r in hinted if r[2] == HintStage.large]
    assert large and 480.0 < large[0][1] <= 500.0, f'first large d={large[0][1] if large else None}'
    assert all(r[4] == '' for r in hinted)
    assert store.get('NavLaneHintManual') in (None, [])
