"""Synthetic Kakao directions tests — no real coordinates from production routes."""
from unittest.mock import MagicMock, patch

import pytest

import numpy as np

from openpilot.selfdrive.nav_assist.routing.kakao import (
  KAKAO_DIRECTIONS_URL, KakaoRoutingProvider, decode_vertexes, kakao_response_to_steps,
  map_kakao_guide_type,
)
from openpilot.selfdrive.nav_assist.navd.lane_hint_context import (
  AutoIntersectionDistanceProvider, KakaoIntersectionDistanceProvider, kakao_motorway_segment,
)
from openpilot.selfdrive.nav_assist.routing.provider import FallbackRoutingProvider, select_routing_provider
from openpilot.selfdrive.nav_assist.common.maneuver import is_lane_change_maneuver
from openpilot.selfdrive.ui.onroad.lane_change_hint import HintStage, NavLaneAdvisor


def _guide(name, x, y, distance, duration, gtype, guidance, road_index):
  return {
    'name': name, 'x': x, 'y': y, 'distance': distance, 'duration': duration,
    'type': gtype, 'guidance': guidance, 'road_index': road_index,
  }


def _road(name, distance, duration, vertexes):
  return {'name': name, 'distance': distance, 'duration': duration, 'vertexes': vertexes}


def synthetic_kakao_payload():
  """Tiny synthetic Kakao-shaped body (fake lon/lat near 0,0 — not a real place)."""
  return {
    'trans_id': 'test',
    'routes': [{
      'result_code': 0,
      'result_msg': '길찾기 성공',
      'summary': {'distance': 500, 'duration': 60},
      'sections': [{
        'distance': 500,
        'duration': 60,
        'roads': [
          _road('', 100, 10, [0.0, 0.0, 0.0005, 0.0, 0.001, 0.0]),
          _road('테스트로', 150, 20, [0.001, 0.0, 0.0015, 0.0, 0.002, 0.0]),
          _road('도시고속화도로', 250, 30, [0.002, 0.0, 0.003, 0.0, 0.004, 0.0]),
        ],
        'guides': [
          _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
          _guide('가상사거리', 0.001, 0.0, 100, 10, 2, '우회전', 1),
          _guide('', 0.002, 0.0, 150, 20, 45, '도시고속도로 입구', 2),
          _guide('가상IC', 0.004, 0.0, 250, 30, 44, '오른쪽에 도시고속도로 출구', -1),
        ],
      }],
    }],
  }


def _kakao_route(guides, roads=None):
  """Build a minimal Kakao payload from guide list (synthetic coords only)."""
  if roads is None:
    roads = []
    for i, g in enumerate(guides[:-1]):
      x0 = float(g['x'])
      x1 = float(guides[i + 1]['x'])
      roads.append(_road('', float(guides[i + 1]['distance']), 10, [x0, 0.0, (x0 + x1) / 2, 0.0, x1, 0.0]))
      g['road_index'] = i
    guides[-1]['road_index'] = -1
  return {
    'routes': [{
      'result_code': 0,
      'sections': [{'roads': roads, 'guides': guides}],
    }],
  }


class TestTypeMapping:
  def test_exit_right_and_fork(self):
    assert map_kakao_guide_type(44) == ('off ramp', 'right')
    assert map_kakao_guide_type(43) == ('off ramp', 'left')
    assert map_kakao_guide_type(9) == ('off ramp', 'right')
    assert map_kakao_guide_type(45) == ('on ramp', '')
    assert map_kakao_guide_type(48) == ('fork', 'left')
    assert map_kakao_guide_type(49) == ('fork', 'right')
    assert map_kakao_guide_type(1) == ('turn', 'left')
    assert map_kakao_guide_type(2) == ('turn', 'right')
    assert map_kakao_guide_type(29) == ('continue', 'straight')
    assert map_kakao_guide_type(15) == ('notification', 'straight')
    assert map_kakao_guide_type(9999) == ('continue', 'straight')
    assert is_lane_change_maneuver(map_kakao_guide_type(44)[0])
    assert is_lane_change_maneuver(map_kakao_guide_type(48)[0])
    assert not is_lane_change_maneuver(map_kakao_guide_type(29)[0])

  def test_undirected_side_from_guidance(self):
    assert map_kakao_guide_type(7, '오른쪽에 고속도로 출구') == ('off ramp', 'right')
    assert map_kakao_guide_type(7, '왼쪽에 고속도로 출구') == ('off ramp', 'left')
    assert map_kakao_guide_type(45, '왼쪽에 도시고속도로 입구') == ('on ramp', 'left')
    assert map_kakao_guide_type(10, '고속도로 입구') == ('on ramp', '')

  @pytest.mark.parametrize('guide_type,expected', [
    (18, ('turn', 'slight right')),
    (19, ('turn', 'right')),
    (20, ('turn', 'right')),
    (21, ('turn', 'sharp right')),
    (22, ('turn', 'sharp right')),
    (23, ('turn', 'uturn')),
    (24, ('turn', 'sharp left')),
    (25, ('turn', 'sharp left')),
    (26, ('turn', 'left')),
    (27, ('turn', 'left')),
    (28, ('turn', 'slight left')),
  ])
  def test_clock_directions_map_to_turn(self, guide_type, expected):
    assert map_kakao_guide_type(guide_type) == expected
    assert map_kakao_guide_type(29) == ('continue', 'straight')
    assert map_kakao_guide_type(82) == ('continue', 'slight left')
    assert map_kakao_guide_type(83) == ('continue', 'slight right')

  def test_side_uses_last_occurrence(self):
    assert map_kakao_guide_type(7, '왼쪽 차로 유지 후 오른쪽에 고속도로 출구') == ('off ramp', 'right')
    assert map_kakao_guide_type(7, '오른쪽 차로 유지 후 왼쪽에 고속도로 출구') == ('off ramp', 'left')


class TestGeometryDecode:
  def test_vertexes_and_steps(self):
    pts = decode_vertexes([1.0, 2.0, 3.0, 4.0])
    assert pts.shape == (2, 2)
    assert pts[1, 0] == 3.0

    steps = kakao_response_to_steps(synthetic_kakao_payload())
    assert len(steps) == 3
    assert steps[0]['bannerInstructions'][0]['primary']['type'] == 'turn'
    assert steps[0]['bannerInstructions'][0]['primary']['modifier'] == 'right'
    assert steps[0]['bannerInstructions'][0]['primary']['text'] == '우회전'
    assert steps[0]['distance'] == 100
    assert len(steps[0]['geometry']['coordinates']) >= 2
    assert [s['distance'] for s in steps] == [100, 150, 250]
    assert steps[1]['bannerInstructions'][0]['primary']['type'] == 'on ramp'
    assert steps[2]['bannerInstructions'][0]['primary'] == {
      'text': '오른쪽에 도시고속도로 출구', 'type': 'off ramp', 'modifier': 'right',
    }
    assert steps[2]['_provider']['name'] == 'kakao'


class TestProviderSelection:
  def test_fallback_prefers_kakao_then_mapbox(self):
    params = MagicMock()
    params.get.side_effect = lambda k: 'kakao_key' if k == 'KakaoRestApiKey' else None
    routing = select_routing_provider(params)
    assert isinstance(routing, FallbackRoutingProvider)
    assert routing.primary.name == 'kakao'
    assert routing.secondary.name == 'mapbox'

    kakao_json = synthetic_kakao_payload()
    resp = MagicMock(status_code=200)
    resp.json.return_value = kakao_json
    with patch('requests.get', return_value=resp) as get:
      steps = routing.fetch((0.0, 0.0), (0.01, 0.0), bearing_deg=90.0)
    assert steps is not None
    assert routing.last_provider_name == 'kakao'
    assert get.call_args.args[0] == KAKAO_DIRECTIONS_URL
    assert get.call_args.kwargs['headers']['Authorization'] == 'KakaoAK kakao_key'

  def test_fallback_to_mapbox_when_no_kakao_key(self):
    params = MagicMock()
    params.get.side_effect = lambda k: 'pk.test' if k == 'MapboxToken' else None
    routing = select_routing_provider(params)
    assert not routing.primary.available()
    mapbox_steps = [{
      'geometry': {'coordinates': [[0, 0], [0.001, 0]]},
      'distance': 10, 'duration': 1, 'bannerInstructions': [],
    }]
    resp = MagicMock(status_code=200)
    resp.json.return_value = {'routes': [{'legs': [{'steps': mapbox_steps}]}]}
    with patch('requests.get', return_value=resp) as get:
      steps = routing.fetch((0.0, 0.0), (0.001, 0.0))
    assert steps is not None
    assert routing.last_provider_name == 'mapbox'
    assert 'mapbox' in get.call_args.args[0]

  def test_kakao_failure_falls_back(self):
    params = MagicMock()

    def _get_param(k):
      if k == 'KakaoRestApiKey':
        return 'kakao_key'
      if k == 'MapboxToken':
        return 'pk.test'
      return None

    params.get.side_effect = _get_param
    routing = select_routing_provider(params)
    bad = MagicMock(status_code=500)
    bad.text = 'err'
    good = MagicMock(status_code=200)
    good.json.return_value = {'routes': [{'legs': [{'steps': [
      {'geometry': {'coordinates': [[0, 0], [0.001, 0]]}, 'distance': 10, 'duration': 1, 'bannerInstructions': []},
    ]}]}]}

    def _get(url, **kwargs):
      return bad if 'kakaomobility' in url else good

    with patch('requests.get', side_effect=_get):
      steps = routing.fetch((0.0, 0.0), (0.001, 0.0))
    assert steps is not None
    assert routing.last_provider_name == 'mapbox'


class TestKakaoIntersectionProvider:
  def test_no_last_intersection_even_with_sagori(self):
    steps = kakao_response_to_steps(synthetic_kakao_payload())
    provider = KakaoIntersectionDistanceProvider()
    # Prior guide has 가상사거리 — must NOT invent last-intersection distance.
    info = provider.route_info({'step': steps[1], 'geometry': np.array(steps[1]['geometry']['coordinates']), 'step_idx': 1})
    assert info.last_intersection_to_maneuver_m is None
    # Entry maneuver is not motorway.
    assert info.is_motorway is False

  def test_exit_is_motorway(self):
    steps = kakao_response_to_steps(synthetic_kakao_payload())
    provider = KakaoIntersectionDistanceProvider()
    info = provider.route_info({'step': steps[2], 'geometry': np.array(steps[2]['geometry']['coordinates']), 'step_idx': 2})
    assert info.is_motorway is True
    assert info.last_intersection_to_maneuver_m is None
    assert info.has_maneuver_location is True

  def test_auto_dispatch(self):
    steps = kakao_response_to_steps(synthetic_kakao_payload())
    auto = AutoIntersectionDistanceProvider()
    info = auto.route_info({'step': steps[2], 'geometry': None, 'step_idx': 2})
    assert info.is_motorway is True


class TestMotorwaySegment:
  def test_surface_fork_after_named_intersection_not_motorway(self):
    # Right turn at 사거리, then 3 km surface, then fork — not motorway.
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('가상사거리', 0.01, 0.0, 200, 20, 2, '우회전', 1),
      _guide('', 0.04, 0.0, 3000, 180, 6, '오른쪽 방향', -1),
    ]
    steps = kakao_response_to_steps(_kakao_route(guides))
    fork = steps[-1]
    is_mw, seg = kakao_motorway_segment(fork, fork['_provider'])
    assert is_mw is False
    assert seg is None

  def test_expressway_entry_not_motorway(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.02, 0.0, 2000, 120, 45, '도시고속도로 입구', -1),
    ]
    steps = kakao_response_to_steps(_kakao_route(guides))
    entry = steps[-1]
    is_mw, seg = kakao_motorway_segment(entry, entry['_provider'])
    assert is_mw is False

  def test_city_fork_after_exit_not_motorway(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 500, 30, 45, '도시고속도로 입구', 1),
      _guide('', 0.03, 0.0, 2000, 100, 44, '오른쪽에 도시고속도로 출구', 2),
      _guide('', 0.05, 0.0, 1500, 90, 6, '오른쪽 방향', -1),
    ]
    steps = kakao_response_to_steps(_kakao_route(guides))
    city_fork = steps[-1]
    is_mw, seg = kakao_motorway_segment(city_fork, city_fork['_provider'])
    assert is_mw is False

  def test_expressway_exit_motorway_with_segment(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 100, 10, 45, '도시고속도로 입구', 1),
      _guide('', 0.05, 0.0, 4000, 200, 44, '오른쪽에 도시고속도로 출구', -1),
    ]
    steps = kakao_response_to_steps(_kakao_route(guides))
    exit_step = steps[-1]
    is_mw, seg = kakao_motorway_segment(exit_step, exit_step['_provider'])
    assert is_mw is True
    assert seg is not None
    assert seg >= 4000.0

  def test_b2_intersection_name_not_entry(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('가상고속도로입구사거리', 0.01, 0.0, 200, 20, 2, '좌회전', 1),
      _guide('', 0.02, 0.0, 600, 40, 6, '오른쪽 방향', -1),
    ]
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    assert kakao_motorway_segment(fork, fork['_provider']) == (False, None)

    guides[1] = _guide('', 0.01, 0.0, 200, 20, 1, '가상고속도로 입구 방면으로 좌회전', 1)
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    assert kakao_motorway_segment(fork, fork['_provider']) == (False, None)

  @pytest.mark.parametrize('surface_type', [1, 3, 16, 32, 72])
  def test_b3_turn_ends_segment(self, surface_type):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 200, 20, 45, '도시고속도로 입구', 1),
      _guide('', 0.02, 0.0, 400, 30, 29, '12시 방향', 2),
      _guide('가상교차', 0.03, 0.0, 300, 20, surface_type, '회전', 3),
      _guide('', 0.04, 0.0, 500, 30, 6, '오른쪽 방향', -1),
    ]
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    assert kakao_motorway_segment(fork, fork['_provider']) == (False, None)

  def test_b3_named_turn_ends_segment(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 200, 20, 45, '도시고속도로 입구', 1),
      _guide('', 0.02, 0.0, 400, 30, 29, '12시 방향', 2),
      _guide('가상교차', 0.03, 0.0, 300, 20, 2, '우회전', 3),
      _guide('', 0.04, 0.0, 500, 30, 6, '오른쪽 방향', -1),
    ]
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    assert kakao_motorway_segment(fork, fork['_provider']) == (False, None)

  @pytest.mark.parametrize('neutral', [15, 14, 84, 300, 86, 5])
  def test_neutral_types_keep_segment(self, neutral):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 200, 20, 45, '도시고속도로 입구', 1),
      _guide('', 0.02, 0.0, 400, 30, neutral, '통과', 2),
      _guide('', 0.03, 0.0, 500, 30, 6, '오른쪽 방향', -1),
    ]
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    is_mw, seg = kakao_motorway_segment(fork, fork['_provider'])
    assert is_mw is True
    assert seg == 900.0

  def test_jc_49_on_motorway(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 500, 30, 45, '도시고속도로 입구', 1),
      _guide('', 0.03, 0.0, 3000, 120, 29, '12시 방향', 2),
      _guide('', 0.04, 0.0, 800, 40, 49, '오른쪽 방향', -1),
    ]
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    assert kakao_motorway_segment(fork, fork['_provider']) == (True, 3800.0)

  def test_49_without_entry_is_surface(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.02, 0.0, 800, 40, 49, '오른쪽 방향', -1),
    ]
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    assert kakao_motorway_segment(fork, fork['_provider']) == (False, None)

  def test_entry_maneuver_while_on_motorway(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 500, 30, 45, '도시고속도로 입구', 1),
      _guide('', 0.03, 0.0, 2000, 90, 29, '12시 방향', 2),
      _guide('', 0.04, 0.0, 600, 30, 47, '오른쪽에 도시고속도로 입구', -1),
    ]
    entry = kakao_response_to_steps(_kakao_route(guides))[-1]
    assert kakao_motorway_segment(entry, entry['_provider']) == (True, 2600.0)


def _advisor_from_step(step, distance_m, *, maneuver_id, blinker_right=False, manual=None, params_store=None, step_idx=0):
  primary = step['bannerInstructions'][0]['primary']
  provider = KakaoIntersectionDistanceProvider()
  info = provider.route_info({
    'step': step,
    'geometry': np.array(step['geometry']['coordinates']),
    'step_idx': step_idx,
  })

  class _Instr:
    maneuverType = primary['type']
    maneuverModifier = primary['modifier']
    maneuverDistance = distance_m

  class _Ctx:
    isMotorway = info.is_motorway
    hasLastIntersection = info.last_intersection_to_maneuver_m is not None
    lastIntersectionToManeuverM = float(info.last_intersection_to_maneuver_m or 0.0)
    maneuverId = maneuver_id
    hasManeuverLocation = info.has_maneuver_location
    maneuverLatitude = info.maneuver_latitude
    maneuverLongitude = info.maneuver_longitude
    approachHeadingDeg = info.approach_heading_deg
    motorwaySegmentLengthM = float(info.motorway_segment_length_m or 0.0)

  store = params_store if params_store is not None else {}

  class _Params:
    def get(self, key):
      if key == 'NavDestination':
        return {'latitude': 0, 'longitude': 0}
      if key == 'NavLaneHintManual':
        return store.get(key, manual)
      return store.get(key)

    def get_bool(self, key):
      return key == 'NavLateralAssistEnabled'

    def put(self, key, value, block=True):
      store[key] = value

  class _SM:
    def __init__(self):
      self.valid = {
        'navInstruction': True, 'navLaneHintContext': True,
        'gpsLocationExternal': False, 'gpsLocation': False, 'carState': True,
      }
      self.alive = {'navInstruction': True}
      self._data = {
        'navInstruction': _Instr(),
        'navLaneHintContext': _Ctx(),
        'carState': MagicMock(leftBlinker=False, rightBlinker=blinker_right),
      }

    def __getitem__(self, key):
      return self._data[key]

  return NavLaneAdvisor(params=_Params(), sm=_SM())


class TestAdvisorFromKakaoStep:
  def test_surface_fork_after_sagori_text_then_arrow(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('가상사거리', 0.01, 0.0, 200, 20, 2, '우회전', 1),
      _guide('', 0.04, 0.0, 3000, 180, 6, '오른쪽 방향', -1),
    ]
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    st = _advisor_from_step(fork, 900.0, maneuver_id='0:fork').state()
    assert st.stage == HintStage.none
    assert st.text == "직진 차로 중 가장 오른쪽으로"
    st = _advisor_from_step(fork, 250.0, maneuver_id='0:fork').state()
    assert st.stage == HintStage.large
    assert st.text == ""

  def test_surface_to_expressway_entry_text_then_arrow(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.02, 0.0, 2000, 120, 45, '오른쪽에 도시고속도로 입구', -1),
    ]
    entry = kakao_response_to_steps(_kakao_route(guides))[-1]
    # Guidance side → on ramp right is lane-intent.
    assert entry['bannerInstructions'][0]['primary']['modifier'] == 'right'
    st = _advisor_from_step(entry, 900.0, maneuver_id='1:entry').state()
    assert st.stage == HintStage.none
    assert '오른쪽' in st.text
    st = _advisor_from_step(entry, 250.0, maneuver_id='1:entry').state()
    assert st.stage == HintStage.large

  def test_city_fork_after_leaving_expressway(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 500, 30, 45, '도시고속도로 입구', 1),
      _guide('', 0.03, 0.0, 2000, 100, 44, '오른쪽에 도시고속도로 출구', 2),
      _guide('', 0.05, 0.0, 1500, 90, 6, '오른쪽 방향', -1),
    ]
    city_fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    st = _advisor_from_step(city_fork, 900.0, maneuver_id='2:city').state()
    assert st.stage == HintStage.none
    assert st.text == "직진 차로 중 가장 오른쪽으로"
    st = _advisor_from_step(city_fork, 250.0, maneuver_id='2:city').state()
    assert st.stage == HintStage.large

  def test_expressway_exit_small_then_large(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.01, 0.0, 100, 10, 45, '도시고속도로 입구', 1),
      _guide('', 0.05, 0.0, 4000, 200, 44, '오른쪽에 도시고속도로 출구', -1),
    ]
    exit_step = kakao_response_to_steps(_kakao_route(guides))[-1]
    st = _advisor_from_step(exit_step, 900.0, maneuver_id='3:exit').state()
    assert st.stage == HintStage.small
    assert st.text == ""
    st = _advisor_from_step(exit_step, 400.0, maneuver_id='3:exit').state()
    assert st.stage == HintStage.large

  def test_two_forks_blinker_resets_on_new_id(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('A', 0.01, 0.0, 500, 30, 6, '오른쪽 방향', 1),
      _guide('B', 0.02, 0.0, 800, 40, 6, '오른쪽 방향', -1),
    ]
    steps = kakao_response_to_steps(_kakao_route(guides))
    advisor = _advisor_from_step(steps[0], 200.0, maneuver_id='10:A', blinker_right=True)
    assert advisor.state().direction == 0
    # Same type, new id — large arrow must return.
    advisor._sm = _advisor_from_step(steps[1], 200.0, maneuver_id='11:B')._sm
    st = advisor.state()
    assert st.direction == 1
    assert st.stage == HintStage.large

  def test_manual_200_and_700(self):
    guides = [
      _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
      _guide('', 0.02, 0.0, 2000, 100, 6, '오른쪽 방향', -1),
    ]
    fork = kakao_response_to_steps(_kakao_route(guides))[-1]
    info = KakaoIntersectionDistanceProvider().route_info({
      'step': fork, 'geometry': np.array(fork['geometry']['coordinates']), 'step_idx': 0,
    })
    for dist, expect_arrow_at, expect_text_at in ((200.0, 180.0, 500.0), (700.0, 650.0, 900.0)):
      manual = [{
        'latitude': info.maneuver_latitude,
        'longitude': info.maneuver_longitude,
        'approachHeadingDeg': info.approach_heading_deg,
        'direction': 'right',
        'distanceFromLastIntersectionM': dist,
      }]
      mid = f'manual-{int(dist)}'
      st = _advisor_from_step(fork, expect_text_at, maneuver_id=mid, manual=manual).state()
      assert st.stage == HintStage.none
      assert st.text == "직진 차로 중 가장 오른쪽으로"
      st = _advisor_from_step(fork, expect_arrow_at, maneuver_id=mid, manual=manual).state()
      assert st.stage in (HintStage.small, HintStage.large)
      assert st.text == ""

  def test_three_forks_all_auto_recorded(self):
    store = {}
    advisor = None
    for i, x in enumerate((0.01, 0.02, 0.03)):
      guides = [
        _guide('출발지', 0.0, 0.0, 0, 0, 100, '출발지', 0),
        _guide(f'F{i}', x, 0.0, 500 + i * 10, 30, 6, '오른쪽 방향', -1),
      ]
      fork = kakao_response_to_steps(_kakao_route(guides))[-1]
      mid = f'{i}:{x:.2f}'
      advisor = _advisor_from_step(fork, -10.0, maneuver_id=mid, params_store=store)
      # Past maneuver → auto-record
      assert advisor.state().direction == 0
    from openpilot.selfdrive.navigation.lane_hint_manual import load_manual

    class _P:
      def get(self, key):
        return store.get(key)

    assert len(load_manual(_P())) == 3
