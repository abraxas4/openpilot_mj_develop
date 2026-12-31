"""Synthetic Kakao directions tests — no real coordinates from production routes."""
from unittest.mock import MagicMock, patch

import numpy as np

from openpilot.selfdrive.navigation.kakao_directions import (
  KAKAO_DIRECTIONS_URL, KakaoRoutingProvider, decode_vertexes, kakao_response_to_steps,
  map_kakao_guide_type,
)
from openpilot.selfdrive.navigation.lane_hint_geometry import (
  AutoIntersectionDistanceProvider, KakaoIntersectionDistanceProvider,
)
from openpilot.selfdrive.navigation.routing import FallbackRoutingProvider, select_routing_provider
from openpilot.selfdrive.ui.onroad.lane_change_hint import HintStage, NavLaneAdvisor, is_lane_change_maneuver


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
          {'name': '', 'distance': 100, 'duration': 10,
           'vertexes': [0.0, 0.0, 0.0005, 0.0, 0.001, 0.0]},
          {'name': '테스트로', 'distance': 150, 'duration': 20,
           'vertexes': [0.001, 0.0, 0.0015, 0.0, 0.002, 0.0]},
          {'name': '도시고속화도로', 'distance': 250, 'duration': 30,
           'vertexes': [0.002, 0.0, 0.003, 0.0, 0.004, 0.0]},
        ],
        'guides': [
          {'name': '출발지', 'x': 0.0, 'y': 0.0, 'distance': 0, 'duration': 0,
           'type': 100, 'guidance': '출발지', 'road_index': 0},
          {'name': '가상사거리', 'x': 0.001, 'y': 0.0, 'distance': 100, 'duration': 10,
           'type': 2, 'guidance': '우회전', 'road_index': 1},
          {'name': '', 'x': 0.002, 'y': 0.0, 'distance': 150, 'duration': 20,
           'type': 45, 'guidance': '도시고속도로 입구', 'road_index': 2},
          {'name': '가상IC', 'x': 0.004, 'y': 0.0, 'distance': 250, 'duration': 30,
           'type': 44, 'guidance': '오른쪽에 도시고속도로 출구', 'road_index': -1},
        ],
      }],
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


class TestGeometryDecode:
  def test_vertexes_and_steps(self):
    pts = decode_vertexes([1.0, 2.0, 3.0, 4.0])
    assert pts.shape == (2, 2)
    assert pts[1, 0] == 3.0

    steps = kakao_response_to_steps(synthetic_kakao_payload())
    assert len(steps) == 3
    # First step ends at right turn.
    assert steps[0]['bannerInstructions'][0]['primary']['type'] == 'turn'
    assert steps[0]['bannerInstructions'][0]['primary']['modifier'] == 'right'
    assert steps[0]['bannerInstructions'][0]['primary']['text'] == '우회전'
    assert steps[0]['distance'] == 100
    assert len(steps[0]['geometry']['coordinates']) >= 2
    # Distance progression follows Kakao guide.distance (from previous guide).
    assert [s['distance'] for s in steps] == [100, 150, 250]
    # IC entry then exit-right.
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
  def test_named_intersection_and_motorway(self):
    steps = kakao_response_to_steps(synthetic_kakao_payload())
    provider = KakaoIntersectionDistanceProvider()
    # Approach to on-ramp: prior guide includes 가상사거리.
    info = provider.route_info({'step': steps[1], 'geometry': np.array(steps[1]['geometry']['coordinates'])})
    assert info.last_intersection_to_maneuver_m is not None
    assert info.last_intersection_to_maneuver_m > 0
    # Exit on city expressway road → motorway true.
    info2 = provider.route_info({'step': steps[2], 'geometry': np.array(steps[2]['geometry']['coordinates'])})
    assert info2.is_motorway is True

  def test_auto_dispatch(self):
    steps = kakao_response_to_steps(synthetic_kakao_payload())
    auto = AutoIntersectionDistanceProvider()
    info = auto.route_info({'step': steps[2], 'geometry': None})
    assert info.is_motorway is True


class TestNavLaneAdvisorFromKakao:
  def test_off_ramp_right_hint(self):
    steps = kakao_response_to_steps(synthetic_kakao_payload())
    exit_step = steps[2]
    primary = exit_step['bannerInstructions'][0]['primary']

    class _Instr:
      maneuverType = primary['type']
      maneuverModifier = primary['modifier']
      maneuverDistance = 200.0

    class _Ctx:
      isMotorway = True
      hasLastIntersection = False
      lastIntersectionToManeuverM = 0.0

    class _Params:
      def get(self, key):
        return {'latitude': 0, 'longitude': 0} if key == 'NavDestination' else None

      def get_bool(self, key):
        return key == 'NavLateralAssistEnabled'

    class _SM:
      def __init__(self):
        self.valid = {'navInstruction': True, 'navLaneHintContext': True, 'gpsLocationExternal': False, 'gpsLocation': False}
        self.alive = {'navInstruction': True}
        self._data = {
          'navInstruction': _Instr(),
          'navLaneHintContext': _Ctx(),
          'carState': MagicMock(leftBlinker=False, rightBlinker=False),
        }

      def __getitem__(self, key):
        return self._data[key]

    st = NavLaneAdvisor(params=_Params(), sm=_SM()).state()
    assert st.direction == 1
    assert st.stage in (HintStage.small, HintStage.large)
