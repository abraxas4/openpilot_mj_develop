"""Fork routing checks that stay out of the official navigation tests."""
from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from openpilot.selfdrive.navigation.tests.test_navigation import mapbox_response, route_engine
from openpilot.selfdrive.nav_assist.routing.mapbox import MapboxRoutingProvider


class TestNavdRouting(unittest.TestCase):
  def setUp(self):
    self.pm = MagicMock()
    self.values = {'NavDestination': {'latitude': 0, 'longitude': 0.002}, 'LanguageSetting': 'main_en'}
    self.sm = MagicMock()
    self.sm.valid = dict.fromkeys(('gpsLocation', 'gpsLocationExternal'), True)
    self.sm.logMonoTime = dict.fromkeys(self.sm.valid, time.monotonic_ns())
    self.sm.recv_time = dict.fromkeys(self.sm.valid, time.monotonic())
    self.sm.__getitem__.return_value = SimpleNamespace(hasFix=True, latitude=0, longitude=0, bearingDeg=90)
    self.engine = route_engine(self.sm, self.pm, self.values)
    self.engine.last_position, self.engine.last_bearing = (0, 0), 90
    distance = 111.195
    self.response = mapbox_response([
      {'geometry': {'coordinates': [[0, 0], [0.0005, 0], [0.001, 0]]}, 'distance': distance, 'duration': 10,
       'bannerInstructions': [{'distanceAlongGeometry': 100, 'primary': {'text': 'Turn right', 'type': 'turn', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [[0.001, 0], [0.002, 0]]}, 'distance': distance, 'duration': 10, 'bannerInstructions': []},
    ])

  def test_mapbox_token_param_and_env(self):
    self.values['MapboxToken'] = 'pk.param'
    provider = MapboxRoutingProvider(params=self.engine.params)
    host, token = provider._endpoint()
    self.assertEqual((host, token), ('https://api.mapbox.com', 'pk.param'))
    with patch.dict('os.environ', {'MAPBOX_TOKEN': 'pk.env'}):
      host, token = provider._endpoint()
    self.assertEqual((host, token), ('https://api.mapbox.com', 'pk.env'))

  def test_routing_uses_mapbox_without_kakao_key(self):
    self.values['MapboxToken'] = 'test-token'
    self.engine = route_engine(self.sm, self.pm, self.values)
    self.engine.last_position, self.engine.last_bearing = (0, 0), 90
    get = self.load_route()
    self.assertIn('mapbox', get.call_args.args[0])
    self.assertEqual(self.engine.ext.routing.last_provider_name, 'mapbox')

  def last_message(self, service):
    return next(call.args[1] for call in reversed(self.pm.send.call_args_list) if call.args[0] == service)

  def load_route(self):
    with patch('requests.get', return_value=self.response) as get:
      self.engine.calculate_route((0.002, 0))
    self.engine.send_route()
    return get

  def test_all_maneuvers_filled(self):
    self.load_route()
    self.engine.send_instruction()
    instruction = self.last_message('navInstruction').navInstruction
    mans = list(instruction.allManeuvers)
    self.assertEqual(len(mans), 1)
    self.assertAlmostEqual(mans[0].distance, instruction.maneuverDistance, places=3)
    self.assertEqual(mans[0].type, 'turn')
