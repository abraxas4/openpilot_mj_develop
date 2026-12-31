import unittest
from unittest.mock import MagicMock, patch

import requests

from openpilot.selfdrive.nav_assist.routing.geocode import (
  GeocodeJob,
  GeocodePlace,
  GeocodeResult,
  geocode_address,
  parse_geocode_response,
  parse_kakao_response,
  resolve_kakao_rest_api_key,
  resolve_mapbox_token,
)


class TestParseGeocodeResponse(unittest.TestCase):
  def test_parses_features(self):
    payload = {
      "features": [
        {"text": "강남역", "place_name": "강남역, 서울특별시", "center": [127.0276, 37.4979]},
        {"text": "Bad", "place_name": "Bad", "center": ["x", "y"]},
        {"text": "Home", "place_name": "Home", "center": [127.0, 37.5]},
      ]
    }
    places = parse_geocode_response(payload, limit=5)
    self.assertEqual(len(places), 2)
    self.assertEqual(places[0].name, "강남역")
    self.assertAlmostEqual(places[0].latitude, 37.4979)
    self.assertAlmostEqual(places[0].longitude, 127.0276)

  def test_empty_features(self):
    self.assertEqual(parse_geocode_response({"features": []}), [])
    self.assertEqual(parse_geocode_response({}), [])


class TestParseKakaoResponse(unittest.TestCase):
  def test_parses_keyword_documents(self):
    payload = {
      "documents": [
        {
          "place_name": "수내역 분당선",
          "road_address_name": "경기 성남시 분당구 황새울로362번길",
          "address_name": "경기 성남시 분당구 수내동",
          "x": "127.1145",
          "y": "37.3784",
        },
        {"place_name": "Bad", "x": "x", "y": "y"},
      ]
    }
    places = parse_kakao_response(payload, limit=5)
    self.assertEqual(len(places), 1)
    self.assertEqual(places[0].name, "수내역 분당선")
    self.assertIn("황새울로", places[0].place_name)
    self.assertAlmostEqual(places[0].latitude, 37.3784)
    self.assertAlmostEqual(places[0].longitude, 127.1145)

  def test_parses_address_documents(self):
    payload = {
      "documents": [
        {
          "address_name": "경기 성남시 분당구 황새울로 315",
          "road_address": {"address_name": "경기 성남시 분당구 황새울로 315"},
          "address": {"address_name": "경기 성남시 분당구 서현동 263"},
          "x": "127.1234",
          "y": "37.3856",
        }
      ]
    }
    places = parse_kakao_response(payload, limit=5)
    self.assertEqual(len(places), 1)
    self.assertEqual(places[0].name, "경기 성남시 분당구 황새울로 315")
    self.assertAlmostEqual(places[0].longitude, 127.1234)


class TestResolveToken(unittest.TestCase):
  def test_env_wins(self):
    params = MagicMock()
    params.get.return_value = "pk.param"
    with patch.dict("os.environ", {"MAPBOX_TOKEN": "pk.env"}):
      self.assertEqual(resolve_mapbox_token(params), "pk.env")

  def test_param_fallback(self):
    params = MagicMock()
    params.get.return_value = "pk.param"
    with patch.dict("os.environ", {}, clear=True):
      self.assertEqual(resolve_mapbox_token(params), "pk.param")


class TestResolveKakaoKey(unittest.TestCase):
  def test_env_wins(self):
    params = MagicMock()
    params.get.return_value = "param_key"
    with patch.dict("os.environ", {"KAKAO_REST_API_KEY": "env_key"}):
      self.assertEqual(resolve_kakao_rest_api_key(params), "env_key")

  def test_param_fallback(self):
    params = MagicMock()
    params.get.return_value = "param_key"
    with patch.dict("os.environ", {}, clear=True):
      self.assertEqual(resolve_kakao_rest_api_key(params), "param_key")


class TestGeocodeAddress(unittest.TestCase):
  def test_no_key(self):
    with patch("openpilot.selfdrive.nav_assist.routing.geocode.resolve_mapbox_token", return_value=None), \
         patch("openpilot.selfdrive.nav_assist.routing.geocode.resolve_kakao_rest_api_key", return_value=None):
      result = geocode_address("강남역", token=None)
    self.assertFalse(result.ok)
    self.assertIn("KakaoRestApiKey", result.error)
    self.assertIn("MapboxToken", result.error)

  def test_no_results(self):
    session = MagicMock()
    response = MagicMock(status_code=200)
    response.json.return_value = {"features": []}
    session.get.return_value = response
    with patch("openpilot.selfdrive.nav_assist.routing.geocode.resolve_kakao_rest_api_key", return_value=None):
      result = geocode_address("nowhere", token="pk.test", session=session)
    self.assertFalse(result.ok)
    self.assertIn("No results", result.error)

  def test_success(self):
    session = MagicMock()
    response = MagicMock(status_code=200)
    response.json.return_value = {
      "features": [{"text": "강남역", "place_name": "강남역, 서울", "center": [127.0, 37.5]}]
    }
    session.get.return_value = response
    with patch("openpilot.selfdrive.nav_assist.routing.geocode.resolve_kakao_rest_api_key", return_value=None):
      result = geocode_address("강남역", token="pk.test", session=session)
    self.assertTrue(result.ok)
    self.assertEqual(result.places[0].name, "강남역")

  def test_network_error(self):
    session = MagicMock()
    session.get.side_effect = requests.exceptions.ConnectionError()
    with patch("openpilot.selfdrive.nav_assist.routing.geocode.resolve_kakao_rest_api_key", return_value=None):
      result = geocode_address("강남역", token="pk.test", session=session)
    self.assertFalse(result.ok)
    self.assertIn("internet", result.error.lower())

  def test_kakao_keyword_hit(self):
    session = MagicMock()
    response = MagicMock(status_code=200)
    response.json.return_value = {
      "documents": [{
        "place_name": "강남역 2호선",
        "road_address_name": "서울 강남구 강남대로 396",
        "address_name": "서울 강남구 역삼동",
        "x": "127.0276",
        "y": "37.4979",
      }]
    }
    session.get.return_value = response
    with patch("openpilot.selfdrive.nav_assist.routing.geocode.resolve_mapbox_token", return_value=None):
      result = geocode_address("강남역", token=None, kakao_key="kakao_test", session=session)
    self.assertTrue(result.ok)
    self.assertEqual(result.places[0].name, "강남역 2호선")
    self.assertAlmostEqual(result.places[0].latitude, 37.4979)
    call_kwargs = session.get.call_args
    self.assertIn("keyword.json", call_kwargs[0][0])
    self.assertEqual(call_kwargs[1]["headers"]["Authorization"], "KakaoAK kakao_test")

  def test_kakao_keyword_miss_address_hit(self):
    session = MagicMock()
    empty = MagicMock(status_code=200)
    empty.json.return_value = {"documents": []}
    address = MagicMock(status_code=200)
    address.json.return_value = {
      "documents": [{
        "address_name": "경기 성남시 분당구 황새울로 315",
        "road_address": {"address_name": "경기 성남시 분당구 황새울로 315"},
        "x": "127.111",
        "y": "37.222",
      }]
    }
    session.get.side_effect = [empty, address]
    with patch("openpilot.selfdrive.nav_assist.routing.geocode.resolve_mapbox_token", return_value=None):
      result = geocode_address("황새울로 315", token=None, kakao_key="kakao_test", session=session)
    self.assertTrue(result.ok)
    self.assertIn("황새울로", result.places[0].name)
    urls = [c[0][0] for c in session.get.call_args_list]
    self.assertIn("keyword.json", urls[0])
    self.assertIn("address.json", urls[1])

  def test_no_kakao_key_mapbox_fallback(self):
    session = MagicMock()
    response = MagicMock(status_code=200)
    response.json.return_value = {
      "features": [{"text": "정자역", "place_name": "정자역, 성남", "center": [127.1, 37.3]}]
    }
    session.get.return_value = response
    with patch("openpilot.selfdrive.nav_assist.routing.geocode.resolve_kakao_rest_api_key", return_value=None):
      result = geocode_address("정자역", token="pk.test", session=session)
    self.assertTrue(result.ok)
    self.assertEqual(result.places[0].name, "정자역")
    self.assertIn("mapbox.com", session.get.call_args[0][0])

  def test_kakao_empty_falls_back_to_mapbox(self):
    session = MagicMock()
    kakao_empty = MagicMock(status_code=200)
    kakao_empty.json.return_value = {"documents": []}
    mapbox_hit = MagicMock(status_code=200)
    mapbox_hit.json.return_value = {
      "features": [{"text": "Neighborhood", "place_name": "Neighborhood", "center": [127.0, 37.5]}]
    }
    # keyword empty, address empty, then mapbox
    session.get.side_effect = [kakao_empty, kakao_empty, mapbox_hit]
    result = geocode_address("somewhere", token="pk.test", kakao_key="kakao_test", session=session)
    self.assertTrue(result.ok)
    self.assertEqual(result.places[0].name, "Neighborhood")
    self.assertEqual(session.get.call_count, 3)


class TestGeocodeJob(unittest.TestCase):
  def test_async_poll(self):
    job = GeocodeJob()
    with patch("openpilot.selfdrive.nav_assist.routing.geocode.geocode_address") as mock_geo:
      mock_geo.return_value = GeocodeResult(ok=True, places=(GeocodePlace("A", 1.0, 2.0, "A"),))
      job.start("A", "pk.test")
      import time
      result = None
      for _ in range(50):
        result = job.poll()
        if result is not None:
          break
        time.sleep(0.02)
      self.assertIsNotNone(result)
      self.assertTrue(result.ok)
      self.assertEqual(result.places[0].name, "A")


if __name__ == "__main__":
  unittest.main()
