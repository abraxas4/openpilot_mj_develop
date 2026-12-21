import unittest
from unittest.mock import MagicMock, patch

from openpilot.selfdrive.navigation.geocode import (
  GeocodeJob,
  geocode_address,
  parse_geocode_response,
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


class TestGeocodeAddress(unittest.TestCase):
  def test_no_token(self):
    with patch("openpilot.selfdrive.navigation.geocode.resolve_mapbox_token", return_value=None):
      result = geocode_address("강남역", token=None)
    self.assertFalse(result.ok)
    self.assertIn("token", result.error.lower())

  def test_no_results(self):
    session = MagicMock()
    response = MagicMock(status_code=200)
    response.json.return_value = {"features": []}
    session.get.return_value = response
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
    result = geocode_address("강남역", token="pk.test", session=session)
    self.assertTrue(result.ok)
    self.assertEqual(result.places[0].name, "강남역")

  def test_network_error(self):
    import requests
    session = MagicMock()
    session.get.side_effect = requests.exceptions.ConnectionError()
    result = geocode_address("강남역", token="pk.test", session=session)
    self.assertFalse(result.ok)
    self.assertIn("internet", result.error.lower())


class TestGeocodeJob(unittest.TestCase):
  def test_async_poll(self):
    job = GeocodeJob()
    with patch("openpilot.selfdrive.navigation.geocode.geocode_address") as mock_geo:
      from openpilot.selfdrive.navigation.geocode import GeocodeResult, GeocodePlace
      mock_geo.return_value = GeocodeResult(ok=True, places=(GeocodePlace("A", 1.0, 2.0, "A"),))
      job.start("A", "pk.test")
      # Wait for thread
      import time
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
