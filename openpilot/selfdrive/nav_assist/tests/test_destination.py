import unittest

from openpilot.selfdrive.nav_assist.routing.destination import (
  clear_nav_destination,
  format_destination,
  parse_destination_text,
  set_nav_destination,
)


class _Params:
  def __init__(self):
    self.values = {}

  def get(self, key):
    return self.values.get(key)

  def put(self, key, value, block=False):
    self.values[key] = value

  def remove(self, key):
    self.values.pop(key, None)


class TestParseDestinationText(unittest.TestCase):
  def test_comma_separated(self):
    self.assertEqual(parse_destination_text("37.7749, -122.4194"), {
      "latitude": 37.7749,
      "longitude": -122.4194,
    })

  def test_whitespace_and_semicolon(self):
    self.assertEqual(parse_destination_text("  32.875134; -117.209777 "), {
      "latitude": 32.875134,
      "longitude": -117.209777,
    })

  def test_space_separated(self):
    self.assertEqual(parse_destination_text("0 0"), {"latitude": 0.0, "longitude": 0.0})

  def test_rejects_out_of_range(self):
    self.assertIsNone(parse_destination_text("91, 0"))
    self.assertIsNone(parse_destination_text("0, -181"))

  def test_rejects_non_coordinates(self):
    self.assertIsNone(parse_destination_text(""))
    self.assertIsNone(parse_destination_text("San Francisco"))
    self.assertIsNone(parse_destination_text("37.7749"))
    self.assertIsNone(parse_destination_text("nan, 0"))


class TestFormatDestination(unittest.TestCase):
  def test_formats_valid(self):
    self.assertEqual(format_destination({"latitude": 37.7749, "longitude": -122.4194}), "37.77490, -122.41940")

  def test_prefers_name(self):
    self.assertEqual(
      format_destination({"latitude": 37.5, "longitude": 127.0, "name": "강남역"}),
      "강남역 (37.50000, 127.00000)",
    )

  def test_empty_when_missing(self):
    self.assertEqual(format_destination(None), "")
    self.assertEqual(format_destination({}), "")


class TestNavDestinationParams(unittest.TestCase):
  def test_set_and_clear(self):
    params = _Params()
    set_nav_destination(params, 32.875134, -117.209777)
    self.assertEqual(params.get("NavDestination"), {"latitude": 32.875134, "longitude": -117.209777})

    clear_nav_destination(params)
    self.assertIsNone(params.get("NavDestination"))
    clear_nav_destination(params)  # idempotent
    self.assertIsNone(params.get("NavDestination"))


if __name__ == "__main__":
  unittest.main()