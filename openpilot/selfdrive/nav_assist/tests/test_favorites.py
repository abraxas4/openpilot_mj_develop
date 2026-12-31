import unittest

from openpilot.selfdrive.nav_assist.routing.favorites import (
  add_favorite,
  load_favorite_as_destination,
  load_favorites,
  parse_favorite,
  remove_favorite,
  save_favorites,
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


class TestParseFavorite(unittest.TestCase):
  def test_valid(self):
    fav = parse_favorite({"name": " 집 ", "latitude": 37.5, "longitude": 127.0, "address": "서울"})
    self.assertEqual(fav["name"], "집")
    self.assertEqual(fav["address"], "서울")

  def test_rejects_bad(self):
    self.assertIsNone(parse_favorite({"name": "", "latitude": 1, "longitude": 2}))
    self.assertIsNone(parse_favorite({"name": "x", "latitude": 91, "longitude": 0}))
    self.assertIsNone(parse_favorite(None))


class TestFavoritesStorage(unittest.TestCase):
  def test_add_load_remove(self):
    params = _Params()
    self.assertEqual(load_favorites(params), [])
    added = add_favorite(params, "집", 37.5, 127.0, address="서울")
    self.assertIsNotNone(added)
    favs = load_favorites(params)
    self.assertEqual(len(favs), 1)
    self.assertEqual(favs[0]["name"], "집")

    # Same name replaces
    add_favorite(params, "집", 37.6, 127.1)
    favs = load_favorites(params)
    self.assertEqual(len(favs), 1)
    self.assertAlmostEqual(favs[0]["latitude"], 37.6)

    self.assertTrue(remove_favorite(params, "집"))
    self.assertEqual(load_favorites(params), [])
    self.assertFalse(remove_favorite(params, "집"))

  def test_load_as_destination(self):
    params = _Params()
    add_favorite(params, "회사", 37.4, 127.2)
    fav = load_favorites(params)[0]
    self.assertTrue(load_favorite_as_destination(params, fav))
    dest = params.get("NavDestination")
    self.assertAlmostEqual(dest["latitude"], 37.4)
    self.assertEqual(dest["name"], "회사")

  def test_survives_clear_destination(self):
    params = _Params()
    add_favorite(params, "집", 37.5, 127.0)
    params.put("NavDestination", {"latitude": 1.0, "longitude": 2.0})
    params.remove("NavDestination")
    self.assertEqual(len(load_favorites(params)), 1)

  def test_save_favorites_filters(self):
    params = _Params()
    save_favorites(params, [{"name": "ok", "latitude": 1, "longitude": 2}, {"name": "", "latitude": 1, "longitude": 2}])
    self.assertEqual(len(load_favorites(params)), 1)


if __name__ == "__main__":
  unittest.main()
