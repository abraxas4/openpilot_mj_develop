"""Local PMTiles selection. Uses the synthetic archive from the navigation tests."""
from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from openpilot.selfdrive.nav_assist.maps import LocalTiles, local_map_path, open_map_tiles
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.tests.test_navigation import make_archive, road_tile


class TestLocalTiles(unittest.TestCase):
  def test_reads_local_pmtiles_without_remote(self):
    archive = make_archive()
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'map.pmtiles'
      path.write_bytes(archive)
      with closing(LocalTiles(path)) as source, closing(PMTiles(source)) as tiles:
        self.assertEqual(tiles.get(0, 0, 0), road_tile())

  def test_open_map_tiles_prefers_local(self):
    archive = make_archive()
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'map.pmtiles'
      path.write_bytes(archive)
      with patch('openpilot.selfdrive.nav_assist.maps.local_map_path', return_value=path):
        with patch('openpilot.selfdrive.nav_assist.maps.RemoteTiles') as remote:
          source = open_map_tiles()
          self.addCleanup(source.close)
          self.assertIsInstance(source, LocalTiles)
          remote.assert_not_called()
          with closing(PMTiles(source)) as tiles:
            self.assertEqual(tiles.get(0, 0, 0), road_tile())

  def test_local_map_path_name(self):
    self.assertEqual(local_map_path().name, 'map.pmtiles')
