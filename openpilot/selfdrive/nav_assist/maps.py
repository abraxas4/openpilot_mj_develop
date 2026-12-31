"""Local Protomaps PMTiles, with the upstream remote archive as fallback."""
from __future__ import annotations

from pathlib import Path

from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.pmtiles import HEADER_LENGTH
from openpilot.selfdrive.navigation.tiles import RemoteTiles

LOCAL_MAP_NAME = 'map.pmtiles'


def navigation_root() -> Path:
  return Path(Paths.comma_home() if PC else '/data') / 'navigation'


def local_map_path() -> Path:
  """Fixed path for an optional on-device Protomaps PMTiles archive."""
  return navigation_root() / LOCAL_MAP_NAME


class LocalTiles:
  """Read-only PMTiles source backed by a local file (no network)."""

  def __init__(self, path: Path | None = None):
    self.path = Path(path) if path is not None else local_map_path()
    self._file = open(self.path, 'rb')  # noqa: SIM115 - closed via close()
    try:
      self.size = self.path.stat().st_size
      if self.size < HEADER_LENGTH:
        raise OSError(f'Local map too small: {self.path}')
      header = self.read(0, HEADER_LENGTH)
      if header[:8] != b'PMTiles\x03':
        raise OSError(f'Not a PMTiles v3 archive: {self.path}')
    except Exception:
      self.close()
      raise

  def read(self, offset: int, length: int) -> bytes:
    self._file.seek(offset)
    return self._file.read(length)

  def prefetch(self, ranges):
    """No-op: the archive is already local."""

  def close(self):
    if getattr(self, '_file', None) is not None:
      self._file.close()
      self._file = None


def open_map_tiles(path: Path | None = None):
  """Prefer a local Protomaps PMTiles file; fall back to the comma remote archive."""
  local = Path(path) if path is not None else local_map_path()
  if local.is_file():
    cloudlog.warning(f'mapsd using local map {local}')
    return LocalTiles(local)
  return RemoteTiles()
