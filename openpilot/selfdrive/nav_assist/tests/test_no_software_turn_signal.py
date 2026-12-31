"""Physical turn signals must not be commanded from software on this opendbc pin."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

opendbc = pytest.importorskip('opendbc')


def _opendbc_car_root() -> Path:
  import opendbc.car as car_pkg
  root = Path(car_pkg.__file__).resolve().parent
  if not root.is_dir():
    pytest.skip('opendbc car sources not found')
  return root


_BLINKER = re.compile(r'(left|right)Blinker')
_FLAG_ASSIGN = re.compile(r'CANFD_ENABLE_BLINKERS')


class TestNoSoftwareTurnSignal:
  def test_carcontrollers_do_not_drive_blinkers_outside_canfd_gate(self):
    root = _opendbc_car_root()
    hits = []
    for path in sorted(root.rglob('carcontroller.py')):
      lines = path.read_text().splitlines()
      for i, line in enumerate(lines):
        if not _BLINKER.search(line):
          continue
        window = '\n'.join(lines[max(0, i - 3):i + 1])
        hits.append((path, i + 1, line, window))
    assert hits, 'expected the Hyundai CAN-FD blinker reader to still exist'
    for path, lineno, line, window in hits:
      assert path.name == 'carcontroller.py'
      assert path.parent.name == 'hyundai', f'{path}:{lineno} reads blinkers: {line}'
      assert 'CANFD_ENABLE_BLINKERS' in window, f'{path}:{lineno} reads blinkers outside the CAN-FD gate'

  def test_canfd_enable_blinkers_never_assigned(self):
    root = _opendbc_car_root() / 'hyundai'
    for path in sorted(root.glob('*.py')):
      for i, line in enumerate(path.read_text().splitlines(), 1):
        if not _FLAG_ASSIGN.search(line):
          continue
        stripped = line.strip()
        if stripped.startswith('CANFD_ENABLE_BLINKERS'):
          continue  # enum definition
        assert '|=' not in line and 'flags=' not in line, f'{path}:{i} sets CANFD_ENABLE_BLINKERS: {line}'

  def test_azera_hev_is_not_canfd(self):
    values = pytest.importorskip('opendbc.car.hyundai.values')
    flags = values.CAR.HYUNDAI_AZERA_HEV_6TH_GEN.config.flags
    assert flags & values.HyundaiFlags.CANFD == 0
