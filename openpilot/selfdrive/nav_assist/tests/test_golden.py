"""Golden outputs recorded once after the N-1/N-2/N-3 fixes. Compare array values."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openpilot.selfdrive.nav_assist.tests.golden_scenarios import record_all

GOLDEN_DIR = Path(__file__).resolve().parent / 'golden'


def _freeze_perf_counter(monkeypatch):
  # A frozen clock makes the build slice depend only on the work cap.
  monkeypatch.setattr('time.perf_counter', lambda: 1.0)


def _load(name):
  path = GOLDEN_DIR / f'{name}.npz'
  assert path.is_file(), f'missing golden {path.name}'
  with np.load(path, allow_pickle=False) as data:
    return {key: data[key] for key in data.files}


def _assert_same(name, got, expected):
  assert set(got) == set(expected), f'{name} keys {sorted(got)} != {sorted(expected)}'
  for key, exp in expected.items():
    actual = np.asarray(got[key])
    exp = np.asarray(exp)
    assert actual.shape == exp.shape, f'{name}.{key} shape {actual.shape} != {exp.shape}'
    if actual.dtype.kind in 'fc' or exp.dtype.kind in 'fc':
      assert np.array_equal(actual, exp), f'{name}.{key} values differ'
    else:
      assert np.array_equal(actual, exp), f'{name}.{key} values differ'


@pytest.fixture(scope='module')
def recorded():
  mp = pytest.MonkeyPatch()
  _freeze_perf_counter(mp)
  try:
    yield record_all()
  finally:
    mp.undo()


@pytest.mark.parametrize('name', [
  'nta_corner', 'nta_s_curve', 'nta_ic_loop', 'nta_uturn_stopped',
  'nta_reroute', 'nta_trn_toggle', 'nta_stale_gps', 'nta_driver_cancel',
  'alc_turn', 'hint_reviewed', 'hint_turn', 'navd_route',
])
def test_golden_arrays_match(recorded, name):
  _assert_same(name, recorded[name], _load(name))
