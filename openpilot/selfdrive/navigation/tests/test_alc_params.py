"""ALC param flags. The compiled library must clear the toggle on manager start."""
from pathlib import Path

import pytest

from openpilot.common.params import ParamKeyFlag, Params

_KEYS = Path(__file__).resolve().parents[3] / 'common' / 'params_keys.h'


def test_params_keys_h_alc_flags():
  text = _KEYS.read_text()
  line = next(ln for ln in text.splitlines() if 'AutoLaneChangeEnabled' in ln and 'CLEAR_ON_MANAGER_START' in ln)
  assert 'BOOL' in line and '"0"' in line
  assert 'PERSISTENT' not in line


def test_compiled_params_clear_alc_on_manager_start(tmp_path):
  try:
    params = Params(str(tmp_path))
  except Exception:
    pytest.skip('params library missing')
  params.put_bool('AutoLaneChangeEnabled', True, block=True)
  assert params.get_bool('AutoLaneChangeEnabled') is True
  params.clear_all(ParamKeyFlag.CLEAR_ON_MANAGER_START)
  assert params.get_bool('AutoLaneChangeEnabled') is False
