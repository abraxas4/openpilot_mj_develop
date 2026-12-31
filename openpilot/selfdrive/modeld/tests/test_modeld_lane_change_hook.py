"""modeld lane-change hook is a single controller call. Source text only."""
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / 'modeld.py'


def test_modeld_imports_only_controller():
  text = _SRC.read_text()
  assert 'auto_lane_change_controller' in text
  assert 'openpilot.selfdrive.navigation' not in text
  assert 'openpilot.selfdrive.ui' not in text


def test_modeld_submaster_has_no_nav_services():
  text = _SRC.read_text()
  assert 'navInstruction' not in text
  assert 'navLaneHintContext' not in text


def test_single_dh_update_with_controller():
  text = _SRC.read_text()
  assert text.count('DH.update(') == 1
  assert 'lane_change_controller.update' in text
