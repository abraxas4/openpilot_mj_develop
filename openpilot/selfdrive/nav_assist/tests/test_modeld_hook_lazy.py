"""modeld hook must not import the nav advisor at module import time."""
import sys


def test_modeld_hook_does_not_import_nav_advisor():
  sys.modules.pop('openpilot.selfdrive.nav_assist.alc.nav_advisor', None)
  sys.modules.pop('openpilot.selfdrive.nav_assist.modeld_hook', None)
  import openpilot.selfdrive.nav_assist.modeld_hook  # noqa: F401
  assert 'openpilot.selfdrive.nav_assist.alc.nav_advisor' not in sys.modules
