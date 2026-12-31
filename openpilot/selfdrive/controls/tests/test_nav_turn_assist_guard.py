"""controlsd NavTurnAssist exception isolation."""
from types import SimpleNamespace

from openpilot.selfdrive.controls.lib.nav_turn_assist import apply_nav_turn_assist


class _Boom:
  def __init__(self):
    self.calls = 0

  def update(self, *args, **kwargs):
    self.calls += 1
    raise RuntimeError('assist failed')


def test_nav_turn_assist_exception_passes_curvature_and_latches(monkeypatch):
  logs = []
  monkeypatch.setattr('openpilot.selfdrive.controls.lib.nav_turn_assist.cloudlog.exception', lambda msg: logs.append(msg))
  holder = SimpleNamespace(
    nav_turn_assist=_Boom(),
    _nav_turn_assist_latched=False,
    _nav_turn_assist_failed_logged=False,
  )
  args = (None, None, 0.0, None, None, 0.2, True)
  assert apply_nav_turn_assist(holder, 0.04, *args) == 0.04
  assert holder._nav_turn_assist_latched is True
  assert logs == ['nav_turn_assist.failed']
  assert apply_nav_turn_assist(holder, 0.05, *args) == 0.05
  assert holder.nav_turn_assist.calls == 1
  assert logs == ['nav_turn_assist.failed']
