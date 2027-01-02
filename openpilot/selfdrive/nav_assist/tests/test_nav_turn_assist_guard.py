"""controlsd NavTurnAssist exception isolation."""

from openpilot.selfdrive.nav_assist.controlsd_hook import NavTurnAssistHook


class _Boom:
  def __init__(self):
    self.calls = 0

  def update(self, *args, **kwargs):
    self.calls += 1
    raise RuntimeError('assist failed')

  def fail_fade(self, k_in):
    return k_in


def test_nav_turn_assist_exception_passes_curvature_and_latches(monkeypatch):
  logs = []
  monkeypatch.setattr('openpilot.selfdrive.nav_assist.controlsd_hook.cloudlog.exception', lambda msg: logs.append(msg))
  hook = NavTurnAssistHook.__new__(NavTurnAssistHook)
  hook._assist = _Boom()
  hook._yield = type('Y', (), {'apply': staticmethod(lambda k, *a, **kws: k)})()
  hook._center = type('C', (), {'apply': staticmethod(lambda k, *a, **kws: k)})()
  hook._latched = False
  hook._failed_logged = False
  args = (None, None, 0.0, None, None, 0.2, True)
  assert hook.apply(0.04, *args) == 0.04
  assert hook._latched is True
  assert logs == ['nav_turn_assist.failed']
  assert hook.apply(0.05, *args) == 0.05
  assert hook._assist.calls == 1
  assert logs == ['nav_turn_assist.failed']
