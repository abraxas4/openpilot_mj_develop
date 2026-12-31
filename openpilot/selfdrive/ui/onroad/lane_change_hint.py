"""UI shim for the navigation lane-hint advisor.

The hint logic lives in navigation.lane_hint_advisor. This module keeps the
historical import path and falls back to ui_state when params or sm are omitted.
"""
from __future__ import annotations

from openpilot.selfdrive.navigation import lane_hint_advisor as core
from openpilot.selfdrive.navigation.lane_hint_advisor import *  # noqa: F403

__all__ = list(core.__all__)


class NavLaneAdvisor(core.NavLaneAdvisor):
  def _get_params(self):
    if self._params is not None:
      return self._params
    from openpilot.selfdrive.ui.ui_state import ui_state
    return ui_state.params

  def _get_sm(self):
    if self._sm is not None:
      return self._sm
    from openpilot.selfdrive.ui.ui_state import ui_state
    return ui_state.sm
