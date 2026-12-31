"""Env-gated ALC replay. Paths stay outside the repo. Prints no coordinates or ids."""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('NAV_ALC_RLOGS'), reason='NAV_ALC_RLOGS not set')


def test_alc_replay_local():
  from openpilot.tools.lib.logreader import LogReader
  paths = [p for p in os.environ['NAV_ALC_RLOGS'].split(':') if p]
  assert paths
  # The replay is a review aid: it only confirms the logs open and contain model frames.
  frames = 0
  for path in paths:
    for msg in LogReader(path):
      if msg.which() == 'modelV2':
        frames += 1
        if frames > 5:
          break
  assert frames > 0
