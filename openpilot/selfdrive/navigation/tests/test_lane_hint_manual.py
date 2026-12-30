from openpilot.selfdrive.navigation.lane_hint_manual import (
  auto_record_passage, load_manual, match_manual, parse_manual_entry, save_manual,
)


class _Params:
  def __init__(self):
    self._data = {}

  def get(self, key):
    return self._data.get(key)

  def put(self, key, value, block=True):
    self._data[key] = value


class TestParseManual:
  def test_requires_direction_and_pose(self):
    assert parse_manual_entry({'latitude': 0.0, 'longitude': 0.0}) is None
    ok = parse_manual_entry({
      'latitude': 0.01, 'longitude': 0.02, 'approachHeadingDeg': 90.0, 'direction': 'right',
      'distanceFromLastIntersectionM': 250.0, 'targetLane': 2,
    })
    assert ok is not None
    assert ok['direction'] == 'right'
    assert ok['distanceFromLastIntersectionM'] == 250.0
    assert ok['targetLane'] == 2


class TestMatchAndAutoRecord:
  def test_match_priority_pose_and_heading(self):
    entries = [
      parse_manual_entry({
        'latitude': 0.0, 'longitude': 0.0, 'approachHeadingDeg': 90.0, 'direction': 'right',
        'distanceFromLastIntersectionM': 200.0,
      }),
    ]
    assert match_manual(entries, latitude=0.0, longitude=0.0, bearing_deg=90.0, direction='right') is not None
    # Opposite carriageway heading should not match.
    assert match_manual(entries, latitude=0.0, longitude=0.0, bearing_deg=270.0, direction='right') is None
    # Wrong side should not match.
    assert match_manual(entries, latitude=0.0, longitude=0.0, bearing_deg=90.0, direction='left') is None

  def test_auto_record_dedupes(self):
    params = _Params()
    assert auto_record_passage(params, latitude=0.0, longitude=0.0, bearing_deg=10.0, direction='left')
    assert not auto_record_passage(params, latitude=0.0, longitude=0.0, bearing_deg=12.0, direction='left')
    assert len(load_manual(params)) == 1

  def test_save_roundtrip(self):
    params = _Params()
    save_manual(params, [{
      'latitude': 0.0, 'longitude': 0.001, 'approachHeadingDeg': 0.0, 'direction': 'left',
      'motorway': True,
    }])
    loaded = load_manual(params)
    assert len(loaded) == 1
    assert loaded[0]['motorway'] is True
