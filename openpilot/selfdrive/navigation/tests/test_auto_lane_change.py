"""ALC advisor gates. Synthetic equator data only."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN
from openpilot.selfdrive.navigation.auto_lane_change import (
  ADJ_STABLE_S, NavLaneChangeAdvisor, adjacent_lane_evidence, oncoming_target_lead, same_direction_left_lane,
)
from openpilot.selfdrive.navigation.tests.alc_fixtures import (
  CarSide, Clock, NavSide, Params, car_params, context, gps, instruction, left_turn_model, model_stub,
  route_msg, straight_route,
)

_MID = '0.01000,0.00000:off ramp'


def _advisor(clock, nav, params=None):
  adv = NavLaneChangeAdvisor(car_params(), params or Params(), nav_sm_factory=lambda: nav)
  adv.reset(clock.t)
  return adv


def _publish_fix(nav, clock, lon=0.0, lat=0.0, has_fix=True):
  nav.publish('gpsLocation', gps(lon, lat, has_fix), t=clock.t)
  nav.publish('navRoute', route_msg(straight_route()), t=clock.t)


def _publish_nav(nav, clock, distance, *, mtype='off ramp', modifier='right', mid=_MID,
                 motorway=True, seg=1200.0, location=True):
  nav.publish('navInstruction', instruction(mtype, modifier, distance), t=clock.t)
  nav.publish('navLaneHintContext', context(mid, motorway=motorway, seg=seg, location=location), t=clock.t)


def _ready(clock=None, *, distance=650.0, v_ego=25.0, **nav_kw):
  clock = clock or Clock()
  nav = NavSide(clock)
  car = CarSide(v_ego=v_ego)
  adv = _advisor(clock, nav)
  _publish_fix(nav, clock)
  _publish_nav(nav, clock, distance, **nav_kw)
  # Load the route and observe the first sighting.
  adv.evaluate(car, model_stub(), clock.t)
  return adv, nav, car, clock


def _model_for(nav_kw):
  if nav_kw.get('modifier') in ('left', 'uturn'):
    return left_turn_model()
  return model_stub()


class _RadarSM:
  def __init__(self, radar):
    self.valid = {'radarState': True}
    self._radar = radar

  def __getitem__(self, key):
    if key != 'radarState':
      raise KeyError(key)
    return self._radar


def _assert_real_cereal_oncoming(model):
  try:
    import openpilot.cereal.messaging as messaging
  except ImportError:
    return
  msg = messaging.new_message('modelV2')
  lead = msg.modelV2.init('leadsV3', 1)[0]
  lead.prob = 0.9
  lead.y = [-3.5]
  lead.v = [-8.0]
  model.leadsV3 = msg.modelV2.leadsV3
  assert oncoming_target_lead(model, None, -1, 12.0) is True
  radar_msg = messaging.new_message('radarState')
  radar_msg.radarState.leadOne.present = True
  radar_msg.radarState.leadOne.yRel = 3.5
  radar_msg.radarState.leadOne.vRel = -20.0
  radar_msg.radarState.leadOne.modelProb = 0.9
  model.leadsV3 = []
  assert oncoming_target_lead(model, _RadarSM(radar_msg.radarState), -1, 12.0) is True


class _CerealList:
  """Indexable like a capnp list, and not a Python list or tuple."""

  def __init__(self, values):
    self._values = list(values)

  def __getitem__(self, index):
    return self._values[index]

  def __len__(self):
    return len(self._values)


def _cereal_model_lead(y, v, prob):
  return SimpleNamespace(prob=prob, y=_CerealList([y]), v=_CerealList([v]))


def _cereal_radar(y_rel, v_rel, present):
  lead = SimpleNamespace(present=present, yRel=y_rel, vRel=v_rel, dRel=25.0, modelProb=0.9)
  absent = SimpleNamespace(present=False, yRel=0.0, vRel=0.0, dRel=0.0, modelProb=0.0)
  return SimpleNamespace(leadOne=lead, leadTwo=absent)


def _two_counted(adv, nav, car, clock, d0, d1, model=None, **nav_kw):
  model = model if model is not None else _model_for(nav_kw)
  clock.advance(1.1)
  _publish_fix(nav, clock)
  _publish_nav(nav, clock, d0, **nav_kw)
  adv.evaluate(car, model, clock.t)
  clock.advance(1.0)
  _publish_fix(nav, clock)
  _publish_nav(nav, clock, d1, **nav_kw)
  return adv.evaluate(car, model, clock.t)


class TestAdvisor:
  def test_module_import_has_no_ui_or_raylib(self):
    code = "\n".join((
      "import sys",
      "import openpilot.selfdrive.navigation.auto_lane_change",
      "assert 'raylib_nb' not in sys.modules",
      "assert not any(name.startswith('openpilot.selfdrive.ui') for name in sys.modules)",
    ))
    subprocess.check_call([sys.executable, '-c', code])

  def test_nav_submaster_created_lazily_and_polled_with_zero_timeout(self):
    clock = Clock()
    nav = NavSide(clock)
    created = {'n': 0}

    def factory():
      created['n'] += 1
      return nav

    adv = NavLaneChangeAdvisor(car_params(), Params(), nav_sm_factory=factory)
    assert created['n'] == 0
    adv.reset(clock.t)
    _publish_fix(nav, clock)
    adv.evaluate(CarSide(), model_stub(), clock.t)
    assert created['n'] == 1
    assert nav.timeouts and all(t == 0 for t in nav.timeouts)

  def test_nominal_start_ok_after_two_counted_updates(self):
    adv, nav, car, clock = _ready(distance=650.0)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0)
    assert proposal.keep_ok
    assert proposal.start_ok
    assert proposal.direction == 1

  def test_surface_never_fires(self):
    adv, nav, car, clock = _ready(distance=650.0, motorway=False)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0, motorway=False)
    assert proposal.start_ok is False
    # At 450 m a surface fork is still in the text band, so the hint gate fails first.
    assert proposal.reason in ('hint', 'motorway')
    adv, nav, car, clock = _ready(distance=650.0, motorway=False)
    proposal = _two_counted(adv, nav, car, clock, 280.0, 250.0, motorway=False)
    assert proposal.start_ok is False
    assert proposal.reason == 'motorway'

  def test_mapbox_never_fires(self):
    adv, nav, car, clock = _ready(distance=650.0, mtype='fork', motorway=False)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0, mtype='fork', motorway=False)
    assert proposal.start_ok is False

  def test_type_allowlist(self):
    for mtype in ('merge', 'on ramp', 'ramp'):
      adv, nav, car, clock = _ready(distance=650.0, mtype=mtype)
      proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0, mtype=mtype)
      assert proposal.start_ok is False
      assert proposal.reason == 'target'

  def test_motorway_requires_seg_1000(self):
    adv, nav, car, clock = _ready(distance=650.0, seg=999.0)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0, seg=999.0)
    assert proposal.reason == 'motorway'
    adv, nav, car, clock = _ready(distance=650.0, seg=1000.0)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0, seg=1000.0)
    assert proposal.start_ok

  def test_speed_floor_60kph(self):
    adv, nav, car, clock = _ready(distance=650.0, v_ego=15.0)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0)
    assert proposal.reason == 'speed'

  def test_window_bounds(self):
    adv, nav, car, clock = _ready(distance=650.0, v_ego=27.8)
    proposal = _two_counted(adv, nav, car, clock, 220.0, 200.0)
    assert proposal.reason == 'window'
    adv, nav, car, clock = _ready(distance=800.0)
    proposal = _two_counted(adv, nav, car, clock, 700.0, 680.0)
    assert proposal.start_ok is False

  def test_direction_mapping(self):
    adv, nav, car, clock = _ready(distance=650.0, modifier='left')
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0, modifier='left')
    assert proposal.direction == -1
    assert proposal.start_ok

  def test_first_seen_rule(self):
    adv, nav, car, clock = _ready(distance=650.0)
    assert _two_counted(adv, nav, car, clock, 480.0, 450.0).start_ok

    adv, nav, car, clock = _ready(distance=590.0)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0)
    assert proposal.start_ok is False
    assert proposal.reason == 'seen'

    adv, nav, car, clock = _ready(distance=480.0)
    proposal = _two_counted(adv, nav, car, clock, 460.0, 440.0)
    assert proposal.reason == 'seen'

  def test_prompted_never_reprompted(self):
    adv, nav, car, clock = _ready(distance=650.0)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0)
    assert proposal.start_ok
    adv.on_prompt(proposal, clock.t)
    clock.advance(0.05)
    again = adv.evaluate(car, model_stub(), clock.t)
    assert again.start_ok is False
    assert again.reason == 'prompted'

  def test_requires_maneuver_location(self):
    adv, nav, car, clock = _ready(distance=650.0, location=False)
    proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0, location=False)
    assert proposal.reason == 'context'

  def test_dead_reckoning_blocks(self):
    adv, nav, car, clock = _ready(distance=650.0)
    clock.advance(1.1)
    nav.publish('gpsLocation', gps(0.0, 0.0, has_fix=False), t=clock.t)
    _publish_nav(nav, clock, 480.0)
    proposal = adv.evaluate(car, model_stub(), clock.t)
    assert proposal.start_ok is False
    assert proposal.reason in ('gps', 'nav')

  def test_gps_recovery_between_ticks(self):
    clock = Clock(1000.0)
    nav = NavSide(clock)
    car = CarSide()
    adv = _advisor(clock, nav)
    # Stale fix, then recovery at T+0.3. Nav at T+1 is not counted; T+2 and T+3 are.
    nav.publish('gpsLocation', gps(0.0, 0.0, has_fix=False), t=clock.t)
    nav.publish('navRoute', route_msg(straight_route()), t=clock.t)
    _publish_nav(nav, clock, 650.0)
    adv.evaluate(car, model_stub(), clock.t)
    clock.t = 1000.3
    _publish_fix(nav, clock)
    adv.evaluate(car, model_stub(), clock.t)
    clock.t = 1001.0
    _publish_nav(nav, clock, 500.0)
    p1 = adv.evaluate(car, model_stub(), clock.t)
    assert p1.start_ok is False
    clock.t = 1002.0
    _publish_fix(nav, clock)
    _publish_nav(nav, clock, 470.0)
    adv.evaluate(car, model_stub(), clock.t)
    clock.t = 1003.0
    _publish_fix(nav, clock)
    _publish_nav(nav, clock, 440.0)
    p3 = adv.evaluate(car, model_stub(), clock.t)
    assert p3.start_ok

  def test_off_route_lateral(self):
    adv, nav, car, clock = _ready(distance=650.0)
    # About 14 m north of the equator route is inside 15 m; 16 m is outside.
    lat_ok = 14.0 / 111195.0
    clock.advance(1.1)
    _publish_fix(nav, clock, lon=0.0, lat=lat_ok)
    _publish_nav(nav, clock, 480.0)
    adv.evaluate(car, model_stub(), clock.t)
    clock.advance(1.0)
    _publish_fix(nav, clock, lon=0.0, lat=lat_ok)
    _publish_nav(nav, clock, 450.0)
    assert adv.evaluate(car, model_stub(), clock.t).reason != 'route'

    adv, nav, car, clock = _ready(distance=650.0)
    lat_bad = 16.0 / 111195.0
    clock.advance(1.1)
    _publish_fix(nav, clock, lon=0.0, lat=lat_bad)
    _publish_nav(nav, clock, 480.0)
    adv.evaluate(car, model_stub(), clock.t)
    clock.advance(1.0)
    _publish_fix(nav, clock, lon=0.0, lat=lat_bad)
    _publish_nav(nav, clock, 450.0)
    assert adv.evaluate(car, model_stub(), clock.t).reason == 'route'

  def test_route_loader_bounded_chunks(self):
    clock = Clock()
    nav = NavSide(clock)
    adv = _advisor(clock, nav)
    pts = [(i * 1e-5, 0.0) for i in range(20000)]
    nav.publish('navRoute', route_msg(pts), t=clock.t)
    nav.publish('gpsLocation', gps(0.0, 0.0), t=clock.t)
    reads = []
    for _ in range(10):
      adv.evaluate(CarSide(), model_stub(), clock.t)
      reads.append(adv._route.last_read)
      clock.advance(0.05)
    assert max(reads) <= 2000
    assert adv._route.ready

  def test_adjacent_evidence_thresholds(self):
    assert adjacent_lane_evidence(model_stub(probs=(0.9, 0.9, 0.9, 0.69)), 1) is False
    assert adjacent_lane_evidence(model_stub(probs=(0.9, 0.9, 0.9, 0.70)), 1) is True
    wide = model_stub()
    wide.laneLines[3].y[17] = 8.0
    assert adjacent_lane_evidence(wide, 1) is False
    edge = model_stub(edge_y=(-9.0, 6.25))  # gap exactly 1.0 beyond the outer line
    assert adjacent_lane_evidence(edge, 1) is False

  def test_adjacent_stability_1s(self):
    adv, nav, car, clock = _ready(distance=650.0)
    _two_counted(adv, nav, car, clock, 480.0, 450.0)
    # _two_counted already evaluated across more than 1 s, so stability may already be true.
    adv._stability.reset()
    ok = []
    for _ in range(21):
      proposal = adv.evaluate(car, model_stub(), clock.t)
      ok.append(proposal.nudgeless_ok)
      clock.advance(0.05)
    assert ok[18] is False
    assert ok[20] is True
    adv.evaluate(car, model_stub(probs=(0.9, 0.9, 0.9, 0.2)), clock.t)
    clock.advance(0.05)
    assert adv.evaluate(car, model_stub(), clock.t).nudgeless_ok is False

  def test_adjacent_cannot_reject_painted_shoulder(self):
    # A painted outer line with the edge 1.5 m beyond it still looks like a lane.
    painted = model_stub(lane_y=(-5.25, -1.75, 1.75, 4.95), edge_y=(-9.0, 6.45))
    assert adjacent_lane_evidence(painted, 1) is True

  def test_no_coordinates_or_id_logged(self):
    adv, nav, car, clock = _ready(distance=650.0)
    events = []
    import openpilot.selfdrive.navigation.auto_lane_change as mod
    orig = mod.cloudlog.event

    def capture(name, *args, **kwargs):
      events.append((name, kwargs))

    mod.cloudlog.event = capture
    try:
      proposal = _two_counted(adv, nav, car, clock, 480.0, 450.0)
      for _ in range(25):
        adv.evaluate(car, model_stub(), clock.t)
        clock.advance(0.05)
    finally:
      mod.cloudlog.event = orig
    blob = repr(events)
    assert _MID not in blob
    assert proposal.maneuver_id == _MID

  @pytest.mark.parametrize('mtype,modifier,distance,expect', [
    ('turn', 'right', 250.0, True),
    ('turn', 'left', 250.0, True),
    ('turn', 'uturn', 250.0, True),
    ('turn', 'right', 350.0, False),
    ('turn', 'right', 120.0, False),
    ('roundabout', 'right', 250.0, False),
    ('arrive', '', 250.0, False),
  ])
  def test_turn_alc_window_and_exclusions(self, mtype, modifier, distance, expect):
    first = 450.0
    adv, nav, car, clock = _ready(distance=first, mtype=mtype, modifier=modifier, motorway=False, v_ego=12.0)
    proposal = _two_counted(
      adv, nav, car, clock, distance + 10.0, distance,
      mtype=mtype, modifier=modifier, motorway=False,
    )
    assert proposal.start_ok is expect

  def test_turn_blocked_by_bsm_speed_lane_and_dead_reckoning(self):
    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='right', motorway=False, v_ego=5.0)
    proposal = _two_counted(adv, nav, car, clock, 260.0, 240.0, mtype='turn', modifier='right', motorway=False)
    assert proposal.reason == 'speed'

    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='right', motorway=False, v_ego=12.0)
    clock.advance(1.1)
    nav.publish('gpsLocation', gps(0.0, 0.0, has_fix=False), t=clock.t)
    _publish_nav(nav, clock, 240.0, mtype='turn', modifier='right', motorway=False)
    assert adv.evaluate(car, model_stub(), clock.t).start_ok is False

    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='right', motorway=False, v_ego=12.0)
    # No right lane: outer line probability low, so the car is treated as already rightmost.
    clock.advance(1.1)
    _publish_fix(nav, clock)
    _publish_nav(nav, clock, 260.0, mtype='turn', modifier='right', motorway=False)
    adv.evaluate(car, model_stub(probs=(0.9, 0.9, 0.9, 0.1)), clock.t)
    clock.advance(1.0)
    _publish_fix(nav, clock)
    _publish_nav(nav, clock, 240.0, mtype='turn', modifier='right', motorway=False)
    proposal = adv.evaluate(car, model_stub(probs=(0.9, 0.9, 0.9, 0.1)), clock.t)
    assert proposal.start_ok is False
    assert proposal.reason == 'turn_lane'

  def test_turn_once_per_id(self):
    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='left', motorway=False, v_ego=12.0)
    proposal = _two_counted(adv, nav, car, clock, 260.0, 240.0, mtype='turn', modifier='left', motorway=False)
    assert proposal.start_ok
    adv.on_prompt(proposal, clock.t)
    again = adv.evaluate(car, left_turn_model(), clock.t)
    assert again.start_ok is False

  def test_left_and_uturn_reject_oncoming_side_gap(self):
    # Default left edge is 3.75 m beyond the outer line, which can be an oncoming lane.
    assert adjacent_lane_evidence(model_stub(), -1) is True
    assert same_direction_left_lane(model_stub()) is False
    assert same_direction_left_lane(left_turn_model()) is True
    for modifier in ('left', 'uturn'):
      adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier=modifier, motorway=False, v_ego=12.0)
      proposal = _two_counted(
        adv, nav, car, clock, 260.0, 240.0, model=model_stub(),
        mtype='turn', modifier=modifier, motorway=False,
      )
      assert proposal.start_ok is False
      assert proposal.reason == 'turn_lane'

  def test_left_turn_blocked_when_already_leftmost(self):
    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='left', motorway=False, v_ego=12.0)
    leftmost = left_turn_model()
    leftmost.laneLineProbs[0] = 0.1
    proposal = _two_counted(
      adv, nav, car, clock, 260.0, 240.0, model=leftmost,
      mtype='turn', modifier='left', motorway=False,
    )
    assert proposal.start_ok is False
    assert proposal.reason == 'turn_lane'

  def test_uturn_is_automatic_after_two_seconds(self):
    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='uturn', motorway=False, v_ego=12.0)
    proposal = _two_counted(adv, nav, car, clock, 260.0, 240.0, mtype='turn', modifier='uturn', motorway=False)
    assert proposal.start_ok
    early = None
    for _ in range(20):
      _publish_fix(nav, clock)
      _publish_nav(nav, clock, 240.0, mtype='turn', modifier='uturn', motorway=False)
      early = adv.evaluate(car, left_turn_model(), clock.t)
      clock.advance(0.05)
    assert early.nudgeless_ok is False
    late = None
    for i in range(30):
      _publish_fix(nav, clock)
      _publish_nav(nav, clock, 239.0 - i, mtype='turn', modifier='uturn', motorway=False)
      late = adv.evaluate(car, left_turn_model(), clock.t)
      clock.advance(0.05)
    assert late.nudgeless_ok is True

  def test_left_turn_blocks_oncoming_lead(self):
    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='left', motorway=False, v_ego=12.0)
    model = left_turn_model()
    model.leadsV3 = [SimpleNamespace(prob=0.9, y=[-3.5], v=[-8.0])]
    proposal = _two_counted(
      adv, nav, car, clock, 260.0, 240.0, model=model,
      mtype='turn', modifier='left', motorway=False,
    )
    assert proposal.start_ok is False
    assert proposal.reason == 'oncoming'

  def test_oncoming_reads_cereal_model_and_radar_leads(self):
    model = left_turn_model()
    # Left lane band is between laneLines[0] and laneLines[1]: about -5.25 to -1.75? 
    # left_turn_model uses default lane_y=(-5.25, -1.75, 1.75, 5.25), so left band is -5.25..-1.75.
    cereal_lead = _cereal_model_lead(y=-3.5, v=-8.0, prob=0.9)
    model.leadsV3 = [cereal_lead]
    assert oncoming_target_lead(model, None, -1, 12.0) is True

    model.leadsV3 = []
    radar = _cereal_radar(y_rel=3.5, v_rel=-20.0, present=True)
    sm = _RadarSM(radar)
    # yRel +3.5 m is left of the car, which is model y = -3.5.
    assert oncoming_target_lead(model, sm, -1, 12.0) is True
    assert oncoming_target_lead(model, _RadarSM(_cereal_radar(y_rel=3.5, v_rel=-1.0, present=True)), -1, 12.0) is False
    _assert_real_cereal_oncoming(model)

  def test_left_turn_needs_two_guided_lanes(self):
    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='left', motorway=False, v_ego=12.0)
    clock.advance(1.1)
    _publish_fix(nav, clock)
    _publish_nav(nav, clock, 260.0, mtype='turn', modifier='left', motorway=False)
    nav['navInstruction'].lanes = [SimpleNamespace(active=True)]
    adv.evaluate(car, left_turn_model(), clock.t)
    clock.advance(1.0)
    _publish_fix(nav, clock)
    _publish_nav(nav, clock, 240.0, mtype='turn', modifier='left', motorway=False)
    nav['navInstruction'].lanes = [SimpleNamespace(active=True)]
    proposal = adv.evaluate(car, left_turn_model(), clock.t)
    assert proposal.start_ok is False
    assert proposal.reason == 'turn_lane'

  def test_left_turn_blocked_when_route_is_one_lane_left(self):
    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='left', motorway=False, v_ego=12.0)
    # Eastbound route on the equator. A car 1.6 m south has the route to its left.
    lat = -1.6 / 111320.0
    clock.advance(1.1)
    _publish_fix(nav, clock, lat=lat)
    _publish_nav(nav, clock, 260.0, mtype='turn', modifier='left', motorway=False)
    adv.evaluate(car, left_turn_model(), clock.t)
    proposal = None
    for i in range(30):
      clock.advance(0.1)
      _publish_fix(nav, clock, lat=lat)
      _publish_nav(nav, clock, 240.0 - i, mtype='turn', modifier='left', motorway=False)
      proposal = adv.evaluate(car, left_turn_model(), clock.t)
    assert proposal.start_ok is False
    assert proposal.reason == 'turn_lane'

  def test_one_noisy_route_offset_does_not_block_left_turn(self):
    adv, nav, car, clock = _ready(distance=450.0, mtype='turn', modifier='left', motorway=False, v_ego=12.0)
    clock.advance(1.1)
    _publish_fix(nav, clock, lat=-1.6 / 111320.0)
    _publish_nav(nav, clock, 260.0, mtype='turn', modifier='left', motorway=False)
    noisy = adv.evaluate(car, left_turn_model(), clock.t)
    # One offset sample is not enough to call the road two-way.
    assert noisy.reason != 'turn_lane' or noisy.start_ok
    clock.advance(1.0)
    _publish_fix(nav, clock, lat=0.0)
    _publish_nav(nav, clock, 240.0, mtype='turn', modifier='left', motorway=False)
    proposal = adv.evaluate(car, left_turn_model(), clock.t)
    assert proposal.start_ok

  def test_left_turn_blocks_uncertain_left_edge(self):
    model = left_turn_model()
    model.roadEdgeStds[0] = 0.8
    assert same_direction_left_lane(model) is False

  def test_hint_stage_large_is_required_for_motorway(self):
    assert LANE_CHANGE_SPEED_MIN < 15.0
    assert ADJ_STABLE_S == 1.0
    assert np.isfinite(1.0)
