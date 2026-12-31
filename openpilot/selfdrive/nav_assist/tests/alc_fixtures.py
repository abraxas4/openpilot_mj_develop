"""Synthetic ALC fixtures. Equator route only; no real coordinates or place names."""
from __future__ import annotations

from types import SimpleNamespace

def left_turn_model():
  """Same-direction left lane: left road edge sits 1.5 m beyond the outer line."""
  return model_stub(edge_y=(-6.75, 9.0))


def model_stub(lane_y=(-5.25, -1.75, 1.75, 5.25), edge_y=(-9.0, 9.0),
               probs=(0.9, 0.9, 0.9, 0.9), edge_std=(0.2, 0.2)):
  n = 33
  return SimpleNamespace(
    laneLines=[SimpleNamespace(y=[y] * n) for y in lane_y],
    laneLineProbs=list(probs),
    roadEdges=[SimpleNamespace(y=[y] * n) for y in edge_y],
    roadEdgeStds=list(edge_std),
  )


class Clock:
  def __init__(self, t=1000.0):
    self.t = float(t)

  def __call__(self):
    return self.t

  def advance(self, dt):
    self.t += dt


class Params:
  def __init__(self, **store):
    self.store = {
      'AutoLaneChangeEnabled': True,
      'NavLateralAssistEnabled': True,
      'NavigationEnabled': True,
      'NavDestination': {'latitude': 0.0, 'longitude': 0.02},
      'NavLaneHintManual': None,
    }
    self.store.update(store)

  def get(self, key):
    return self.store.get(key)

  def get_bool(self, key):
    return bool(self.store.get(key, False))

  def put(self, key, value, block=True):
    self.store[key] = value


def car_params():
  return SimpleNamespace(brand='x', flags=0, enableBsm=True)


class CarSide:
  def __init__(self, v_ego=25.0):
    self.car = SimpleNamespace(
      leftBlinker=False, rightBlinker=False, vEgo=v_ego, steeringPressed=False,
      steeringTorque=0.0, brakePressed=False, standstill=False,
      leftBlindspot=False, rightBlindspot=False, canValid=True,
    )
    self.control = SimpleNamespace(enabled=True, latActive=True)
    self.valid = {'carState': True, 'carControl': True}
    self.alive = {'carState': True}

  def __getitem__(self, key):
    if key == 'carState':
      return self.car
    if key == 'carControl':
      return self.control
    raise KeyError(key)


class NavSide:
  def __init__(self, clock: Clock):
    self.clock = clock
    self.valid = dict.fromkeys(
      ('navInstruction', 'navLaneHintContext', 'navRoute', 'gpsLocation', 'gpsLocationExternal', 'radarState'), False,
    )
    self.logMonoTime = dict.fromkeys(self.valid, 0)
    self.updated = dict.fromkeys(self.valid, False)
    self._data = dict.fromkeys(self.valid, None)
    self.timeouts = []

  def update(self, timeout=100):
    self.timeouts.append(timeout)

  def publish(self, service, msg, t=None):
    stamp = self.clock.t if t is None else t
    self._data[service] = msg
    self.valid[service] = True
    self.logMonoTime[service] = int(stamp * 1e9)
    self.updated[service] = True

  def __getitem__(self, key):
    return self._data[key]


def maneuver(mtype, modifier, distance):
  return SimpleNamespace(type=mtype, modifier=modifier, distance=distance)


def instruction(mtype, modifier, distance):
  return SimpleNamespace(
    maneuverType=mtype, maneuverModifier=modifier, maneuverDistance=distance,
    allManeuvers=[maneuver(mtype, modifier, distance)],
  )


def context(mid, *, motorway=True, seg=1200.0, location=True):
  return SimpleNamespace(
    maneuverId=mid, isMotorway=motorway, motorwaySegmentLengthM=seg,
    hasManeuverLocation=location, maneuverLatitude=0.0, maneuverLongitude=0.01,
    hasLastIntersection=False, lastIntersectionToManeuverM=0.0, approachHeadingDeg=90.0,
  )


def gps(lon, lat, has_fix=True):
  return SimpleNamespace(longitude=lon, latitude=lat, hasFix=has_fix, bearingDeg=90.0, horizontalAccuracy=3.0)


def route_msg(points):
  coords = [SimpleNamespace(longitude=float(lon), latitude=float(lat)) for lon, lat in points]
  return SimpleNamespace(coordinates=coords)


def straight_route(n=8, step_deg=0.001):
  return [(i * step_deg, 0.0) for i in range(n)]
