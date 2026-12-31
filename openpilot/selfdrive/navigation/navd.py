#!/usr/bin/env python3
import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.lane_hint_geometry import (
  AutoIntersectionDistanceProvider, apply_lane_hint_route_info,
)
from openpilot.selfdrive.navigation.lane_hint_target import select_lane_hint_index
from openpilot.selfdrive.navigation.route import along_path, local_meters
from openpilot.selfdrive.navigation.routing import select_routing_provider

REROUTE_DISTANCE = 25
MANEUVER_TRANSITION_THRESHOLD = 10
REROUTE_COUNTER_MIN = 3
ROUTE_RESEND_PERIOD = 10  # updates (seconds); a restarted mapsd gets the route within this
# Also the directions request rate limit: at most one fetch per RECOMPUTE_HOLD seconds.
RECOMPUTE_HOLD = 10


def set_banner(instruction, banners, distance_to_maneuver):
  """Fill the banner fields from the banner to show now: the last one still ahead of the ego, else the first."""
  if not banners:
    return
  banner = next((b for b in reversed(banners) if distance_to_maneuver < b['distanceAlongGeometry']), banners[0])
  instruction.showFull = distance_to_maneuver < banner['distanceAlongGeometry']
  primary = banner['primary']
  instruction.maneuverPrimaryText = primary.get('text') or ''
  instruction.maneuverType = primary.get('type') or ''
  instruction.maneuverModifier = primary.get('modifier') or ''
  if banner.get('secondary') is not None:
    instruction.maneuverSecondaryText = banner['secondary']['text']


class RouteEngine:
  def __init__(self, sm, pm, params=None, routing=None):
    self.sm = sm
    self.pm = pm
    self.params = params if params is not None else Params()

    self.last_position = None  # (longitude, latitude)
    self.last_bearing = None

    self.nav_destination = None
    self.step_idx = None
    self.route = None
    self.route_geometry = None  # an (n, 2) array of (longitude, latitude) per step

    self.recompute_hold = 0
    self.reroute_counter = 0

    # Kakao first, Mapbox/comma proxy fallback. Intersection provider auto-dispatches by step tag.
    self.routing = routing if routing is not None else select_routing_provider(self.params)
    self._lane_hint_provider = AutoIntersectionDistanceProvider()

  def update(self):
    self.sm.update(0)

    source = latest_gps_source(self.sm)
    if source is not None:
      gps = self.sm[source]
      self.last_position, self.last_bearing = (gps.longitude, gps.latitude), gps.bearingDeg
    route = self.route
    try:
      self.recompute_route(gps_ok=source is not None)
      self.send_instruction()
    except Exception:
      cloudlog.exception("navd.failed_to_compute")
    # mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route
    if self.route is not route or self.sm.frame % ROUTE_RESEND_PERIOD == 0:
      self.send_route()

  def recompute_route(self, gps_ok: bool):
    if self.last_position is None:
      return

    destination = self.params.get("NavDestination")
    if destination is None:
      self.clear_route()
      self.recompute_hold = 0
      return
    new_destination = (destination['longitude'], destination['latitude'])

    # Don't recompute when GPS drifts in tunnels
    if not gps_ok and self.step_idx is not None:
      return

    self.recompute_hold -= 1
    if (self.should_recompute() or new_destination != self.nav_destination) and self.recompute_hold <= 0:
      self.recompute_hold = RECOMPUTE_HOLD
      self.calculate_route(new_destination)
      self.reroute_counter = 0

  def calculate_route(self, destination):
    assert self.last_position is not None
    cloudlog.warning(f"Calculating route {self.last_position} -> {destination}")
    self.nav_destination = destination

    lang = self.params.get('LanguageSetting')
    if lang is not None:
      lang = lang.replace('main_', '')

    steps = self.routing.fetch(
      self.last_position,
      destination,
      bearing_deg=self.last_bearing,
      language=lang,
    )
    if not steps:
      cloudlog.warning("Got empty route response")
      self.clear_route()
      return

    self.route = steps
    self.route_geometry = [
      np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2))
      for step in self.route
    ]
    self.step_idx = 0
    provider = getattr(self.routing, 'last_provider_name', None) or getattr(self.routing, 'name', '?')
    cloudlog.warning(f"Route ready via {provider}: {len(self.route)} steps")

  def send_instruction(self):
    msg = messaging.new_message('navInstruction', valid=True)
    hint_msg = messaging.new_message('navLaneHintContext', valid=True)

    if self.step_idx is None:
      msg.valid = False
      hint_msg.valid = False
      self.pm.send('navInstruction', msg)
      self.pm.send('navLaneHintContext', hint_msg)
      return

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    step = self.route[self.step_idx]
    along_geometry, _ = along_path(self.route_geometry[self.step_idx], self.last_position)
    distance_to_maneuver_along_geometry = step['distance'] - along_geometry

    # Banner instructions are for the following maneuver step, don't use empty last step
    banner_step = step
    if not len(banner_step.get('bannerInstructions') or []) and self.step_idx == len(self.route) - 1:
      banner_step = self.route[max(self.step_idx - 1, 0)]

    # Current instruction
    msg.navInstruction.maneuverDistance = distance_to_maneuver_along_geometry
    set_banner(msg.navInstruction, banner_step.get('bannerInstructions') or [], distance_to_maneuver_along_geometry)

    # Total remaining distance and time: the rest of this step, then every step after it
    remaining = 1.0 - along_geometry / max(step['distance'], 1)
    future = self.route[self.step_idx + 1:]
    msg.navInstruction.distanceRemaining = step['distance'] * remaining + sum(s['distance'] for s in future)
    msg.navInstruction.timeRemaining = step['duration'] * remaining + sum(s['duration'] for s in future)

    # Upcoming maneuvers from the current step (banner primary, not step.maneuver:
    # Mapbox step.maneuver is the maneuver at the start of the step).
    upcoming, d = [], distance_to_maneuver_along_geometry
    for k in range(self.step_idx, len(self.route)):
      if k > self.step_idx:
        d += self.route[k]['distance']
      banners = self.route[k].get('bannerInstructions') or []
      if banners:
        p = banners[0]['primary']
        upcoming.append((k, d, p.get('type') or '', p.get('modifier') or ''))
    msg.navInstruction.allManeuvers = [
      {'distance': dist, 'type': t, 'modifier': m} for _, dist, t, m in upcoming
    ]
    target = select_lane_hint_index(msg.navInstruction.allManeuvers)

    self.pm.send('navInstruction', msg)

    # Lane-hint context for the lookahead target (empty defaults if none).
    if target is not None:
      k = upcoming[target][0]
      info = self._lane_hint_provider.route_info({
        'step': self.route[k],
        'geometry': self.route_geometry[k],
        'step_idx': k,
      })
      apply_lane_hint_route_info(hint_msg, info)
    self.pm.send('navLaneHintContext', hint_msg)

    # Transition to next route segment
    if distance_to_maneuver_along_geometry < -MANEUVER_TRANSITION_THRESHOLD:
      if self.step_idx + 1 < len(self.route):
        self.step_idx += 1
        self.recompute_hold = 0
      else:
        cloudlog.warning("Destination reached")

        # Clear route if driving away from destination
        if np.linalg.norm(local_meters(self.last_position, self.nav_destination)) > REROUTE_DISTANCE:
          self.params.remove("NavDestination")
          self.clear_route()

  def send_route(self):
    coords = np.concatenate(self.route_geometry) if self.route_geometry is not None else np.empty((0, 2))
    msg = messaging.new_message('navRoute', valid=True)
    msg.navRoute.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coords.tolist()]
    self.pm.send('navRoute', msg)

  def clear_route(self):
    self.route = None
    self.route_geometry = None
    self.step_idx = None
    self.nav_destination = None

  def should_recompute(self):
    if self.step_idx is None:
      return True

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    # Don't recompute in last segment, assume destination is reached
    if self.step_idx == len(self.route) - 1:
      return False

    # TODO: Check for going wrong way in segment
    if along_path(self.route_geometry[self.step_idx], self.last_position)[1] > REROUTE_DISTANCE:
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    return self.reroute_counter > REROUTE_COUNTER_MIN


def main():
  pm = messaging.PubMaster(['navInstruction', 'navRoute', 'navLaneHintContext'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal'])

  rk = Ratekeeper(1.0)
  route_engine = RouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
