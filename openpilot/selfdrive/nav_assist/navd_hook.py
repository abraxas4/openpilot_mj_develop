"""navd hook. Official Mapbox routing stays in navd; this runs only when a key is set."""
from __future__ import annotations

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.nav_assist.common.maneuver import select_lane_hint_index
from openpilot.selfdrive.nav_assist.navd.dead_reckoning import RouteDeadReckoning, car_speed_sample
from openpilot.selfdrive.nav_assist.navd.lane_hint_context import (
  AutoIntersectionDistanceProvider, apply_lane_hint_route_info,
)
from openpilot.selfdrive.nav_assist.routing.geocode import resolve_kakao_rest_api_key, resolve_mapbox_token
from openpilot.selfdrive.nav_assist.routing.provider import select_routing_provider

REROUTE_DISTANCE = 25


def _ensure_banners(steps):
  out = []
  for step in steps:
    if not isinstance(step, dict):
      continue
    tagged = dict(step)
    if not tagged.get('bannerInstructions'):
      tagged['bannerInstructions'] = []
    out.append(tagged)
  return out


class NavdExtension:
  PUBLISHES = ('navLaneHintContext',)
  SUBSCRIBES = ('carState',)

  def __init__(self, params, routing=None):
    self.params = params
    self.routing = routing
    self._lane_hint_provider = AutoIntersectionDistanceProvider()
    self.dead_reckoning = RouteDeadReckoning(REROUTE_DISTANCE)
    self._dr_route = None
    self._last_fix_key = None
    self._dr_state = 'off'

  def geometry(self, steps):
    return [np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2)) for step in steps]

  def fetch_route(self, position, destination, bearing, lang):
    """None: no Kakao key and no Mapbox token, caller uses official routing.
    []: our provider ran and returned nothing. Otherwise the step list."""
    routing = self.routing
    if routing is None:
      if resolve_kakao_rest_api_key(self.params) is None and resolve_mapbox_token(self.params) is None:
        return None
      routing = select_routing_provider(self.params)
      self.routing = routing
    steps = routing.fetch(position, destination, bearing_deg=bearing, language=lang)
    if not steps:
      return []
    provider = getattr(routing, 'last_provider_name', None) or getattr(routing, 'name', '?')
    cloudlog.warning(f"Route ready via {provider}: {len(steps)} steps")
    return _ensure_banners(steps)

  def dead_reckon(self, *, route, route_geometry, step_idx, position, bearing, source, sm, log_mono):
    """Return (position, bearing). Never raises."""
    try:
      if route is not self._dr_route:
        self.dead_reckoning.set_route(route_geometry)
        self._dr_route = route
        self._last_fix_key = None
        if self._dr_state != 'off':
          self._dr_state = 'off'

      if source is not None and step_idx is not None and position is not None:
        key = (source, log_mono[source])
        if key != self._last_fix_key:
          self._last_fix_key = key
          t = float(log_mono[source]) * 1e-9
          traveled = self.dead_reckoning.traveled_m
          correction = self.dead_reckoning.on_fix(t, position, step_idx)
          if self._dr_state != 'off':
            cloudlog.event(
              "navd.dead_reckoning",
              status="recovered",
              traveled_m=round(traveled, 1),
              correction_m=None if correction is None else round(correction, 1),
            )
            self._dr_state = 'off'

      sample = car_speed_sample(sm)
      if sample is not None:
        self.dead_reckoning.on_speed(*sample)

      if source is None and step_idx is not None:
        pose = self.dead_reckoning.estimate()
        if pose is not None and self.dead_reckoning.traveled_m > 0.0:
          lon, lat, new_bearing = pose
          position = (lon, lat)
          bearing = new_bearing
          if self._dr_state != 'active':
            cloudlog.event("navd.dead_reckoning", status="active")
            self._dr_state = 'active'
        elif self._dr_state == 'active':
          cloudlog.event("navd.dead_reckoning", status="hold", traveled_m=round(self.dead_reckoning.traveled_m, 1))
          self._dr_state = 'hold'
    except Exception:
      cloudlog.exception("navd.dead_reckoning_failed")
      self.dead_reckoning.set_route(None)
      self._dr_route = None
      self._last_fix_key = None
      self._dr_state = 'off'
    return position, bearing

  def fill_upcoming(self, route, step_idx, instruction, distance_to_maneuver):
    upcoming, d = [], distance_to_maneuver
    for k in range(step_idx, len(route)):
      if k > step_idx:
        d += route[k]['distance']
      banners = route[k]['bannerInstructions']
      if banners:
        p = banners[0]['primary']
        upcoming.append((k, d, p.get('type') or '', p.get('modifier') or ''))
    instruction.allManeuvers = [
      {'distance': dist, 'type': t, 'modifier': m} for _, dist, t, m in upcoming
    ]
    return select_lane_hint_index(instruction.allManeuvers), upcoming

  def send_invalid_context(self, pm):
    self._send_context_msg(pm, messaging.new_message('navLaneHintContext', valid=False))

  def send_context(self, pm, route, route_geometry, target, upcoming):
    hint_msg = messaging.new_message('navLaneHintContext', valid=True)
    if target is not None:
      k = upcoming[target][0]
      info = self._lane_hint_provider.route_info({
        'step': route[k],
        'geometry': route_geometry[k],
        'step_idx': k,
      })
      apply_lane_hint_route_info(hint_msg, info)
    self._send_context_msg(pm, hint_msg)

  def _send_context_msg(self, pm, hint_msg):
    try:
      pm.send('navLaneHintContext', hint_msg)
    except KeyError:
      # Official tests construct a PubMaster with only the upstream topics.
      return
