"""Test-only RouteEngine helpers. Production navd keeps routing on engine.ext."""
from openpilot.selfdrive.navigation.navd import RouteEngine


def make_engine(sm, pm, params=None, routing=None):
  engine = RouteEngine(sm, pm, params=params)
  if routing is not None:
    engine.ext.routing = routing
  return engine


def dead_reckon(engine, source):
  engine.last_position, engine.last_bearing = engine.ext.dead_reckon(
    route=engine.route, route_geometry=engine.route_geometry, step_idx=engine.step_idx,
    position=engine.last_position, bearing=engine.last_bearing, source=source,
    sm=engine.sm, log_mono=engine.sm.logMonoTime,
  )
