import time


def latest_gps_source(sm) -> str | None:
  """The service with the freshest usable GPS fix, or None."""
  now = time.monotonic()
  sources = [s for s in ('gpsLocation', 'gpsLocationExternal')
             if sm.valid[s] and sm[s].hasFix and 0 <= now - sm.recv_time[s] < 2]
  return max(sources, key=lambda s: sm.logMonoTime[s]) if sources else None


def fresh_gps_fix(sm, now: float, max_age_s: float) -> str | None:
  """Freshest fix whose own send time is within max_age_s of now. None if stale."""
  best = None
  best_t = -1
  for service in ('gpsLocation', 'gpsLocationExternal'):
    try:
      if not sm.valid[service]:
        continue
      msg = sm[service]
      if not bool(getattr(msg, 'hasFix', False)):
        continue
      sent = sm.logMonoTime[service] * 1e-9
      age = now - sent
      # Equal timestamps can land a few microseconds negative after the ns conversion.
      if -1e-3 <= age < max_age_s and sm.logMonoTime[service] > best_t:
        best = service
        best_t = sm.logMonoTime[service]
    except (KeyError, TypeError, AttributeError):
      continue
  return best
