"""ALC GPS freshness. gpsLocation wins a tie. now is float seconds."""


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


def fresh_gps_external_first(sm, now_ns: int, max_age_s: float = 1.5):
  """NTA GPS freshness. gpsLocationExternal wins a tie. now is carState nanoseconds.

  Returns (service, msg, sent_ns) or None. Kept separate from fresh_gps_fix,
  which uses float seconds and prefers gpsLocation on a tie.
  """
  best = None
  best_t = -1
  for service in ('gpsLocationExternal', 'gpsLocation'):
    try:
      if not sm.valid[service]:
        continue
      msg = sm[service]
      if not bool(getattr(msg, 'hasFix', False)):
        continue
      sent = int(sm.logMonoTime[service])
      age = (int(now_ns) - sent) * 1e-9
      if -1e-3 <= age < max_age_s and sent > best_t:
        best = (service, msg, sent)
        best_t = sent
    except (KeyError, TypeError, AttributeError):
      continue
  return best
