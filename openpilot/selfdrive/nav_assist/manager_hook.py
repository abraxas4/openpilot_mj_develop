"""manager hook."""


def migrate_params(params) -> None:
  # One-time: old NavigationEnabled default was off; turn it on once for existing devices.
  # After NavigationEnabledMigrated is set, an explicit user off stays off across reboots.
  if not params.get_bool("NavigationEnabledMigrated"):
    if not params.get_bool("NavigationEnabled"):
      params.put_bool("NavigationEnabled", True, block=True)
    params.put_bool("NavigationEnabledMigrated", True, block=True)
