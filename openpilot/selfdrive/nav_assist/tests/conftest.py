"""nav_assist pytest markers."""
import pytest


def pytest_configure(config):
  config.addinivalue_line('markers', 'nav_timing: route-build timing check, excluded from the default run')


def pytest_collection_modifyitems(config, items):
  if config.option.markexpr:
    return
  skip = pytest.mark.skip(reason='nav_timing is excluded from the default run')
  for item in items:
    if item.get_closest_marker('nav_timing'):
      item.add_marker(skip)
