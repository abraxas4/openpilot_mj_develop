"""Import layering for the nav assist package. The allowlist shrinks as files move."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = 'openpilot.selfdrive.nav_assist'

# Fork modules that still live outside the package. Later moves delete these entries.
FORK_MODULES = (
  'openpilot.selfdrive.navigation.kakao_directions',
  'openpilot.selfdrive.navigation.mapbox_directions',
  'openpilot.selfdrive.navigation.routing',
  'openpilot.selfdrive.navigation.geocode',
  'openpilot.selfdrive.navigation.destination',
  'openpilot.selfdrive.navigation.favorites',
  'openpilot.selfdrive.navigation.dead_reckoning',
  'openpilot.selfdrive.navigation.lane_hint_geometry',
  'openpilot.selfdrive.navigation.lane_hint_advisor',
  'openpilot.selfdrive.navigation.lane_hint_manual',
  'openpilot.selfdrive.navigation.auto_lane_change',
  'openpilot.selfdrive.controls.lib.nav_turn_assist',
  'openpilot.selfdrive.controls.lib.auto_lane_change_controller',
  'openpilot.selfdrive.controls.lib.lane_change_request',
  'openpilot.selfdrive.ui.onroad.lane_change_hint',
  'openpilot.selfdrive.ui.onroad.nav_lane_change_arrow',
  'openpilot.selfdrive.ui.onroad.nav_arrow_geometry',
  'openpilot.selfdrive.ui.onroad.nav_control_switches',
  'openpilot.selfdrive.ui.onroad.nav_destination_button',
  'openpilot.selfdrive.ui.onroad.nav_destination_ui',
  'openpilot.selfdrive.ui.widgets.nav_destination',
  'openpilot.selfdrive.ui.onroad.navigation',
)

# (importer path relative to repo, imported module). Shrinks as hooks replace these.
ALLOWLIST = {
  ('openpilot/selfdrive/navigation/navd.py', 'openpilot.selfdrive.navigation.dead_reckoning'),
  ('openpilot/selfdrive/navigation/navd.py', 'openpilot.selfdrive.navigation.lane_hint_geometry'),
  ('openpilot/selfdrive/navigation/navd.py', 'openpilot.selfdrive.nav_assist.common.maneuver'),
  ('openpilot/selfdrive/navigation/navd.py', 'openpilot.selfdrive.navigation.routing'),
  ('openpilot/selfdrive/controls/controlsd.py', 'openpilot.selfdrive.controls.lib.nav_turn_assist'),
  ('openpilot/selfdrive/controls/lib/desire_helper.py', 'openpilot.selfdrive.controls.lib.lane_change_request'),
  ('openpilot/selfdrive/modeld/modeld.py', 'openpilot.selfdrive.controls.lib.auto_lane_change_controller'),
  ('openpilot/selfdrive/ui/onroad/augmented_road_view.py', 'openpilot.selfdrive.ui.onroad.nav_control_switches'),
  ('openpilot/selfdrive/ui/onroad/augmented_road_view.py', 'openpilot.selfdrive.ui.onroad.nav_destination_button'),
  ('openpilot/selfdrive/ui/onroad/augmented_road_view.py', 'openpilot.selfdrive.ui.onroad.nav_lane_change_arrow'),
  ('openpilot/selfdrive/ui/onroad/augmented_road_view.py', 'openpilot.selfdrive.ui.onroad.navigation'),
  ('openpilot/selfdrive/ui/layouts/settings/developer.py', 'openpilot.selfdrive.ui.widgets.nav_destination'),
  ('openpilot/selfdrive/ui/onroad/nav_control_switches.py', 'openpilot.selfdrive.controls.lib.auto_lane_change_controller'),
  ('openpilot/selfdrive/navigation/auto_lane_change.py', 'openpilot.selfdrive.controls.lib.auto_lane_change_controller'),
  ('openpilot/tools/nav_turn_assist/replay_synthetic.py', 'openpilot.selfdrive.controls.lib.nav_turn_assist'),
  ('openpilot/tools/nav_turn_assist/replay_synthetic.py', 'openpilot.selfdrive.controls.tests.test_nav_turn_assist'),
}

SCAN_ROOTS = (
  ROOT / 'openpilot',
)


def _module_of(path: Path) -> str:
  rel = path.relative_to(ROOT).with_suffix('')
  return '.'.join(rel.parts)


def _imports(path: Path) -> set[str]:
  tree = ast.parse(path.read_text(), filename=str(path))
  found = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        found.add(alias.name)
    elif isinstance(node, ast.ImportFrom) and node.module:
      found.add(node.module)
  return found


def _is_fork_module(name: str) -> bool:
  return any(name == mod or name.startswith(mod + '.') for mod in FORK_MODULES)


def _is_test(path: Path) -> bool:
  return 'tests' in path.parts or path.name.startswith('test_')


def _violations() -> set[tuple[str, str]]:
  bad = set()
  for base in SCAN_ROOTS:
    for path in base.rglob('*.py'):
      if _is_test(path):
        continue
      rel = path.relative_to(ROOT).as_posix()
      importer = _module_of(path)
      inside = importer == PACKAGE or importer.startswith(PACKAGE + '.')
      for imported in _imports(path):
        if imported == PACKAGE or imported.startswith(PACKAGE + '.'):
          hook = imported[len(PACKAGE) + 1:]
          # Fork files still outside the package may import internals until they move.
          if not inside and not hook.endswith('_hook') and not _is_fork_module(importer):
            bad.add((rel, imported))
          continue
        if inside:
          continue
        if _is_fork_module(imported) and not _is_fork_module(importer):
          bad.add((rel, imported))
        # UI must not import the controls package once the indicator moves.
        if importer.startswith('openpilot.selfdrive.ui.') and _is_fork_module(imported) and imported.startswith('openpilot.selfdrive.controls.'):
          bad.add((rel, imported))
        # The nav advisor must not import the controller package.
        if importer == 'openpilot.selfdrive.navigation.auto_lane_change' and imported.startswith('openpilot.selfdrive.controls.lib.auto_lane_change_controller'):
          bad.add((rel, imported))
  tool = ROOT / 'openpilot/tools/nav_turn_assist/replay_synthetic.py'
  if tool.is_file():
    for imported in _imports(tool):
      if 'test_nav_turn_assist' in imported or imported.endswith('nav_turn_assist'):
        bad.add((tool.relative_to(ROOT).as_posix(), imported))
  return bad


def test_layering_matches_allowlist():
  found = _violations()
  extra = sorted(found - ALLOWLIST)
  missing = sorted(ALLOWLIST - found)
  assert not extra, f'new layering violations: {extra}'
  assert not missing, f'allowlist entries no longer present: {missing}'


def test_package_root_has_no_eager_imports():
  init = ROOT / 'openpilot/selfdrive/nav_assist/__init__.py'
  assert _imports(init) == set()
