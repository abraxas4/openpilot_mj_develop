"""Import layering for the nav assist package. The allowlist shrinks as files move."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = 'openpilot.selfdrive.nav_assist'

# Fork modules that still live outside the package. Later moves delete these entries.
FORK_MODULES = ()

# (importer path relative to repo, imported module). Shrinks as hooks replace these.
ALLOWLIST = set()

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
        if importer == 'openpilot.selfdrive.nav_assist.alc.nav_advisor' and imported.startswith('openpilot.selfdrive.nav_assist.alc.controller'):
          bad.add((rel, imported))
  tool = ROOT / 'openpilot/selfdrive/nav_assist/tools/replay_synthetic.py'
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


# Cross-layer imports. A layer may also import itself.
LAYER_ALLOW = {
  'common': set(),
  'routing': {'common'},
  'navd': {'common'},
  'hint': {'common'},
  'turn': {'common'},
  'alc': {'common', 'hint'},
  'speed': {'common'},
  'ui': {'common', 'hint', 'routing', 'alc'},
}


def _layer_of(module: str) -> str | None:
  prefix = PACKAGE + '.'
  if not module.startswith(prefix):
    return None
  return module[len(prefix):].split('.', 1)[0]


def test_intra_package_layering():
  bad = []
  root = ROOT / 'openpilot/selfdrive/nav_assist'
  for path in root.rglob('*.py'):
    if _is_test(path):
      continue
    importer = _module_of(path)
    layer = _layer_of(importer)
    if layer not in LAYER_ALLOW:
      continue
    allowed = LAYER_ALLOW[layer] | {layer}
    for imported in _imports(path):
      other = _layer_of(imported)
      if other is not None and other not in allowed:
        bad.append((path.relative_to(ROOT).as_posix(), imported))
  assert not bad, f'intra-package layering violations: {bad}'


# Production hook lines outside the package. Must match the README table.
HOOK_FILES = {
  'openpilot/cereal/custom.capnp',
  'openpilot/cereal/log.capnp',
  'openpilot/cereal/services.py',
  'openpilot/common/params_keys.h',
  'openpilot/selfdrive/controls/lib/desire_helper.py',
  'openpilot/selfdrive/modeld/modeld.py',
  'openpilot/selfdrive/controls/controlsd.py',
  'openpilot/selfdrive/controls/lib/longitudinal_planner.py',
  'openpilot/selfdrive/navigation/navd.py',
  'openpilot/selfdrive/navigation/mapsd.py',
  'openpilot/selfdrive/ui/ui_state.py',
  'openpilot/selfdrive/ui/onroad/augmented_road_view.py',
  'openpilot/selfdrive/ui/layouts/settings/developer.py',
  'openpilot/system/manager/manager.py',
}


def test_hook_sites_match_readme():
  readme = (ROOT / 'openpilot/selfdrive/nav_assist/README.md').read_text()
  for path in HOOK_FILES:
    short = path.split('openpilot/', 1)[-1]
    if short.startswith('selfdrive/'):
      short = short[len('selfdrive/'):]
    if short.startswith('system/'):
      short = short[len('system/'):]
    assert short in readme, f'README missing hook file {short}'
  found = set()
  for path in (ROOT / 'openpilot').rglob('*'):
    if not path.is_file() or 'nav_assist' in path.parts or 'tests' in path.parts:
      continue
    if path.suffix not in {'.py', '.h', '.capnp'}:
      continue
    text = path.read_text(errors='ignore')
    if 'nav_assist' in text or path.relative_to(ROOT).as_posix() in {
      'openpilot/cereal/custom.capnp', 'openpilot/cereal/log.capnp',
      'openpilot/cereal/services.py', 'openpilot/common/params_keys.h',
    }:
      rel = path.relative_to(ROOT).as_posix()
      if rel in HOOK_FILES or 'nav_assist' in text:
        found.add(rel)
  extra = sorted(found - HOOK_FILES)
  missing = sorted(HOOK_FILES - found)
  assert not extra, f'hook files not in README table: {extra}'
  assert not missing, f'README hook files with no remaining hook: {missing}'

