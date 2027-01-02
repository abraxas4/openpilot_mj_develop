# nav_assist

Removable navigation guidance, lane-change hint, automatic lane change, and turn assist.

## Bases

- Official upstream base: `8773a6b3f`
- Owner main: `915bb5f9a` (this fork's main, not official upstream)

Line counts in reviews use both commits. `915bb5f9a` already contains this fork's non-navigation changes.

## Hook sites

Every production hook line outside this package contains the text `nav_assist`, except the cereal schema, `cereal/services.py`, and `common/params_keys.h`. Those three files contain no `nav_assist` string, so `git grep nav_assist` does not list them.

| File | Hook |
|---|---|
| `cereal/custom.capnp` | `NavLaneHintContext` in the custom slot |
| `cereal/log.capnp` | `navLaneHintContext` event field |
| `cereal/services.py` | `navLaneHintContext` service |
| `common/params_keys.h` | navigation and assist keys, including `AlwaysWideRoadCam` |
| `controls/lib/desire_helper.py` | optional `request`; abort; nudgeless torque |
| `modeld/modeld.py` | `modeld_hook.make_lane_change_controller` |
| `controls/controlsd.py` | `controlsd_hook.NavTurnAssistHook` before `clip_curvature` |
| `controls/lib/longitudinal_planner.py` | `longitudinal_hook.NavLongitudinalHook` after candidate min |
| `navigation/navd.py` | `navd_hook.NavdExtension`; official Mapbox block stays |
| `navigation/mapsd.py` | `mapsd_hook.open_map_tiles` |
| `ui/ui_state.py` | `navLaneHintContext` topic |
| `ui/onroad/augmented_road_view.py` | `ui_hook.NavOnroadOverlay`; `ui_hook.road_stream_override` |
| `ui/layouts/settings/developer.py` | `ui_hook.NavSettingsSection` |
| `system/manager/manager.py` | `manager_hook.migrate_params` |

`navigation/tests/test_navigation.py` stays the official file. Fork routing checks live in `tests/test_navd_routing.py`.

## Removal

1. `git rm -r openpilot/selfdrive/nav_assist`
2. Revert the hook lines listed by `git grep nav_assist -- ':!openpilot/selfdrive/nav_assist'`
3. Also revert `cereal/custom.capnp`, `cereal/log.capnp`, `cereal/services.py`, and `common/params_keys.h` if those keys and the topic should go away. They contain no `nav_assist` string. Leaving them is harmless: unused topic and keys.

Hangul keyboard files are separate and stay when this package is removed.

## Out of scope this round

`nav_turn_assist` remains one module at `turn/assist.py`. The later split is deferred until after a drive.

## Pre-install checks

- `pytest openpilot/selfdrive/ui/tests/test_raylib_ui.py` (launch the real ui; use xvfb if there is no display)
- `python3 -c "import openpilot.selfdrive.controls.controlsd"`
- `python3 -c "import openpilot.selfdrive.modeld.modeld"`
- `python3 -c "import openpilot.selfdrive.navigation.navd"`
- `pytest openpilot/selfdrive/nav_assist/tests/test_ui_widgets.py` (no display -> run with `xvfb-run -a`)
