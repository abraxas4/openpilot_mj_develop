#!/usr/bin/env python3
import math
from numbers import Number

from openpilot.cereal import log
from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, DT_CTRL, Priority, Ratekeeper
from openpilot.common.swaglog import cloudlog

from opendbc.car.car_helpers import interfaces
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.drive_helpers import PathSteerHelper, clip_curvature
from openpilot.selfdrive.controls.lib.nav_lateral_assist import NavLateralAssist
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle, STEER_ANGLE_SATURATION_THRESHOLD
from openpilot.selfdrive.controls.lib.latcontrol_curvature import LatControlCurvature
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.modeld.modeld import LAT_SMOOTH_SECONDS
from openpilot.selfdrive.locationd.helpers import PoseCalibrator, Pose

State = log.SelfdriveState.OpenpilotState
LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

ACTUATOR_FIELDS = tuple(car.CarControl.Actuators.schema.fields.keys())
# Keep AOL lateral active for 5 seconds after the car first reaches standstill.
# DT_CTRL is the control loop period, so this converts 5.0 seconds into control frames.
AOL_STANDSTILL_RELEASE_DELAY_FRAMES = int(5.0 / DT_CTRL)
HIGH_SPEED_AOL_DEBUG_MIN_VEGO = 60 * CV.KPH_TO_MS
AOL_HIGH_SPEED_TEMP_DEBOUNCE_MIN_VEGO = 80 * CV.KPH_TO_MS
AOL_TEMP_FAULT_DEBOUNCE_FRAMES = int(0.2 / DT_CTRL)


class Controls:
  def __init__(self) -> None:
    self.params = Params()
    cloudlog.info("controlsd is waiting for CarParams")
    self.CP = messaging.log_from_bytes(self.params.get("CarParams", block=True), car.CarParams)
    cloudlog.info("controlsd got CarParams")

    self.CI = interfaces[self.CP.carFingerprint](self.CP)

    self.sm = messaging.SubMaster(['lateralDelay', 'vehicleParameters', 'lateralTorqueParameters', 'modelV2', 'selfdriveState',
                                   'extrinsicsCalibration', 'deviceMotion', 'longitudinalPlan', 'lateralManeuverPlan', 'carState', 'carOutput',
                                   'driverMonitoringState', 'onroadEvents', 'driverAssistance', 'frogpilotCarState',
                                   'navInstruction', 'navRoute', 'gpsLocation', 'gpsLocationExternal'], poll='selfdriveState')
    self.pm = messaging.PubMaster(['carControl', 'controlsState', 'navLateralAssistState'])

    self.steer_limited_by_safety = False
    self.curvature = 0.0
    self.desired_curvature = 0.0
    self.path_steer = PathSteerHelper()
    self.nav_assist = NavLateralAssist(self.params)
    self.aol_standstill_frames = 0
    self.aol_high_speed_temp_event_active = False
    self.aol_temp_fault_frames = 0

    self.pose_calibrator = PoseCalibrator()
    self.calibrated_pose: Pose | None = None

    self.LoC = LongControl(self.CP)
    self.VM = VehicleModel(self.CP)
    self.LaC: LatControl
    if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
      self.LaC = LatControlAngle(self.CP, self.CI, DT_CTRL)
    elif self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
      self.LaC = LatControlCurvature(self.CP, self.CI, DT_CTRL)
    elif self.CP.lateralTuning.which() == 'pid':
      self.LaC = LatControlPID(self.CP, self.CI, DT_CTRL)
    elif self.CP.lateralTuning.which() == 'torque':
      self.LaC = LatControlTorque(self.CP, self.CI, DT_CTRL)

  def update(self):
    self.sm.update(15)
    if self.sm.updated["extrinsicsCalibration"]:
      self.pose_calibrator.feed_extrinsics_calibration(self.sm['extrinsicsCalibration'])
    if self.sm.updated["deviceMotion"]:
      device_motion = Pose.from_device_motion(self.sm['deviceMotion'])
      self.calibrated_pose = self.pose_calibrator.build_calibrated_pose(device_motion)

  def state_control(self):
    CS = self.sm['carState']

    # Update VehicleModel
    lp = self.sm['vehicleParameters']
    x = max(lp.stiffnessFactor, 0.1)
    sr = max(lp.steerRatio, 0.1)
    self.VM.update_params(x, sr)

    steer_angle_without_offset = math.radians(CS.steeringAngleDeg - lp.angleOffsetDeg)
    self.curvature = -self.VM.calc_curvature(steer_angle_without_offset, CS.vEgo, lp.roll)

    # Update Torque Params
    if isinstance(self.LaC, LatControlTorque):
      torque_params = self.sm['lateralTorqueParameters']
      if self.sm.all_checks(['lateralTorqueParameters']) and torque_params.useParams:
        self.LaC.update_torque_parameters(torque_params.latAccelFactorFiltered, torque_params.latAccelOffsetFiltered,
                                           torque_params.frictionCoefficientFiltered)

    long_plan = self.sm['longitudinalPlan']
    model_v2 = self.sm['modelV2']
    try:
      event_names = [str(e.name) for e in self.sm['onroadEvents']]
    except Exception:
      event_names = [str(e) for e in self.sm['onroadEvents']]

    CC = car.CarControl.new_message()
    CC.enabled = self.sm['selfdriveState'].enabled

    # Check which actuators can be enabled
    #
    # `below_lateral_control_speed` is the normal openpilot low-speed steering gate.
    # On cars that don't support steering all the way to standstill, this would normally
    # make `CC.latActive` drop in the final slow-down phase.
    below_lateral_control_speed = abs(CS.vEgo) <= max(self.CP.minSteerSpeed, 0.3)
    frogpilot_car_state = self.sm['frogpilotCarState']

    # For Always On Lateral (AOL), start counting once the car has actually reached standstill.
    # Any time the car moves again, or AOL is off, the counter resets immediately.
    if frogpilot_car_state.alwaysOnLateralEnabled and CS.standstill:
      self.aol_standstill_frames += 1
    else:
      self.aol_standstill_frames = 0

    # AOL behavior:
    # - While the car is still moving, keep lateral active even below min steer speed.
    # - After standstill begins, keep lateral active for 5 more seconds.
    # - After that delay expires, AOL no longer overrides the low-speed gate.
    allow_aol_low_speed = frogpilot_car_state.alwaysOnLateralEnabled and \
      (not CS.standstill or self.aol_standstill_frames < AOL_STANDSTILL_RELEASE_DELAY_FRAMES)

    aol_only_active = frogpilot_car_state.alwaysOnLateralEnabled and not self.sm['selfdriveState'].active
    aol_temp_unavailable_event = 'steerTempUnavailable' in event_names or 'steerTempUnavailableSilent' in event_names
    aol_high_speed_temp_event = aol_only_active and not CS.brakePressed and CS.vEgo >= HIGH_SPEED_AOL_DEBUG_MIN_VEGO and \
      aol_temp_unavailable_event
    aol_temp_fault_debounce_active = aol_only_active and not CS.brakePressed and \
      not CS.steeringPressed and not frogpilot_car_state.pauseLateral and not CS.steerFaultPermanent and \
      CS.vEgo >= AOL_HIGH_SPEED_TEMP_DEBOUNCE_MIN_VEGO and (CS.steerFaultTemporary or aol_temp_unavailable_event)
    if aol_temp_fault_debounce_active:
      self.aol_temp_fault_frames += 1
    else:
      self.aol_temp_fault_frames = 0
    allow_aol_temp_fault_debounce = aol_temp_fault_debounce_active and \
      self.aol_temp_fault_frames < AOL_TEMP_FAULT_DEBOUNCE_FRAMES

    # `CC.latActive` still respects temporary/permanent steering faults and manual AOL pause.
    # The only thing overridden here is the normal low-speed disengage condition.
    # In addition, a very short high-speed AOL-only debounce is allowed for temporary steering-unavailable
    # flicker when the driver is neither braking nor overriding steering.
    CC.latActive = (self.sm['selfdriveState'].active or frogpilot_car_state.alwaysOnLateralEnabled) and \
         (allow_aol_temp_fault_debounce or not CS.steerFaultTemporary) and not CS.steerFaultPermanent and \
         (not below_lateral_control_speed or self.CP.steerAtStandstill or allow_aol_low_speed) and not frogpilot_car_state.pauseLateral
    CC.longActive = CC.enabled and not any(e.overrideLongitudinal for e in self.sm['onroadEvents']) and \
            self.CP.openpilotLongitudinalControl and not frogpilot_car_state.pauseLongitudinal

    actuators = CC.actuators
    actuators.longControlState = self.LoC.long_control_state

    # Enable blinkers while DesireHelper lane changing (driver stalk / supported cars).
    # Nav lateral assist intentionally does NOT set these — Azera HEV has no software
    # blinker path, and the owner wants UI arrows instead of real turn lights.
    if model_v2.meta.laneChangeState != LaneChangeState.off:
      CC.leftBlinker = model_v2.meta.laneChangeDirection == LaneChangeDirection.left
      CC.rightBlinker = model_v2.meta.laneChangeDirection == LaneChangeDirection.right

    if not CC.latActive:
      self.LaC.reset()
    if not CC.longActive:
      self.LoC.reset()

    # accel PID loop
    pid_accel_limits = self.CI.get_pid_accel_limits(self.CP, CS.vEgo, CS.vCruise * CV.KPH_TO_MS)
    actuators.accel = float(self.LoC.update(CC.longActive, CS, long_plan.aTarget, long_plan.shouldStop, pid_accel_limits))

    # Steering PID loop and lateral MPC
    # Reset desired curvature to current to avoid violating the limits on engage
    if self.sm.valid['lateralManeuverPlan']:
      new_desired_curvature = self.sm['lateralManeuverPlan'].desiredCurvature if CC.latActive else self.curvature
      self.nav_assist.reset()
    else:
      action_curvature = model_v2.action.desiredCurvature if CC.latActive else self.curvature
      if CC.latActive:
        new_desired_curvature = self.path_steer.blend(model_v2, CS.vEgo, action_curvature,
                                                      model_updated=self.sm.updated['modelV2'])
        # Comma-nav assist: bias toward upcoming navInstruction / navRoute while a
        # destination is set. Still passes through clip_curvature below.
        new_desired_curvature = self.nav_assist.blend(new_desired_curvature, CS.vEgo, self.sm,
                                                      lat_active=True)
      else:
        self.path_steer.reset()
        self.nav_assist.reset()
        new_desired_curvature = action_curvature
    self.desired_curvature, curvature_limited = clip_curvature(CS.vEgo, self.desired_curvature, new_desired_curvature, lp.roll)
    lat_delay = self.sm["lateralDelay"].lateralDelay + LAT_SMOOTH_SECONDS

    actuators.curvature = self.desired_curvature
    steer, lateral_output, lac_log = self.LaC.update(CC.latActive, CS, self.VM, lp,
                                                     self.steer_limited_by_safety, self.desired_curvature,
                                                     curvature_limited, lat_delay)
    actuators.torque = float(steer)
    if self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
      actuators.curvature = float(lateral_output)
    else:
      actuators.steeringAngleDeg = float(lateral_output)

    if aol_high_speed_temp_event and not self.aol_high_speed_temp_event_active:
      lane_change_state = str(model_v2.meta.laneChangeState)
      lane_change_direction = str(model_v2.meta.laneChangeDirection)
      car_output = self.sm['carOutput']
      cloudlog.event("aol_high_speed_steer_temp_debug",
                     speed_kph=round(CS.vEgo * CV.MS_TO_KPH, 3),
                     lat_active=bool(CC.latActive),
                     enabled=bool(CC.enabled),
                     selfdrive_active=bool(self.sm['selfdriveState'].active),
                     aol_enabled=bool(frogpilot_car_state.alwaysOnLateralEnabled),
                     wrong_car_mode=('wrongCarMode' in event_names),
                     pause_lateral=bool(frogpilot_car_state.pauseLateral),
                     brake_pressed=bool(CS.brakePressed),
                     gas_pressed=bool(CS.gasPressed),
                     steering_pressed=bool(CS.steeringPressed),
                     steer_fault_temp=bool(CS.steerFaultTemporary),
                     steer_fault_perm=bool(CS.steerFaultPermanent),
                     steering_torque=float(CS.steeringTorque),
                     steering_torque_eps=float(CS.steeringTorqueEps),
                     steering_angle_deg=float(CS.steeringAngleDeg),
                     steering_rate_deg=float(CS.steeringRateDeg),
                     desired_curvature=float(self.desired_curvature),
                     output_torque=float(car_output.actuatorsOutput.torque),
                     output_angle_deg=float(car_output.actuatorsOutput.steeringAngleDeg),
                     steer_limited_by_safety=bool(self.steer_limited_by_safety),
                     lane_change_state=lane_change_state,
                     lane_change_direction=lane_change_direction,
                     events=event_names)
    self.aol_high_speed_temp_event_active = aol_high_speed_temp_event
    # Ensure no NaNs/Infs
    for p in ACTUATOR_FIELDS:
      attr = getattr(actuators, p)
      if not isinstance(attr, Number):
        continue

      if not math.isfinite(attr):
        cloudlog.error(f"actuators.{p} not finite {actuators.to_dict()}")
        setattr(actuators, p, 0.0)

    return CC, lac_log

  def publish(self, CC, lac_log):
    CS = self.sm['carState']
    frogpilot_car_state = self.sm['frogpilotCarState']

    # Orientation and angle rates can be useful for carcontroller
    # Only calibrated (car) frame is relevant for the carcontroller
    CC.currentCurvature = self.curvature
    if self.calibrated_pose is not None:
      CC.orientationNED = self.calibrated_pose.orientation.xyz.tolist()
      CC.angularVelocity = self.calibrated_pose.angular_velocity.xyz.tolist()

    CC.cruiseControl.override = CC.enabled and not CC.longActive and self.CP.openpilotLongitudinalControl
    CC.cruiseControl.cancel = CS.cruiseState.enabled and (not (CC.enabled or frogpilot_car_state.alwaysOnLateralEnabled) or not self.CP.pcmCruise)
    CC.cruiseControl.resume = CC.enabled and CS.cruiseState.standstill and not self.sm['longitudinalPlan'].shouldStop

    hudControl = CC.hudControl
    hudControl.setSpeed = float(CS.vCruiseCluster * CV.KPH_TO_MS)
    hudControl.speedVisible = CC.enabled or CC.latActive
    hudControl.lanesVisible = CC.enabled or CC.latActive
    hudControl.leadVisible = self.sm['longitudinalPlan'].hasLead
    hudControl.leadDistanceBars = self.sm['selfdriveState'].personality.raw + 1
    hudControl.visualAlert = self.sm['selfdriveState'].alertHudVisual

    hudControl.rightLaneVisible = True
    hudControl.leftLaneVisible = True
    if self.sm.valid['driverAssistance']:
      hudControl.leftLaneDepart = self.sm['driverAssistance'].leftLaneDeparture
      hudControl.rightLaneDepart = self.sm['driverAssistance'].rightLaneDeparture

    if self.sm['selfdriveState'].active:
      CO = self.sm['carOutput']
      if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
        self.steer_limited_by_safety = abs(CC.actuators.steeringAngleDeg - CO.actuatorsOutput.steeringAngleDeg) > \
                                              STEER_ANGLE_SATURATION_THRESHOLD
      else:
        self.steer_limited_by_safety = abs(CC.actuators.torque - CO.actuatorsOutput.torque) > 1e-2

    # TODO: both controlsState and carControl valids should be set by
    #       sm.all_checks(), but this creates a circular dependency

    # controlsState
    dat = messaging.new_message('controlsState')
    dat.valid = CS.canValid
    cs = dat.controlsState

    cs.curvature = self.curvature
    cs.longitudinalPlanMonoTime = self.sm.logMonoTime['longitudinalPlan']
    cs.lateralPlanMonoTime = self.sm.logMonoTime['modelV2']
    cs.desiredCurvature = self.desired_curvature
    cs.longControlState = self.LoC.long_control_state
    cs.upAccelCmd = float(self.LoC.pid.p)
    cs.uiAccelCmd = float(self.LoC.pid.i)
    cs.ufAccelCmd = float(self.LoC.pid.f)
    cs.forceDecel = bool(self.sm['driverMonitoringState'].noResponseForceDecel or
                         (self.sm['selfdriveState'].state == State.softDisabling))

    # trigger the car's stock driver monitoring escalation
    CC.driverMonitoringEscalation = cs.forceDecel

    lat_tuning = self.CP.lateralTuning.which()
    if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
      cs.lateralControlState.angleState = lac_log
    elif self.CP.steerControlType == car.CarParams.SteerControlType.curvature:
      cs.lateralControlState.curvatureState = lac_log
    elif lat_tuning == 'pid':
      cs.lateralControlState.pidState = lac_log
    elif lat_tuning == 'torque':
      cs.lateralControlState.torqueState = lac_log

    self.pm.send('controlsState', dat)

    # Nav assist UI state (flashing on-screen arrow; never commands car blinkers).
    nav_dat = messaging.new_message('navLateralAssistState')
    nav_dat.valid = CS.canValid
    nav_dat.navLateralAssistState.active = bool(self.nav_assist.active)
    nav_dat.navLateralAssistState.laneChangeUiArrow = int(self.nav_assist.lane_change_ui_arrow)
    self.pm.send('navLateralAssistState', nav_dat)

    # carControl
    cc_send = messaging.new_message('carControl')
    cc_send.valid = CS.canValid
    cc_send.carControl = CC
    self.pm.send('carControl', cc_send)

  def run(self):
    rk = Ratekeeper(100, print_delay_threshold=None)
    while True:
      self.update()
      CC, lac_log = self.state_control()
      self.publish(CC, lac_log)
      rk.monitor_time()


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  controls = Controls()
  controls.run()


if __name__ == "__main__":
  main()
