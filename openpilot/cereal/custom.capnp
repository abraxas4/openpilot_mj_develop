using Cxx = import "/include/c++.capnp";
$Cxx.namespace("cereal");

@0xb526ba661d550a59;

# custom.capnp: a home for empty structs reserved for custom forks
# These structs are guaranteed to remain reserved and empty in mainline
# cereal, so use these if you want custom events in your fork.

# DO rename the structs
# DON'T change the identifier (e.g. @0x81c2f05a394cf4af)

struct NavLateralAssistState @0x81c2f05a394cf4af {
  # Reserved / unused (UI LaneChangeHint no longer reads this). Kept to avoid churn.
  active @0 :Bool;
  laneChangeUiArrow @1 :Int8;
}

# Published by navd for UI lane-change hints. Official NavInstruction unchanged.
struct NavLaneHintContext @0xaedffd8f31e7b55d {
  # True only when the route provider is confident this approach is motorway-only.
  isMotorway @0 :Bool;
  # True when lastIntersectionToManeuverM is known (provider found an intersection).
  # Kakao always leaves this false (pass-through intersections are not reported).
  hasLastIntersection @1 :Bool;
  # Meters from the last known intersection before the maneuver to the maneuver.
  lastIntersectionToManeuverM @2 :Float32;
  # Unique id for the current lane-intent maneuver (resets blinker / auto-record).
  maneuverId @3 :Text;
  # Fork / ramp coordinates (WGS84). Manual match and auto-record use these, not the car.
  hasManeuverLocation @4 :Bool;
  maneuverLatitude @5 :Float64;
  maneuverLongitude @6 :Float64;
  # Approach heading into the fork (degrees clockwise from north).
  approachHeadingDeg @7 :Float32;
  # Continuous motorway/expressway length before the maneuver (0 = unknown).
  # Arrow start on motorway is min(1000, this) when > 0.
  motorwaySegmentLengthM @8 :Float32;
}

struct FrogPilotCarParams @0xf35cc4560bbf6ec2 {
	openpilotLongitudinalControlDisabled @0 :Bool;
}

struct FrogPilotCarState @0xda96579883444c35 {
	alwaysOnLateralAllowed @0 :Bool;
	alwaysOnLateralEnabled @1 :Bool;
	brakeLights @2 :Bool;
	pauseLateral @3 :Bool;
	pauseLongitudinal @4 :Bool;
}

struct CustomReserved4 @0x80ae746ee2596b11 {
}

struct CustomReserved5 @0xa5cd762cd951a455 {
}

struct CustomReserved6 @0xf98d843bfd7004a3 {
}

struct CustomReserved7 @0xb86e6369214c01c8 {
}

struct CustomReserved8 @0xf416ec09499d9d19 {
}

struct CustomReserved9 @0xa1680744031fdb2d {
}

struct CustomReserved10 @0xcb9fd56c7057593a {
}

struct CustomReserved11 @0xc2243c65e0340384 {
}

struct CustomReserved12 @0x9ccdc8676701b412 {
}

struct CustomReserved13 @0xcd96dafb67a082d0 {
}

struct CustomReserved14 @0xb057204d7deadf3f {
}

struct CustomReserved15 @0xbd443b539493bc68 {
}

struct CustomReserved16 @0xfc6241ed8877b611 {
}

struct CustomReserved17 @0xa30662f84033036c {
}

struct CustomReserved18 @0xc86a3d38d13eb3ef {
}

struct CustomReserved19 @0xa4f1eb3323f5f582 {
}
