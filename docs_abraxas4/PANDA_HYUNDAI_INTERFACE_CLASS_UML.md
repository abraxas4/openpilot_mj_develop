# 현대차 저속 Engage ? 실제 클래스

## 기준

- `opendbc_repo/opendbc/car/hyundai/carstate.py`의 `CarState`
- `openpilot/selfdrive/selfdrived/selfdrived.py`의 `SelfdriveD`
- 별도 fault-gate 클래스, `ICarStateProvider`, `IEventEvaluator`, `SafetySnapshot`은 없음

## Class Diagram (Mermaid)

```mermaid
classDiagram
  direction TB

  class CarState {
    +cruise_buttons deque
    +main_buttons deque
    +gear_msg_canfd string
    +accelerator_msg_canfd string
    +cluster_speed float
    +update(can_parsers) CarState
  }

  class SelfdriveD {
    +mismatch_counter int
    +slow_speed_engage bool
    +hyundai_controls_blocked_frames int
  }

  class EventName {
    <<enumeration>>
    pedalPressed
    controlsMismatch
    steerOverride
  }

  CarState --> SelfdriveD : carState
  SelfdriveD --> EventName : emits
```

## 가드

- Hyundai + `SlowSpeedEngage` + `vEgo < 8.33` + fault가 `interruptRateCan2`만 있을 때
- `hyundai_controls_blocked_frames`가 0.7초 미만이면 카운터를 올리지 않음
- safety mismatch와 `safetyRxChecksInvalid`는 그대로 `controlsMismatch`

## 언제 보나

- `controlsMismatch`가 어떤 필드에서 나는지 볼 때
- 다이어그램 이름이 코드 클래스와 같은지 확인할 때
