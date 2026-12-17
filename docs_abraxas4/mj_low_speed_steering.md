# 저속 코너 곡률 변화율(jerk) 제한: `LOW_SPEED_MAX_LAT_JERK` 8.0 → 12.0

- 적용: 방법 A (`LOW_SPEED_MAX_LAT_JERK`만 8.0 → 12.0)
- 파일: `openpilot/selfdrive/controls/lib/drive_helpers.py`
- 기준 로그: `000003ee`
- 그림: 자전거 모델로 계산한 궤적·곡률 (12.2 km/h, 경로 추종 시작 시 목표 곡률 0.280으로 계단 입력, 코너 끝에서 직진 복귀)

![저속 코너 곡률 변화율 제한 비교](images/mj_low_speed_jerk_limit.svg)

## 1. 무엇이 바뀌나

- 경로 추종이 켜진 뒤 목표 곡률까지 **감아 올리는 속도**가 빨라짐
- 경로 추종을 **언제 시작하는지**(`PATH_NEAR_TURN_MIN`)는 그대로 → 뒷바퀴 보호 동작 유지
- 30 km/h 이하: 8.0 → 12.0 m/s³
- 30~80 km/h: 직선 보간이라 같이 올라감
- 80 km/h 이상: 6.0 m/s³ 그대로

## 2. 파라미터 표

| 파라미터 | 파일 | 이전 | 이후 | 역할 |
|---|---|---|---|---|
| `PATH_NEAR_TURN_MIN` | `drive_helpers.py` | 0.08 | 0.08 (변경 없음) | 4 m 앞 경로 곡률 `\|k_near\| ≥ 0.08`일 때만 경로 추종 시작. 15 m 앞 UI 커브를 보고 일찍 꺾어 뒷바퀴가 안쪽 코너에 닿는 것을 막음 |
| `LOW_SPEED_MAX_LAT_JERK` | `drive_helpers.py` | 8.0 m/s³ | **12.0 m/s³** | 30 km/h 이하 횡저크 상한. 곡률을 얼마나 빨리 올릴 수 있는지 결정 |
| `MAX_LATERAL_JERK` | `drive_helpers.py` | 5.0 m/s³ | 5.0 m/s³ (변경 없음) | EU 기준 횡저크. 고속 상한의 기준값 |
| `HIGH_SPEED_LIMIT_SCALE` | `drive_helpers.py` | 1.20 | 1.20 (변경 없음) | 80 km/h 이상 상한 = 기준값 × 1.20 (저크 5.0 → 6.0 m/s³, 횡가속 3.0 → 3.6 m/s²) |
| `V_LIMIT_LOW` | `drive_helpers.py` | 30 km/h | 30 km/h (변경 없음) | 이 속도 이하는 저속 상한 그대로 |
| `V_LIMIT_HIGH` | `drive_helpers.py` | 80 km/h | 80 km/h (변경 없음) | 이 속도 이상은 고속 상한 그대로. 30~80 km/h는 직선 보간 |
| `LOW_SPEED_MAX_LAT_ACCEL` | `drive_helpers.py` | 5.0 m/s² | 5.0 m/s² (변경 없음) | 30 km/h 이하 횡가속 상한. 곡률 크기 상한 (`\|κ\| ≤ a / v²`) |
| `LOW_SPEED_MAX_CURVATURE` | `drive_helpers.py` | 0.35 | 0.35 (변경 없음) | 30 km/h 이하 최대 곡률 (반경 약 2.9 m) |

## 3. 계산식

```text
t = clip((v - V_LIMIT_LOW) / (V_LIMIT_HIGH - V_LIMIT_LOW), 0, 1)
scheduled_lat_jerk_limit(v) = LOW_SPEED_MAX_LAT_JERK * (1 - t) + MAX_LATERAL_JERK * HIGH_SPEED_LIMIT_SCALE * t

max_curvature_rate = scheduled_lat_jerk_limit(v) / v^2      (v는 최소 1.0 m/s)
Δκ_max = max_curvature_rate * 0.01                          (제어 주기 DT_CTRL = 10 ms)
```

- `clip_curvature()`가 매 10 ms마다 목표 곡률을 이전 곡률 ± `Δκ_max` 안으로 자름

## 4. 속도별 변화율 상한

| 속도 | 이전 (8.0) | 이후 (12.0) |
|---|---|---|
| ≤ 30 km/h | 8.0 m/s³ | 12.0 m/s³ |
| 40 km/h | 7.6 m/s³ | 10.8 m/s³ |
| 50 km/h | 7.2 m/s³ | 9.6 m/s³ |
| 60 km/h | 6.8 m/s³ | 8.4 m/s³ |
| 70 km/h | 6.4 m/s³ | 7.2 m/s³ |
| ≥ 80 km/h | 6.0 m/s³ | 6.0 m/s³ (변화 없음) |

## 5. 목표 곡률까지 올리는 시간·거리 (곡률 0에서 시작)

| 속도 | 목표 곡률 | 8.0: 시간 | 8.0: 거리 | 12.0: 시간 | 12.0: 거리 |
|---|---|---|---|---|---|
| 12.2 km/h | 0.280 | 0.40 s (40프레임) | 1.36 m | 0.27 s (27프레임) | 0.91 m |
| 20 km/h | 0.150 | 0.58 s (58프레임) | 3.22 m | 0.39 s (39프레임) | 2.14 m |
| 30 km/h | 0.072 | 0.63 s (62프레임) | 5.21 m | 0.42 s (42프레임) | 3.47 m |

- 시간은 `목표 곡률 / (jerk / v²)`로 계산한 이론값. 실제로는 목표 곡률이 계속 바뀜

## 6. 로그 근거 (`000003ee`)

- 변화율(jerk) 제한에 걸린 프레임: 1,297프레임 (약 13초)
- 횡가속 상한(`LOW_SPEED_MAX_LAT_ACCEL`)에 걸린 프레임: 0
- 최대 곡률 상한(`LOW_SPEED_MAX_CURVATURE`)에 걸린 프레임: 0
- 세그먼트 1, 77.9초, 12.2 km/h 코너 사례: 목표 곡률 0.280까지 올라가는 동안 변화율 제한이 걸림
- 결론: 저속 코너에서 조향을 늦추는 것은 곡률 크기 상한이 아니라 변화율 제한 → 변화율 상한을 올리는 것이 1순위

## 7. 확인할 점

- 직진·완만한 구간에서도 저속 변화율 상한이 같이 올라가므로 핸들 반응이 조금 빨라질 수 있음
- 현대 안전 토크 상한(`STEER_MAX` 384)과 토크 레이트 제한은 그대로
