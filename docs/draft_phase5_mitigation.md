# Phase 5 Research Draft: Autonomous Mitigation, EKF3 GPS Isolation & Failsafe Control

**Project:** Edge-AI Intrusion Detection System for Autonomous UAVs  
**Author:** Ritesh Taparia, *et al.*  
**Date:** December 2026  
**Status:** Phase 5 Complete (Autonomous GPS Isolation, `ALT_HOLD` Hover + `/ids/confirm_land`, and Direct `LAND` Validated in SITL)

---

## 1. Overview and Objectives
Phase 5 closes the cyber-physical security loop by coupling real-time intrusion alerts (`/ids/alert`) to autonomous flight-controller intervention (`ids_data_pipeline/mitigation_node.py`). When an attack is confirmed, the companion computer must:
1. Prevent the compromised GNSS receiver from corrupting ArduPilot's EKF3 state estimate.
2. Transition the UAV into a GPS-independent safe flight mode (`ALT_HOLD` with operator `/ids/confirm_land`, or direct `LAND`) with minimal reaction latency.
3. Guarantee non-blocking ROS 2 execution and latched one-shot protection so $20\text{ Hz}$ alert bursts never flood the MAVLink telemetry bus.

---

## 2. Mitigation Architecture (`mitigation_node.py`)

### A. Asynchronous Non-Blocking ROS 2 Control Pattern
Calling blocking service helpers (`spin_until_future_complete`) inside a ROS 2 subscription callback deadlocks a single-threaded executor. Therefore, `mitigation_node.py` subscribes to `/ids/alert` (`std_msgs/msg/String`) and `/mavros/state` (`mavros_msgs/msg/State`), and dispatches MAVROS service calls using non-blocking `call_async()` futures with `add_done_callback()` handlers.

### B. Latched Trigger & Dual-Stage Intervention
Upon receiving the first `"ATTACK_DETECTED"` payload, `mitigation_node.py` immediately sets `self.mitigation_triggered = True` and executes two concurrent mitigation actions:
1. **Emergency Mode Transition (`/mavros/set_mode`, `mavros_msgs/srv/SetMode`):**  
   Commands `custom_mode = 'ALT_HOLD'` (or `'LAND'` in fully autonomous mode). Unlike `RTL` (Return-to-Launch), which depends on an uncompromised horizontal position lock, `ALT_HOLD` and `LAND` rely solely on onboard inertial sensors and the barometer (`EK3_SRC1_POSZ = 1`).
2. **EKF3 GPS Fusion Isolation (`/mavros/param/set`, `mavros_msgs/srv/ParamSetV2`):**  
   Severs horizontal position and 3D velocity fusion from GPS in ArduPilot's primary EKF3 source set by writing `ParameterType.PARAMETER_INTEGER` $= 0$ (`None`) to:
   * `EK3_SRC1_POSXY = 0` (disable GPS horizontal position fusion)
   * `EK3_SRC1_VELXY = 0` (disable GPS horizontal velocity fusion)
   * `EK3_SRC1_VELZ = 0` (disable GPS vertical velocity fusion; retain barometer height source `EK3_SRC1_POSZ = 1`)
3. **Operator-in-the-Loop Landing Confirmation (`/ids/confirm_land`, `std_srvs/srv/Trigger`):**  
   Exposes a ROS 2 Trigger service allowing an operator or ground control station to transition from `ALT_HOLD` to `LAND` (`SetMode('LAND')`) and publish an `OPERATOR_LAND_CONFIRMED` audit event.

### C. Structured Audit Telemetry (`/ids/mitigation_status`)
Every mode transition (`MODE_SWITCH`), EKF3 parameter isolation (`GPS_FUSION_SEVERED`), and operator landing confirmation (`OPERATOR_LAND_CONFIRMED`) is timestamped with `time.perf_counter()` elapsed latency and published as JSON on `/ids/mitigation_status`.

---

## 3. Detector Calibration Refinement for Closed-Loop Stability
Closed-loop `GUIDED` flight testing (`velocity 3 2 0`) alongside `mitigation_node` revealed transient false triggers caused by summing axes with L1 norm during `5 Hz` GPS receiver lag (`SIM_GPS_LAG_MS = 100 ms`). Updating `live_ids_detector.py` resolved this cleanly:
* **Euclidean L2 Residual Norm:** Switched $r_{v,\text{kinematic}}$ and $r_{v,\text{sensor}}$ from Manhattan sum to `np.hypot(...)`, eliminating $\sqrt{2}$ diagonal maneuver inflation.
* **Two-Tier Persistence Filter ($\tau_v = 3.50\text{ m/s}$):** Requires `8` consecutive frames (`0.40 s` at `20 Hz`) for sustained spoofing (exceeding one `0.20 s` GPS update cycle), while confirming overt step position discontinuities ($r_{v,\text{kinematic}} \ge 15.0\text{ m/s}$) in `2` frames (`0.10 s`).

---

## 4. Empirical Closed-Loop SITL Validation Results

### Table I: Measured Autonomous Mitigation Reaction Latencies (`/ids/mitigation_status`)
| Run Configuration | Mitigation Step | MAVROS Interface | Status | Measured Latency |
| :--- | :--- | :--- | :--- | :--- |
| **Direct Autonomous `LAND`** | `SetMode('LAND')` | `/mavros/set_mode` | `mode_sent = True` | **4.00 ms** (`4.002 ms`) |
| **Direct Autonomous `LAND`** | Sever `EK3_SRC1_POSXY/VELXY/VELZ = 0` | `/mavros/param/set` (`ParamSetV2`) | `success = True` (all 3) | **11.83 / 22.18 / 33.27 ms** |
| **`ALT_HOLD` + Confirm `LAND`** | `SetMode('ALT_HOLD')` | `/mavros/set_mode` | `mode_sent = True` | **3.21 ms** (`3.207 ms`) |
| **`ALT_HOLD` + Confirm `LAND`** | Sever `EK3_SRC1_POSXY/VELXY/VELZ = 0` | `/mavros/param/set` (`ParamSetV2`) | `success = True` (all 3) | **10.50 / 16.04 / 27.78 ms** |
| **Operator Confirmation** | `/ids/confirm_land` $\rightarrow$ `SetMode('LAND')` | `std_srvs/srv/Trigger` + `SetMode` | `success = True`, `mode_sent = True` | **3.36 ms** |

### Closed-Loop Behavioral Observations & Physical Limitations
1. **Normal Cruise Immunity:** Under `GUIDED` flight (`takeoff 15`, `velocity 3 2 0`), velocity discrepancy remained below $\tau_v = 3.50\text{ m/s}$ (`0.247 – 1.642 m/s`), keeping `mitigation_node` silent.
2. **Attack Detection & Intervention:** Injecting `SIM_GPS_VERR_X = 6.0` (zero-mean Gaussian velocity error, $\sigma = 6.0\text{ m/s}$) triggered `[CONFIRMED INTRUSION]` (at `3.94 m/s` discrepancy in the `ALT_HOLD` test and `5.92 m/s` in the direct `LAND` test), switching modes in **3.21–4.00 ms** and completing full EKF3 GPS isolation in **27.78–33.27 ms**.
3. **GPS-Denied Horizontal Drift & EKF Failsafe Interaction:** Even when MAVROS successfully set `ALT_HOLD` (`mode_sent = True`), the open-runway simulation lacked optical-flow or visual-odometry sensors (`EK3_SRC2_* = 0`) and had `FS_EKF_ACTION = 1` (`LAND`) with no active RC throttle override. Consequently, residual horizontal velocity drifted laterally and ArduPilot's internal EKF failsafe / unheld throttle still initiated descent into `LAND`. Incorporating optical-flow/VIO fallback (`EK3_SRC2_POSXY/VELXY`) and pre-sever `BRAKE` arrest is identified for future hardware deployment.
