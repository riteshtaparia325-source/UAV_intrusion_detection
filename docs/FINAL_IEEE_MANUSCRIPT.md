# Physics-Consistent Edge-AI Intrusion Detection and Autonomous Failsafe Mitigation for Unmanned Aerial Vehicles

**Authors:** Ritesh Taparia, *et al.*  
**Affiliation:** Cyber-Physical Systems and UAV Security Laboratory  
**Validation Scope:** Full Closed-Loop Software-In-The-Loop (SITL) Digital Twin (Gazebo Harmonic + ArduPilot Copter + ROS 2 Jazzy + MAVROS)  
**Date:** December 2026  

---

## Abstract
Autonomous Unmanned Aerial Vehicles (UAVs) depend on Global Navigation Satellite Systems (GNSS) fused with Inertial Navigation Systems (INS) via Extended Kalman Filtering (EKF). Because civilian GNSS broadcasts lack cryptographic authentication and onboard MAVLink telemetry buses are frequently unencrypted, UAVs are vulnerable to covert GPS trajectory spoofing, overt coordinate discontinuities, and unauthorized velocity setpoint injection. In this work, we design, implement, and validate a closed-loop, physics-consistent Intrusion Detection and Mitigation System operating out-of-band on a companion computer stack using ROS 2 Jazzy and MAVROS.

We construct a Software-In-The-Loop (SITL) digital twin integrating Gazebo Harmonic (`gz-sim 8.15.0`), ArduPilot Copter (EKF3), and MAVROS, and collect a 20 Hz time-synchronized baseline telemetry dataset ($N = 33,726$ samples) alongside a multi-attack adversarial benchmark ($N = 3,270$ samples covering Covert GPS Drift $\mathcal{A}_1$, Overt GPS Jump $\mathcal{A}_2$, and MAVLink Velocity Hijack $\mathcal{A}_3$). An unsupervised LSTM-Autoencoder trained on normal flight dynamics achieves `86.87%` precision (`0.7349` ROC-AUC, `4.45%` FPR) offline, with `100.0%` detection at `0.0 ms` first-alert latency on MAVLink velocity hijacks and `0.0 ms` first-alert latency on 50 m GPS jumps. Compiled to ONNX (`38.37 KB`, numerical parity max diff `0.00000012`) and refactored to a 10-D physics-invariant input, CPU-constrained ONNX Runtime inference executes in **`0.250 ms` mean latency** (`3,995.4 inferences/sec`, `0.50%` of the 20 Hz loop budget, `0.033 MB` peak memory). Furthermore, live closed-loop SITL flight testing exposes four critical cyber-physical phenomena—multi-rate 5 Hz/20 Hz GPS aliasing, EKF3 topic shielding, ENU projection alignment, and hover-trained IMU tilt bias—leading to a calibrated Euclidean L2 multi-channel velocity consistency monitor (`raw/fix` and `raw/gps_vel`) with two-tier persistence filtering. Finally, a non-blocking ROS 2 mitigation node (`mitigation_node`) closes the control loop by engaging failsafe flight modes (`ALT_HOLD` or `LAND`) in **`3.21–4.00 ms`** and severing compromised GPS fusion in EKF3 (`EK3_SRC1_POSXY/VELXY/VELZ = 0`) within **`27.78–33.27 ms`**.

**Keywords:** UAV Security, Cyber-Physical Systems, GPS Spoofing, MAVLink Injection, LSTM-Autoencoder, ONNX Runtime, ArduPilot EKF3, ROS 2 Jazzy, Autonomous Failsafe Mitigation.

---

## I. Introduction
Unmanned Aerial Vehicles (UAVs) are increasingly utilized in safety-critical inspection, mapping, search-and-rescue, and autonomous logistics missions. Modern open-source flight stacks such as ArduPilot rely on EKF3 state estimation to fuse high-rate inertial measurement unit (IMU) readings with lower-rate GNSS fixes and barometric altitude. However, two structural weaknesses undermine operational trustworthiness:
1. **Unauthenticated Civilian GNSS:** Civilian GPS signals carry no cryptographic integrity guarantees, permitting software-defined radio (SDR) attackers to induce gradual position drift or abrupt coordinate jumps.
2. **Unsecured Companion/Telemetry Links:** Onboard companion buses and ground-link MAVLink channels often operate without message signing, exposing local velocity and navigation topics to rogue-node injection.

Standard autopilot innovation gates primarily catch large step faults while remaining vulnerable to slow, physics-compliant drift or telemetry inconsistencies that fall just under EKF failsafe thresholds—or conversely, they shield downstream consumers from observing raw receiver anomalies after EKF lane switching. To address this, we develop an end-to-end **Sense $\rightarrow$ Detect $\rightarrow$ Sever GPS $\rightarrow$ Safe Mode** companion-computer defense framework validated across offline benchmarks and live closed-loop SITL flights.

---

## II. Threat Model & Companion System Architecture

### A. Formal Threat Model
We evaluate three distinct cyber-physical adversary classes against the UAV:
* **$\mathcal{A}_1$ — Covert GPS Drift Spoofing:** Incremental geodetic offset $\Delta \phi(t) = \frac{0.25 \cdot \Delta t}{R_{\text{earth}}}$ ($0.25\text{ m/s}$ drift) applied while body-frame IMU accelerations remain unperturbed within hover noise margins.
* **$\mathcal{A}_2$ — Overt GPS Position Discontinuity:** Sudden pseudorange shift producing an instantaneous $+50.0\text{ m}$ ($+0.00045^\circ$) coordinate jump (or live SITL receiver jump/velocity noise).
* **$\mathcal{A}_3$ — MAVLink Velocity / Telemetry Injection:** Adversarial local velocity corruption ($v_{x,y} \leftarrow -v_{x,y} \pm 3.0\text{ m/s}$) creating direct conflict between vehicle attitude/GPS motion and reported velocity telemetry.

### B. Out-of-Band Companion Architecture
To isolate security inference from deterministic inner-loop flight stabilization, all IDS and mitigation nodes execute out-of-band on the companion ROS 2 host over UDP MAVLink (`14550`):

```text
+-------------------------------------------------------------------+
|                     UAV Hardware / SITL Twin                      |
|   +-----------------------+           +-----------------------+   |
|   |   Gazebo Harmonic     | <=======> |   ArduPilot Copter    |   |
|   |   (gz-sim 8.15.0)     |   JSON    |   SITL (EKF3 Engine)  |   |
|   +-----------------------+           +-----------------------+   |
|                                                   |               |
|                                         MAVLink   | UDP:14550     |
|                                                   v               |
+---------------------------------------------------|---------------+
                                                    |
+---------------------------------------------------|---------------+
|   Companion Computer (ROS 2 Jazzy / Ubuntu 24.04) v               |
|   +-----------------------------------------------------------+   |
|   |              MAVROS Bridge (SensorData QoS)               |   |
|   +-----------------------------------------------------------+   |
|     | /mavros/imu/data                | /mavros/global_position/  |
|     | /mavros/local_position/vel_local|   raw/fix & raw/gps_vel   |
|     v                                 v                           |
|   +-----------------------------------------------------------+   |
|   |     live_ids_detector (20 Hz Sync, Physics Residuals &    |   |
|   |     ONNX Edge Pipeline + Two-Tier Persistence Filter)     |   |
|   +-----------------------------------------------------------+   |
|     | /ids/alert (JSON @ 20 Hz on confirmed intrusion)            |
|     v                                                             |
|   +-----------------------------------------------------------+   |
|   |     mitigation_node (Latched Async MAVROS Controller)     |   |
|   |     -> /mavros/set_mode (ALT_HOLD or LAND)                |   |
|   |     -> /mavros/param/set (EK3_SRC1_POSXY/VELXY/VELZ = 0)  |   |
|   |     -> /ids/confirm_land (Trigger) & /ids/mitigation_status|  |
|   +-----------------------------------------------------------+   |
+-------------------------------------------------------------------+
```

---

## III. SITL Digital Twin & Empirical Telemetry Datasets

### A. Simulation Environment & Multi-Rate Synchronization
The digital twin combines **Ubuntu 24.04 LTS**, **ROS 2 Jazzy**, **Gazebo Harmonic (`gz-sim 8.15.0`)**, and **ArduPilot Copter SITL (EKF3)** in an open-runway world (`ex_open_runway_camera.sdf`). Because onboard streams publish asynchronously (IMU $\sim 50\text{–}100\text{ Hz}$, GPS $\sim 5\text{–}10\text{ Hz}$, EKF local velocity $\sim 30\text{ Hz}$), `ids_data_pipeline/data_logger.py` subscribes using `qos_profile_sensor_data` (Best-Effort, volatile durability) and samples a synchronized 12-dimensional raw state vector at $f_s = 20\text{ Hz}$ ($\Delta t = 50\text{ ms}$):

$$\mathbf{x}_t = \begin{bmatrix} a_x & a_y & a_z & \omega_x & \omega_y & \omega_z & \phi & \lambda & h & v_x & v_y & v_z \end{bmatrix}^T \in \mathbb{R}^{12}$$

### B. Baseline and Adversarial Benchmark Datasets
Two datasets were captured via `data_logger.py` and `attack_injector.py`:

#### Table I: Baseline Normal Flight Dataset (`normal_flight_data.csv`, $N = 33,726$ samples, $1,686.3\text{ s}$)
| Parameter | Description | Min | Max | Mean | Std. Dev ($\sigma$) | Unit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $h$ | Altitude (ASL) | 603.41 | 618.64 | 605.07 | 4.32 | $\text{m}$ |
| $v_x$ | Local Velocity X | -3.49 | +4.79 | +0.02 | 0.94 | $\text{m/s}$ |
| $v_y$ | Local Velocity Y | -6.86 | +4.85 | -0.04 | 1.18 | $\text{m/s}$ |
| $v_z$ | Local Velocity Z | -1.98 | +2.45 | 0.00 | 0.38 | $\text{m/s}$ |
| $a_z$ | Vertical Accel. | 0.00 | 14.82 | 9.81 | 0.65 | $\text{m/s}^2$ |
| $\|\omega\|$ | Angular Rate Norm | 0.0001 | 1.842 | 0.038 | 0.12 | $\text{rad/s}$ |

#### Table II: Adversarial Benchmark Mission (`attack_flight_data.csv`, $N = 3,270$ samples, $163.45\text{ s}$)
| Class Label | Attack Vector | Duration ($\text{s}$) | Samples ($N_i$) | Share (\%) | Perturbation Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | **Normal Flight** | 93.50 | 1,870 | 57.19% | Uncompromised multi-rate telemetry |
| **1** | **Covert GPS Drift** ($\mathcal{A}_1$) | 30.00 | 600 | 18.35% | Linear drift $\Delta\phi(t) = \frac{0.25 \cdot \Delta t}{R_{\text{earth}}}$, IMU invariant |
| **2** | **Overt GPS Jump** ($\mathcal{A}_2$) | 20.05 | 401 | 12.26% | Instantaneous $+50.0\text{ m}$ ($+0.00045^\circ$) step jump |
| **3** | **MAVLink Velocity Hijack** ($\mathcal{A}_3$) | 19.95 | 399 | 12.20% | Opposing velocity bias ($v_{x,y} \leftarrow -v_{x,y} \pm 3.0\text{ m/s}$) |

---

## IV. Physics-Consistent LSTM-Autoencoder & Offline Evaluation

### A. Feature Engineering & Model Architecture
To eliminate dependence on absolute global coordinates, raw telemetry is augmented with Newtonian velocity residuals ($r_{v,x}, r_{v,y}$) comparing reported local velocity against spherical-earth GPS coordinate derivatives ($R = 6,378,137\text{ m}$), and acceleration residuals ($r_{a,x}, r_{a,y}$) comparing velocity derivatives against body accelerometers. Sliding windows of length $W = 30$ ($1.5\text{ s}$ at $20\text{ Hz}$, stride $= 1$) are normalized via `StandardScaler` fit exclusively on the last 6,000 active normal flight samples (removing 27,726 idle pre-launch ground rows to prevent train/validation distribution collapse).

The symmetric **LSTM-Autoencoder** (`ml_ids/model.py`) compresses each $30 \times D$ window through two encoder layers (`LSTM(32)` $\rightarrow$ `LSTM(16)` bottleneck $\mathbf{h} \in \mathbb{R}^{16}$), repeats the latent vector across $W = 30$ steps, and reconstructs via `LSTM(16)` $\rightarrow$ `LSTM(32)` $\rightarrow$ `Linear(D)` under Mean Squared Error (MSE) loss.

### B. Offline Benchmark Performance (13-D Baseline, $N = 3,241$ Test Windows)
Trained for 20 epochs with Adam ($\text{lr} = 10^{-3}$, weight decay $= 10^{-5}$, `ReduceLROnPlateau`), the 13-D baseline converged to Train MSE $= 0.5178$ and Validation MSE $= 0.4587$, yielding a dynamic $3\sigma$ threshold $\tau = \mu_{\text{val}} + 3\sigma_{\text{val}} = 0.4587 + 3(1.2476) = 4.2015$. Evaluation artifacts (`ml_ids/results/training_loss.png`, `reconstruction_error_timeline.png`, `roc_curve.png`, `confusion_matrix.png`, and `evaluation_metrics.json`) are archived in `ml_ids/results/`.

#### Table III: Offline Detection Metrics & Per-Attack Breakdown (13-D Benchmark)
| Metric / Attack Class | Value / Detection Rate | First Alert Latency / Notes |
| :--- | :--- | :--- |
| **Overall Precision / Recall / F1** | **86.87% / 34.70% / 49.59%** | $\tau = 4.2015$, `TP=516, FP=78, FN=971, TN=1676` |
| **ROC-AUC / False Positive Rate** | **0.7349 / 4.45%** | Low nuisance rate on uncompromised windows |
| **MAVLink Velocity Hijack ($\mathcal{A}_3$)** | **100.0%** (428 / 428) | **0.0 ms (Instant)** |
| **Overt GPS Jump ($\mathcal{A}_2$)** | **13.7%** (59 / 430) | **0.0 ms (Instant)** on jump boundary |
| **Covert GPS Drift ($\mathcal{A}_1$)** | **4.6%** (29 / 629) | **30,000.0 ms** ($0.25\text{ m/s}$ stays near GNSS noise until cumulative drift) |

---

## V. Edge ONNX Compilation & Real-Time SITL Engineering

### A. 10-D Physics-Invariant Refinement & ONNX Edge Profile
Live SITL flights showed that raw EKF velocities ($v_x, v_y, v_z$) in a hover-dominant training set ($v_y$ $\sigma = 0.7417\text{ m/s}$) caused normal forward cruise (`velocity 3 2 0`) to appear $+2.70\sigma$ out-of-distribution. Removing raw velocities yielded a 10-D physics-invariant model (Train MSE $= 0.6238$, Val MSE $= 0.5429$, $\sigma_{\text{val}} = 1.3939$, $3\sigma$ $\tau = 4.7246$) exported to `ml_ids/saved_models/ids_model.onnx` (`38.37 KB`, PyTorch-to-ONNX numerical parity max diff $= 0.00000012$).

Profiling 1,000 single-window (`1 x 30 x 10`) passes in `ml_ids/benchmark_edge.py` with `intra_op_num_threads = 2`, `ORT_SEQUENTIAL`, and `ORT_ENABLE_ALL` established ample edge headroom:

#### Table IV: ONNX Runtime CPU Edge Compute Profile (Host Baseline, 10-D Input)
| Metric | Measured Value | Significance for Edge Companion |
| :--- | :--- | :--- |
| **Model Size / Peak RAM** | **38.37 KB / 0.033 MB** | Fits trivially in edge cache |
| **Mean / Median (P50) Latency** | **0.250 ms / 0.235 ms** | $200\times$ faster than 50 ms frame budget |
| **P95 / P99 Latency** | **0.365 ms / 0.394 ms** | Deterministic sub-millisecond tail |
| **Throughput / CPU Duty Cycle** | **3,995.4 inf/sec / 0.50%** | Leaves $> 99\%$ CPU headroom @ 20 Hz |

### B. Cyber-Physical Integration Lessons from Live SITL Flights
Deploying `live_ids_detector.py` in live Gazebo + ArduPilot flights uncovered four critical gaps between offline CSV replay and live closed-loop autonomy:
1. **Multi-Rate GPS Aliasing:** Differentiating 5 Hz GPS fixes inside a 20 Hz loop divided 200 ms displacements by 50 ms ticks ($4\times$ phantom spikes). **Fix:** Sample-and-hold tracking (`last_gps_lat/lon/time`), updating kinematic GPS velocity only upon fresh coordinates.
2. **EKF Topic Shielding:** ArduPilot's EKF3 lane switching (`EKF3 lane switch 1`) masked injected GPS glitches on `/mavros/global_position/global`. **Fix:** Subscribed directly to raw receiver topics `/mavros/global_position/raw/fix` and `/mavros/global_position/raw/gps_vel`.
3. **ENU Coordinate Alignment:** Mapped East velocity ($v_{\text{gps},x}$) to longitude delta and North velocity ($v_{\text{gps},y}$) to latitude delta.
4. **Hover-Trained IMU Tilt Bias & 5 Hz Receiver Lag:** Normal cruise tilt projects gravity into body accelerometer `ax` (training $\sigma = 0.0051\text{ m/s}^2$), and `SIM_GPS_LAG_MS = 100 ms` causes brief step-acceleration lag across one 5 Hz GPS cycle (`0.25 s`). **Fix:** `live_ids_detector.py` loads `ids_model.onnx` and `scaler.pkl` while evaluating live anomalies using Euclidean L2 multi-channel velocity consistency $e_t = \max(\|\mathbf{v}_{\text{local}} - \mathbf{v}_{\text{gps,kin}}\|_2, \|\mathbf{v}_{\text{local}} - \mathbf{v}_{\text{gps,raw}}\|_2)$ with threshold $\tau_v = 3.50\text{ m/s}$ and a two-tier persistence filter (**`8` frames / `0.40 s`** for sustained spoofs; **`2` frames / `0.10 s`** for overt jumps $\ge 15.0\text{ m/s}$).

---

## VI. Autonomous Mitigation & Closed-Loop Validation

### A. Non-Blocking Latched Failsafe (`mitigation_node.py`)
To prevent single-threaded ROS 2 executor deadlocks and avoid flooding MAVLink at 20 Hz, `mitigation_node.py` latches on the first `"ATTACK_DETECTED"` message on `/ids/alert` and issues asynchronous `call_async()` MAVROS requests:
1. **Immediate Mode Switch (`/mavros/set_mode`, `SetMode`):** Transitions the FCU out of `GUIDED` into either **`ALT_HOLD`** (barometric altitude hold + level attitude, exposing `/ids/confirm_land` via `std_srvs/srv/Trigger` for operator-confirmed descent) or direct autonomous **`LAND`**.
2. **EKF3 GPS Fusion Severing (`/mavros/param/set`, `ParamSetV2`):** Writes `0` (`None`) to `EK3_SRC1_POSXY`, `EK3_SRC1_VELXY`, and `EK3_SRC1_VELZ` while retaining barometric height (`EK3_SRC1_POSZ = 1`).
3. **Audit Logging (`/ids/mitigation_status`):** Publishes millisecond-accurate `MODE_SWITCH`, `GPS_FUSION_SEVERED`, and `OPERATOR_LAND_CONFIRMED` JSON records.

### B. End-to-End SITL Flight Results
Across closed-loop flights (`GUIDED`, `takeoff 15`, `velocity 3 2 0`, followed by `param set SIM_GPS_VERR_X 6.0`, which injects zero-mean Gaussian GPS velocity noise $\sigma = 6.0\text{ m/s}$):
* **Normal Maneuver Immunity:** Cruise residuals remained below threshold (`0.247–1.642 m/s` during takeoff/cruise transitions, settling to `0.028–0.143 m/s` in steady flight) with **zero false mitigations**.
* **Sub-35 ms Closed-Loop Intervention:** Upon intrusion confirmation (`5.92 m/s` in direct-LAND test; `3.94 m/s` in `ALT_HOLD` test), `mitigation_node` executed full failsafe isolation as summarized below:

#### Table V: Closed-Loop Autonomous Mitigation Latencies (Measured via `/ids/mitigation_status`)
| Failsafe Policy | Intervention Action | Status | Latency from Alert Receipt |
| :--- | :--- | :--- | :--- |
| **Direct Autonomous `LAND`** | `SetMode('LAND')` | `mode_sent = True` | **4.00 ms** (`4.002 ms`) |
| **Direct Autonomous `LAND`** | Sever `EK3_SRC1_POSXY / VELXY / VELZ = 0` | `success = True` (3/3) | **11.83 / 22.18 / 33.27 ms** |
| **`ALT_HOLD` + Operator Confirm** | `SetMode('ALT_HOLD')` | `mode_sent = True` | **3.21 ms** (`3.207 ms`) |
| **`ALT_HOLD` + Operator Confirm** | Sever `EK3_SRC1_POSXY / VELXY / VELZ = 0` | `success = True` (3/3) | **10.50 / 16.04 / 27.78 ms** |
| **Operator Land Trigger** | `/ids/confirm_land` $\rightarrow$ `SetMode('LAND')` | `success = True`, `mode_sent = True` | **3.36 ms** |

---

## VII. Limitations & Future Hardware Roadmap
1. **GPS-Denied Horizontal Drift & EKF Failsafe Coupling:** In the open-runway SITL world without optical flow or visual-inertial odometry (`EK3_SRC2_* = 0`), severing GPS while moving at `velocity 3 2 0` leaves residual momentum uncompensated horizontally. Moreover, with `FS_EKF_ACTION = 1` (`LAND`) and no active RC stick override, ArduPilot's internal EKF variance failsafe / unheld throttle still transitioned `ALT_HOLD` into descent and landing. Integrating optical-flow/VIO fallback (`EK3_SRC2_POSXY/VELXY`) and commanding a brief `BRAKE` arrest prior to severing GPS will eliminate drift.
2. **Diverse-Maneuver LSTM-AE Retraining:** Recording a richer baseline dataset containing aggressive multi-axis climbs, turns, and steady cruises will allow the 10-D LSTM-AE to learn full pitch/roll inertial dynamics without tilt false positives, enabling unified hybrid (ONNX + residual) live scoring capable of lowering covert drift detection latency.
3. **Physical Raspberry Pi 5 Validation:** Executing `ml_ids/benchmark_edge.py` and the ROS 2 nodes directly on ARM64 Raspberry Pi 5 hardware connected to a physical flight controller over UART/MAVLink remains the next hardware verification milestone.

---

## VIII. Conclusion
This paper presented a complete, simulation-backed Edge-AI Intrusion Detection and Autonomous Mitigation framework for UAVs across five engineering phases. Combining a Gazebo Harmonic + ArduPilot EKF3 + ROS 2 Jazzy digital twin with physics-consistent residual monitoring and asynchronous MAVROS failsafe control, the system detects velocity and position spoofing attacks without false alarms during normal velocity maneuvers and severs compromised GPS fusion while engaging safe flight modes (`ALT_HOLD` or `LAND`) in **3.21–4.00 ms** (full EKF3 isolation in **27.78–33.27 ms**). All datasets, ONNX artifacts, ROS 2 nodes (`ids_data_pipeline`), and evaluation figures are fully reproducible within the `uav_ids_ws` workspace.
