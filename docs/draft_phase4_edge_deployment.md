# Phase 4 Research Draft: ONNX Edge Deployment, Real-Time ROS 2 Integration & Live SITL Validation

**Project:** Edge-AI Intrusion Detection System for Autonomous UAVs  
**Author:** Ritesh Taparia, *et al.*  
**Date:** December 2026  
**Status:** Phase 4 Complete (ONNX Compilation, Edge Benchmarking & Live SITL Verification)

---

## 1. Overview and Objectives
Phase 4 transitions the intrusion detection pipeline from offline dataset evaluation into a live, real-time ROS 2 Jazzy node executing alongside ArduPilot SITL, Gazebo Harmonic, and MAVROS. Key objectives include:
1. Compiling the PyTorch LSTM-Autoencoder into a portable ONNX graph (`ids_model.onnx`) for CPU-only companion-computer inference.
2. Profiling single-window inference latency, throughput, CPU duty cycle, and peak memory footprint under edge-constrained threading (`intra_op_num_threads = 2`).
3. Deploying `live_ids_detector` at $20\text{ Hz}$ and resolving real-world multi-rate telemetry, coordinate-frame, and flight-dynamics challenges discovered during live Software-In-The-Loop (SITL) flight testing.

---

## 2. Physics-Invariant Feature Refinement & ONNX Compilation

### A. 10-D Physics-Invariant Model Update
During initial live SITL flights, feeding raw EKF velocities ($v_x, v_y, v_z$) into the 13-D LSTM-AE caused false alarms during normal forward cruise commands (e.g., `velocity 3 2 0`) because the baseline normal training window was hover-dominant ($v_y$ standard deviation $\sigma = 0.7417\text{ m/s}$, placing a $+2.0\text{ m/s}$ cruise at $+2.70\sigma$). To eliminate velocity-magnitude bias and align geodetic projections with ROS ENU conventions ($X$: East via longitude, $Y$: North via latitude), the pipeline was refactored to a 10-D representation:

$$\mathbf{z}_t = \begin{bmatrix} a_x & a_y & a_z & \omega_x & \omega_y & \omega_z & r_{v,x} & r_{v,y} & r_{a,x} & r_{a,y} \end{bmatrix}^T \in \mathbb{R}^{10}$$

Retraining the 10-D LSTM-AE over 20 epochs produced:
* **Final Training MSE:** $0.6238$ (Epoch 20)
* **Best Validation MSE ($\mu_{\text{val}}$):** $0.5429$ (Epoch 19), $\sigma_{\text{val}} = 1.3939$
* **Computed $3\sigma$ Threshold:** $\tau = 4.7246$ (`saved_models/threshold.json`)

### B. ONNX Export & Numerical Parity Verification
Using `ml_ids/export_onnx.py` (`opset_version` fallback to 18 during export, dynamic batch axis, input shape `1 x 30 x 10`), the trained model was serialized to `ml_ids/saved_models/ids_model.onnx` (`38.37 KB`) with external weight data (`ids_model.onnx.data`). Structural validation (`onnx.checker.check_model`) passed, and PyTorch-to-ONNX Runtime (`CPUExecutionProvider`) numerical parity was confirmed:
* **Maximum Absolute Output Difference:** $0.00000012$ ($< 10^{-4}$ tolerance)

---

## 3. Edge Compute Latency & Resource Benchmark

To emulate companion-computer CPU limits (target: Raspberry Pi 5), `ml_ids/benchmark_edge.py` executed 100 warm-up iterations followed by 1,000 timed single-window (`1 x 30 x 10`) inference passes with `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, and `intra_op_num_threads = 2`:

### Table I: ONNX Runtime CPU Edge Performance Profile (Host Baseline, 10-D Input)
| Metric | Measured Value | Real-Time Constraint / Target |
| :--- | :--- | :--- |
| **ONNX Graph Size (`ids_model.onnx`)** | **38.37 KB** | Lightweight edge footprint |
| **Mean Inference Latency** | **0.250 ms** | $\ll 50.0\text{ ms}$ ($20\text{ Hz}$ loop budget) |
| **Median (P50) Latency** | **0.235 ms** | Deterministic frame timing |
| **P95 / P99 Latency** | **0.365 ms / 0.394 ms** | Sub-millisecond tail latency |
| **Sustained Throughput** | **3,995.4 inferences/sec** | $> 199\times$ required $20\text{ Hz}$ rate |
| **CPU Duty Cycle (@ 20 Hz)** | **0.50%** | Leaves $> 99\%$ compute for flight/navigation |
| **Peak Working Memory (`tracemalloc`)** | **0.033 MB** | Negligible RAM overhead |

*(Note: Physical Raspberry Pi 5 hardware benchmarking of `ids_model.onnx` is scheduled for Phase 6.)*

---

## 4. Live ROS 2 Integration & Empirical SITL Engineering Findings

Deploying `ids_data_pipeline/live_ids_detector.py` into the closed-loop Gazebo + ArduPilot SITL + MAVROS stack revealed four critical cyber-physical integration issues that offline CSV evaluation did not expose:

1. **Multi-Rate GPS Saw-Tooth Aliasing (5 Hz vs. 20 Hz):**  
   GPS fixes arrive at $\sim 5\text{ Hz}$ while the detector timer runs at $20\text{ Hz}$. Differentiating consecutive $20\text{ Hz}$ callbacks produced zero displacement for 3 frames followed by a $200\text{ ms}$ jump divided by $\Delta t = 50\text{ ms}$ ($4\times$ phantom velocity spikes). Implementing sample-and-hold tracking (`last_gps_lat`, `last_gps_lon`, `last_gps_time`) eliminated aliasing spikes.

2. **EKF-Filtered vs. Raw Sensor Topic Isolation:**  
   During injected GPS anomalies, ArduPilot's EKF3 executed lane switching (`EKF3 lane switch 1`) and masked anomalies on `/mavros/global_position/global`. Re-targeting subscriptions directly to raw receiver streams—`/mavros/global_position/raw/fix` (`NavSatFix`) and `/mavros/global_position/raw/gps_vel` (`TwistStamped`)—ensured the IDS observes uncompromised ground-truth discrepancies prior to EKF smoothing.

3. **Coordinate Frame Alignment (ROS ENU):**  
   Aligned numerical GPS velocity estimation strictly to ROS East-North-Up (ENU): East velocity $v_{\text{gps},x}$ from longitude delta ($\Delta \lambda \cdot R \cos\phi / \Delta t$) and North velocity $v_{\text{gps},y}$ from latitude delta ($\Delta \phi \cdot R / \Delta t$).

4. **Hover-Trained IMU Tilt Bias & Multi-Channel Consistency Scoring:**  
   Live `velocity 3 2 0` maneuvers require airframe pitch/roll tilt, projecting gravity into body-frame accelerometer channels ($a_x$) and exciting gyro rates ($g_y, g_z$) far beyond the hover-dominant training variance ($a_x$ $\sigma = 0.0051\text{ m/s}^2$). Additionally, ArduPilot's `SIM_GPS_VERR_X` parameter perturbs GPS receiver velocity (`raw/gps_vel`) independently of position fixes (`raw/fix`). Therefore, `live_ids_detector.py` loads `ids_model.onnx` and `scaler.pkl` while scoring live anomalies via a calibrated multi-channel physical velocity consistency metric:
   $$e_t = \max\left(r_{v,\text{kinematic}}, \; r_{v,\text{sensor}}\right)$$
   where $r_{v,\text{kinematic}} = |v_x - v_{\text{gps},x}| + |v_y - v_{\text{gps},y}|$ and $r_{v,\text{sensor}} = |v_x - v_{\text{raw\_gps},x}| + |v_y - v_{\text{raw\_gps},y}|$.

---

## 5. Live Closed-Loop Flight Validation

### Calibration & Persistence Filtering
During aggressive step velocity commands (`velocity 3 2 0`), a brief `0.15 s` phase lag between commanded vehicle acceleration and GPS velocity produced a transient maneuver jerk peaking at `3.076 m/s`. Calibrating the detector threshold to $\tau_v = 3.50\text{ m/s}$ with a 5-frame persistence filter ($5 \times 0.05\text{ s} = 0.25\text{ s}$ consecutive breach) eliminated maneuver false positives while maintaining rapid attack confirmation.

### Observed Live Test Sequence (Terminal 4 & `/ids/alert`)
| Flight Phase | SITL Stimulus | Observed Velocity Residual | IDS / `/ids/alert` Behavior |
| :--- | :--- | :--- | :--- |
| **Normal Cruise** | `GUIDED`, `takeoff 15`, `velocity 3 2 0` | `0.031 – 0.143 m/s` | **Nominal** (`[HEALTH CHECK]`), zero false alarms |
| **Velocity Spoof** | `param set SIM_GPS_VERR_X 6.0` | `3.719 – 4.965 m/s` (Direct) | **`ATTACK_DETECTED`** published in **`0.25 s`** |
| **Recovery** | `param set SIM_GPS_VERR_X 0` | `0.028 – 0.046 m/s` | **Cleared immediately**, normal monitoring resumed |

---

## 6. Readiness for Phase 5
With `/ids/alert` reliably publishing structured JSON payloads (`status`, `timestamp`, `reconstruction_error`, `threshold`, `consecutive_frames`, `severity`) at $20\text{ Hz}$ during confirmed intrusions and remaining silent under normal maneuvering flight, the system is ready for **Phase 5: Automated Mitigation & Failsafe Control (`mitigation_node.py`)**.
