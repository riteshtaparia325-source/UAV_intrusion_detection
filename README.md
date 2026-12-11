# UAV Edge-AI Intrusion Detection System (IDS)

A physics-consistent Edge-AI Intrusion Detection System for autonomous Unmanned Aerial Vehicles (UAVs) targeting GPS spoofing and MAVLink command/telemetry injection attacks, built on **ROS 2 Jazzy**, **ArduPilot Copter SITL**, **Gazebo Harmonic**, **PyTorch**, and **ONNX Runtime**.

## System Architecture

```text
+-------------------------------------------------------------------+
|                     UAV Hardware / SITL Twin                      |
|   Gazebo Harmonic (gz-sim 8.15.0) <==> ArduPilot Copter SITL      |
+---------------------------------+---------------------------------+
                                  | MAVLink (UDP:14550)
                                  v
+-------------------------------------------------------------------+
|             Companion Computer Node (ROS 2 Jazzy + MAVROS)        |
|                                                                   |
|  /mavros/imu/data                                                 |
|  /mavros/global_position/raw/fix                                  |
|  /mavros/global_position/raw/gps_vel                              |
|  /mavros/local_position/velocity_local                            |
|                                  |                                |
|                                  v                                |
|  [ids_data_pipeline] 20 Hz Sensor Sync & Physics Residuals        |
|                                  |                                |
|                                  v                                |
|  [ONNX Runtime CPU] 10-D LSTM-Autoencoder + Consistency Monitor   |
|                                  |                                |
|                                  v                                |
|  /ids/alert (JSON intrusion alerts)                               |
+-------------------------------------------------------------------+
```

## Completed Phases

1. **Phase 1 — SITL Digital Twin & Threat Model:** Configured Gazebo Harmonic (`gz-sim 8.15.0`), ArduPilot Copter v4.6-dev SITL (EKF3), and MAVROS on ROS 2 Jazzy (Ubuntu 24.04), formalizing three threat vectors: covert GPS drift ($\mathcal{A}_1$), overt GPS position jump ($\mathcal{A}_2$), and MAVLink velocity injection ($\mathcal{A}_3$).
2. **Phase 2 — Multi-Rate Telemetry & Attack Data Collection:** Built a 20 Hz Best-Effort (`qos_profile_sensor_data`) telemetry pipeline (`data_logger`) and adversarial injection node (`attack_injector`), producing `normal_flight_data.csv` (33,726 baseline samples) and `attack_flight_data.csv`.
3. **Phase 3 — Physics-Consistent LSTM-AE Training & Evaluation:** Formulated kinematics-invariant velocity and acceleration residuals, trained the LSTM-Autoencoder (`lstm_ae_best.pth`), derived $3\sigma$ thresholds, and evaluated detection performance across attack vectors (`ml_ids/results/`).
4. **Phase 4 — ONNX Edge Compilation & Live Closed-Loop SITL Validation:** Refined the model to a 10-D physics-invariant feature space, exported `ids_model.onnx` (`38.37 KB`, `0.250 ms` mean CPU latency, `3,995.4 FPS`), and validated `live_ids_detector` at 20 Hz with sample-and-hold GPS tracking, raw topic isolation, and a 5-frame persistence filter (`0.25 s` detection latency, zero false positives during nominal cruise maneuvers).

## Repository Structure

```text
uav_ids_ws/
├── src/ids_data_pipeline/       # ROS 2 Jazzy Python package
│   ├── ids_data_pipeline/
│   │   ├── data_logger.py       # 20 Hz synchronized telemetry CSV logger
│   │   ├── attack_injector.py   # Multi-vector GPS/MAVLink attack generator
│   │   └── live_ids_detector.py # Real-time 20 Hz ONNX + consistency IDS node
│   ├── package.xml
│   └── setup.py
├── ml_ids/                      # PyTorch & ONNX ML pipeline
│   ├── preprocess.py            # 10-D physics feature engineering & windowing
│   ├── model.py                 # 4-layer LSTM-Autoencoder (32 -> 16 -> 16 -> 32)
│   ├── train.py                 # 20-epoch Adam training + 3-sigma threshold calc
│   ├── evaluate.py              # ROC, confusion matrix & per-attack metrics
│   ├── export_onnx.py           # ONNX export & PyTorch/ORT parity verification
│   ├── benchmark_edge.py        # Edge CPU latency, throughput & memory profiler
│   ├── saved_models/            # ids_model.onnx, lstm_ae_best.pth, scaler.pkl, threshold.json
│   └── results/                 # Evaluation plots & JSON benchmark reports
├── normal_flight_data.csv       # Baseline normal SITL telemetry (~7.4 MB)
├── attack_flight_data.csv       # Multi-attack SITL telemetry (~764 KB)
└── docs/                        # IEEE manuscript & Phase 3–4 research drafts
```

## ROS 2 Nodes (`ids_data_pipeline`)

- `data_logger`: Subscribes to MAVROS IMU, GPS, and local velocity topics with `qos_profile_sensor_data` and logs time-aligned 20 Hz telemetry to CSV.
- `attack_injector`: Injects covert GPS drift, overt GPS jumps, and MAVLink velocity spoofing scenarios for dataset generation.
- `live_ids_detector`: Loads `ml_ids/saved_models/ids_model.onnx` and `scaler.pkl`, monitors `/mavros/imu/data`, `/mavros/global_position/raw/fix`, `/mavros/global_position/raw/gps_vel`, and `/mavros/local_position/velocity_local` at 20 Hz, and publishes structured JSON alerts on `/ids/alert`.

## ML Pipeline (`ml_ids/`)

- **Input Window:** $W = 30$ timesteps ($1.5\text{ s}$ at $20\text{ Hz}$) over $D = 10$ physics-invariant features: $[a_x, a_y, a_z, \omega_x, \omega_y, \omega_z, r_{v,x}, r_{v,y}, r_{a,x}, r_{a,y}]$.
- **Architecture:** Encoder (`LSTM(10→32) → LSTM(32→16)`) → `16`-D latent bottleneck → Decoder (`LSTM(16→16) → LSTM(16→32) → Linear(32→10)`).
- **Edge Benchmark (`benchmark_edge.py`, 2 CPU threads):**
  - Model size: `38.37 KB`
  - Mean / P99 latency: `0.250 ms` / `0.394 ms`
  - Throughput: `3,995.4 inferences/sec` (`0.50%` duty cycle at 20 Hz)
  - Peak working memory: `0.033 MB`
