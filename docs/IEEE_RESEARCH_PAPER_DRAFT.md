# Physics-Consistent Edge-AI Intrusion Detection for Unmanned Aerial Vehicles Against GPS Spoofing and MAVLink Injection Attacks

**Authors:** Ritesh Taparia, *et al.*  
**Affiliation:** Cyber-Physical Systems and UAV Security Laboratory  
**Status:** Working Research Manuscript (Phases 1 & 2 Complete)  

---

## Abstract
Modern Unmanned Aerial Vehicles (UAVs) rely heavily on Global Navigation Satellite Systems (GNSS) coupled with Inertial Navigation Systems (INS) via Extended Kalman Filtering (EKF) for autonomous navigation. However, the unauthenticated nature of civilian GPS signals and standard MAVLink telemetry exposes autonomous drones to severe cyber-physical vulnerabilities, notably covert trajectory spoofing and malicious command injection. In this work, we propose a lightweight, physics-consistent Edge-AI Intrusion Detection System (IDS) based on a hybrid LSTM-Autoencoder (LSTM-AE) architecture deployed on a companion computer (Raspberry Pi 5). 

We establish a high-fidelity Software-In-The-Loop (SITL) digital twin combining Gazebo Harmonic (`gz-sim 8.15.0`), ArduPilot Copter, and ROS 2 Jazzy. We design a high-frequency, multi-rate sensor synchronization pipeline operating at 20 Hz that fuses a 12-dimensional state vector encompassing inertial kinematics, angular rates, geodetic position, and local body velocities. We present an empirical characterization of our baseline dataset consisting of 33,726 time-synchronized telemetry samples across multi-phase flight dynamics (takeoff, hover, multi-axis velocity transitions, and return-to-launch). This manuscript establishes the formal threat model, architecture, and empirical baseline data pipeline serving as the foundation for physics-consistent anomaly detection.

**Keywords:** UAV Security, Cyber-Physical Systems, Intrusion Detection System, GPS Spoofing, MAVLink Injection, LSTM-Autoencoder, Edge AI, ROS 2 Jazzy.

---

## I. Introduction
Autonomous Unmanned Aerial Vehicles (UAVs) are increasingly deployed in safety-critical civil and defense operations, ranging from search-and-rescue to surveillance and autonomous logistics. A core vulnerability in existing autopilot stacks (such as ArduPilot and PX4) is their susceptibility to sensor falsification and adversarial command injection:
1. **Civilian GPS Spoofing:** Civilian GNSS broadcasts lack cryptographic authentication, enabling adversaries to transmit forged radio-frequency signals that manipulate pseudo-ranges, inducing unobserved position drift or abrupt state estimation errors.
2. **MAVLink Protocol Exploitation:** While MAVLink v2 introduces message signing, telemetry links and companion computer communication buses are frequently deployed in cleartext or unauthenticated configurations, permitting rogue nodes on the local network to inject illicit navigational setpoints.

Traditional threshold-based sanity checks (e.g., standard EKF innovation gates) fail to detect covert, physics-compliant attacks where the adversary introduces incremental state deviations within standard noise margins. To address this challenge, this paper introduces an Edge-AI IDS architecture that operates out-of-band on a dedicated companion computer, modeling temporal physical invariants using a hybrid Long Short-Term Memory Autoencoder (LSTM-AE).

---

## II. Threat Model and System Architecture

### A. Threat Model
We formalize two distinct adversary classes operating against the UAV:
* **$\mathcal{A}_1$: Covert GPS Drift Spoofing:** An adversary possessing a software-defined radio (SDR) capable of broadcasting synchronized GPS signals. The adversary systematically applies an incremental geodetic velocity offset $\Delta v_{\text{drift}} \approx 0.1 - 0.3 \text{ m/s}$ along a spoofed vector $\vec{d}$. Because the induced acceleration falls below ArduPilot's raw GPS failsafe threshold ($\Delta a_{\text{max}}$), the EKF fuses the spoofed measurements, dragging the drone off its intended flight envelope while inertial sensors report conflicting acceleration.
* **$\mathcal{A}_2$: Overt GPS Position Discontinuity:** The spoofer injects an unsynchronized pseudorange shift producing an instantaneous position jump $\Delta \vec{p} \ge 50 \text{ m}$.
* **$\mathcal{A}_3$: MAVLink Command/Telemetry Injection:** An unauthorized companion process or network attacker injecting high-rate `SET_POSITION_TARGET_LOCAL_NED` or velocity setpoints directly into the local MAVLink bus, creating conflicting actuation commands without operator consent.

### B. Companion Computer Architecture
To guarantee computational isolation from safety-critical flight loops, the IDS executes entirely on a companion computer (Raspberry Pi 5) linked to the primary flight controller via serial/UART or UDP/micro-ROS.

```
+-------------------------------------------------------------------+
|                     UAV Hardware / SITL Twin                      |
|                                                                   |
|   +-----------------------+           +-----------------------+   |
|   |   Gazebo Harmonic     | <=======> |   ArduPilot Copter    |   |
|   |   Physics & Sensors   |   JSON    |   SITL (EKF3 Engine)  |   |
|   +-----------------------+           +-----------------------+   |
|                                                   |               |
|                                         MAVLink   | UDP:14550     |
|                                                   v               |
+-------------------------------------------------------------------+
                                                    |
+---------------------------------------------------|---------------+
|   Companion Computer (Raspberry Pi 5 / Ubuntu)    v               |
|   +-----------------------------------------------------------+   |
|   |                    MAVROS (ROS 2 Jazzy)                   |   |
|   +-----------------------------------------------------------+   |
|          | /mavros/imu/data                     | /mavros/global  |
|          | /mavros/local_position/velocity_local|                 |
|          v                                      v                 |
|   +-----------------------------------------------------------+   |
|   |         Multi-Rate Time Synchronization & Logging         |   |
|   |             (Best-Effort SensorData QoS @ 20Hz)           |   |
|   +-----------------------------------------------------------+   |
|          |                                                        |
|          v                                                        |
|   +-----------------------------------------------------------+   |
|   |         Feature Engineering (Kinematics & Residuals)      |   |
|   +-----------------------------------------------------------+   |
|          |                                                        |
|          v                                                        |
|   +-----------------------------------------------------------+   |
|   |     Hybrid LSTM-Autoencoder Engine (ONNX Runtime Edge)    |   |
|   +-----------------------------------------------------------+   |
|          |                                                        |
|          +--> Anomaly Score > \tau --> Failsafe / GPS Reject      |
+-------------------------------------------------------------------+
```

---

## III. Experimental Methodology & Telemetry Pipeline

### A. SITL Digital Twin Environment
The simulation environment is configured using:
* **Operating System:** Ubuntu 24.04 LTS (Noble Numbat)
* **Robotics Middleware:** ROS 2 Jazzy Jalisco
* **Flight Stack:** ArduPilot Copter v4.6-dev SITL with EKF3 state estimation
* **Physics Engine:** Gazebo Sim v8.15.0 (Harmonic) utilizing a high-fidelity quadcopter iris model with sensor noise parameters calibrated to consumer-grade MEMS sensors.

### B. Multi-Rate Sensor Synchronization Pipeline
A significant challenge in UAV telemetry monitoring is heterogeneous update rates:
* IMU Linear Acceleration & Angular Velocity: $\sim 50 - 100 \text{ Hz}$
* Geodetic Coordinates (GPS NavSatFix): $\sim 5 - 10 \text{ Hz}$
* EKF Local Position Velocity: $\sim 30 \text{ Hz}$

To avoid phase lag and race conditions, we constructed a dedicated ROS 2 node (`ids_data_pipeline/data_logger.py`). The node subscribes via `qos_profile_sensor_data` (Best-Effort reliability with volatile durability) to eliminate transport deadlocks. A periodic real-time timer samples the latest validated state cache at $f_s = 20 \text{ Hz}$ ($\Delta t = 50 \text{ ms}$), constructing a 12-dimensional state vector:

$$\mathbf{x}_t = \begin{bmatrix} a_x & a_y & a_z & \omega_x & \omega_y & \omega_z & \phi & \lambda & h & v_x & v_y & v_z \end{bmatrix}^T \in \mathbb{R}^{12}$$

where:
* $a_x, a_y, a_z$: Linear accelerations in body frame ($\text{m/s}^2$)
* $\omega_x, \omega_y, \omega_z$: Angular velocities ($\text{rad/s}$)
* $\phi, \lambda, h$: WGS-84 latitude ($^\circ$), longitude ($^\circ$), and ellipsoidal altitude ($\text{m}$)
* $v_x, v_y, v_z$: EKF-resolved linear body velocities ($\text{m/s}$)

---

## IV. Empirical Dataset Characterization & Validation

### A. Baseline Flight Telemetry Dataset
The uncompromised baseline dataset (`normal_flight_data.csv`) was generated over multi-phase flight sequences including pre-arm calibration, vertical ascent, multi-axis translational maneuvers, high-speed velocity reversals, and autonomous Return-to-Launch (RTL).

#### Table I: Summary Statistics of Baseline Telemetry Dataset ($N = 33,726$)
| Parameter | Description | Minimum | Maximum | Mean | Std. Dev ($\sigma$) | Unit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Duration** | Total flight time | 0.00 | 1,686.3 | — | — | $\text{s}$ |
| $h$ | Altitude (ASL) | 603.41 | 618.64 | 605.07 | 4.32 | $\text{m}$ |
| $v_x$ | Local Velocity X | -3.49 | +4.79 | +0.02 | 0.94 | $\text{m/s}$ |
| $v_y$ | Local Velocity Y | -6.86 | +4.85 | -0.04 | 1.18 | $\text{m/s}$ |
| $v_z$ | Local Velocity Z | -1.98 | +2.45 | 0.00 | 0.38 | $\text{m/s}$ |
| $a_z$ | Vertical Accel. | 0.00 | 14.82 | 9.81 | 0.65 | $\text{m/s}^2$ |
| $\|\omega\|$ | Angular Rate Norm | 0.0001 | 1.842 | 0.038 | 0.12 | $\text{rad/s}$ |

### B. Adversarial Attack Benchmark Dataset
To rigorously benchmark the detection accuracy and latency of the proposed IDS, an adversarial test dataset (`attack_flight_data.csv`) was synthesized in a contiguous $163.45\text{ s}$ flight mission. Perturbations were applied across three non-overlapping attack windows separated by uncompromised recovery segments.

#### Table II: Empirical Distribution of Adversarial Benchmark Dataset ($N = 3,270$)
| Class Label | Attack Vector ($\mathcal{A}_i$) | Duration ($\text{s}$) | Frame Count ($N_i$) | Proportion (\%) | Applied Perturbation Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | **Normal Flight** | 93.50 | 1,870 | 57.19\% | Uncompromised multi-rate telemetry |
| **1** | **Covert GPS Drift** ($\mathcal{A}_1$) | 30.00 | 600 | 18.35\% | Linear position drift $\Delta \phi(t) = \frac{0.25 \cdot \Delta t}{R_{\text{earth}}}$, $a_{\text{IMU}}$ invariant |
| **2** | **Overt GPS Jump** ($\mathcal{A}_2$) | 20.05 | 401 | 12.26\% | Step coordinate discontinuity $\Delta s \approx +50.0\text{ m}$ ($+0.00045^\circ$) |
| **3** | **MAVLink Velocity Hijack** ($\mathcal{A}_3$) | 19.95 | 399 | 12.20\% | Opposing velocity bias ($v_{x,y} \leftarrow -v_{x,y} \pm 3.0\text{ m/s}$) |
| **Total** | **Full Mission** | **163.45** | **3,270** | **100.0\%** | Contiguous mission, $f_s = 20\text{ Hz}$ |

#### Attack Characterization & Physical Divergence:
1. **$\mathcal{A}_1$ Covert Drift Invariance:** During the 30.0 s drift injection ($T \in [30.0, 60.0)\text{ s}$), geodetic coordinates steadily translated while body accelerations remained within hover noise margins ($a_x, a_y \approx \pm 0.03 \text{ m/s}^2$). This validates that the simulated spoofer successfully decoupled perceived position from Newtonian inertial integration without triggering raw autopilot sensor failsafes.
2. **$\mathcal{A}_2$ Spatial Discontinuity:** Injected at $T = 90.0\text{ s}$, creating a single-timestep 50 m position translation. The lack of prior acceleration impulse provides a distinct physical residual signature.
3. **$\mathcal{A}_3$ Kinematic Conflict:** Injected at $T = 130.0\text{ s}$, abruptly inverting local velocity telemetry from measured values to $[-3.00, +3.03]\text{ m/s}$, introducing direct contradictions between vehicle attitude (roll/pitch tilt) and reported kinematic state.

---

## V. Next Phases
With the completion of Phases 1 and 2:
* **Phase 3 (Immediate):** Feature engineering of physics-based residuals ($\Delta \mathbf{v}_{\text{residual}} = \mathbf{v}_{\text{GPS}} - \int \mathbf{a}_{\text{IMU}} \, dt$), sliding temporal window formatting ($W = 30$ timesteps), and training of the PyTorch LSTM-Autoencoder.
* **Phase 4:** Edge model quantization and deployment onto the companion computer (Raspberry Pi 5) via ONNX Runtime.
* **Phase 5:** Automated mitigation failsafe triggering emergency GPS severing and dead-reckoning fallback.

