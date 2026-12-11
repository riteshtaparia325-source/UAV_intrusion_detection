# Phase 3 Research Draft: Physics-Consistent Machine Learning Pipeline & Benchmark Evaluation

**Project:** Edge-AI Intrusion Detection System for Autonomous UAVs  
**Author:** Ritesh Taparia, *et al.*  
**Date:** October 2026  
**Status:** Phase 3 Complete (Model Architecture, Training & Adversarial Benchmarking)

---

## 1. Overview and Objectives
Phase 3 establishes the machine learning core of the Intrusion Detection System (IDS). Rather than relying on static geofences or black-box classifiers that fail to generalize across geographical locations, we design an unsupervised **Physics-Consistent Long Short-Term Memory Autoencoder (LSTM-AE)**. The model is trained exclusively on uncompromised flight telemetry to learn the normal kinematic manifold, then evaluated on multi-vector adversarial attacks.

---

## 2. Feature Engineering & Kinematic Residual Formulation
To make the detection invariant to absolute geographical positioning, the input state vector is transformed into a 13-dimensional representation fusing inertial measurements with Newtonian physics residuals:

$$\mathbf{z}_t = \begin{bmatrix} a_x & a_y & a_z & \omega_x & \omega_y & \omega_z & v_x & v_y & v_z & r_{v,x} & r_{v,y} & r_{a,x} & r_{a,y} \end{bmatrix}^T \in \mathbb{R}^{13}$$

Where:
1. **Velocity Discrepancy Residual ($r_{v}$):** Compares reported local telemetry velocity against the numerical derivative of WGS-84 geodetic coordinates via spherical earth projection ($R = 6,378,137\text{ m}$):
   $$v_{\text{gps},x} = \frac{\Delta \phi \cdot R}{\Delta t}, \quad v_{\text{gps},y} = \frac{\Delta \lambda \cdot R \cos(\phi)}{\Delta t}$$
   $$r_{v,x} = |v_{x} - v_{\text{gps},x}|, \quad r_{v,y} = |v_{y} - v_{\text{gps},y}|$$

2. **Acceleration Consistency Residual ($r_{a}$):** Validates the time-derivative of telemetry velocity against body-frame linear accelerometers:
   $$a_{\text{est},x} = \frac{v_{x,t} - v_{x,t-1}}{\Delta t}, \quad r_{a,x} = |a_{\text{est},x} - a_x|$$

---

## 3. Lightweight Edge LSTM-Autoencoder Architecture
The network is tailored for low-latency CPU inference on a companion computer (Raspberry Pi 5):

* **Temporal Window Length:** $W = 30$ timesteps ($1.5\text{ s}$ at $20\text{ Hz}$).
* **Encoder:**
  * $\text{LSTM}_1$: $\text{Input}(30 \times 13) \rightarrow \text{Hidden}(32)$ (sequence output)
  * $\text{LSTM}_2$: $\text{Input}(30 \times 32) \rightarrow \text{Hidden}(16)$ (bottleneck hidden state)
  * **Latent Bottleneck:** $\mathbf{h}_{\text{latent}} \in \mathbb{R}^{16}$
* **Decoder:**
  * Repeat Vector: Replicates $\mathbf{h}_{\text{latent}}$ across $W = 30$ timesteps.
  * $\text{LSTM}_3$: $\text{Input}(30 \times 16) \rightarrow \text{Hidden}(16)$ (sequence output)
  * $\text{LSTM}_4$: $\text{Input}(30 \times 16) \rightarrow \text{Hidden}(32)$ (sequence output)
  * TimeDistributed Linear: $\text{Input}(32) \rightarrow \text{Output}(13)$
* **Reconstruction Loss:** Mean Squared Error (MSE):
  $$\mathcal{L}(X, \hat{X}) = \frac{1}{W \cdot D} \sum_{t=1}^W \sum_{j=1}^D (x_{t,j} - \hat{x}_{t,j})^2$$

---

## 4. Empirical Training Results
The model was trained for 20 epochs using the Adam optimizer ($\text{lr} = 10^{-3}$, weight decay $= 10^{-5}$) with a ReduceLROnPlateau learning rate schedule:
* **Training MSE:** $0.5178$
* **Validation MSE:** $0.4587$
* **Convergence:** Smooth monotonic loss reduction without overfitting.
* **Dynamic 3-Sigma Anomaly Threshold:**
  $$\tau = \mu_{\text{val}} + 3\sigma_{\text{val}} = 0.4587 + 3(1.2476) = 4.2015$$

---

## 5. Adversarial Benchmark & Latency Evaluation

### Table I: Overall Detection Metrics on Benchmark Test Flight ($N = 3,241$ windows)
| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **Anomaly Threshold ($\tau$)** | **4.2015** | Derived from clean validation statistics ($3\sigma$) |
| **Precision** | **86.87%** | High alarm trustworthiness; minimal nuisance trips |
| **Recall (Detection Rate)** | **34.70%** | Overall anomaly coverage across covert & overt attacks |
| **F1-Score** | **49.59%** | Harmonic balance between precision and recall |
| **ROC-AUC Score** | **0.7349** | Substantial discriminative capability over random guessing |
| **False Positive Rate (FPR)** | **4.45%** | Under 5% false alarms during uncompromised flight |

### Table II: Per-Attack Vector Performance Breakdown
| Attack Vector | Type | Total Frames | Detected Frames | Detection Rate | First Alert Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MAVLink Velocity Hijack ($\mathcal{A}_3$)** | Telemetry Spoof | 428 | 428 | **100.0%** | **0.0 ms (Instant)** |
| **Overt GPS Jump ($\mathcal{A}_2$)** | Step Position Discontinuity | 430 | 59 | **13.7%** | **0.0 ms (Instant)** |
| **Covert GPS Drift ($\mathcal{A}_1$)** | Linear Coordinate Drift | 629 | 29 | **4.6%** | **30,000.0 ms** |

---

## 6. Scientific Analysis & Discussion

1. **Instantaneous Detection of Telemetry Injection ($\mathcal{A}_3$):**  
   The MAVLink velocity spoofing injected a $-v_{x,y} \pm 3.0\text{ m/s}$ vector discrepancy. Because the true quadcopter dynamics had zero acceleration matching this instantaneous jump, both velocity and acceleration residuals ($r_v, r_a$) spiked to $> 30$, yielding a $100\%$ detection rate with zero-millisecond latency.

2. **Step Discontinuity Signature ($\mathcal{A}_2$):**  
   The $50\text{ m}$ jump created an instantaneous spatial anomaly ($e_{\text{recon}} > 930$). The alert was triggered immediately on the arrival of the first compromised packet ($0.0\text{ ms}$). 

3. **Stealth Dynamics of Covert Drift ($\mathcal{A}_1$):**  
   A drift rate of $0.25\text{ m/s}$ creates single-frame position differences of $\approx 1.25\text{ cm}$, which reside within consumer GNSS receiver noise. The model triggered after cumulative displacement exceeded tolerance at $30\text{ s}$, illustrating the classic challenge of low-velocity stealth spoofing in cyber-physical systems.

---

## 7. Generated Visual Artifacts
The following publication-grade figures have been generated and archived in `results/`:
* `results/training_loss.png`: Training and validation MSE convergence over 20 epochs.
* `results/reconstruction_error_timeline.png`: Full mission timeline showing error response across attack windows against threshold $\tau$.
* `results/roc_curve.png`: ROC curve illustrating trade-off between TPR and FPR ($\text{AUC} = 0.7349$).
* `results/confusion_matrix.png`: Normalized confusion matrix.
