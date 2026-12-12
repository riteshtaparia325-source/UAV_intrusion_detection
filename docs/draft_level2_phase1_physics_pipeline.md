# Level 2 — Phase 1: Sensor Provenance, Gravity-Compensated Physics & Leakage-Free Preprocessing

## 1. Objective
Eliminate the four foundational data-provenance and preprocessing flaws identified in Level 1:
1. **EKF3 Topic Shielding:** Logging `/mavros/global_position/global` masked raw GNSS anomalies after EKF3 lane switching.
2. **Cruise Tilt Gravity Leakage:** Body-frame accelerations (`accel_x`, `accel_y`) were not rotated into the world ENU frame, causing normal forward/lateral pitch/roll to leak gravity into acceleration residuals.
3. **5 Hz / 20 Hz Multi-Rate Aliasing & Step-Jump Decay:** Differentiating 5 Hz GPS fixes at 20 Hz created $4\times$ velocity spikes, while single-step velocity residuals decayed immediately after a $+50\text{ m}$ jump.
4. **Overlapping-Window Data Leakage:** Shuffling `stride=1` sliding windows before `train_test_split` leaked adjacent temporal windows between training and validation sets.

---

## 2. Changes Implemented

### A. `ids_data_pipeline/data_logger.py`
- **Raw GNSS Provenance:** Replaced `/mavros/global_position/global` with `/mavros/global_position/raw/fix` (`NavSatFix`, logging `lat`, `lon`, `alt`, `gps_status`) and `/mavros/global_position/raw/gps_vel` (`TwistStamped`, logging `gps_vel_x/y/z`).
- **Attitude Quaternion Logging:** Added `q_w, q_x, q_y, q_z` from `/mavros/imu/data` (`orientation`).
- **Session-Isolated CSVs:** Added ROS 2 parameter `output_file` (defaulting to `~/uav_ids_ws/datasets/flight_<timestamp>.csv`) so each flight session is recorded to its own file.

### B. `ml_ids/preprocess.py`
- **Gravity-Compensated ENU Acceleration:** Implemented `quat_rotate_vector()` to compute $\mathbf{a}_{\text{world}} = \mathbf{R}(\mathbf{q})\mathbf{a}_{\text{body}} - [0, 0, 9.80665]^T$.
- **Sample-and-Hold GPS Velocity:** Updates `v_gps_kin_x/y` only when `(lat, lon)` changes, eliminating 5 Hz / 20 Hz aliasing.
- **Short-Horizon Dead-Reckoned Position Residual (`r_px, r_py`):** Compares cumulative integrated `vel_x/y` over `horizon=30` steps ($1.5\text{ s}$) against GPS displacement so step jumps persist across the full window.
- **14-D Feature Vector:** `[accel_enu_x/y/z, gyro_x/y/z, residual_vel_kin_x/y, residual_vel_raw_x/y, residual_acc_x/y, residual_pos_x/y]`.
- **Strict Flight-Wise Splitting:** `load_flight_dir()` loads separate flight CSVs from `~/uav_ids_ws/datasets/normal/` (70% train flights / 30% val flights) and `~/uav_ids_ws/datasets/attack/` (test flights), fitting `StandardScaler` strictly on training flights before windowing.

---

## 3. Verification
- `colcon build --packages-select ids_data_pipeline` succeeded (`3.00s`).
- Synthetic hover sanity check on `compute_physics_features()` confirmed `(100, 14)` output shape with `0.0` max residual (exact gravity cancellation).
