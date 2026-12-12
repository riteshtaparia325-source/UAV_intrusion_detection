import glob
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import pickle
import os

G_ACCEL = 9.80665
EARTH_RADIUS_M = 6378137.0


def quat_rotate_vector(qw, qx, qy, qz, vx, vy, vz):
    """Rotate 3D vectors from body frame to world ENU frame using unit quaternions."""
    norm = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
    norm = np.where(norm == 0, 1.0, norm)
    w, x, y, z = qw / norm, qx / norm, qy / norm, qz / norm

    # Rotation matrix R(q) applied to v
    wx = w * x; wy = w * y; wz = w * z
    xx = x * x; xy = x * y; xz = x * z
    yy = y * y; yz = y * z; zz = z * z

    rx = (1.0 - 2.0 * (yy + zz)) * vx + 2.0 * (xy - wz) * vy + 2.0 * (xz + wy) * vz
    ry = 2.0 * (xy + wz) * vx + (1.0 - 2.0 * (xx + zz)) * vy + 2.0 * (yz - wx) * vz
    rz = 2.0 * (xz - wy) * vx + 2.0 * (yz + wx) * vy + (1.0 - 2.0 * (xx + yy)) * vz
    return rx, ry, rz


def compute_physics_features(df, horizon=30):
    """
    Computes gravity-compensated ENU physics residuals, sample-and-hold GPS velocity
    residuals, and short-horizon dead-reckoned position residuals.
    """
    dt = df['timestamp'].diff().fillna(0.05).replace(0, 0.05).values
    dt = np.clip(dt, 0.01, 0.5)

    # 1. Gravity-compensated world ENU acceleration: a_world = R(q) * a_body - g
    ax_w, ay_w, az_w = quat_rotate_vector(
        df['q_w'].values, df['q_x'].values, df['q_y'].values, df['q_z'].values,
        df['accel_x'].values, df['accel_y'].values, df['accel_z'].values
    )
    az_w = az_w - G_ACCEL

    # 2. Sample-and-hold GPS kinematic velocity (prevents 5 Hz / 20 Hz aliasing)
    lat_rad = np.radians(df['lat'].values)
    lon_rad = np.radians(df['lon'].values)
    n = len(df)
    v_gps_kin_x = np.zeros(n, dtype=np.float64)
    v_gps_kin_y = np.zeros(n, dtype=np.float64)

    last_lat, last_lon, last_t = lat_rad[0], lon_rad[0], df['timestamp'].values[0]
    cur_vx, cur_vy = 0.0, 0.0
    for i in range(1, n):
        if lat_rad[i] != last_lat or lon_rad[i] != last_lon:
            gps_dt = max(df['timestamp'].values[i] - last_t, 0.05)
            cur_vx = ((lon_rad[i] - last_lon) * EARTH_RADIUS_M * np.cos(lat_rad[i])) / gps_dt
            cur_vy = ((lat_rad[i] - last_lat) * EARTH_RADIUS_M) / gps_dt
            last_lat, last_lon, last_t = lat_rad[i], lon_rad[i], df['timestamp'].values[i]
        v_gps_kin_x[i] = cur_vx
        v_gps_kin_y[i] = cur_vy

    # 3. Velocity residuals (EKF local vel vs kinematic GPS & raw receiver GPS vel)
    r_vx_kin = np.abs(df['vel_x'].values - v_gps_kin_x)
    r_vy_kin = np.abs(df['vel_y'].values - v_gps_kin_y)
    r_vx_raw = np.abs(df['vel_x'].values - df['gps_vel_x'].values)
    r_vy_raw = np.abs(df['vel_y'].values - df['gps_vel_y'].values)

    # 4. Acceleration residuals (dVel/dt vs gravity-compensated world ENU accel)
    a_est_x = np.diff(df['vel_x'].values, prepend=df['vel_x'].values[0]) / dt
    a_est_y = np.diff(df['vel_y'].values, prepend=df['vel_y'].values[0]) / dt
    r_ax = np.abs(a_est_x - ax_w)
    r_ay = np.abs(a_est_y - ay_w)

    # 5. Short-horizon dead-reckoned position residual (catches step jumps across windows)
    dx_dr = np.cumsum(df['vel_x'].values * dt)
    dy_dr = np.cumsum(df['vel_y'].values * dt)
    dx_gps = (lon_rad - lon_rad[0]) * EARTH_RADIUS_M * np.cos(lat_rad)
    dy_gps = (lat_rad - lat_rad[0]) * EARTH_RADIUS_M

    r_px = np.zeros(n, dtype=np.float64)
    r_py = np.zeros(n, dtype=np.float64)
    for i in range(n):
        j = max(0, i - horizon)
        r_px[i] = np.abs((dx_dr[i] - dx_dr[j]) - (dx_gps[i] - dx_gps[j]))
        r_py[i] = np.abs((dy_dr[i] - dy_dr[j]) - (dy_gps[i] - dy_gps[j]))

    r_vx_kin[0] = r_vy_kin[0] = r_ax[0] = r_ay[0] = 0.0

    features = np.column_stack([
        ax_w, ay_w, az_w,
        df['gyro_x'].values, df['gyro_y'].values, df['gyro_z'].values,
        r_vx_kin, r_vy_kin,
        r_vx_raw, r_vy_raw,
        r_ax, r_ay,
        r_px, r_py
    ])

    feature_names = [
        'accel_enu_x', 'accel_enu_y', 'accel_enu_z',
        'gyro_x', 'gyro_y', 'gyro_z',
        'residual_vel_kin_x', 'residual_vel_kin_y',
        'residual_vel_raw_x', 'residual_vel_raw_y',
        'residual_acc_x', 'residual_acc_y',
        'residual_pos_x', 'residual_pos_y'
    ]

    return features, feature_names

def create_sliding_windows(data, window_size=30, stride=1, labels=None):
    """
    Creates temporal sequence windows of shape (N, window_size, num_features).
    """
    windows = []
    window_labels = []
    
    for i in range(0, len(data) - window_size + 1, stride):
        windows.append(data[i:i + window_size])
        if labels is not None:
            # If any sample in the window is an attack, label window by maximum severity
            window_labels.append(np.max(labels[i:i + window_size]))
            
    windows = np.array(windows, dtype=np.float32)
    if labels is not None:
        window_labels = np.array(window_labels, dtype=np.int64)
        return windows, window_labels
    return windows

def load_flight_dir(folder, has_labels=False):
    """Load all CSV flight sessions from a directory, returning per-flight arrays."""
    files = sorted(glob.glob(os.path.join(folder, '*.csv')))
    flights = []
    for f in files:
        df = pd.read_csv(f)
        feats, names = compute_physics_features(df)
        labels = df['label'].values if (has_labels and 'label' in df.columns) else None
        flights.append((os.path.basename(f), feats, labels, names))
    return flights


def main():
    base_ds = os.path.expanduser('~/uav_ids_ws/datasets')
    normal_dir = os.path.join(base_ds, 'normal')
    attack_dir = os.path.join(base_ds, 'attack')
    save_dir = os.path.expanduser('~/uav_ids_ws/ml_ids')

    normal_flights = load_flight_dir(normal_dir, has_labels=False)
    attack_flights = load_flight_dir(attack_dir, has_labels=True)

    if len(normal_flights) < 2:
        raise RuntimeError(
            f"Need at least 2 normal flight CSVs in {normal_dir} for flight-wise train/val split "
            f"(found {len(normal_flights)})."
        )

    # Strict flight-wise split (70% train flights, 30% val flights; no window overlap leakage)
    n_train = max(1, int(0.7 * len(normal_flights)))
    train_flights = normal_flights[:n_train]
    val_flights = normal_flights[n_train:]
    feature_names = train_flights[0][3]

    print(f">>> Flight-wise split: {len(train_flights)} train flights, {len(val_flights)} val flights, {len(attack_flights)} test flights")

    # Fit StandardScaler ONLY on training flights
    X_train_raw = np.vstack([f[1] for f in train_flights])
    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    os.makedirs(os.path.join(save_dir, 'saved_models'), exist_ok=True)
    scaler_path = os.path.join(save_dir, 'saved_models', 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to: {scaler_path}")

    window_size = 30
    X_train = np.concatenate([create_sliding_windows(scaler.transform(f[1]), window_size, 1) for f in train_flights], axis=0)
    X_val = np.concatenate([create_sliding_windows(scaler.transform(f[1]), window_size, 1) for f in val_flights], axis=0)

    X_test_list, y_test_list = [], []
    for fname, feats, labels, _ in attack_flights:
        w, y = create_sliding_windows(scaler.transform(feats), window_size, 1, labels=labels)
        X_test_list.append(w)
        y_test_list.append(y)

    X_test = np.concatenate(X_test_list, axis=0) if X_test_list else np.empty((0, window_size, len(feature_names)), dtype=np.float32)
    y_test = np.concatenate(y_test_list, axis=0) if y_test_list else np.empty((0,), dtype=np.int64)

    print(f"Train windows: {X_train.shape} | Val windows: {X_val.shape} | Test windows: {X_test.shape}")

    tensor_path = os.path.join(save_dir, 'processed_data.pt')
    torch.save({
        'X_train': torch.from_numpy(X_train),
        'X_val': torch.from_numpy(X_val),
        'X_test': torch.from_numpy(X_test),
        'y_test': torch.from_numpy(y_test),
        'feature_names': feature_names
    }, tensor_path)
    print(f">>> Processed tensors saved to: {tensor_path}")

if __name__ == '__main__':
    main()