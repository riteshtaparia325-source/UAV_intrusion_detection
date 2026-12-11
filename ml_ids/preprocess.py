import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import pickle
import os

def compute_physics_features(df):
    """
    Computes kinematics and physical consistency residuals.
    """
    dt = df['timestamp'].diff().fillna(0.05).replace(0, 0.05).values
    
    # Earth radius in meters
    R = 6378137.0
    lat_rad = np.radians(df['lat'].values)
    
    # 1. Numerical displacement from GPS coordinates
    d_lat = np.diff(lat_rad, prepend=lat_rad[0])
    d_lon = np.diff(np.radians(df['lon'].values), prepend=np.radians(df['lon'].values[0]))
    
        # Correct ROS ENU mapping: X is East (Longitude), Y is North (Latitude)
    v_gps_x = (d_lon * R * np.cos(lat_rad)) / dt
    v_gps_y = (d_lat * R) / dt
    
    # 2. Physics Residual 1: Velocity Discrepancy (Telemetry vs GPS coordinates)
    r_vx = np.abs(df['vel_x'].values - v_gps_x)
    r_vy = np.abs(df['vel_y'].values - v_gps_y)
    
    # 3. Numerical acceleration from telemetry velocity
    a_est_x = np.diff(df['vel_x'].values, prepend=df['vel_x'].values[0]) / dt
    a_est_y = np.diff(df['vel_y'].values, prepend=df['vel_y'].values[0]) / dt
    
    # 4. Physics Residual 2: Kinematic Consistency (dVel/dt vs IMU accelerometer)
    r_ax = np.abs(a_est_x - df['accel_x'].values)
    r_ay = np.abs(a_est_y - df['accel_y'].values)
    
    # Handle initial edge artifacts
    r_vx[0] = 0.0
    r_vy[0] = 0.0
    r_ax[0] = 0.0
    r_ay[0] = 0.0
    
    features = np.column_stack([
        df['accel_x'].values, df['accel_y'].values, df['accel_z'].values,
        df['gyro_x'].values,  df['gyro_y'].values,  df['gyro_z'].values,
        r_vx, r_vy,
        r_ax, r_ay
    ])
    
    feature_names = [
        'accel_x', 'accel_y', 'accel_z',
        'gyro_x',  'gyro_y',  'gyro_z',
        'residual_vel_x', 'residual_vel_y',
        'residual_acc_x', 'residual_acc_y'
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

from sklearn.model_selection import train_test_split

def main():
    normal_csv = os.path.expanduser('~/uav_ids_ws/normal_flight_data.csv')
    attack_csv = os.path.expanduser('~/uav_ids_ws/attack_flight_data.csv')
    save_dir = os.path.expanduser('~/uav_ids_ws/ml_ids')
    
    print(">>> Loading raw telemetry datasets...")
    df_normal = pd.read_csv(normal_csv)
    df_attack = pd.read_csv(attack_csv)
    
    # 1. Trim the 24 minutes of idle ground waiting time
    # Keep the final 6,000 samples (1 min pre-flight calibration + full 4 min active flight)
    if len(df_normal) > 6000:
        print(f"Trimming {len(df_normal) - 6000} idle pre-launch ground samples...")
        df_normal = df_normal.iloc[-6000:].reset_index(drop=True)
        
    print(f"Active Normal samples: {len(df_normal)} | Attack samples: {len(df_attack)}")
    
    # 2. Feature Engineering
    print(">>> Extracting physics residuals and state vectors...")
    X_normal_raw, feature_names = compute_physics_features(df_normal)
    X_attack_raw, _ = compute_physics_features(df_attack)
    y_attack_raw = df_attack['label'].values
    
    # 3. Fit Scaler ONLY on Normal Flight Data
    print(">>> Normalizing features (StandardScaler fit on balanced normal baseline)...")
    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal_raw)
    X_attack_scaled = scaler.transform(X_attack_raw)
    
    scaler_path = os.path.join(save_dir, 'saved_models', 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to: {scaler_path}")
    
    # 4. Create Sliding Temporal Windows (W = 30 timesteps = 1.5s @ 20Hz)
    window_size = 30
    print(f">>> Generating sliding temporal windows (W={window_size})...")
    normal_windows = create_sliding_windows(X_normal_scaled, window_size=window_size, stride=1)
    
    # Shuffled split ensures both train and val see all flight regimes
    X_train, X_val = train_test_split(normal_windows, test_size=0.20, random_state=42, shuffle=True)
    X_test, y_test = create_sliding_windows(X_attack_scaled, window_size=window_size, stride=1, labels=y_attack_raw)
    
    print(f"Train windows shape: {X_train.shape}")
    print(f"Val windows shape:   {X_val.shape}")
    print(f"Test windows shape:  {X_test.shape} | Test labels: {y_test.shape}")
    
    # 5. Save preprocessed PyTorch tensors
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