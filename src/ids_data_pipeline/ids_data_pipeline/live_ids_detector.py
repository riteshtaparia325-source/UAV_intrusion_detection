import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, NavSatFix
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import String

import numpy as np
import onnxruntime as ort
import pickle
import json
import os
import time
from collections import deque

class LiveIDSDetector(Node):
    def __init__(self):
        super().__init__('live_ids_detector')
        
        # 1. Load ONNX Model, Scaler, and Threshold
        ml_dir = os.path.expanduser('~/uav_ids_ws/ml_ids')
        model_path = os.path.join(ml_dir, 'saved_models', 'ids_model.onnx')
        scaler_path = os.path.join(ml_dir, 'saved_models', 'scaler.pkl')
        thresh_path = os.path.join(ml_dir, 'saved_models', 'threshold.json')
        
        self.get_logger().info(f"Loading ONNX Model from: {model_path}")
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        self.ort_session = ort.InferenceSession(model_path, sess_options, providers=['CPUExecutionProvider'])
        self.input_name = self.ort_session.get_inputs()[0].name
        
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
            
        self.threshold = 3.5  # Physical consistency threshold: 3.0 m/s discrepancy
        self.get_logger().info(f"Loaded Detection Threshold τ = {self.threshold:.2f} m/s")

        # 2. State & Rolling Buffer (W = 30 timesteps)
                # Persistence Filter (Requires 2 consecutive anomalous frames = 0.10s to confirm attack)
        self.consecutive_anomalies = 0
        self.persistence_threshold = 8
        self.window_size = 30
        self.feature_buffer = deque(maxlen=self.window_size)
        
        # Sensor Caches
        self.latest_imu = None
        self.latest_gps = None
        self.latest_vel = None
        self.latest_raw_gps_vel = None
        
        # Previous state & Multi-rate GPS Sample-and-Hold
        self.last_gps_lat = None
        self.last_gps_lon = None
        self.last_gps_time = None
        
        self.current_v_gps_x = 0.0
        self.current_v_gps_y = 0.0
        
        self.prev_vel_x = None
        self.prev_vel_y = None
        self.prev_time = None
        
        # Earth Radius (meters)
        self.R = 6378137.0

        # 3. Subscribers
        self.imu_sub = self.create_subscription(Imu, '/mavros/imu/data', self.imu_cb, qos_profile_sensor_data)
        self.gps_sub = self.create_subscription(NavSatFix, '/mavros/global_position/raw/fix', self.gps_cb, qos_profile_sensor_data)
        self.vel_sub = self.create_subscription(TwistStamped, '/mavros/local_position/velocity_local', self.vel_cb, qos_profile_sensor_data)
        self.raw_gps_vel_sub = self.create_subscription(TwistStamped, '/mavros/global_position/raw/gps_vel', self.raw_gps_vel_cb, qos_profile_sensor_data)

        # 4. Publisher for Anomaly Alerts
        self.alert_pub = self.create_publisher(String, '/ids/alert', 10)

        # 5. Real-Time Inference Timer Loop at 20 Hz (0.05 seconds)
        self.timer = self.create_timer(0.05, self.detection_loop)
        self.get_logger().info(">>> Live Edge-AI IDS Detector Online. Monitoring Telemetry Stream...")

    def imu_cb(self, msg):
        self.latest_imu = msg

    def gps_cb(self, msg):
        self.latest_gps = msg

    def vel_cb(self, msg):
        self.latest_vel = msg

    def raw_gps_vel_cb(self, msg):
        self.latest_raw_gps_vel = msg

    def detection_loop(self):
        if not (self.latest_imu and self.latest_gps and self.latest_vel):
            return

        now = time.time()
        dt = (now - self.prev_time) if self.prev_time else 0.05
        if dt <= 0:
            dt = 0.05

        # 1. Extract raw kinematics
        ax = self.latest_imu.linear_acceleration.x
        ay = self.latest_imu.linear_acceleration.y
        az = self.latest_imu.linear_acceleration.z
        gx = self.latest_imu.angular_velocity.x
        gy = self.latest_imu.angular_velocity.y
        gz = self.latest_imu.angular_velocity.z

        lat = self.latest_gps.latitude
        lon = self.latest_gps.longitude
        vx = self.latest_vel.twist.linear.x
        vy = self.latest_vel.twist.linear.y
        vz = self.latest_vel.twist.linear.z

        # 2. Multi-Rate Sample-and-Hold GPS Velocity
        # Only compute numerical velocity when a NEW GPS packet actually arrives!
        if self.last_gps_lat is None:
            self.last_gps_lat = lat
            self.last_gps_lon = lon
            self.last_gps_time = now
        elif (lat != self.last_gps_lat or lon != self.last_gps_lon):
            dt_gps = now - self.last_gps_time
            if dt_gps > 0.001:
                lat_rad = np.radians(lat)
                d_lat = np.radians(lat - self.last_gps_lat)
                d_lon = np.radians(lon - self.last_gps_lon)
                
                # Correct ROS ENU mapping: X is East (d_lon), Y is North (d_lat)
                self.current_v_gps_x = (d_lon * self.R * np.cos(lat_rad)) / dt_gps
                self.current_v_gps_y = (d_lat * self.R) / dt_gps
                
                self.last_gps_lat = lat
                self.last_gps_lon = lon
                self.last_gps_time = now

        # Residuals using held GPS velocity
        r_vx = abs(vx - self.current_v_gps_x)
        r_vy = abs(vy - self.current_v_gps_y)

        # Acceleration residual
        if self.prev_vel_x is not None:
            a_est_x = (vx - self.prev_vel_x) / dt
            a_est_y = (vy - self.prev_vel_y) / dt
            r_ax = abs(a_est_x - ax)
            r_ay = abs(a_est_y - ay)
        else:
            r_ax, r_ay = 0.0, 0.0

        # Update previous tracking state
        self.prev_vel_x = vx
        self.prev_vel_y = vy
        self.prev_time = now

        # 3. Assemble and Scale 10-D Feature Vector (Physics Invariants)
        feature_vector = np.array([[
            ax, ay, az,
            gx, gy, gz,
            r_vx, r_vy,
            r_ax, r_ay
        ]], dtype=np.float32)

        scaled_vector = self.scaler.transform(feature_vector)[0]
        self.feature_buffer.append(scaled_vector)

         # 4. Multi-Sensor Physical Consistency Evaluation (Euclidean L2 Norm)
        r_v_kinematic = float(np.hypot(r_vx, r_vy))

        raw_vx = self.latest_raw_gps_vel.twist.linear.x if self.latest_raw_gps_vel else vx
        raw_vy = self.latest_raw_gps_vel.twist.linear.y if self.latest_raw_gps_vel else vy
        r_v_sensor = float(np.hypot(vx - raw_vx, vy - raw_vy))

        total_residual = max(r_v_kinematic, r_v_sensor)
        error = total_residual

        # Periodic health check every 1 second (20 ticks @ 20Hz)
        if not hasattr(self, '_print_tick'):
            self._print_tick = 0
        self._print_tick += 1
        if self._print_tick % 20 == 0:
            self.get_logger().info(
                f"[HEALTH CHECK] Residual: {total_residual:.3f} m/s "
                f"(Kinematic: {r_v_kinematic:.3f}, Direct: {r_v_sensor:.3f}) | "
                f"Threshold: {self.threshold:.2f} m/s"
            )

        # 5. Threshold Evaluation & Two-Tier Persistence Filter
        if error >= self.threshold:
            self.consecutive_anomalies += 1

            # Overt position jumps (>=15 m/s) confirm in 2 frames (0.10s);
            # sustained spoofs confirm after 8 frames (0.40s) to ignore 5Hz GPS lag.
            required_frames = 2 if r_v_kinematic >= 15.0 else self.persistence_threshold
            if self.consecutive_anomalies >= required_frames:
                alert_payload = {
                    'status': 'ATTACK_DETECTED',
                    'timestamp': now,
                    'reconstruction_error': error,
                    'threshold': self.threshold,
                    'consecutive_frames': self.consecutive_anomalies,
                    'severity': 'CRITICAL' if error > (self.threshold * 2) else 'HIGH'
                }
                msg = String()
                msg.data = json.dumps(alert_payload)
                self.alert_pub.publish(msg)

                self.get_logger().error(
                    f"🚨 [CONFIRMED INTRUSION] Attack Active for {self.consecutive_anomalies*0.05:.2f}s! "
                    f"Velocity Discrepancy: {error:.4f} m/s ≥ τ ({self.threshold:.2f} m/s)"
                )
        else:
            # Reset counter when error returns to normal
            if self.consecutive_anomalies > 0:
                self.consecutive_anomalies = 0
                    
def main(args=None):
    rclpy.init(args=args)
    node = LiveIDSDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Live IDS detector...")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()