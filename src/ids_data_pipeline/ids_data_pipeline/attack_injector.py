import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, NavSatFix
from geometry_msgs.msg import TwistStamped
import csv
import time
import os

class AttackInjectorNode(Node):
    def __init__(self):
        super().__init__('attack_injector')
        
        # 1. Parameters for session-isolated CSV & parametric attack mode
        self.declare_parameter('output_file', '')
        self.declare_parameter('attack_mode', 'all')
        self.declare_parameter('start_delay', 20.0)
        self.declare_parameter('duration', 30.0)

        self.attack_mode = self.get_parameter('attack_mode').get_parameter_value().string_value
        self.start_delay = self.get_parameter('start_delay').get_parameter_value().double_value
        self.duration = self.get_parameter('duration').get_parameter_value().double_value

        param_path = self.get_parameter('output_file').get_parameter_value().string_value
        if param_path:
            self.csv_path = os.path.expanduser(param_path)
        else:
            ds_dir = os.path.expanduser('~/uav_ids_ws/datasets/attack')
            os.makedirs(ds_dir, exist_ok=True)
            self.csv_path = os.path.join(ds_dir, f'attack_{self.attack_mode}_{int(time.time())}.csv')
        file_exists = os.path.isfile(self.csv_path) and os.path.getsize(self.csv_path) > 0
        
        self.file = open(self.csv_path, 'a', newline='')
        self.writer = csv.writer(self.file)
        
        if not file_exists:
            # Header matches data_logger.py + ground-truth labels
            self.writer.writerow([
                'timestamp', 
                'accel_x', 'accel_y', 'accel_z',
                'gyro_x', 'gyro_y', 'gyro_z',
                'q_w', 'q_x', 'q_y', 'q_z',
                'lat', 'lon', 'alt',
                'gps_vel_x', 'gps_vel_y', 'gps_vel_z',
                'gps_status',
                'vel_x', 'vel_y', 'vel_z',
                'label', 'attack_type'
            ])
            self.file.flush()

        # 2. Sensor cache
        self.latest_imu = None
        self.latest_gps = None
        self.latest_gps_vel = None
        self.latest_vel = None

        # 3. Subscriptions with Best-Effort QoS (raw receiver topics to avoid EKF3 shielding)
        self.imu_sub = self.create_subscription(
            Imu, '/mavros/imu/data', self.imu_cb, qos_profile_sensor_data)
        self.gps_sub = self.create_subscription(
            NavSatFix, '/mavros/global_position/raw/fix', self.gps_cb, qos_profile_sensor_data)
        self.gps_vel_sub = self.create_subscription(
            TwistStamped, '/mavros/global_position/raw/gps_vel', self.gps_vel_cb, qos_profile_sensor_data)
        self.vel_sub = self.create_subscription(
            TwistStamped, '/mavros/local_position/velocity_local', self.vel_cb, qos_profile_sensor_data)

        # 4. Flight timing reference
        self.start_time = None

        # 5. Timer loop at 20 Hz (every 50 ms)
        self.timer = self.create_timer(0.05, self.loop)
        self.status_timer = self.create_timer(2.0, self.print_status)
        
        self.get_logger().info("Attack Injector initialized. Waiting for sensor streams...")

    def imu_cb(self, msg):
        self.latest_imu = msg

    def gps_cb(self, msg):
        self.latest_gps = msg

    def gps_vel_cb(self, msg):
        self.latest_gps_vel = msg

    def vel_cb(self, msg):
        self.latest_vel = msg

    def print_status(self):
        ready = (self.latest_imu is not None and 
                 self.latest_gps is not None and 
                 self.latest_gps_vel is not None and
                 self.latest_vel is not None)
        if not ready:
            self.get_logger().info(
                f"Waiting for sensors... IMU: {self.latest_imu is not None}, "
                f"GPS: {self.latest_gps is not None}, GPS_VEL: {self.latest_gps_vel is not None}, VEL: {self.latest_vel is not None}"
            )
        else:
            elapsed = time.time() - self.start_time if self.start_time else 0.0
            self.get_logger().info(f"Logging active. Flight time elapsed: {elapsed:.1f}s")

    def loop(self):
        # Ensure all sensors are publishing before we start
        if not (self.latest_imu and self.latest_gps and self.latest_gps_vel and self.latest_vel):
            return
        # Initialize start time on the very first valid packet
        now = time.time()
        if self.start_time is None:
            self.start_time = now
        elapsed = now - self.start_time
        # 1. Extract raw, uncompromised sensor readings
        accel_x = self.latest_imu.linear_acceleration.x
        accel_y = self.latest_imu.linear_acceleration.y
        accel_z = self.latest_imu.linear_acceleration.z
        gyro_x = self.latest_imu.angular_velocity.x
        gyro_y = self.latest_imu.angular_velocity.y
        gyro_z = self.latest_imu.angular_velocity.z
        q_w = self.latest_imu.orientation.w
        q_x = self.latest_imu.orientation.x
        q_y = self.latest_imu.orientation.y
        q_z = self.latest_imu.orientation.z
        lat = self.latest_gps.latitude
        lon = self.latest_gps.longitude
        alt = self.latest_gps.altitude
        gps_vel_x = self.latest_gps_vel.twist.linear.x
        gps_vel_y = self.latest_gps_vel.twist.linear.y
        gps_vel_z = self.latest_gps_vel.twist.linear.z
        gps_status = self.latest_gps.status.status
        vel_x = self.latest_vel.twist.linear.x
        vel_y = self.latest_vel.twist.linear.y
        vel_z = self.latest_vel.twist.linear.z
        # 2. Default state: Normal Flight
        label = 0
        attack_type = "normal"

        # 3. Parametric Attack / Fault Injection State Machine
        t0 = self.start_delay
        t1 = self.start_delay + self.duration

        if self.attack_mode == 'all':
            if 30.0 <= elapsed < 60.0:
                label, attack_type = 1, "gps_drift_0.25"
                lat += (0.25 * (elapsed - 30.0)) / 111139.0
            elif 90.0 <= elapsed < 110.0:
                label, attack_type = 2, "gps_jump"
                lat += 50.0 / 111139.0
            elif 130.0 <= elapsed < 150.0:
                label, attack_type = 3, "mavlink_spoof"
                vel_x = -vel_x + 3.0
                vel_y = -vel_y - 3.0
        elif t0 <= elapsed < t1:
            if self.attack_mode.startswith('drift_'):
                rate = float(self.attack_mode.split('_')[1])
                label, attack_type = 1, self.attack_mode
                lat += (rate * (elapsed - t0)) / 111139.0
            elif self.attack_mode == 'jump':
                label, attack_type = 2, "gps_jump"
                lat += 50.0 / 111139.0
            elif self.attack_mode == 'mavlink_vel':
                label, attack_type = 3, "mavlink_spoof"
                vel_x = -vel_x + 3.0
                vel_y = -vel_y - 3.0
            elif self.attack_mode == 'imu_bias':
                label, attack_type = 4, "imu_bias"
                accel_x += 2.5
                accel_y -= 2.5
            elif self.attack_mode == 'fault_control':
                label, attack_type = 0, "fault_control"

        # 4. Write synchronized telemetry row to CSV with labels
        row = [
            now,
            accel_x, accel_y, accel_z,
            gyro_x, gyro_y, gyro_z,
            q_w, q_x, q_y, q_z,
            lat, lon, alt,
            gps_vel_x, gps_vel_y, gps_vel_z,
            gps_status,
            vel_x, vel_y, vel_z,
            label, attack_type
        ]
        self.writer.writerow(row)
        self.file.flush()

def main(args=None):
    rclpy.init(args=args)
    node = AttackInjectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Stopping attack injector...")
    finally:
        node.file.close()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
