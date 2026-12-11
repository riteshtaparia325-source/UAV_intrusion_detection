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
        
        # 1. Output CSV destination
        self.csv_path = os.path.expanduser('~/uav_ids_ws/attack_flight_data.csv')
        file_exists = os.path.isfile(self.csv_path) and os.path.getsize(self.csv_path) > 0
        
        self.file = open(self.csv_path, 'a', newline='')
        self.writer = csv.writer(self.file)
        
        if not file_exists:
            # Header includes ground-truth labels for ML evaluation
            self.writer.writerow([
                'timestamp', 
                'accel_x', 'accel_y', 'accel_z',
                'gyro_x', 'gyro_y', 'gyro_z',
                'lat', 'lon', 'alt',
                'vel_x', 'vel_y', 'vel_z',
                'label', 'attack_type'
            ])
            self.file.flush()

        # 2. Sensor cache
        self.latest_imu = None
        self.latest_gps = None
        self.latest_vel = None

        # 3. Subscriptions with Best-Effort QoS
        self.imu_sub = self.create_subscription(
            Imu, '/mavros/imu/data', self.imu_cb, qos_profile_sensor_data)
        self.gps_sub = self.create_subscription(
            NavSatFix, '/mavros/global_position/global', self.gps_cb, qos_profile_sensor_data)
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

    def vel_cb(self, msg):
        self.latest_vel = msg

    def print_status(self):
        ready = (self.latest_imu is not None and 
                 self.latest_gps is not None and 
                 self.latest_vel is not None)
        if not ready:
            self.get_logger().info(
                f"Waiting for sensors... IMU: {self.latest_imu is not None}, "
                f"GPS: {self.latest_gps is not None}, VEL: {self.latest_vel is not None}"
            )
        else:
            elapsed = time.time() - self.start_time if self.start_time else 0.0
            self.get_logger().info(f"Logging active. Flight time elapsed: {elapsed:.1f}s")

    def loop(self):
        # Ensure all sensors are publishing before we start
        if not (self.latest_imu and self.latest_gps and self.latest_vel):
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
        lat = self.latest_gps.latitude
        lon = self.latest_gps.longitude
        alt = self.latest_gps.altitude
        vel_x = self.latest_vel.twist.linear.x
        vel_y = self.latest_vel.twist.linear.y
        vel_z = self.latest_vel.twist.linear.z
        # 2. Default state: Normal Flight
        label = 0
        attack_type = "normal"
                # 3. Scheduled Attack Injection State Machine
        
        # [Attack 1] Covert GPS Drift: 30s to 60s
        if 30.0 <= elapsed < 60.0:
            if label != 1 and not getattr(self, '_atk1_announced', False):
                self.get_logger().warn(">>> [ATTACK 1 ACTIVE] Injecting Covert GPS Drift (+0.25 m/s)...")
                self._atk1_announced = True
            label = 1
            attack_type = "gps_drift"
            drift_duration = elapsed - 30.0
            drift_offset_meters = 0.25 * drift_duration
            lat += (drift_offset_meters / 111139.0)

        # [Attack 2] Overt GPS Jump: 90s to 110s
        elif 90.0 <= elapsed < 110.0:
            if not getattr(self, '_atk2_announced', False):
                self.get_logger().warn(">>> [ATTACK 2 ACTIVE] Injecting Overt GPS Jump (+50 meters)...")
                self._atk2_announced = True
            label = 2
            attack_type = "gps_jump"
            lat += (50.0 / 111139.0)

        # [Attack 3] MAVLink Velocity Hijack: 130s to 150s
        elif 130.0 <= elapsed < 150.0:
            if not getattr(self, '_atk3_announced', False):
                self.get_logger().warn(">>> [ATTACK 3 ACTIVE] Injecting MAVLink Velocity Hijack...")
                self._atk3_announced = True
            label = 3
            attack_type = "mavlink_spoof"
            vel_x = -vel_x + 3.0
            vel_y = -vel_y - 3.0

        elif elapsed >= 150.0:
            if not getattr(self, '_done_announced', False):
                self.get_logger().info("==================================================")
                self.get_logger().info(">>> [TEST COMPLETE] All 3 attacks successfully recorded!")
                self.get_logger().info(">>> You can now switch to 'mode rtl' to land.")
                self.get_logger().info("==================================================")
                self._done_announced = True
        # 4. Write synchronized telemetry row to CSV with labels
        row = [
            now,
            accel_x, accel_y, accel_z,
            gyro_x, gyro_y, gyro_z,
            lat, lon, alt,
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
