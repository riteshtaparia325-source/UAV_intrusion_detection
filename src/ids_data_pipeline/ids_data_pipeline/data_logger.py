import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, NavSatFix
from geometry_msgs.msg import TwistStamped
import csv
import time
import os

class DataLoggerNode(Node):
    def __init__(self):
        super().__init__('data_logger')
        
        self.declare_parameter('output_file', '')
        param_path = self.get_parameter('output_file').get_parameter_value().string_value
        if param_path:
            self.csv_path = os.path.expanduser(param_path)
        else:
            ds_dir = os.path.expanduser('~/uav_ids_ws/datasets')
            os.makedirs(ds_dir, exist_ok=True)
            self.csv_path = os.path.join(ds_dir, f'flight_{int(time.time())}.csv')
        file_exists = os.path.isfile(self.csv_path) and os.path.getsize(self.csv_path) > 0
        
        self.file = open(self.csv_path, 'a', newline='')
        self.writer = csv.writer(self.file)
        
        if not file_exists:
            self.writer.writerow([
                'timestamp',
                'accel_x', 'accel_y', 'accel_z',
                'gyro_x', 'gyro_y', 'gyro_z',
                'q_w', 'q_x', 'q_y', 'q_z',
                'lat', 'lon', 'alt',
                'gps_vel_x', 'gps_vel_y', 'gps_vel_z',
                'gps_status',
                'vel_x', 'vel_y', 'vel_z'
            ])
            self.file.flush()
            
        self.latest_imu = None
        self.latest_gps = None
        self.latest_gps_vel = None
        self.latest_vel = None
        
        # ROS 2 REQUIRES qos_profile_sensor_data for MAVROS topics!
        self.imu_sub = self.create_subscription(Imu, '/mavros/imu/data', self.imu_cb, qos_profile_sensor_data)
        self.gps_sub = self.create_subscription(NavSatFix, '/mavros/global_position/raw/fix', self.gps_cb, qos_profile_sensor_data)
        self.gps_vel_sub = self.create_subscription(TwistStamped, '/mavros/global_position/raw/gps_vel', self.gps_vel_cb, qos_profile_sensor_data)
        self.vel_sub = self.create_subscription(TwistStamped, '/mavros/local_position/velocity_local', self.vel_cb, qos_profile_sensor_data)
            
        self.timer = self.create_timer(0.05, self.log_data)
        self.status_timer = self.create_timer(2.0, self.print_status)
        
        self.get_logger().info(f"IDS Data Logger initialized. Writing to {self.csv_path} at 20Hz.")

    def imu_cb(self, msg):
        self.latest_imu = msg
    def gps_cb(self, msg):
        self.latest_gps = msg
    def gps_vel_cb(self, msg):
        self.latest_gps_vel = msg
    def vel_cb(self, msg):
        self.latest_vel = msg
        
    def print_status(self):
        self.get_logger().info(f"Status - IMU: {self.latest_imu is not None}, GPS: {self.latest_gps is not None}, GPS_VEL: {self.latest_gps_vel is not None}, VEL: {self.latest_vel is not None}")

    def log_data(self):
        if self.latest_imu and self.latest_gps and self.latest_gps_vel and self.latest_vel:
            row = [
                time.time(),
                self.latest_imu.linear_acceleration.x, self.latest_imu.linear_acceleration.y, self.latest_imu.linear_acceleration.z,
                self.latest_imu.angular_velocity.x, self.latest_imu.angular_velocity.y, self.latest_imu.angular_velocity.z,
                self.latest_imu.orientation.w, self.latest_imu.orientation.x, self.latest_imu.orientation.y, self.latest_imu.orientation.z,
                self.latest_gps.latitude, self.latest_gps.longitude, self.latest_gps.altitude,
                self.latest_gps_vel.twist.linear.x, self.latest_gps_vel.twist.linear.y, self.latest_gps_vel.twist.linear.z,
                self.latest_gps.status.status,
                self.latest_vel.twist.linear.x, self.latest_vel.twist.linear.y, self.latest_vel.twist.linear.z
            ]
            self.writer.writerow(row)
            self.file.flush()

def main(args=None):
    rclpy.init(args=args)
    node = DataLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down logger...")
    finally:
        node.file.close()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
