import json
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import Trigger
from mavros_msgs.msg import State
from mavros_msgs.srv import SetMode, ParamSetV2
from rcl_interfaces.msg import ParameterValue, ParameterType

class MitigationNode(Node):
    def __init__(self):
        super().__init__('mitigation_node')

        # 1. State & Latch Flag (prevents spamming MAVLink at 20 Hz)
        self.current_state = None
        self.mitigation_triggered = False
        self.trigger_start_perf = None
        self.pending_params = 0
        self.params_succeeded = {}

        # 2. Subscribers
        self.alert_sub = self.create_subscription(
            String,
            '/ids/alert',
            self.alert_cb,
            10,
        )
        self.state_sub = self.create_subscription(
            State,
            '/mavros/state',
            self.state_cb,
            qos_profile_sensor_data,
        )

        # 3. Audit Publisher (logs exact mitigation actions & reaction latency)
        self.status_pub = self.create_publisher(String, '/ids/mitigation_status', 10)
        # Operator-in-the-loop landing confirmation service
        self.confirm_land_srv = self.create_service(
            Trigger,
            '/ids/confirm_land',
            self.confirm_land_cb,
        )

        # 4. MAVROS Service Clients
        self.set_mode_client = self.create_client(SetMode, '/mavros/set_mode')
        self.param_set_client = self.create_client(ParamSetV2, '/mavros/param/set')

        self.get_logger().info("Waiting for MAVROS services (/mavros/set_mode, /mavros/param/set)...")
        self.set_mode_client.wait_for_service()
        self.param_set_client.wait_for_service()
        self.get_logger().info(">>> Mitigation & Failsafe Node Armed. Listening on /ids/alert...")

    def state_cb(self, msg):
        self.current_state = msg

    def alert_cb(self, msg):
        # Ignore repeat alerts once mitigation has already latched
        if self.mitigation_triggered:
            return

        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        if payload.get('status') != 'ATTACK_DETECTED':
            return

        # Latch immediately so 20 Hz alert stream only triggers one failsafe sequence
        self.mitigation_triggered = True
        self.trigger_start_perf = time.perf_counter()

        armed = self.current_state.armed if self.current_state else False
        mode = self.current_state.mode if self.current_state else "UNKNOWN"
        error_val = payload.get('reconstruction_error', 0.0)

        self.get_logger().error(
            f"🚨 [MITIGATION TRIGGERED] Intrusion confirmed (Discrepancy={error_val:.2f} m/s) | "
            f"Current FCU Mode={mode}, Armed={armed}. Severing GPS & engaging ALT_HOLD!"
        )

        # Action 1: Immediately switch FCU to ALT_HOLD (levels drone, holds baro altitude)
        self.send_set_mode('ALT_HOLD')
        self.get_logger().warn(
            "⏸️ [OPERATOR ACTION] Hovering in ALT_HOLD. Run: "
            "ros2 service call /ids/confirm_land std_srvs/srv/Trigger"
        )

        # Action 2: Sever compromised GPS fusion in EKF3 (keep EK3_SRC1_POSZ=1 Baro)
        gps_sever_params = ['EK3_SRC1_POSXY', 'EK3_SRC1_VELXY', 'EK3_SRC1_VELZ']
        self.pending_params = len(gps_sever_params)
        self.params_succeeded = {}
        for param_name in gps_sever_params:
            self.set_ekf_int_param(param_name, 0)

    def confirm_land_cb(self, request, response):
        if not self.mitigation_triggered:
            response.success = False
            response.message = "No active mitigation event; drone is not in failsafe ALT_HOLD."
            return response

        self.trigger_start_perf = time.perf_counter()
        self.get_logger().warn("🛬 [OPERATOR CONFIRMED] Switching from ALT_HOLD -> LAND...")
        self.send_set_mode('LAND')
        self._publish_audit('OPERATOR_LAND_CONFIRMED', mode_name='LAND')

        response.success = True
        response.message = "Operator land confirmed; LAND mode requested."
        return response        

    def send_set_mode(self, mode_name):
        req = SetMode.Request()
        req.base_mode = 0
        req.custom_mode = mode_name
        # Non-blocking call_async (never block inside a ROS 2 callback!)
        future = self.set_mode_client.call_async(req)
        future.add_done_callback(lambda f: self._on_mode_response(f, mode_name))

    def _on_mode_response(self, future, mode_name):
        elapsed_ms = (time.perf_counter() - self.trigger_start_perf) * 1000.0
        try:
            resp = future.result()
            self.get_logger().warn(
                f"✈️ [FAILSAFE MODE] SetMode('{mode_name}') -> mode_sent={resp.mode_sent} "
                f"(Reaction latency: {elapsed_ms:.2f} ms)"
            )
            self._publish_audit('MODE_SWITCH', mode_name=mode_name, mode_sent=resp.mode_sent, latency_ms=elapsed_ms)
        except Exception as exc:
            self.get_logger().error(f"SetMode('{mode_name}') failed: {exc}")

    def set_ekf_int_param(self, param_id, value_int):
        req = ParamSetV2.Request()
        req.force_set = False
        req.param_id = param_id
        req.value = ParameterValue(
            type=ParameterType.PARAMETER_INTEGER,
            integer_value=int(value_int),
        )
        future = self.param_set_client.call_async(req)
        future.add_done_callback(lambda f: self._on_param_response(f, param_id, value_int))

    def _on_param_response(self, future, param_id, value_int):
        elapsed_ms = (time.perf_counter() - self.trigger_start_perf) * 1000.0
        try:
            resp = future.result()
            self.params_succeeded[param_id] = resp.success
            self.get_logger().warn(
                f"🛡️ [GPS SEVERED] {param_id} = {value_int} -> success={resp.success} "
                f"(Elapsed: {elapsed_ms:.2f} ms)"
            )
        except Exception as exc:
            self.params_succeeded[param_id] = False
            self.get_logger().error(f"ParamSetV2('{param_id}') failed: {exc}")

        self.pending_params -= 1
        if self.pending_params == 0:
            self._publish_audit(
                'GPS_FUSION_SEVERED',
                params=self.params_succeeded,
                latency_ms=elapsed_ms,
            )

    def _publish_audit(self, event_name, **details):
        record = {'event': event_name, 'timestamp': time.time(), **details}
        msg = String()
        msg.data = json.dumps(record)
        self.status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = MitigationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Mitigation Node...")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()