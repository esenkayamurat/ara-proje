"""Push controller for the Husky NAMO project.

M10 implementation:
- Subscribes to /husky_namo/push_request from FSM.
- Subscribes to /husky_namo/detections from perception.
- Publishes TwistStamped to Clearpath mux input:
      /a200_0000/rc_teleop/cmd_vel

Behavior:
- APPROACHING:
    Robot visually aligns to the purple obstacle using error_x.
- PUSHING:
    Starts only when:
        class_id == READY_TO_PUSH
        area_ratio >= push_start_area_ratio
        abs(error_x) <= push_start_max_abs_error_x
- FAR never directly triggers pushing.
- If READY_TO_PUSH is not reached before approach timeout, sequence fails.
"""

from enum import Enum
from typing import Optional

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection3DArray


class PushPhase(Enum):
    IDLE = 'idle'
    APPROACHING = 'approaching'
    PUSHING = 'pushing'
    STOPPING_AFTER_PUSH = 'stopping_after_push'
    RECOVERING = 'recovering'
    COMPLETED = 'completed'
    FAILED = 'failed'


class PushControllerNode(Node):
    """Visual alignment, approach, push and recovery controller."""

    def __init__(self):
        super().__init__('push_controller')

        self.declare_parameter('cmd_vel_topic', '/a200_0000/rc_teleop/cmd_vel')

        self.declare_parameter('detection_topic', '/husky_namo/detections')
        self.declare_parameter('push_request_topic', '/husky_namo/push_request')
        self.declare_parameter('push_status_topic', '/husky_namo/push_status')

        self.declare_parameter('ready_class_id', 'READY_TO_PUSH')
        self.declare_parameter('far_class_id', 'FAR')

        # Visual approach parameters.
        self.declare_parameter('approach_linear_speed', 0.28)
        self.declare_parameter('approach_min_linear_speed', 0.12)
        self.declare_parameter('approach_angular_speed', 0.0)
        self.declare_parameter('approach_timeout_s', 14.0)

        self.declare_parameter('approach_k_w', 0.9)
        self.declare_parameter('approach_max_angular_speed', 0.50)
        self.declare_parameter('approach_center_deadband', 0.08)

        self.declare_parameter('detection_timeout_s', 4.0)

        # Critical:
        # false means do NOT start PUSHING unless the push gate is satisfied.
        self.declare_parameter('force_push_on_approach_timeout', False)

        # M10 push gate:
        # READY_TO_PUSH alone is not enough. The obstacle must also be close
        # and centered enough before physical pushing starts.
        self.declare_parameter('push_start_area_ratio', 0.34)
        self.declare_parameter('push_start_max_abs_error_x', 0.20)

        # Push parameters.
        self.declare_parameter('push_linear_speed', 0.38)
        self.declare_parameter('push_angular_speed', 0.0)
        self.declare_parameter('push_duration_s', 8.0)

        # Recovery parameters.
        self.declare_parameter('recovery_linear_speed', -0.30)
        self.declare_parameter('recovery_angular_speed', 0.0)
        self.declare_parameter('recovery_duration_s', 4.5)

        self.declare_parameter('final_stop_duration_s', 0.4)
        self.declare_parameter('control_rate_hz', 20.0)

        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        detection_topic = self.get_parameter('detection_topic').value
        request_topic = self.get_parameter('push_request_topic').value
        status_topic = self.get_parameter('push_status_topic').value

        self.ready_class_id = str(
            self.get_parameter('ready_class_id').value
        )
        self.far_class_id = str(
            self.get_parameter('far_class_id').value
        )

        self.approach_linear_speed = float(
            self.get_parameter('approach_linear_speed').value
        )
        self.approach_min_linear_speed = float(
            self.get_parameter('approach_min_linear_speed').value
        )
        self.approach_angular_speed = float(
            self.get_parameter('approach_angular_speed').value
        )
        self.approach_timeout_s = float(
            self.get_parameter('approach_timeout_s').value
        )

        self.approach_k_w = float(
            self.get_parameter('approach_k_w').value
        )
        self.approach_max_angular_speed = float(
            self.get_parameter('approach_max_angular_speed').value
        )
        self.approach_center_deadband = float(
            self.get_parameter('approach_center_deadband').value
        )

        self.detection_timeout_s = float(
            self.get_parameter('detection_timeout_s').value
        )
        self.force_push_on_approach_timeout = bool(
            self.get_parameter('force_push_on_approach_timeout').value
        )

        self.push_start_area_ratio = float(
            self.get_parameter('push_start_area_ratio').value
        )
        self.push_start_max_abs_error_x = float(
            self.get_parameter('push_start_max_abs_error_x').value
        )

        self.push_linear_speed = float(
            self.get_parameter('push_linear_speed').value
        )
        self.push_angular_speed = float(
            self.get_parameter('push_angular_speed').value
        )
        self.push_duration_s = float(
            self.get_parameter('push_duration_s').value
        )

        self.recovery_linear_speed = float(
            self.get_parameter('recovery_linear_speed').value
        )
        self.recovery_angular_speed = float(
            self.get_parameter('recovery_angular_speed').value
        )
        self.recovery_duration_s = float(
            self.get_parameter('recovery_duration_s').value
        )

        self.final_stop_duration_s = float(
            self.get_parameter('final_stop_duration_s').value
        )
        control_rate_hz = float(
            self.get_parameter('control_rate_hz').value
        )

        self._cmd_pub = self.create_publisher(
            TwistStamped,
            cmd_vel_topic,
            10
        )
        self._status_pub = self.create_publisher(
            String,
            status_topic,
            10
        )

        self._request_sub = self.create_subscription(
            Bool,
            request_topic,
            self._request_cb,
            10
        )
        self._detection_sub = self.create_subscription(
            Detection3DArray,
            detection_topic,
            self._detection_cb,
            10
        )

        self._timer = self.create_timer(
            1.0 / control_rate_hz,
            self._control_step
        )

        self._phase = PushPhase.IDLE
        self._phase_start_time = None
        self._completed_latched = False
        self._request_active = False

        self._last_detection_class: Optional[str] = None
        self._last_detection_score = 0.0
        self._last_detection_error_x = 0.0
        self._last_detection_depth = float('nan')
        self._last_detection_time = None

        self.get_logger().info(
            f'push_controller started. Publishing cmd_vel on {cmd_vel_topic}'
        )
        self.get_logger().info(
            f'M10 visual approach: '
            f'approach_v={self.approach_linear_speed:.2f}, '
            f'approach_min_v={self.approach_min_linear_speed:.2f}, '
            f'k_w={self.approach_k_w:.2f}, '
            f'w_max={self.approach_max_angular_speed:.2f}, '
            f'deadband={self.approach_center_deadband:.2f}'
        )
        self.get_logger().info(
            f'M10 push gate: '
            f'area_ratio>={self.push_start_area_ratio:.3f}, '
            f'abs(error_x)<={self.push_start_max_abs_error_x:.3f}, '
            f'force_push_on_timeout={self.force_push_on_approach_timeout}'
        )

        self._publish_status(PushPhase.IDLE.value)

    def _request_cb(self, msg: Bool) -> None:
        self._request_active = bool(msg.data)

        if msg.data:
            if self._completed_latched:
                return

            if self._phase == PushPhase.IDLE:
                if self._is_push_start_allowed():
                    self._set_phase(PushPhase.PUSHING)
                else:
                    self._set_phase(PushPhase.APPROACHING)

        else:
            if self._phase not in (PushPhase.IDLE, PushPhase.COMPLETED):
                self.get_logger().info('push_request=false -> stopping sequence')
                self._stop_robot()

            self._phase = PushPhase.IDLE
            self._phase_start_time = None
            self._completed_latched = False
            self._publish_status(PushPhase.IDLE.value)

    def _detection_cb(self, msg: Detection3DArray) -> None:
        if len(msg.detections) == 0:
            return

        detection = msg.detections[0]

        if len(detection.results) == 0:
            return

        hypothesis = detection.results[0].hypothesis

        self._last_detection_class = hypothesis.class_id
        self._last_detection_score = float(hypothesis.score)

        # Detector convention:
        # bbox.center.position.x = normalized horizontal image error.
        # bbox.center.position.z = depth estimate.
        self._last_detection_error_x = float(
            detection.bbox.center.position.x
        )
        self._last_detection_depth = float(
            detection.bbox.center.position.z
        )

        self._last_detection_time = self.get_clock().now()

    def _control_step(self) -> None:
        if self._phase == PushPhase.IDLE:
            return

        if self._phase_start_time is None:
            self._phase_start_time = self.get_clock().now()

        elapsed_s = self._elapsed_in_phase_s()

        if self._phase == PushPhase.APPROACHING:
            self._handle_approaching(elapsed_s)
            return

        if self._phase == PushPhase.PUSHING:
            self._handle_pushing(elapsed_s)
            return

        if self._phase == PushPhase.STOPPING_AFTER_PUSH:
            self._handle_stopping_after_push(elapsed_s)
            return

        if self._phase == PushPhase.RECOVERING:
            self._handle_recovering(elapsed_s)
            return

        if self._phase == PushPhase.COMPLETED:
            self._cmd_pub.publish(self._make_zero_twist())
            self._completed_latched = True
            return

        if self._phase == PushPhase.FAILED:
            self._cmd_pub.publish(self._make_zero_twist())
            self._completed_latched = True
            return

    def _handle_approaching(self, elapsed_s: float) -> None:
        detection_fresh = self._is_detection_fresh()

        if detection_fresh and self._is_push_start_allowed():
            self.get_logger().info(
                'Push gate satisfied during visual approach -> pushing'
            )
            self._set_phase(PushPhase.PUSHING)
            return

        if elapsed_s >= self.approach_timeout_s:
            if self.force_push_on_approach_timeout:
                self.get_logger().warn(
                    f'approach timeout after {elapsed_s:.2f} s, forcing PUSHING'
                )
                self._set_phase(PushPhase.PUSHING)
                return

            self.get_logger().warn(
                f'approach timeout after {elapsed_s:.2f} s -> failed; '
                'push gate was not satisfied'
            )
            self._stop_robot()
            self._set_phase(PushPhase.FAILED)
            return

        linear_x, angular_z = self._make_approach_command(detection_fresh)

        self._cmd_pub.publish(
            self._make_twist(
                linear_x=linear_x,
                angular_z=angular_z
            )
        )

    def _make_approach_command(self, detection_fresh: bool) -> tuple[float, float]:
        if not detection_fresh:
            # If detection is temporarily lost, keep moving slowly forward.
            # This keeps rc_teleop active and prevents immediate Nav2 dominance.
            return self.approach_min_linear_speed, 0.0

        error_x = self._last_detection_error_x

        if abs(error_x) < self.approach_center_deadband:
            angular_z = 0.0
        else:
            # In this Gazebo/Husky camera-command setup:
            # error_x > 0 means obstacle appears on the right side of the image,
            # and positive angular.z was verified to turn the robot correctly
            # toward the obstacle.
            angular_z = self.approach_k_w * error_x
            angular_z = self._clip(
                angular_z,
                -self.approach_max_angular_speed,
                self.approach_max_angular_speed
            )

        # Reduce forward speed when the object is far from image center.
        error_abs = min(1.0, abs(error_x))
        speed_scale = max(0.35, 1.0 - error_abs)

        linear_x = self.approach_linear_speed * speed_scale
        linear_x = max(self.approach_min_linear_speed, linear_x)

        return linear_x, angular_z

    def _is_push_start_allowed(self) -> bool:
        if self._last_detection_class != self.ready_class_id:
            return False

        if not self._is_detection_fresh():
            return False

        area_ok = self._last_detection_score >= self.push_start_area_ratio
        center_ok = (
            abs(self._last_detection_error_x)
            <= self.push_start_max_abs_error_x
        )

        return area_ok and center_ok

    def _handle_pushing(self, elapsed_s: float) -> None:
        if elapsed_s >= self.push_duration_s:
            self._stop_robot()
            self._set_phase(PushPhase.STOPPING_AFTER_PUSH)
            return

        self._cmd_pub.publish(
            self._make_twist(
                linear_x=self.push_linear_speed,
                angular_z=self.push_angular_speed
            )
        )

    def _handle_stopping_after_push(self, elapsed_s: float) -> None:
        self._cmd_pub.publish(self._make_zero_twist())

        if elapsed_s >= self.final_stop_duration_s:
            self._set_phase(PushPhase.RECOVERING)

    def _handle_recovering(self, elapsed_s: float) -> None:
        if elapsed_s >= self.recovery_duration_s:
            self._stop_robot()
            self._set_phase(PushPhase.COMPLETED)
            return

        self._cmd_pub.publish(
            self._make_twist(
                linear_x=self.recovery_linear_speed,
                angular_z=self.recovery_angular_speed
            )
        )

    def _set_phase(self, new_phase: PushPhase) -> None:
        old_phase = self._phase
        self._phase = new_phase
        self._phase_start_time = self.get_clock().now()

        self._publish_status(new_phase.value)

        self.get_logger().info(
            f'push phase transition: {old_phase.value} -> {new_phase.value} '
            f'(detection={self._last_detection_class}, '
            f'score={self._last_detection_score:.3f}, '
            f'error_x={self._last_detection_error_x:.3f})'
        )

        if new_phase in (PushPhase.COMPLETED, PushPhase.FAILED):
            self._completed_latched = True
            self.get_logger().info(f'push sequence ended with {new_phase.value}')

    def _elapsed_in_phase_s(self) -> float:
        if self._phase_start_time is None:
            return 0.0

        return (
            self.get_clock().now() - self._phase_start_time
        ).nanoseconds / 1e9

    def _is_detection_fresh(self) -> bool:
        if self._last_detection_time is None:
            return False

        now = self.get_clock().now()
        age_s = (now - self._last_detection_time).nanoseconds / 1e9

        return age_s <= self.detection_timeout_s

    def _make_twist(self, linear_x: float, angular_z: float) -> TwistStamped:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'

        msg.twist.linear.x = linear_x
        msg.twist.angular.z = angular_z

        return msg

    def _make_zero_twist(self) -> TwistStamped:
        return self._make_twist(0.0, 0.0)

    def _stop_robot(self) -> None:
        for _ in range(8):
            self._cmd_pub.publish(self._make_zero_twist())

    def _publish_status(self, status: str) -> None:
        msg = String()
        msg.data = status
        self._status_pub.publish(msg)

    @staticmethod
    def _clip(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def destroy_node(self):
        self._stop_robot()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PushControllerNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_robot()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()