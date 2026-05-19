"""World model node for the Husky NAMO project.

M11-C scope:
- Subscribes to /husky_namo/detections.
- Subscribes to /a200_0000/amcl_pose.
- Estimates an approximate movable obstacle pose in the map frame.
- Smooths object_x/object_y over time.
- Maintains a simple confidence score.
- Publishes:
    /husky_namo/world_model_debug      std_msgs/String
    /husky_namo/tracked_obstacle       std_msgs/String JSON

This node does not control the robot.
It does not publish cmd_vel.
It does not modify FSM state.

Detection convention from color_obstacle_detector:
- detection.results[0].hypothesis.class_id:
    FAR or READY_TO_PUSH
- detection.results[0].hypothesis.score:
    area_ratio
- detection.bbox.center.position.x:
    normalized horizontal image error_x
    object left  -> negative
    object right -> positive
- detection.bbox.center.position.z:
    depth estimate in meters if available, otherwise NaN
"""

import json
import math
from typing import Optional

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseWithCovarianceStamped
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray


class WorldModelNode(Node):
    """Tracks a coarse movable obstacle estimate in map frame."""

    def __init__(self):
        super().__init__('world_model_node')

        self.declare_parameter('detection_topic', '/husky_namo/detections')
        self.declare_parameter('amcl_pose_topic', '/a200_0000/amcl_pose')

        self.declare_parameter('debug_topic', '/husky_namo/world_model_debug')
        self.declare_parameter(
            'tracked_obstacle_topic',
            '/husky_namo/tracked_obstacle'
        )

        self.declare_parameter('camera_horizontal_fov_deg', 70.0)

        self.declare_parameter('area_distance_gain', 0.55)
        self.declare_parameter('min_valid_depth_m', 0.10)
        self.declare_parameter('max_valid_depth_m', 8.0)

        self.declare_parameter('object_timeout_s', 1.0)
        self.declare_parameter('debug_publish_rate_hz', 5.0)
        self.declare_parameter('debug_log_period_s', 1.0)

        # M11-B / M11-C smoothing and confidence parameters.
        self.declare_parameter('smoothing_alpha', 0.20)
        self.declare_parameter('confidence_increase', 0.06)
        self.declare_parameter('confidence_decrease', 0.10)
        self.declare_parameter('min_tracked_confidence', 0.55)
        self.declare_parameter('max_position_jump_m', 1.50)

        detection_topic = self.get_parameter('detection_topic').value
        amcl_pose_topic = self.get_parameter('amcl_pose_topic').value
        debug_topic = self.get_parameter('debug_topic').value
        tracked_obstacle_topic = self.get_parameter(
            'tracked_obstacle_topic'
        ).value

        self.camera_horizontal_fov_rad = math.radians(
            float(self.get_parameter('camera_horizontal_fov_deg').value)
        )
        self.area_distance_gain = float(
            self.get_parameter('area_distance_gain').value
        )
        self.min_valid_depth_m = float(
            self.get_parameter('min_valid_depth_m').value
        )
        self.max_valid_depth_m = float(
            self.get_parameter('max_valid_depth_m').value
        )
        self.object_timeout_s = float(
            self.get_parameter('object_timeout_s').value
        )
        debug_publish_rate_hz = float(
            self.get_parameter('debug_publish_rate_hz').value
        )
        self.debug_log_period_s = float(
            self.get_parameter('debug_log_period_s').value
        )

        self.smoothing_alpha = float(
            self.get_parameter('smoothing_alpha').value
        )
        self.confidence_increase = float(
            self.get_parameter('confidence_increase').value
        )
        self.confidence_decrease = float(
            self.get_parameter('confidence_decrease').value
        )
        self.min_tracked_confidence = float(
            self.get_parameter('min_tracked_confidence').value
        )
        self.max_position_jump_m = float(
            self.get_parameter('max_position_jump_m').value
        )

        self._detection_sub = self.create_subscription(
            Detection3DArray,
            detection_topic,
            self._detection_cb,
            10
        )
        self._amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            amcl_pose_topic,
            self._amcl_pose_cb,
            10
        )

        self._debug_pub = self.create_publisher(
            String,
            debug_topic,
            10
        )
        self._tracked_obstacle_pub = self.create_publisher(
            String,
            tracked_obstacle_topic,
            10
        )

        self._timer = self.create_timer(
            1.0 / debug_publish_rate_hz,
            self._tick
        )

        self._latest_robot_pose: Optional[PoseWithCovarianceStamped] = None

        self._latest_detection_class: Optional[str] = None
        self._latest_area_ratio = 0.0
        self._latest_error_x = 0.0
        self._latest_depth_m = float('nan')
        self._latest_detection_time = None

        self._raw_object_x = float('nan')
        self._raw_object_y = float('nan')

        self._filtered_object_x = float('nan')
        self._filtered_object_y = float('nan')
        self._filtered_distance_m = float('nan')
        self._filtered_bearing_rad = float('nan')

        self._object_confidence = 0.0
        self._object_initialized = False

        self._last_debug_log_time = self.get_clock().now()

        self.get_logger().info(
            'world_model_node M11-C started '
            f'(detections={detection_topic}, amcl_pose={amcl_pose_topic}, '
            f'debug={debug_topic}, tracked={tracked_obstacle_topic})'
        )
        self.get_logger().info(
            f'camera_horizontal_fov_deg='
            f'{math.degrees(self.camera_horizontal_fov_rad):.1f}, '
            f'area_distance_gain={self.area_distance_gain:.2f}, '
            f'smoothing_alpha={self.smoothing_alpha:.2f}, '
            f'min_tracked_confidence={self.min_tracked_confidence:.2f}'
        )

    def _amcl_pose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        self._latest_robot_pose = msg

    def _detection_cb(self, msg: Detection3DArray) -> None:
        if len(msg.detections) == 0:
            return

        detection = msg.detections[0]

        if len(detection.results) == 0:
            return

        hypothesis = detection.results[0].hypothesis

        self._latest_detection_class = hypothesis.class_id
        self._latest_area_ratio = float(hypothesis.score)
        self._latest_error_x = float(detection.bbox.center.position.x)
        self._latest_depth_m = float(detection.bbox.center.position.z)
        self._latest_detection_time = self.get_clock().now()

    def _tick(self) -> None:
        self._update_world_model()

        debug_text = self._make_debug_text()
        tracked_json = self._make_tracked_obstacle_json()

        debug_msg = String()
        debug_msg.data = debug_text
        self._debug_pub.publish(debug_msg)

        tracked_msg = String()
        tracked_msg.data = tracked_json
        self._tracked_obstacle_pub.publish(tracked_msg)

        self._log_debug_periodically(debug_text)

    def _update_world_model(self) -> None:
        detection_fresh = self._is_detection_fresh()

        if self._latest_robot_pose is None:
            self._decrease_confidence()
            return

        if not detection_fresh:
            self._decrease_confidence()
            return

        robot_x = self._latest_robot_pose.pose.pose.position.x
        robot_y = self._latest_robot_pose.pose.pose.position.y
        robot_yaw = self._yaw_from_quaternion_msg(
            self._latest_robot_pose.pose.pose.orientation
        )

        estimated_distance = self._estimate_object_distance_m()
        bearing = self._estimate_object_bearing_rad()

        raw_object_x, raw_object_y = self._project_object_to_map(
            robot_x=robot_x,
            robot_y=robot_y,
            robot_yaw=robot_yaw,
            distance_m=estimated_distance,
            bearing_rad=bearing
        )

        self._raw_object_x = raw_object_x
        self._raw_object_y = raw_object_y

        if not self._object_initialized:
            self._filtered_object_x = raw_object_x
            self._filtered_object_y = raw_object_y
            self._filtered_distance_m = estimated_distance
            self._filtered_bearing_rad = bearing
            self._object_initialized = True
            self._increase_confidence()
            return

        jump_m = self._distance_2d(
            raw_object_x,
            raw_object_y,
            self._filtered_object_x,
            self._filtered_object_y
        )

        if jump_m > self.max_position_jump_m:
            alpha = min(0.05, self.smoothing_alpha)
        else:
            alpha = self.smoothing_alpha

        self._filtered_object_x = self._ema(
            old_value=self._filtered_object_x,
            new_value=raw_object_x,
            alpha=alpha
        )
        self._filtered_object_y = self._ema(
            old_value=self._filtered_object_y,
            new_value=raw_object_y,
            alpha=alpha
        )
        self._filtered_distance_m = self._ema(
            old_value=self._filtered_distance_m,
            new_value=estimated_distance,
            alpha=alpha
        )
        self._filtered_bearing_rad = self._ema(
            old_value=self._filtered_bearing_rad,
            new_value=bearing,
            alpha=alpha
        )

        self._increase_confidence()

    def _make_debug_text(self) -> str:
        robot_x, robot_y, robot_yaw = self._get_robot_pose_values()

        object_seen = self._is_detection_fresh()
        object_tracked = self._is_object_tracked()

        if self._latest_robot_pose is None:
            return (
                'world_model: robot_pose_available=false, '
                f'object_seen={str(object_seen).lower()}, '
                f'object_tracked={str(object_tracked).lower()}, '
                f'confidence={self._object_confidence:.3f}'
            )

        if not self._object_initialized:
            return (
                'world_model: '
                f'object_seen={str(object_seen).lower()}, '
                f'object_tracked={str(object_tracked).lower()}, '
                f'confidence={self._object_confidence:.3f}, '
                f'robot_x={robot_x:.3f}, '
                f'robot_y={robot_y:.3f}, '
                f'robot_yaw={robot_yaw:.3f}'
            )

        return (
            'world_model: '
            f'object_seen={str(object_seen).lower()}, '
            f'object_tracked={str(object_tracked).lower()}, '
            f'confidence={self._object_confidence:.3f}, '
            f'class_id={self._latest_detection_class}, '
            f'area_ratio={self._latest_area_ratio:.3f}, '
            f'error_x={self._latest_error_x:.3f}, '
            f'depth_m={self._format_float(self._latest_depth_m)}, '
            f'raw_object_x={self._format_float(self._raw_object_x)}, '
            f'raw_object_y={self._format_float(self._raw_object_y)}, '
            f'filtered_object_x={self._format_float(self._filtered_object_x)}, '
            f'filtered_object_y={self._format_float(self._filtered_object_y)}, '
            f'filtered_distance_m={self._format_float(self._filtered_distance_m)}, '
            f'filtered_bearing_rad={self._format_float(self._filtered_bearing_rad)}, '
            f'robot_x={robot_x:.3f}, '
            f'robot_y={robot_y:.3f}, '
            f'robot_yaw={robot_yaw:.3f}'
        )

    def _make_tracked_obstacle_json(self) -> str:
        robot_x, robot_y, robot_yaw = self._get_robot_pose_values()

        object_seen = self._is_detection_fresh()
        object_tracked = self._is_object_tracked()

        payload = {
            'stamp_sec': self.get_clock().now().to_msg().sec,
            'stamp_nanosec': self.get_clock().now().to_msg().nanosec,

            'object_seen': object_seen,
            'object_tracked': object_tracked,
            'confidence': round(self._object_confidence, 4),

            'class_id': self._latest_detection_class,
            'area_ratio': self._safe_float(self._latest_area_ratio),
            'error_x': self._safe_float(self._latest_error_x),
            'depth_m': self._safe_float(self._latest_depth_m),

            'raw_object_x': self._safe_float(self._raw_object_x),
            'raw_object_y': self._safe_float(self._raw_object_y),

            'object_x': self._safe_float(self._filtered_object_x),
            'object_y': self._safe_float(self._filtered_object_y),
            'object_distance_m': self._safe_float(self._filtered_distance_m),
            'object_bearing_rad': self._safe_float(self._filtered_bearing_rad),

            'robot_pose_available': self._latest_robot_pose is not None,
            'robot_x': self._safe_float(robot_x),
            'robot_y': self._safe_float(robot_y),
            'robot_yaw': self._safe_float(robot_yaw),
        }

        return json.dumps(payload, ensure_ascii=False)

    def _get_robot_pose_values(self) -> tuple[float, float, float]:
        if self._latest_robot_pose is None:
            return float('nan'), float('nan'), float('nan')

        robot_x = self._latest_robot_pose.pose.pose.position.x
        robot_y = self._latest_robot_pose.pose.pose.position.y
        robot_yaw = self._yaw_from_quaternion_msg(
            self._latest_robot_pose.pose.pose.orientation
        )

        return robot_x, robot_y, robot_yaw

    def _is_detection_fresh(self) -> bool:
        if self._latest_detection_time is None:
            return False

        now = self.get_clock().now()
        age_s = (now - self._latest_detection_time).nanoseconds / 1e9

        return age_s <= self.object_timeout_s

    def _estimate_object_distance_m(self) -> float:
        if self._is_valid_depth(self._latest_depth_m):
            return self._latest_depth_m

        if self._latest_area_ratio <= 1e-6:
            return self.max_valid_depth_m

        estimated = self.area_distance_gain / math.sqrt(self._latest_area_ratio)

        return self._clip(
            estimated,
            self.min_valid_depth_m,
            self.max_valid_depth_m
        )

    def _estimate_object_bearing_rad(self) -> float:
        half_fov = self.camera_horizontal_fov_rad / 2.0
        return self._latest_error_x * half_fov

    @staticmethod
    def _project_object_to_map(
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        distance_m: float,
        bearing_rad: float
    ) -> tuple[float, float]:
        object_yaw = robot_yaw + bearing_rad

        object_x = robot_x + distance_m * math.cos(object_yaw)
        object_y = robot_y + distance_m * math.sin(object_yaw)

        return object_x, object_y

    def _is_valid_depth(self, depth_m: float) -> bool:
        if not math.isfinite(depth_m):
            return False

        return self.min_valid_depth_m <= depth_m <= self.max_valid_depth_m

    def _is_object_tracked(self) -> bool:
        return self._object_confidence >= self.min_tracked_confidence

    def _increase_confidence(self) -> None:
        self._object_confidence = self._clip(
            self._object_confidence + self.confidence_increase,
            0.0,
            1.0
        )

    def _decrease_confidence(self) -> None:
        self._object_confidence = self._clip(
            self._object_confidence - self.confidence_decrease,
            0.0,
            1.0
        )

        if self._object_confidence <= 0.0:
            self._object_initialized = False
            self._filtered_object_x = float('nan')
            self._filtered_object_y = float('nan')
            self._filtered_distance_m = float('nan')
            self._filtered_bearing_rad = float('nan')
            self._raw_object_x = float('nan')
            self._raw_object_y = float('nan')
            self._latest_detection_class = None
            self._latest_area_ratio = 0.0
            self._latest_error_x = 0.0
            self._latest_depth_m = float('nan')

    @staticmethod
    def _ema(old_value: float, new_value: float, alpha: float) -> float:
        if not math.isfinite(old_value):
            return new_value

        return (1.0 - alpha) * old_value + alpha * new_value

    @staticmethod
    def _distance_2d(
        x1: float,
        y1: float,
        x2: float,
        y2: float
    ) -> float:
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return 0.0

        return math.hypot(x1 - x2, y1 - y2)

    def _log_debug_periodically(self, text: str) -> None:
        now = self.get_clock().now()
        elapsed_s = (now - self._last_debug_log_time).nanoseconds / 1e9

        if elapsed_s >= self.debug_log_period_s:
            self.get_logger().info(text)
            self._last_debug_log_time = now

    @staticmethod
    def _yaw_from_quaternion_msg(q) -> float:
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)

        return math.atan2(siny_cosp, cosy_cosp)

    @staticmethod
    def _clip(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    @staticmethod
    def _format_float(value: float) -> str:
        if not math.isfinite(value):
            return 'nan'

        return f'{value:.3f}'

    @staticmethod
    def _safe_float(value: float):
        if value is None:
            return None

        if not isinstance(value, float):
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None

        if not math.isfinite(value):
            return None

        return round(value, 4)


def main(args=None):
    rclpy.init(args=args)
    node = WorldModelNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()