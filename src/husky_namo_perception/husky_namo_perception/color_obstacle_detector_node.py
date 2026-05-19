"""Color-based movable obstacle detector.

M7 implementation:
- Detects the purple movable obstacle using HSV masking.
- Computes area_ratio.
- Computes normalized horizontal image error.

Publishing convention:
- Empty Detection3DArray means no valid purple obstacle detected.
- detection.results[0].hypothesis.class_id:
    FAR or READY_TO_PUSH
- detection.results[0].hypothesis.score:
    area_ratio
- detection.bbox.center.position.x:
    normalized horizontal error in image:
        object on left  -> negative
        object centered -> near zero
        object on right -> positive
- detection.bbox.center.position.z:
    depth estimate in meters if available, otherwise NaN
"""

import math
from typing import Optional, Tuple

import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from cv_bridge import CvBridge

from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import (
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)


class ColorObstacleDetectorNode(Node):
    """Detects a purple movable obstacle from RGB image stream."""

    def __init__(self):
        super().__init__('color_obstacle_detector')

        self.declare_parameter(
            'color_image_topic',
            '/a200_0000/sensors/camera_0/color/image'
        )
        self.declare_parameter(
            'depth_image_topic',
            '/a200_0000/sensors/camera_0/depth/image'
        )
        self.declare_parameter(
            'camera_info_topic',
            '/a200_0000/sensors/camera_0/color/camera_info'
        )
        self.declare_parameter(
            'detections_topic',
            '/husky_namo/detections'
        )

        self.declare_parameter('hsv_lower', [115, 30, 30])
        self.declare_parameter('hsv_upper', [170, 255, 255])

        self.declare_parameter('min_area_ratio', 0.005)
        self.declare_parameter('trigger_area_ratio', 0.30)
        self.declare_parameter('consistent_frames_required', 1)
        self.declare_parameter('debug_log_period_s', 0.5)

        color_topic = self.get_parameter('color_image_topic').value
        depth_topic = self.get_parameter('depth_image_topic').value
        info_topic = self.get_parameter('camera_info_topic').value
        det_topic = self.get_parameter('detections_topic').value

        self.hsv_lower = np.array(
            self.get_parameter('hsv_lower').value,
            dtype=np.uint8
        )
        self.hsv_upper = np.array(
            self.get_parameter('hsv_upper').value,
            dtype=np.uint8
        )
        self.min_area_ratio = float(
            self.get_parameter('min_area_ratio').value
        )
        self.trigger_area_ratio = float(
            self.get_parameter('trigger_area_ratio').value
        )
        self.consistent_frames_required = int(
            self.get_parameter('consistent_frames_required').value
        )
        self.debug_log_period_s = float(
            self.get_parameter('debug_log_period_s').value
        )

        self.bridge = CvBridge()

        self.detection_pub = self.create_publisher(
            Detection3DArray,
            det_topic,
            10
        )

        self.color_sub = self.create_subscription(
            Image,
            color_topic,
            self._color_cb,
            10
        )
        self.depth_sub = self.create_subscription(
            Image,
            depth_topic,
            self._depth_cb,
            10
        )
        self.info_sub = self.create_subscription(
            CameraInfo,
            info_topic,
            self._info_cb,
            10
        )

        self._latest_depth_msg: Optional[Image] = None
        self._camera_info: Optional[CameraInfo] = None
        self._consecutive_detections = 0
        self._last_debug_log_time = self.get_clock().now()

        self.get_logger().info(
            'color_obstacle_detector started '
            f'(color={color_topic}, depth={depth_topic}, '
            f'camera_info={info_topic}, detections={det_topic})'
        )
        self.get_logger().info(
            f'HSV lower={self.hsv_lower.tolist()}, '
            f'upper={self.hsv_upper.tolist()}, '
            f'min_area_ratio={self.min_area_ratio:.3f}, '
            f'trigger_area_ratio={self.trigger_area_ratio:.3f}'
        )

    def _depth_cb(self, msg: Image) -> None:
        self._latest_depth_msg = msg

    def _info_cb(self, msg: CameraInfo) -> None:
        self._camera_info = msg

    def _color_cb(self, msg: Image) -> None:
        try:
            bgr_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )
        except Exception as exc:
            self.get_logger().warn(f'Failed to convert color image: {exc}')
            self._publish_empty(msg)
            return

        detection_result = self._detect_purple_obstacle(bgr_image)

        if detection_result is None:
            self._consecutive_detections = 0
            self._publish_empty(msg)
            self._log_debug('No valid purple obstacle detected.')
            return

        center_u, center_v, area_ratio, bbox_xywh, image_width = detection_result

        self._consecutive_detections += 1

        if self._consecutive_detections < self.consistent_frames_required:
            self._publish_empty(msg)
            self._log_debug(
                'Purple candidate seen, waiting for consistency: '
                f'{self._consecutive_detections}/'
                f'{self.consistent_frames_required}'
            )
            return

        normalized_error_x = self._compute_normalized_error_x(
            center_u=center_u,
            image_width=image_width
        )

        depth_m = self._estimate_depth_m(center_u, center_v, bbox_xywh)

        detection_msg = self._make_detection_msg(
            header_msg=msg,
            area_ratio=area_ratio,
            normalized_error_x=normalized_error_x,
            depth_m=depth_m
        )

        array_msg = Detection3DArray()
        array_msg.header = msg.header
        array_msg.detections.append(detection_msg)

        self.detection_pub.publish(array_msg)

        state = 'READY_TO_PUSH' if area_ratio >= self.trigger_area_ratio else 'FAR'
        depth_text = 'nan' if math.isnan(depth_m) else f'{depth_m:.2f} m'

        self._log_debug(
            f'DETECTED state={state}, '
            f'area_ratio={area_ratio:.3f}, '
            f'error_x={normalized_error_x:.3f}, '
            f'center=({center_u}, {center_v}), '
            f'depth={depth_text}'
        )

    def _detect_purple_obstacle(
        self,
        bgr_image: np.ndarray
    ) -> Optional[Tuple[int, int, float, Tuple[int, int, int, int], int]]:
        height, width = bgr_image.shape[:2]
        image_area = float(height * width)

        hsv_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(hsv_image, self.hsv_lower, self.hsv_upper)

        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        largest_contour = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(largest_contour))
        area_ratio = contour_area / image_area

        if area_ratio < self.min_area_ratio:
            return None

        moments = cv2.moments(largest_contour)
        if abs(moments['m00']) < 1e-6:
            return None

        center_u = int(moments['m10'] / moments['m00'])
        center_v = int(moments['m01'] / moments['m00'])

        x, y, w, h = cv2.boundingRect(largest_contour)

        return center_u, center_v, area_ratio, (x, y, w, h), width

    @staticmethod
    def _compute_normalized_error_x(center_u: int, image_width: int) -> float:
        image_center_u = image_width / 2.0

        if image_center_u <= 1e-6:
            return 0.0

        error_x = (float(center_u) - image_center_u) / image_center_u

        return max(-1.0, min(1.0, error_x))

    def _estimate_depth_m(
        self,
        center_u: int,
        center_v: int,
        bbox_xywh: Tuple[int, int, int, int]
    ) -> float:
        if self._latest_depth_msg is None:
            return float('nan')

        try:
            depth_image = self.bridge.imgmsg_to_cv2(
                self._latest_depth_msg,
                desired_encoding='passthrough'
            )
        except Exception as exc:
            self.get_logger().warn(f'Failed to convert depth image: {exc}')
            return float('nan')

        if depth_image is None:
            return float('nan')

        x, y, w, h = bbox_xywh
        roi_half_size = max(4, min(w, h) // 8)

        height, width = depth_image.shape[:2]

        u_min = max(0, center_u - roi_half_size)
        u_max = min(width, center_u + roi_half_size)
        v_min = max(0, center_v - roi_half_size)
        v_max = min(height, center_v + roi_half_size)

        if u_max <= u_min or v_max <= v_min:
            return float('nan')

        roi = depth_image[v_min:v_max, u_min:u_max]

        if roi.size == 0:
            return float('nan')

        roi = roi.astype(np.float32)

        if self._latest_depth_msg.encoding == '16UC1':
            roi = roi / 1000.0

        valid = roi[np.isfinite(roi)]
        valid = valid[valid > 0.05]

        if valid.size == 0:
            return float('nan')

        return float(np.median(valid))

    def _make_detection_msg(
        self,
        header_msg: Image,
        area_ratio: float,
        normalized_error_x: float,
        depth_m: float
    ) -> Detection3D:
        detection = Detection3D()
        detection.header = header_msg.header

        state = 'READY_TO_PUSH' if area_ratio >= self.trigger_area_ratio else 'FAR'
        detection.id = f'purple_movable_obstacle:{state}'

        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = state
        hypothesis.hypothesis.score = float(area_ratio)

        detection.results.append(hypothesis)

        # M7 convention:
        # bbox.center.position.x stores normalized horizontal image error.
        # bbox.center.position.z stores estimated depth if available.
        detection.bbox.center.position.x = float(normalized_error_x)
        detection.bbox.center.position.y = 0.0
        detection.bbox.center.position.z = float(depth_m)
        detection.bbox.center.orientation.w = 1.0

        detection.bbox.size.x = 0.55
        detection.bbox.size.y = 0.55
        detection.bbox.size.z = 0.80

        return detection

    def _publish_empty(self, header_msg: Image) -> None:
        array_msg = Detection3DArray()
        array_msg.header = header_msg.header
        self.detection_pub.publish(array_msg)

    def _log_debug(self, text: str) -> None:
        now = self.get_clock().now()
        elapsed = (now - self._last_debug_log_time).nanoseconds / 1e9

        if elapsed >= self.debug_log_period_s:
            self.get_logger().info(text)
            self._last_debug_log_time = now


def main(args=None):
    rclpy.init(args=args)
    node = ColorObstacleDetectorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()