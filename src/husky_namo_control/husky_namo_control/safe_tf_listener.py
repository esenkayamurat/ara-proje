"""Crash-safe TF listener.

The stock tf2_ros.TransformListener calls Buffer.set_transform() directly
inside its subscription callback. If a single incoming transform has a
malformed stamp (a known issue with some Clearpath / Jazzy setups), the
callback raises and the executor kills the whole node.

SafeTransformListener wraps each transform in its own try/except so one bad
message is dropped instead of crashing the process. The public surface
(buffer.lookup_transform, buffer.transform) is unchanged.
"""

from tf2_msgs.msg import TFMessage
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy


class SafeTransformListener:
    """Drop-in replacement for tf2_ros.TransformListener that never crashes."""

    def __init__(self, buffer, node, tf_topic='/tf', tf_static_topic='/tf_static'):
        self.buffer = buffer
        self.node = node
        self._authority = 'safe_tf_listener'

        dynamic_qos = QoSProfile(depth=100)

        static_qos = QoSProfile(
            depth=100,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
        )

        self._sub_dynamic = node.create_subscription(
            TFMessage, tf_topic, self._dynamic_cb, dynamic_qos
        )
        self._sub_static = node.create_subscription(
            TFMessage, tf_static_topic, self._static_cb, static_qos
        )

    def _dynamic_cb(self, msg: TFMessage) -> None:
        for transform in msg.transforms:
            try:
                self.buffer.set_transform(transform, self._authority)
            except Exception:  # noqa: BLE001
                # One malformed transform must not kill the node.
                continue

    def _static_cb(self, msg: TFMessage) -> None:
        for transform in msg.transforms:
            try:
                self.buffer.set_transform_static(transform, self._authority)
            except Exception:  # noqa: BLE001
                continue