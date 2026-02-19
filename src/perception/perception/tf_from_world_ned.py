#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

import tf2_ros
from geometry_msgs.msg import TransformStamped


def clean_frame(frame: str) -> str:
    if frame is None:
        return ""
    frame = frame.strip()
    while frame.startswith("/"):
        frame = frame[1:]
    return frame


class TFToTopics(Node):
    def __init__(self):
        super().__init__("tf_to_topics")

        # Frames
        self.declare_parameter("world_frame", "world_ned")

        self.declare_parameter("gt_child_frame", "pez/ground_truth")
        self.declare_parameter("pez_child_frame", "pez_frame")
        self.declare_parameter("blueboat_child_frame", "blueboat/base_link")

        # Topics de salida
        self.declare_parameter("gt_topic", "pez/groundtruth_tf")
        self.declare_parameter("pez_topic", "pez/frame_tf")
        self.declare_parameter("blueboat_topic", "blueboat/base_link_tf")

        # Rate
        self.declare_parameter("rate", 30.0)

        self.world_frame = clean_frame(self.get_parameter("world_frame").value)
        self.gt_child = clean_frame(self.get_parameter("gt_child_frame").value)
        self.pez_child = clean_frame(self.get_parameter("pez_child_frame").value)
        self.blueboat_child = clean_frame(self.get_parameter("blueboat_child_frame").value)

        self.gt_topic = self.get_parameter("gt_topic").value
        self.pez_topic = self.get_parameter("pez_topic").value
        self.blueboat_topic = self.get_parameter("blueboat_topic").value

        rate_hz = float(self.get_parameter("rate").value)
        period = 1.0 / max(rate_hz, 1e-6)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.pub_gt = self.create_publisher(TransformStamped, self.gt_topic, qos)
        self.pub_pez = self.create_publisher(TransformStamped, self.pez_topic, qos)
        self.pub_blueboat = self.create_publisher(TransformStamped, self.blueboat_topic, qos)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.timer = self.create_timer(period, self.on_timer)

        self.get_logger().info(f"world_frame: {self.world_frame}")
        self.get_logger().info(f"GT input TF:        {self.world_frame} -> {self.gt_child}  | topic: {self.gt_topic}")
        self.get_logger().info(f"PEZ input TF:       {self.world_frame} -> {self.pez_child} | topic: {self.pez_topic}")
        self.get_logger().info(f"BLUEBOAT input TF:  {self.world_frame} -> {self.blueboat_child} | topic: {self.blueboat_topic}")
        self.get_logger().info(f"rate: {rate_hz} Hz")

    def on_timer(self):

        # world -> gt_child
        try:
            t_gt = self.tf_buffer.lookup_transform(
                self.world_frame,
                self.gt_child,
                rclpy.time.Time()
            )
            t_gt.header.stamp = self.get_clock().now().to_msg()
            self.pub_gt.publish(t_gt)
        except Exception as e:
            self.get_logger().debug(f"No TF GT ({self.world_frame}->{self.gt_child}): {e}")

        # world -> pez_child
        try:
            t_pez = self.tf_buffer.lookup_transform(
                self.world_frame,
                self.pez_child,
                rclpy.time.Time()
            )
            t_pez.header.stamp = self.get_clock().now().to_msg()
            self.pub_pez.publish(t_pez)
        except Exception as e:
            self.get_logger().debug(f"No TF PEZ ({self.world_frame}->{self.pez_child}): {e}")

        # world -> blueboat/base_link
        try:
            t_blue = self.tf_buffer.lookup_transform(
                self.world_frame,
                self.blueboat_child,
                rclpy.time.Time()
            )
            t_blue.header.stamp = self.get_clock().now().to_msg()
            self.pub_blueboat.publish(t_blue)
        except Exception as e:
            self.get_logger().debug(f"No TF BLUEBOAT ({self.world_frame}->{self.blueboat_child}): {e}")


def main():
    rclpy.init()
    node = TFToTopics()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
