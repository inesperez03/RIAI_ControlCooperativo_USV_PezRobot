#!/usr/bin/env python3
import os
import time

import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile

from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge

from ament_index_python.packages import get_package_share_directory


class VideoPublisher(Node):
    def __init__(self, video_path: str):
        super().__init__('video_publisher')

        qos = QoSProfile(depth=10)
        self.pub = self.create_publisher(CompressedImage, '/image/compressed', qos)

        self.bridge = CvBridge()
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            self.get_logger().error(f"Error al abrir el video: {video_path}")
            raise RuntimeError("No se pudo abrir el video")

        # tasa de publicación
        self.frame_rate = 15.0
        self.frame_time = 1.0 / self.frame_rate

        # info del video
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 0.0
        self.video_duration = (self.total_frames / self.video_fps) if self.video_fps > 0 else 0.0

        self.get_logger().info(f"Cargando video: {video_path}")
        self.get_logger().info(f"Total de frames: {self.total_frames}")
        self.get_logger().info(f"FPS del video: {self.video_fps:.2f}")
        self.get_logger().info(f"Duración estimada: {self.video_duration:.2f} segundos")
        self.get_logger().info("Publicación de frames iniciada...")

        self.frame_number = 0
        self.start_time_global = time.time()

        self.timer = self.create_timer(self.frame_time, self.publish_frame)

    def publish_frame(self):
        start_time = time.time()

        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn("Fin del video o error en la lectura")
            self.cleanup_and_shutdown()
            return

        self.frame_number += 1
        elapsed_video_time = time.time() - self.start_time_global

        try:
            msg: CompressedImage = self.bridge.cv2_to_compressed_imgmsg(frame, dst_format='jpeg')
            self.pub.publish(msg)

        except Exception as e:
            self.get_logger().error(f"Error publicando la imagen: {e}")

    def cleanup_and_shutdown(self):
        if self.cap is not None:
            self.cap.release()
        self.get_logger().info("Publicación de video finalizada.")
        # Parar el nodo
        rclpy.shutdown()


def main():
    rclpy.init()
    pkg_share = get_package_share_directory('perception')
    video_path = '/home/usuario/pez_cirtesu/src/perception/videos/video3_sim.mp4'

    node = VideoPublisher(video_path)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Publicación interrumpida (Ctrl+C).")
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        node.destroy_node()


if __name__ == '__main__':
    main()

