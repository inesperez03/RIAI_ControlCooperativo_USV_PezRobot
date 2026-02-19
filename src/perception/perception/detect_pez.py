#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import PoseStamped, TransformStamped
from cv_bridge import CvBridge

import tf2_ros
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster, TransformListener
import tf_transformations as tf 

from ultralytics import YOLO


def rotmat_to_quat(R: np.ndarray):
    """R(3x3) -> quaternion (x,y,z,w)"""
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    else:
        if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / S
            x = 0.25 * S
            y = (R[0, 1] + R[1, 0]) / S
            z = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / S
            x = (R[0, 1] + R[1, 0]) / S
            y = 0.25 * S
            z = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / S
            x = (R[0, 2] + R[2, 0]) / S
            y = (R[1, 2] + R[2, 1]) / S
            z = 0.25 * S
    return float(x), float(y), float(z), float(w)


class YoloPosePnPNode(Node):
    def __init__(self):
        super().__init__("yolo_pose_pnp_node")

        # ---- Params ----
        self.declare_parameter(
            "pose_model_path",
            "/home/usuario/pez_cirtesu/src/perception/models/kpts_pez/best_prueba.pt",
        )
        self.declare_parameter(
            "det_model_path",
            "/home/usuario/pez_cirtesu/src/perception/models/det_pez/best_sim.pt",
        )
        self.declare_parameter("use_det", True)
        self.declare_parameter("padding", 0.10)
        self.declare_parameter("kp_conf_th", 0.5)
        self.declare_parameter("debug", True)

        # Intrínsecos de CameraInfo (sim)
        self.declare_parameter("fx", 1104.353670932169)
        self.declare_parameter("fy", 1104.3536709321693)
        self.declare_parameter("cx", 960.0)
        self.declare_parameter("cy", 540.0)

        # Simulación sin distorsión
        self.declare_parameter("k1", 0.0)
        self.declare_parameter("k2", 0.0)
        self.declare_parameter("p1", 0.0)
        self.declare_parameter("p2", 0.0)
        self.declare_parameter("k3", 0.0)

        self.declare_parameter(
            "input_topic", "/blueboat/camera/image_raw/image_color/compressed"
        )
        self.declare_parameter("output_topic", "/pez_pose_img/compressed")

        self.declare_parameter("camera_link_frame", "blueboat_camera_link")
        self.declare_parameter("camera_optical_frame", "blueboat_camera_link")

        self.declare_parameter("object_frame", "pez_frame")

        self.declare_parameter("min_kpts_pnp", 5)
        self.declare_parameter("reproj_max_px", 25.0)

        self.declare_parameter("alpha_t", 0.25)
        self.declare_parameter("alpha_r", 0.20)   

        self.declare_parameter("axis_len_mm", 80.0)
        self.declare_parameter("pnp_use_ransac_init", True)

        self.declare_parameter("max_z_mm", 5000.0)        
        self.declare_parameter("max_jump_mm", 400.0)     

        self.declare_parameter("alpha_tx", 0.05)
        self.declare_parameter("alpha_ty", 1.0)  

        self.declare_parameter("alpha_tz", 0.008)          
        self.declare_parameter("max_jump_z_mm", 80.0)    
        self.declare_parameter("max_dz_mm_per_frame", 6.0) 

        self.declare_parameter("rp_alpha", 0.04) 
        self.declare_parameter("rp_zero_pull", 0.12)
        self.declare_parameter("rp_max_abs", 0.16)
        self.declare_parameter("rp_max_drad_per_frame", 0.03)


        self.declare_parameter(
            "kpt_labels",
            [
                "frente",
                "centro",
                "aleta_dch",
                "aleta_izq",
                "servo_dch",
                "servo_izq",
                "cola_arriba",
                "cola_abajo",
            ],
        )

        # Modelo 3D (cm)
        defaults_3d = {
            "frente": [16.0, 0.0, 0.0],
            "centro": [0.0, 0.0, 0.0],
            "aleta_dch": [7.0, 20.0, 4.0],
            "aleta_izq": [7.0, -20.0, 4.0],
            "servo_dch": [11.0, 11.0, 4.0],
            "servo_izq": [11.0, -11.0, 4.0],
            "cola_arriba": [-23.0, 0.0, -1.0],
            "cola_abajo": [-23.0, 0.0, 10.0],
        }
        for name, xyz in defaults_3d.items():
            self.declare_parameter(f"kpt_model_3d.{name}", xyz)

        # Mapeo idx->name
        self.kpt_idx_to_name = {
            0: "frente",
            1: "centro",
            2: "aleta_dch",
            3: "servo_dch",
            4: "servo_izq",
            5: "aleta_izq",
            6: "cola_arriba",
            7: "cola_abajo",
        }

        # ---- Read params ----
        self.pose_model_path = self.get_parameter("pose_model_path").value
        self.det_model_path = self.get_parameter("det_model_path").value
        self.use_det = bool(self.get_parameter("use_det").value)
        self.padding = float(self.get_parameter("padding").value)
        self.kp_conf_th = float(self.get_parameter("kp_conf_th").value)
        self.debug = bool(self.get_parameter("debug").value)

        fx = float(self.get_parameter("fx").value)
        fy = float(self.get_parameter("fy").value)
        cx = float(self.get_parameter("cx").value)
        cy = float(self.get_parameter("cy").value)
        self.cam_mtx = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        k1 = float(self.get_parameter("k1").value)
        k2 = float(self.get_parameter("k2").value)
        p1 = float(self.get_parameter("p1").value)
        p2 = float(self.get_parameter("p2").value)
        k3 = float(self.get_parameter("k3").value)
        self.dist = np.array([k1, k2, p1, p2, k3], dtype=np.float32)

        self.input_topic = self.get_parameter("input_topic").value
        self.output_topic = self.get_parameter("output_topic").value

        self.camera_link_frame = self.get_parameter("camera_link_frame").value
        self.camera_optical_frame = self.get_parameter("camera_optical_frame").value
        self.object_frame = self.get_parameter("object_frame").value

        self.min_kpts_pnp = int(self.get_parameter("min_kpts_pnp").value)
        self.reproj_max_px = float(self.get_parameter("reproj_max_px").value)
        self.alpha_t = float(self.get_parameter("alpha_t").value)
        self.alpha_r = float(self.get_parameter("alpha_r").value)
        self.axis_len_mm = float(self.get_parameter("axis_len_mm").value)
        self.pnp_use_ransac_init = bool(self.get_parameter("pnp_use_ransac_init").value)

        self.max_z_mm = float(self.get_parameter("max_z_mm").value)
        self.max_jump_mm = float(self.get_parameter("max_jump_mm").value)

        self.alpha_tx = float(self.get_parameter("alpha_tx").value)
        self.alpha_ty = float(self.get_parameter("alpha_ty").value)

        self.alpha_tz = float(self.get_parameter("alpha_tz").value)
        self.max_jump_z_mm = float(self.get_parameter("max_jump_z_mm").value)
        self.max_dz_mm_per_frame = float(self.get_parameter("max_dz_mm_per_frame").value)

        self.rp_alpha = float(self.get_parameter("rp_alpha").value)
        self.rp_zero_pull = float(self.get_parameter("rp_zero_pull").value)
        self.rp_max_abs = float(self.get_parameter("rp_max_abs").value)
        self.rp_max_drad_per_frame = float(self.get_parameter("rp_max_drad_per_frame").value)

        self.kpt_labels = self.get_parameter("kpt_labels").value
        self.kpt_model_3d = {
            name: self.get_parameter(f"kpt_model_3d.{name}").value for name in defaults_3d.keys()
        }

        # ---- State ----
        self.rvec_prev = None
        self.tvec_prev = None

        # estado roll/pitch filtrado
        self.roll_prev = None
        self.pitch_prev = None

        # ---- TF2 ----
        self.buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.listener = TransformListener(self.buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_broadcaster = StaticTransformBroadcaster(self)

        # ---- ROS pub/sub ----
        self.bridge = CvBridge()
        self.pub_overlay = self.create_publisher(CompressedImage, self.output_topic, 1)
        self.pub_pose = self.create_publisher(PoseStamped, "/pez/pose", 1)
        self.sub = self.create_subscription(CompressedImage, self.input_topic, self.cb_image, 1)

        # ---- YOLO ----
        self.get_logger().info("Cargando modelos YOLO…")
        self.pose_model = YOLO(self.pose_model_path)
        self.det_model = YOLO(self.det_model_path) if self.use_det else None

        self.get_logger().info(f"Suscrito a: {self.input_topic}")
        self.get_logger().info(f"Overlay: {self.output_topic}")
        self.get_logger().info(f"TF dinámico: {self.camera_optical_frame} -> {self.object_frame}")

    # ---------------- Utils ----------------

    @staticmethod
    def crop_with_padding(img, xyxy, pad=0.10):
        H, W = img.shape[:2]
        x1, y1, x2, y2 = map(int, xyxy)
        w = x2 - x1
        h = y2 - y1
        px = int(w * pad)
        py = int(h * pad)
        x1p = max(0, x1 - px)
        y1p = max(0, y1 - py)
        x2p = min(W, x2 + px)
        y2p = min(H, y2 + py)
        roi = img[y1p:y2p, x1p:x2p]
        return roi, (x1p, y1p), (x1, y1, x2, y2), (x1p, y1p, x2p, y2p)

    def draw_visible_kpts(self, img, kxy, kcf, conf_th):
        for i, ((u, v), c) in enumerate(zip(kxy, kcf)):
            if c >= conf_th and np.isfinite(u) and np.isfinite(v):
                u_i, v_i = int(u), int(v)
                cv2.circle(img, (u_i, v_i), 4, (0, 255, 0), -1)
                name = self.kpt_idx_to_name.get(i, None)
                if name is not None:
                    cv2.putText(
                        img,
                        name,
                        (u_i + 6, v_i - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

    def build_pnp(self, kxy, kcf):
        obj_pts, img_pts = [], []
        for i, ((u, v), c) in enumerate(zip(kxy, kcf)):
            if c < self.kp_conf_th or not np.isfinite(u) or not np.isfinite(v):
                continue
            name = self.kpt_idx_to_name.get(i, None)
            if name is None or name not in self.kpt_model_3d:
                continue
            obj_pts.append(self.kpt_model_3d[name])
            img_pts.append([u, v])

        if len(obj_pts) < self.min_kpts_pnp:
            return None, None
        return np.array(obj_pts, np.float32), np.array(img_pts, np.float32)

    def solve_pnp_with_prior(self, obj3d, img2d):
        if self.rvec_prev is not None and self.tvec_prev is not None:
            ok, rvec, tvec = cv2.solvePnP(
                obj3d,
                img2d,
                self.cam_mtx,
                self.dist,
                rvec=self.rvec_prev,
                tvec=self.tvec_prev,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok:
                return True, rvec, tvec
            self.rvec_prev = None
            self.tvec_prev = None

        if self.pnp_use_ransac_init:
            ok, rvec, tvec, _ = cv2.solvePnPRansac(
                obj3d,
                img2d,
                self.cam_mtx,
                self.dist,
                flags=cv2.SOLVEPNP_EPNP,
                reprojectionError=4.0,
                iterationsCount=200,
            )
            if ok:
                return True, rvec, tvec
            return False, None, None

        ok, rvec, tvec = cv2.solvePnP(
            obj3d, img2d, self.cam_mtx, self.dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return False, None, None
        return True, rvec, tvec

    def reprojection_error(self, obj3d, img2d, rvec, tvec):
        proj, _ = cv2.projectPoints(obj3d, rvec, tvec, self.cam_mtx, self.dist)
        proj = proj.reshape(-1, 2)
        return float(np.mean(np.linalg.norm(proj - img2d, axis=1)))

    def apply_ema(self, rvec, tvec):
        if self.rvec_prev is None:
            self.rvec_prev = rvec.copy()
            self.tvec_prev = tvec.copy()
            return rvec, tvec

        rvec_f = (1.0 - self.alpha_r) * self.rvec_prev + self.alpha_r * rvec

        t_prev = self.tvec_prev.reshape(3, 1)
        t_cur = tvec.reshape(3, 1)
        tvec_f = t_prev.copy()

        tvec_f[0, 0] = (1.0 - self.alpha_tx) * t_prev[0, 0] + self.alpha_tx * t_cur[0, 0]
        tvec_f[1, 0] = (1.0 - self.alpha_ty) * t_prev[1, 0] + self.alpha_ty * t_cur[1, 0]

        z_ema = (1.0 - self.alpha_tz) * t_prev[2, 0] + self.alpha_tz * t_cur[2, 0]
        dz = float(z_ema - t_prev[2, 0])
        max_dz = abs(float(self.max_dz_mm_per_frame))
        if max_dz > 0.0:
            dz = float(np.clip(dz, -max_dz, max_dz))
        z_ema = (1.0 - self.alpha_tz) * t_prev[2, 0] + self.alpha_tz * t_cur[2, 0]
        dz = float(z_ema - t_prev[2, 0])
        max_dz = abs(float(self.max_dz_mm_per_frame))
        if max_dz > 0.0:
            dz = float(np.clip(dz, -max_dz, max_dz))
        tvec_f[2, 0] = float(t_prev[2, 0] + dz)


        self.rvec_prev = rvec_f.copy()
        self.tvec_prev = tvec_f.copy()
        return rvec_f, tvec_f

    def reset_prior(self, reason: str):
        if self.debug:
            self.get_logger().warn(f"Reset prior: {reason}")
        self.rvec_prev = None
        self.tvec_prev = None
        self.roll_prev = None
        self.pitch_prev = None

    def publish_overlay(self, vis_bgr, stamp_msg, frame_id):
        msg_out = self.bridge.cv2_to_compressed_imgmsg(vis_bgr, dst_format="jpeg")
        msg_out.header.stamp = stamp_msg
        msg_out.header.frame_id = frame_id
        self.pub_overlay.publish(msg_out)

    # ---------------- Callback ----------------

    def cb_image(self, msg: CompressedImage):
        stamp_msg = msg.header.stamp

        try:
            img = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"No se pudo convertir imagen: {e}")
            return

        vis = img.copy()

        try:
                det = self.det_model.predict(
                    img, conf=0.5, iou=0.6, max_det=1, verbose=False
                )[0]
                if det.boxes is None or len(det.boxes) == 0:
                    self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                    return
                x1, y1, x2, y2 = det.boxes.xyxy[0].cpu().numpy()

                roi, (ox, oy), bbox_det, bbox_pad = self.crop_with_padding(
                    img, (x1, y1, x2, y2), self.padding
                )

                x1i, y1i, x2i, y2i = map(int, bbox_det)
                cv2.rectangle(vis, (x1i, y1i), (x2i, y2i), (255, 0, 0), 2)
                cv2.putText(vis, "det", (x1i, max(0, y1i - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2, cv2.LINE_AA)

                x1p, y1p, x2p, y2p = map(int, bbox_pad)
                cv2.rectangle(vis, (x1p, y1p), (x2p, y2p), (0, 255, 255), 2)
                cv2.putText(vis, "det+pad", (x1p, max(0, y1p - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

                p = self.pose_model.predict(roi, conf=0.25, verbose=False)[0]
                if p.keypoints is None or len(p.keypoints) == 0:
                    self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                    return

                kxy = p.keypoints.xy[0].cpu().numpy()
                kcf = p.keypoints.conf[0].cpu().numpy()
                kxy[:, 0] += ox
                kxy[:, 1] += oy
            else:
                p = self.pose_model.predict(
                    img, conf=0.25, iou=0.5, max_det=1, verbose=False
                )[0]
                if p.keypoints is None or len(p.keypoints) == 0:
                    self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                    return
                kxy = p.keypoints.xy[0].cpu().numpy()
                kcf = p.keypoints.conf[0].cpu().numpy()

            self.draw_visible_kpts(vis, kxy, kcf, self.kp_conf_th)

            obj3d, img2d = self.build_pnp(kxy, kcf)
            if obj3d is None:
                self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                return

            ok, rvec, tvec = self.solve_pnp_with_prior(obj3d, img2d)
            if not ok:
                self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                return

            err = self.reprojection_error(obj3d, img2d, rvec, tvec)
            if err > self.reproj_max_px:
                self.reset_prior(f"reproj too high: {err:.2f}px")
                self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                return

            rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
            tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)

            tx, ty, tz = tvec.flatten()
            if not np.isfinite([tx, ty, tz]).all():
                self.reset_prior("tvec not finite")
                self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                return

            if tz <= 0 or tz > self.max_z_mm:
                self.reset_prior(f"tz out of range: {tz:.1f}mm")
                self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                return

            if self.tvec_prev is not None:
                jump = float(
                    np.linalg.norm(np.asarray(tvec).flatten() - np.asarray(self.tvec_prev).flatten())
                )
                if jump > self.max_jump_mm:
                    self.reset_prior(f"jump too large: {jump:.1f}mm")
                    self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                    return

                prev_z = float(self.tvec_prev.reshape(3, 1)[2, 0])
                if abs(float(tvec[2, 0]) - prev_z) > self.max_jump_z_mm:
                    self.reset_prior(f"jump Z too large: {abs(float(tvec[2,0]) - prev_z):.1f}mm")
                    self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)
                    return

            rvec, tvec = self.apply_ema(rvec, tvec)
            rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
            tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
            tx, ty, tz = tvec.flatten()

            if self.debug:
                self.get_logger().info(
                    f"PnP: tvec(mm)=({tx:.1f},{ty:.1f},{tz:.1f})  reproj={err:.2f}px  kpts={len(img2d)}"
                )

            cv2.drawFrameAxes(vis, self.cam_mtx, self.dist, rvec, tvec, float(self.axis_len_mm))

            R, _ = cv2.Rodrigues(rvec)

            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            roll, pitch, yaw = tf.euler_from_matrix(T, axes="sxyz")

            if self.roll_prev is None:
                self.roll_prev = roll
                self.pitch_prev = pitch

            a = max(0.0, min(1.0, float(self.rp_alpha)))
            roll_f = (1.0 - a) * self.roll_prev + a * roll
            pitch_f = (1.0 - a) * self.pitch_prev + a * pitch

            pz = max(0.0, min(1.0, float(self.rp_zero_pull)))
            roll_f = (1.0 - pz) * roll_f
            pitch_f = (1.0 - pz) * pitch_f

            m = abs(float(self.rp_max_abs))
            if m > 0.0:
                roll_f = float(np.clip(roll_f, -m, m))
                pitch_f = float(np.clip(pitch_f, -m, m))

            m = abs(float(self.rp_max_abs))
            if m > 0.0:
                roll_f = float(np.clip(roll_f, -m, m))
                pitch_f = float(np.clip(pitch_f, -m, m))

            self.roll_prev = roll_f
            self.pitch_prev = pitch_f

            q = tf.quaternion_from_euler(roll_f, pitch_f, yaw)
            qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])

            now = self.get_clock().now().to_msg()

            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = self.camera_optical_frame
            t.child_frame_id = self.object_frame

            t.transform.translation.x = float(tx / 100.0)
            t.transform.translation.y = float(ty / 100.0)
            t.transform.translation.z = float(tz / 100.0)

            t.transform.rotation.x = qx
            t.transform.rotation.y = qy
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            self.tf_broadcaster.sendTransform(t)

            pose = PoseStamped()
            pose.header.stamp = now
            pose.header.frame_id = self.camera_optical_frame
            pose.pose.position.x = float(tx / 100.0)
            pose.pose.position.y = float(ty / 100.0)
            pose.pose.position.z = float(tz / 100.0)
            pose.pose.orientation.x = qx
            pose.pose.orientation.y = qy
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            self.pub_pose.publish(pose)

        except Exception as e:
            self.get_logger().error(f"Error procesando frame: {e}")

        self.publish_overlay(vis, stamp_msg, self.camera_optical_frame)


def main():
    rclpy.init()
    node = YoloPosePnPNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
