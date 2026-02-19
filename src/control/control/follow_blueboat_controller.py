#!/usr/bin/env python3
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

import tf2_ros
from tf2_ros import TransformException


# ======== CONFIG ========
WORLD_FRAME  = "world_ned"
BASE_FRAME   = "pez_frame"
TARGET_FRAME = "blueboat/base_link"

CMD_VEL_TOPIC = "/pez/cmd_vel"
CONTROL_RATE_HZ = 20.0
DT = 1.0 / CONTROL_RATE_HZ

# Distancia deseada
D_REF = 0.0

# Lineal
V_MAX = 1.0

# --- PID distancia ---
KP_D = 2.5
KI_D = 0.1
KD_D = 0.1
I_D_MAX = 0.6

# Angular
W_MAX = 1.0
KP_PSI = 0.8
KD_PSI = 0.05

# Alineación final
K_W_GOAL = 2.0
D_TH     = 1.0

# Suavizado por ángulo
MIN_ANGLE_FACTOR = 0.6

# Gate
PSI_GATE = 2.5

# Rate limits
A_MAX = 0.35
ALPHA_MAX = 0.8

# Stop cerca
D_STOP = 0.12
PSI_STOP = 0.12

# Convención de yaw
INVERT_YAW_CMD = True


KAPPA_MAX = 0.25
V_MIN_TURN = 0.12
BEHIND_TH = math.pi/2


def wrap_to_pi(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class FollowFishController(Node):
    def __init__(self):
        super().__init__("follow_blueboat_controller")

        self.tf_buffer = tf2_ros.Buffer(cache_time=rclpy.duration.Duration(seconds=5.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.pub_cmd = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)
        self.timer = self.create_timer(DT, self.control_loop)

        # rate limit
        self.v_prev = 0.0
        self.w_prev = 0.0

        # PID state (distancia)
        self.i_d = 0.0
        self.e_d_prev = None

        # PD state (yaw)
        self.epsi_prev = None

        self.get_logger().info(
            f"[pid-like] Following '{TARGET_FRAME}' from '{BASE_FRAME}' in '{WORLD_FRAME}', cmd_vel='{CMD_VEL_TOPIC}'"
        )

    def lookup_pose_xy_yaw(self, frame: str):
        tf = self.tf_buffer.lookup_transform(WORLD_FRAME, frame, rclpy.time.Time())
        x = tf.transform.translation.x
        y = tf.transform.translation.y
        q = tf.transform.rotation
        yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        return x, y, yaw

    def publish_stop(self):
        if not rclpy.ok():
            return
        try:
            self.pub_cmd.publish(Twist())
        except Exception:
            pass

    def control_loop(self):
        try:
            xb, yb, psib = self.lookup_pose_xy_yaw(BASE_FRAME)
            xt, yt, psit = self.lookup_pose_xy_yaw(TARGET_FRAME)
        except TransformException:
            self.publish_stop()
            return

        ex = xt - xb
        ey = yt - yb
        d = math.hypot(ex, ey)

        heading_to_target = math.atan2(ey, ex) if d > 1e-9 else psib
        epsi_path = wrap_to_pi(heading_to_target - psib)
        epsi_goal = wrap_to_pi(psit - psib)

        if abs(epsi_path) > BEHIND_TH:
            epsi_path = clamp(epsi_path, -BEHIND_TH, BEHIND_TH)

        alpha = min(1.0, d / D_TH) if D_TH > 1e-6 else 1.0

        if d < D_STOP and abs(epsi_goal) < PSI_STOP:
            self.publish_stop()
            self.v_prev = 0.0
            self.w_prev = 0.0
            self.i_d = 0.0
            self.e_d_prev = None
            self.epsi_prev = None
            return

        e_d = d - D_REF

        if self.e_d_prev is None:
            de_d = 0.0
        else:
            de_d = (e_d - self.e_d_prev) / DT
        self.e_d_prev = e_d

        if PSI_GATE is None or abs(epsi_path) < PSI_GATE:
            self.i_d += e_d * DT
            self.i_d = clamp(self.i_d, -I_D_MAX, I_D_MAX)

        u_d = KP_D * e_d + KI_D * self.i_d + KD_D * de_d

        v_cmd = 0.0
        if e_d > 0.0:
            v_cmd = V_MAX * math.tanh(u_d)

        angle_factor = max(MIN_ANGLE_FACTOR, math.cos(epsi_path))
        v_cmd *= angle_factor

        if PSI_GATE is not None:
            gate = clamp(1.0 - abs(epsi_path) / PSI_GATE, 0.0, 1.0)
            v_cmd *= gate

        if self.epsi_prev is None:
            depsi = 0.0
        else:
            depsi = wrap_to_pi(epsi_path - self.epsi_prev) / DT
        self.epsi_prev = epsi_path

        w_cmd = (KP_PSI * epsi_path) + (-KD_PSI * depsi) + (1.0 - alpha) * K_W_GOAL * epsi_goal
        w_cmd = clamp(w_cmd, -W_MAX, W_MAX)
.
        if abs(w_cmd) > 0.05:
            v_cmd = max(v_cmd, V_MIN_TURN)

        v_for_limit = max(V_MIN_TURN, abs(v_cmd))
        w_curve_max = KAPPA_MAX * v_for_limit
        w_cmd = clamp(w_cmd, -w_curve_max, w_curve_max)

        dv = clamp(v_cmd - self.v_prev, -A_MAX * DT, A_MAX * DT)
        v = self.v_prev + dv
        self.v_prev = v

        dw = clamp(w_cmd - self.w_prev, -ALPHA_MAX * DT, ALPHA_MAX * DT)
        w = self.w_prev + dw
        self.w_prev = w

        # Publish
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.linear.y = float(-w if INVERT_YAW_CMD else w)
        self.pub_cmd.publish(cmd)


def main():
    rclpy.init()
    node = FollowFishController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.publish_stop()
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
