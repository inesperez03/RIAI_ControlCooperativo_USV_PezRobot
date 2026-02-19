#!/usr/bin/env python3
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import Float64MultiArray


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class PezSimController(Node):
    def __init__(self):
        super().__init__('pez_sim_controller')

        # --- Parámetros ---
        self.declare_parameter('rate_hz', 50.0)

        # Cola
        self.declare_parameter('tail_freq_slow', 1.5)
        self.declare_parameter('tail_freq_fast', 5.0)
        self.declare_parameter('tail_amp_slow', 0.6)
        self.declare_parameter('tail_amp_fast', 0.4)
        self.declare_parameter('tail_limit', 0.8)
        self.declare_parameter('tail_steer_max', 0.25)

        # Aletas
        self.declare_parameter('fin_limit', 1.5)
        self.declare_parameter('fin_dive_max', 0.45)
        self.declare_parameter('fin_turn_max', 0.45)
        self.declare_parameter('fin_blend', 0.5)

        # Joystick
        self.declare_parameter('joy_topic', '/joy')
        self.declare_parameter('tail_toggle_button', 2)
        self.declare_parameter('deadband', 0.05)

        self.cmd_vel_topic = 'pez/cmd_vel'
        self.servo_topic = '/pez/servo_commands'

        self.tail_joint = 'pez/cola'
        self.fin_l_joint = 'pez/aleta_izq'
        self.fin_r_joint = 'pez/aleta_dch'

        self.cmd_x = 0.0
        self.cmd_y = 0.0
        self.cmd_z = 0.0

        self.phase = 0.0
        self.last_t = time.monotonic()

        self.fin_l = 0.0
        self.fin_r = 0.0

        # Estado cola ON/OFF
        self.tail_enabled = True
        self._last_btn2 = 0

        self.create_subscription(Twist, self.cmd_vel_topic, self._cmd_cb, 10)

        joy_topic = str(self.get_parameter('joy_topic').value)
        self.create_subscription(Joy, joy_topic, self._joy_cb, 10)

        self.joint_pub = self.create_publisher(JointState, self.servo_topic, 10)

        self.thruster_pub = self.create_publisher(
            Float64MultiArray,
            '/pez/controller/thruster_setpoints_sim',
            10
        )

        period = 1.0 / float(self.get_parameter('rate_hz').value)
        self.create_timer(period, self._tick)

    def _cmd_cb(self, msg: Twist):
        self.cmd_x = float(msg.linear.x)  # throttle [-1..1]
        self.cmd_y = float(msg.linear.y)  # turn    [-1..1]
        self.cmd_z = float(msg.linear.z)  # dive    [-1..1]

    def _joy_cb(self, msg: Joy):
        btn_idx = int(self.get_parameter('tail_toggle_button').value)

        if btn_idx < 0 or btn_idx >= len(msg.buttons):
            return

        b = int(msg.buttons[btn_idx])

        if b == 1 and self._last_btn2 == 0:
            deadband = float(self.get_parameter('deadband').value)
            if (abs(self.cmd_x) < deadband and
                abs(self.cmd_y) < deadband and
                abs(self.cmd_z) < deadband):
                self.tail_enabled = not self.tail_enabled
                self.get_logger().info(f"Tail enabled: {self.tail_enabled}")

        self._last_btn2 = b

    def _tick(self):
        now = time.monotonic()
        rate_hz = float(self.get_parameter('rate_hz').value)
        dt = min(now - self.last_t, (1.0 / rate_hz) * 1.5)
        self.last_t = now

        x, y, z = self.cmd_x, self.cmd_y, self.cmd_z

        v = clamp(abs(x), 0.0, 1.0)

        # --- Cola ---
        f0 = float(self.get_parameter('tail_freq_slow').value)
        f1 = float(self.get_parameter('tail_freq_fast').value)
        a0 = float(self.get_parameter('tail_amp_slow').value)
        a1 = float(self.get_parameter('tail_amp_fast').value)

        freq = f0 + (f1 - f0) * v
        amp = a0 + (a1 - a0) * v

        self.phase = (self.phase + 2.0 * math.pi * freq * dt) % (2.0 * math.pi)

        tail_limit = float(self.get_parameter('tail_limit').value)
        steer_max = float(self.get_parameter('tail_steer_max').value)

        if self.tail_enabled:
            tail = steer_max * y + amp * math.sin(self.phase)
        else:
            tail = steer_max * y

        tail = clamp(tail, -tail_limit, tail_limit)

        # --- Aletas ---
        fin_limit = float(self.get_parameter('fin_limit').value)
        dive_max = float(self.get_parameter('fin_dive_max').value)
        turn_max = float(self.get_parameter('fin_turn_max').value)
        blend = float(self.get_parameter('fin_blend').value)

        fin_dive = clamp(-dive_max * z, -fin_limit, fin_limit)
        fin_turn = clamp(turn_max * y, -fin_limit, fin_limit)

        target_l = clamp(fin_dive + fin_turn, -fin_limit, fin_limit)
        target_r = clamp(fin_dive - fin_turn, -fin_limit, fin_limit)

        self.fin_l += (target_l - self.fin_l) * blend
        self.fin_r += (target_r - self.fin_r) * blend

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = [self.tail_joint, self.fin_l_joint, self.fin_r_joint]
        js.position = [tail, self.fin_l, self.fin_r]
        self.joint_pub.publish(js)

        # --- Thrusters ---
        # cola
        tail_thr = 0.55 if abs(x) > 0.5 else 0.35

        # girar
        if y > 0.0:
            turn_thr = 0.25
        elif y < 0.0:
            turn_thr = -0.25
        else:
            turn_thr = 0.0

        # subir/bajar
        if z > 0.0:
            dive_thr = -0.2
        elif z < 0.0:
            dive_thr = 0.2
        else:
            dive_thr = 0.0

        thr = Float64MultiArray()
        thr.data = [tail_thr, turn_thr, dive_thr]  # [cola, girar, subir/bajar]
        if not self.tail_enabled:
            thr.data = [0.0, 0.0, 0.0]
        self.thruster_pub.publish(thr)


def main(args=None):
    rclpy.init(args=args)
    node = PezSimController()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()