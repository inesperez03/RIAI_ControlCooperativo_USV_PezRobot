#!/usr/bin/env python3
import subprocess
import os
import signal

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Joy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool


class JoyMuxPezBlueboat(Node):
    def __init__(self):
        super().__init__('joy_mux_pez_blueboat')

        # ---------------- Topics ----------------
        self.declare_parameter('joy_topic', 'joy')
        self.declare_parameter('blueboat_cmd_vel_topic', '/blueboat/cmd_vel')
        self.declare_parameter('blueboat_arm_topic', '/blueboat/arm')
        self.declare_parameter('pez_cmd_vel_topic', '/pez/cmd_vel')

        # ---------------- Follow controller trigger ----------------
        self.declare_parameter('follow_axis', 5)
        self.declare_parameter('follow_threshold_on', -0.95)   # ON si <= esto
        self.declare_parameter('follow_threshold_off', -0.80)  # OFF si > esto (histeresis)
        self.declare_parameter('follow_pkg', 'control')
        self.declare_parameter('follow_exec', 'follow_blueboat_controller')

        # Watchdog (si no llegan Joy, apaga follow)
        self.declare_parameter('joy_timeout_s', 0.3)

        self.follow_process = None
        self.follow_active = False
        self.last_joy_time = self.get_clock().now()
        self.last_follow_pressed = False

        # ---------------- BlueBoat mapping ----------------
        self.declare_parameter('blueboat_axis_throttle', 1)
        self.declare_parameter('blueboat_axis_steer', 0)
        self.declare_parameter('blueboat_axis_enable', 2)

        self.declare_parameter('blueboat_scale_throttle', 1.0)
        self.declare_parameter('blueboat_scale_steer', 1.0)
        self.declare_parameter('enable_threshold', -0.95)

        self.declare_parameter('button_arm', 7)
        self.declare_parameter('button_disarm', 6)

        # ---------------- Pez mapping ----------------
        self.declare_parameter('pez_axis_forward', 4)
        self.declare_parameter('pez_axis_turn', 0)
        self.declare_parameter('pez_axis_dive', 1)

        self.declare_parameter('pez_scale_forward', 1.0)
        self.declare_parameter('pez_scale_turn', 1.0)
        self.declare_parameter('pez_scale_dive', -1.0)

        # ---------------- Publishers ----------------
        self.pub_blueboat_cmd = self.create_publisher(
            Twist, self.get_parameter('blueboat_cmd_vel_topic').value, 10
        )
        self.pub_blueboat_arm = self.create_publisher(
            Bool, self.get_parameter('blueboat_arm_topic').value, 10
        )
        self.pub_pez_cmd = self.create_publisher(
            Twist, self.get_parameter('pez_cmd_vel_topic').value, 10
        )

        # Subscriber
        self.create_subscription(
            Joy, self.get_parameter('joy_topic').value, self.cb, 10
        )

        # Edge detection for arm/disarm buttons
        self.prev_arm_btn = 0
        self.prev_disarm_btn = 0

        # Watchdog timer
        self.create_timer(0.05, self.watchdog)

        self.get_logger().info(
            "OK: deadman axes[2]~-1 => /blueboat/cmd_vel, si no => /pez/cmd_vel. "
            "Mantener axes[5]~-1 => FOLLOW controller ON. "
            "IMPORTANTE: con FOLLOW activo NO se publica /blueboat/cmd_vel desde joystick (no pisa al autónomo)."
        )

    @staticmethod
    def safe_axis(msg: Joy, idx: int, default: float = 0.0) -> float:
        return msg.axes[idx] if 0 <= idx < len(msg.axes) else default

    @staticmethod
    def safe_button(msg: Joy, idx: int, default: int = 0) -> int:
        return msg.buttons[idx] if 0 <= idx < len(msg.buttons) else default

    def start_follow(self):
        if self.follow_active:
            return
        pkg = self.get_parameter('follow_pkg').value
        exe = self.get_parameter('follow_exec').value
        self.get_logger().info(f"Launching: ros2 run {pkg} {exe} (new process group)")
        try:
            self.follow_process = subprocess.Popen(
                ["ros2", "run", pkg, exe],
                preexec_fn=os.setsid
            )
            self.follow_active = True
        except Exception as e:
            self.get_logger().error(f"Failed to launch follow controller: {e}")
            self.follow_process = None
            self.follow_active = False

    def stop_follow(self):
        if not self.follow_active:
            return

        self.get_logger().info("Stopping follow controller...")

        try:
            if self.follow_process is not None and self.follow_process.poll() is None:
                # Primero intenta terminar limpio (SIGINT simula Ctrl+C)
                os.killpg(os.getpgid(self.follow_process.pid), signal.SIGINT)

                try:
                    self.follow_process.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self.get_logger().warn("Follow didn't exit cleanly, sending SIGTERM...")
                    os.killpg(os.getpgid(self.follow_process.pid), signal.SIGTERM)

                    try:
                        self.follow_process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self.get_logger().warn("Still alive, forcing SIGKILL...")
                        os.killpg(os.getpgid(self.follow_process.pid), signal.SIGKILL)

        except Exception as e:
            self.get_logger().error(f"Error stopping follow: {e}")
        finally:
            self.follow_process = None
            self.follow_active = False

    def watchdog(self):
        timeout_s = float(self.get_parameter('joy_timeout_s').value)
        dt = (self.get_clock().now() - self.last_joy_time).nanoseconds / 1e9
        if dt > timeout_s:
            if self.follow_active:
                self.get_logger().warn(f"Joy timeout ({dt:.2f}s) -> stopping follow")
                self.stop_follow()
            self.last_follow_pressed = False

    def cb(self, msg: Joy):
        self.last_joy_time = self.get_clock().now()

        # -------- Trigger follow controller con axes[5] (con histeresis) --------
        follow_axis = int(self.get_parameter('follow_axis').value)
        th_on = float(self.get_parameter('follow_threshold_on').value)
        th_off = float(self.get_parameter('follow_threshold_off').value)

        follow_val = float(self.safe_axis(msg, follow_axis, 1.0))

        if not self.follow_active:
            follow_pressed = (follow_val <= th_on)
        else:
            follow_pressed = (follow_val <= th_off)

        if follow_pressed and not self.follow_active:
            self.start_follow()
        elif (not follow_pressed) and self.follow_active:
            self.stop_follow()

        self.last_follow_pressed = follow_pressed

        # -------- Arm/Disarm BlueBoat (flanco) --------
        arm_idx = self.get_parameter('button_arm').value
        disarm_idx = self.get_parameter('button_disarm').value

        arm_btn = self.safe_button(msg, arm_idx, 0)
        disarm_btn = self.safe_button(msg, disarm_idx, 0)

        if arm_btn == 1 and self.prev_arm_btn == 0:
            self.pub_blueboat_arm.publish(Bool(data=True))
            self.get_logger().info("ARM -> /blueboat/arm True")

        if disarm_btn == 1 and self.prev_disarm_btn == 0:
            self.pub_blueboat_arm.publish(Bool(data=False))
            self.get_logger().info("DISARM -> /blueboat/arm False")

        self.prev_arm_btn = arm_btn
        self.prev_disarm_btn = disarm_btn

        # -------- Deadman para BlueBoat --------
        en_axis = self.get_parameter('blueboat_axis_enable').value
        enable_threshold = float(self.get_parameter('enable_threshold').value)
        en_val = float(self.safe_axis(msg, en_axis, 1.0))
        blueboat_enabled = (en_val <= enable_threshold)

        blueboat_twist = Twist()
        pez_twist = Twist()

        if blueboat_enabled:
            # ---- Control BlueBoat ----
            th_ax = self.get_parameter('blueboat_axis_throttle').value
            st_ax = self.get_parameter('blueboat_axis_steer').value
            th_sc = float(self.get_parameter('blueboat_scale_throttle').value)
            st_sc = float(self.get_parameter('blueboat_scale_steer').value)

            throttle = float(self.safe_axis(msg, th_ax, 0.0))
            steer = float(self.safe_axis(msg, st_ax, 0.0))

            blueboat_twist.linear.x = throttle * th_sc
            blueboat_twist.angular.z = steer * st_sc

            # Parar pez
            pez_twist.linear.x = 0.0
            pez_twist.linear.y = 0.0
            pez_twist.linear.z = 0.0

        else:
            # ---- Control Pez ----
            f_ax = self.get_parameter('pez_axis_forward').value
            t_ax = self.get_parameter('pez_axis_turn').value
            d_ax = self.get_parameter('pez_axis_dive').value

            f_sc = float(self.get_parameter('pez_scale_forward').value)
            t_sc = float(self.get_parameter('pez_scale_turn').value)
            d_sc = float(self.get_parameter('pez_scale_dive').value)

            forward = float(self.safe_axis(msg, f_ax, 0.0))
            turn = float(self.safe_axis(msg, t_ax, 0.0))
            dive = float(self.safe_axis(msg, d_ax, 0.0))

            pez_twist.linear.x = forward * f_sc
            pez_twist.linear.y = turn * t_sc
            pez_twist.linear.z = dive * d_sc


        if self.follow_active:
            self.pub_blueboat_cmd.publish(blueboat_twist)
            return

        self.pub_blueboat_cmd.publish(blueboat_twist)
        self.pub_pez_cmd.publish(pez_twist)


def main():
    rclpy.init()
    node = JoyMuxPezBlueboat()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop_follow()
        except Exception:
            pass

        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
