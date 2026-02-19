#!/usr/bin/env python3
from pymavlink import mavutil
from pymavlink.dialects.v20 import common as mavlink2

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool

import numpy as np
import time


class RoverCmdVelToRC(Node):
    # ---------------- CONFIG ----------------
    UDP_ENDPOINT = "udpin:127.0.0.1:14560"  # tu SITL --out (deja 14550 para QGC)
    STEER_CH = 1       # CH1 Steering en Rover
    THROTTLE_CH = 3    # CH3 Throttle en Rover

    PWM_MIN = 1100
    PWM_MAX = 1900
    PWM_NEUTRAL = 1500

    MAX_STEER_DELTA = 300
    MAX_THROTTLE_DELTA = 300

    DEADBAND = 0.0         # para probar sin recortes
    CMD_TIMEOUT = 1.5      # segundos sin cmd_vel => neutral
    SEND_HZ = 50           # más suave que 20 Hz

    MAX_PWM_STEP = 15      # rampa: max cambio de PWM por ciclo
    # ---------------------------------------

    def __init__(self):
        super().__init__("rover_cmdvel_to_rc_override")

        self.last_cmd_time = time.time()
        self.last_twist = Twist()

        self.prev_throttle_pwm = self.PWM_NEUTRAL
        self.prev_steer_pwm = self.PWM_NEUTRAL

        self.master = mavutil.mavlink_connection(self.UDP_ENDPOINT)
        self.master.wait_heartbeat()
        self.get_logger().info(f"Conectado por MAVLink a {self.UDP_ENDPOINT}")

        self.create_subscription(Twist, "blueboat/cmd_vel", self.cmdvel_cb, 10)
        self.create_subscription(Bool, "blueboat/arm", self.arm_cb, 10)

        period = 1.0 / float(self.SEND_HZ)
        self.create_timer(period, self.timer_cb)

        self.get_logger().info("Listo: /cmd_vel -> RC override | /arm (Bool) arma/desarma")

    # ---------- MAVLink helpers ----------
    def set_rc_channel_pwm(self, channel_id: int, pwm: float):
        if channel_id < 1 or channel_id > 18:
            self.get_logger().warn(f"Canal inválido: {channel_id}")
            return

        rc = [65535] * 18
        rc[channel_id - 1] = int(np.clip(pwm, self.PWM_MIN, self.PWM_MAX))

        self.master.mav.rc_channels_override_send(
            self.master.target_system,
            self.master.target_component,
            *rc
        )

    def arm(self):
        self.master.mav.command_long_send(
            self.master.target_system,
            self.master.target_component,
            mavlink2.MAV_CMD_COMPONENT_ARM_DISARM,
            0,
            1, 0, 0, 0, 0, 0, 0
        )
        self.get_logger().info("Arm command enviado")

    def disarm(self):
        self.master.mav.command_long_send(
            self.master.target_system,
            self.master.target_component,
            mavlink2.MAV_CMD_COMPONENT_ARM_DISARM,
            0,
            0, 0, 0, 0, 0, 0, 0
        )
        self.get_logger().info("Disarm command enviado")

    # ---------- ROS callbacks ----------
    def cmd_to_pwm(self, cmd: float, neutral: int, max_delta: int) -> float:
        if abs(cmd) < self.DEADBAND:
            return float(neutral)
        cmd = float(np.clip(cmd, -1.0, 1.0))
        return float(neutral + cmd * max_delta)

    def cmdvel_cb(self, msg: Twist):
        self.last_cmd_time = time.time()
        self.last_twist = msg

    def arm_cb(self, msg: Bool):
        if msg.data:
            self.arm()
        else:
            self.disarm()

    def apply_ramp(self, target_pwm: float, prev_pwm: float) -> float:
        return float(np.clip(
            target_pwm,
            prev_pwm - self.MAX_PWM_STEP,
            prev_pwm + self.MAX_PWM_STEP
        ))

    def timer_cb(self):
        now = time.time()
        timed_out = (now - self.last_cmd_time) > self.CMD_TIMEOUT

        if timed_out:
            throttle_target = float(self.PWM_NEUTRAL)
            steer_target = float(self.PWM_NEUTRAL)
        else:
            throttle_target = self.cmd_to_pwm(
                self.last_twist.linear.x, self.PWM_NEUTRAL, self.MAX_THROTTLE_DELTA
            )
            steer_target = self.cmd_to_pwm(
                self.last_twist.angular.z, self.PWM_NEUTRAL, self.MAX_STEER_DELTA
            )

        # rampa para suavizar
        throttle_pwm = self.apply_ramp(throttle_target, self.prev_throttle_pwm)
        steer_pwm = self.apply_ramp(steer_target, self.prev_steer_pwm)

        self.prev_throttle_pwm = throttle_pwm
        self.prev_steer_pwm = steer_pwm

        self.set_rc_channel_pwm(self.THROTTLE_CH, throttle_pwm)
        self.set_rc_channel_pwm(self.STEER_CH, steer_pwm)


def main():
    rclpy.init()
    node = RoverCmdVelToRC()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
