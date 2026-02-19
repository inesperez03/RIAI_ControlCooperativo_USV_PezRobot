#!/usr/bin/env python3

import math
import numpy as np

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rosidl_runtime_py.utilities import get_message


BAG_PATH = "/home/usuario/entornos_stonefish/tf_simulacion_01"
T0 = 0.0
T1 = 0.0

TARGET_TOPIC = "/pez/frame_tf"
BOAT_TOPIC   = "/pez/groundtruth_tf"
CMD_TOPIC    = "/blueboat/cmd_vel"

R_CAPTURE = 1.0
V_MAX = 1.0
W_MAX = 1.0

# =======================


def wrap_to_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def euler_from_quat(x, y, z, w):
    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp) 
    else:
        pitch = math.asin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def rms(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(x**2)))


def interp_angle(tb, tt, ang_t):
    sin_i = np.interp(tb, tt, np.sin(ang_t))
    cos_i = np.interp(tb, tt, np.cos(ang_t))
    return np.arctan2(sin_i, cos_i)


def read_bag():

    reader = SequentialReader()
    storage_options = StorageOptions(uri=BAG_PATH, storage_id="sqlite3")
    converter_options = ConverterOptions("cdr", "cdr")
    reader.open(storage_options, converter_options)

    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}

    msg_classes = {
        TARGET_TOPIC: get_message(topic_types[TARGET_TOPIC]),
        BOAT_TOPIC: get_message(topic_types[BOAT_TOPIC]),
        CMD_TOPIC: get_message(topic_types[CMD_TOPIC]),
    }

    target = []
    boat = []
    cmd = []

    t_start = None

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic not in msg_classes:
            continue

        t = t_ns * 1e-9
        if t_start is None:
            t_start = t

        msg = deserialize_message(data, msg_classes[topic])

        if hasattr(msg, "transform"):
            tr = msg.transform.translation
            q = msg.transform.rotation

            x = tr.x
            y = tr.y
            z = tr.z

            roll, pitch, yaw = euler_from_quat(q.x, q.y, q.z, q.w)

            if topic == TARGET_TOPIC:
                target.append((t, x, y, z, roll, pitch, yaw))
            elif topic == BOAT_TOPIC:
                boat.append((t, x, y, z, roll, pitch, yaw))

        elif hasattr(msg, "linear"):
            v = msg.linear.x
            w = msg.angular.z
            cmd.append((t, v, w))

    return t_start, target, boat, cmd


def compute_metrics(t_start, target, boat, cmd):

    t0 = t_start + T0
    t1 = t_start + T1

    boat = [b for b in boat if t0 <= b[0] <= t1]
    target = [t for t in target if t0 <= t[0] <= t1]
    cmd = [c for c in cmd if t0 <= c[0] <= t1]

    if len(boat) < 2 or len(target) < 2:
        print("No hay suficientes muestras en boat/target dentro del intervalo.")
        return

    tb = np.array([b[0] for b in boat])

    xb = np.array([b[1] for b in boat])
    yb = np.array([b[2] for b in boat])
    zb = np.array([b[3] for b in boat])
    rollb  = np.array([b[4] for b in boat])
    pitchb = np.array([b[5] for b in boat])
    yawb   = np.array([b[6] for b in boat])

    tt = np.array([t[0] for t in target])

    xt = np.array([t[1] for t in target])
    yt = np.array([t[2] for t in target])
    zt = np.array([t[3] for t in target])
    rollt  = np.array([t[4] for t in target])
    pitcht = np.array([t[5] for t in target])
    yawt   = np.array([t[6] for t in target])

    xt_i = np.interp(tb, tt, xt)
    yt_i = np.interp(tb, tt, yt)
    zt_i = np.interp(tb, tt, zt)

    rollt_i  = interp_angle(tb, tt, rollt)
    pitcht_i = interp_angle(tb, tt, pitcht)
    yawt_i   = interp_angle(tb, tt, yawt)

    # Errores por componente (WORLD frame)
    ex = xt_i - xb
    ey = yt_i - yb
    ez = zt_i - zb

    e_roll  = np.array([wrap_to_pi(a - b) for a, b in zip(rollt_i, rollb)])
    e_pitch = np.array([wrap_to_pi(a - b) for a, b in zip(pitcht_i, pitchb)])
    e_yaw   = np.array([wrap_to_pi(a - b) for a, b in zip(yawt_i, yawb)])

    e_xyz = np.sqrt(ex**2 + ey**2 + ez**2)


    print("\n===== MÉTRICAS =====")

    print("RMSE X (m):", rms(ex))
    print("RMSE Y (m):", rms(ey))
    print("RMSE Z (m):", rms(ez))

    print("RMSE Roll (rad):", rms(e_roll))
    print("RMSE Pitch (rad):", rms(e_pitch))
    print("RMSE Yaw (rad):", rms(e_yaw))

    print("\n--- Ángulos en grados (opcional) ---")
    print("RMSE Roll (deg):", float(np.degrees(rms(e_roll))))
    print("RMSE Pitch (deg):", float(np.degrees(rms(e_pitch))))
    print("RMSE Yaw (deg):", float(np.degrees(rms(e_yaw))))

    print("\n--- Extra ---")
    print("RMSE posición 3D (m):", rms(e_xyz))
    print("Máx posición 3D (m):", float(np.max(e_xyz)))
    print("% dentro radio R (m):", float(100*np.mean(e_xyz <= R_CAPTURE)))

    vc = np.array([c_[1] for c_ in cmd]) if len(cmd) else np.array([])
    wc = np.array([c_[2] for c_ in cmd]) if len(cmd) else np.array([])

    if vc.size > 0:
        print("\n--- Control ---")
        print("RMSE v:", rms(vc))
        print("RMSE w:", rms(wc))
        print("% v saturada:", float(100*np.mean(np.abs(vc) >= 0.98*V_MAX)))
        print("% w saturada:", float(100*np.mean(np.abs(wc) >= 0.98*W_MAX)))

if __name__ == "__main__":
    t_start, target, boat, cmd = read_bag()
    compute_metrics(t_start, target, boat, cmd)
