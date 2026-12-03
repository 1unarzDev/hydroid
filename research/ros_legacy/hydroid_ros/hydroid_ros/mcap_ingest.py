"""rosbag2 / MCAP -> hydroid VehicleLog (pure Python: stdlib + numpy; no rclpy, no mcap package).

Pattern from crane_ml/plantcard/marine/mcap_lite.py (re-implemented here, read-only reference): a stdlib reader for
UNCOMPRESSED MCAP files and CDR decoders for the message types characterization needs. Compressed chunks are refused
(re-record with compression off, or decompress with `ros2 bag convert` / the mcap CLI first).

Topic map (dict or YAML), one entry per topic:
    {"/odom/local": {"type": "odometry"},                 -> gt_vel (lin_body, ang_body) + gt_pose (pos, yaw)
     "/mavros/imu/data": {"type": "imu"},                 -> imu (acc, gyro) + attitude (rpy)
     "/mavros/battery": {"type": "battery_state"},        -> battery (voltage)
     "/thrusters/pwm": {"type": "uint16_array", "cmd_kind": "pwm_us"}}       -> cmd (u)
     "/thrusters/cmd": {"type": "float64_array" | "float32_array", "cmd_kind": "normalized"}
Frames: ROS REP-103 (body FLU, world ENU) is converted to the VehicleLog convention (body FRD, heading as NED yaw)
unless ``frames="frd_ned"`` (already converted; passthrough). Positions stay in the odometry world frame; meta says so.
Time: header stamps when nonzero, else the bag log time (``clock="log"`` forces log time).
"""
from __future__ import annotations

import math
import struct

import numpy as np

MAGIC = b"\x89MCAP0\r\n"


# ============================================================================== MCAP reader
def _string(b, o):
    n = struct.unpack_from("<I", b, o)[0]
    return b[o + 4:o + 4 + n].decode("utf-8", "replace"), o + 4 + n


def _records(b, start, end):
    pos = start
    while pos + 9 <= end:
        op = b[pos]
        n = struct.unpack_from("<Q", b, pos + 1)[0]
        yield op, pos + 9, n
        pos += 9 + n


def read_mcap(path, topics=None):
    """{topic: [(log_time_s, payload bytes)]} for the requested topics (all when None) plus {"__channels__": {...}}."""
    with open(path, "rb") as fh:
        b = fh.read()
    if not b.startswith(MAGIC):
        raise ValueError(f"{path}: not an MCAP file")
    channels, out = {}, {}

    def want(t):
        return topics is None or t in topics

    def scan(buf, start, end):
        for op, o, n in _records(buf, start, end):
            if op == 0x04:                                   # Channel
                cid = struct.unpack_from("<H", buf, o)[0]
                topic, p = _string(buf, o + 4)
                enc, _ = _string(buf, p)
                channels[cid] = (topic, enc)
            elif op == 0x05:                                 # Message
                cid, _, log_t = struct.unpack_from("<HIQ", buf, o)
                topic = channels.get(cid, (None,))[0]
                if topic is not None and want(topic):
                    out.setdefault(topic, []).append((log_t * 1e-9, bytes(buf[o + 22:o + n])))
            elif op == 0x06:                                 # Chunk
                comp, p = _string(buf, o + 28)
                if comp:
                    raise ValueError(f"{path}: compressed chunk ({comp}) not supported; decompress first")
                rl = struct.unpack_from("<Q", buf, p)[0]
                scan(buf, p + 8, p + 8 + rl)
            elif op == 0x0F:                                 # DataEnd: summary section follows
                return False
        return True
    scan(b, 8, len(b))
    out["__channels__"] = {t: e for t, e in channels.values()}
    return out


# ============================================================================== CDR
class CDRReader:
    def __init__(self, data):
        self.b, self.o = data, 4                             # skip encapsulation header; alignment relative to it

    def align(self, n):
        r = (self.o - 4) % n
        if r:
            self.o += n - r

    def get(self, fmt, size):
        self.align(size)
        v = struct.unpack_from("<" + fmt, self.b, self.o)
        self.o += size * len(fmt)
        return v if len(v) > 1 else v[0]

    def arr(self, fmt, size, n):
        return [self.get(fmt, size) for _ in range(n)]

    def string(self):
        n = self.get("I", 4)
        s = self.b[self.o:self.o + n]
        self.o += n
        return s.rstrip(b"\0").decode("utf-8", "replace")

    def header(self):
        sec, nsec = self.get("i", 4), self.get("I", 4)
        return sec + nsec * 1e-9, self.string()


class CDRWriter:
    """Little-endian CDR writer (used by tests and to synthesise bags; mirrors CDRReader)."""

    def __init__(self):
        self.b = bytearray(b"\x00\x01\x00\x00")

    def align(self, n):
        r = (len(self.b) - 4) % n
        if r:
            self.b += b"\0" * (n - r)

    def put(self, fmt, size, *vals):
        for v in vals:
            self.align(size)
            self.b += struct.pack("<" + fmt, v)
        return self

    def string(self, s):
        e = s.encode() + b"\0"
        self.put("I", 4, len(e))
        self.b += e
        return self

    def header(self, stamp, frame):
        sec = int(math.floor(stamp))
        self.put("i", 4, sec).put("I", 4, int(round((stamp - sec) * 1e9)))
        return self.string(frame)

    def bytes(self):
        return bytes(self.b)


def _yaw(qx, qy, qz, qw):
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def _rpy(qx, qy, qz, qw):
    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
    return roll, pitch, _yaw(qx, qy, qz, qw)


def dec_odometry(data):
    c = CDRReader(data)
    stamp, frame = c.header()
    child = c.string()
    pos = c.arr("d", 8, 3)
    q = c.arr("d", 8, 4)
    c.arr("d", 8, 36)
    lin, ang = c.arr("d", 8, 3), c.arr("d", 8, 3)
    return dict(stamp=stamp, frame=frame, child=child, pos=pos, q=q, lin=lin, ang=ang)


def dec_imu(data):
    c = CDRReader(data)
    stamp, frame = c.header()
    q = c.arr("d", 8, 4)
    c.arr("d", 8, 9)
    w = c.arr("d", 8, 3)
    c.arr("d", 8, 9)
    a = c.arr("d", 8, 3)
    return dict(stamp=stamp, frame=frame, q=q, gyro=w, acc=a)


def dec_battery_state(data):
    c = CDRReader(data)
    stamp, frame = c.header()
    return dict(stamp=stamp, voltage=c.get("f", 4))


def _multiarray(data, fmt, size):
    c = CDRReader(data)
    ndim = c.get("I", 4)
    for _ in range(ndim):
        c.string()
        c.get("I", 4)
        c.get("I", 4)
    c.get("I", 4)                                            # data_offset
    n = c.get("I", 4)
    return dict(stamp=0.0, data=c.arr(fmt, size, n))


DECODERS = {"odometry": dec_odometry, "imu": dec_imu, "battery_state": dec_battery_state,
            "uint16_array": lambda d: _multiarray(d, "H", 2), "float32_array": lambda d: _multiarray(d, "f", 4),
            "float64_array": lambda d: _multiarray(d, "d", 8)}


# ============================================================================== conversion
def _times(msgs, decoded, clock):
    tl = np.array([t for t, _ in msgs])
    if clock == "log":
        return tl
    ts = np.array([d.get("stamp", 0.0) for d in decoded])
    return np.where(ts > 0, ts, tl)


def bag_to_vehicle_log(path, topic_map, meta=None, frames="flu_enu", clock="header"):
    """Convert one uncompressed MCAP file to a VehicleLog (hydroid_research.data.schema). ``meta`` overrides/extends the
    required meta fields (dataset, run, vehicle, n_thrusters, cmd_kind, frames, licence, source)."""
    from hydroid_research.data.schema import Stream, VehicleLog
    raw = read_mcap(path, set(topic_map))
    flu = frames == "flu_enu"
    streams, info = {}, {}
    cmd_kind = None
    for topic, spec in topic_map.items():
        msgs = raw.get(topic, [])
        if not msgs:
            info[topic] = "no messages"
            continue
        typ = spec["type"]
        dec = [DECODERS[typ](m) for _, m in msgs]
        t = _times(msgs, dec, clock)
        order = np.argsort(t, kind="stable")
        t, dec = t[order], [dec[i] for i in order]
        if typ == "odometry":
            lin = np.array([d["lin"] for d in dec])
            ang = np.array([d["ang"] for d in dec])
            yaw = np.array([_yaw(*d["q"]) for d in dec])
            if flu:
                lin, ang = lin * [1, -1, -1], ang * [1, -1, -1]
                yaw = np.arctan2(np.sin(np.pi / 2 - yaw), np.cos(np.pi / 2 - yaw))
            streams[spec.get("stream", "gt_vel")] = Stream(t, {"lin_body": lin, "ang_body": ang},
                                                           {"lin_body": "m/s", "ang_body": "rad/s"})
            streams[spec.get("pose_stream", "gt_pose")] = Stream(t, {"pos": np.array([d["pos"] for d in dec]),
                                                                     "yaw": yaw}, {"pos": "m", "yaw": "rad"})
        elif typ == "imu":
            g, a = np.array([d["gyro"] for d in dec]), np.array([d["acc"] for d in dec])
            rpy = np.array([_rpy(*d["q"]) for d in dec])
            if flu:
                g, a = g * [1, -1, -1], a * [1, -1, -1]
                rpy = rpy * [1, -1, 1]
                rpy[:, 2] = np.arctan2(np.sin(np.pi / 2 - rpy[:, 2]), np.cos(np.pi / 2 - rpy[:, 2]))
            streams[spec.get("stream", "imu")] = Stream(t, {"acc": a, "gyro": g}, {"acc": "m/s^2", "gyro": "rad/s"})
            streams[spec.get("attitude_stream", "attitude")] = Stream(t, {"rpy": rpy}, {"rpy": "rad"})
        elif typ == "battery_state":
            streams[spec.get("stream", "battery")] = Stream(t, {"voltage": np.array([d["voltage"] for d in dec])},
                                                            {"voltage": "V"})
        else:
            u = np.array([d["data"] for d in dec], float)
            streams[spec.get("stream", "cmd")] = Stream(t, {"u": u}, {"u": spec.get("cmd_kind", "normalized")})
            cmd_kind = spec.get("cmd_kind", "pwm_us" if typ == "uint16_array" else "normalized")
        info[topic] = f"{len(msgs)} msgs ({typ})"
    n_thr = streams["cmd"]["u"].shape[1] if "cmd" in streams else 0
    m = dict(dataset="rosbag2", run=str(path), vehicle="unknown", n_thrusters=n_thr, cmd_kind=cmd_kind or "normalized",
             frames={"body": "FRD", "world": "odometry frame (ENU if REP-103)" if flu else "as recorded",
                     "converted_from": "FLU/ENU (REP-103)" if flu else "none"},
             licence="owner data", source=f"mcap: {path}", topics=info, clock=clock)
    m.update(meta or {})
    return VehicleLog(m, streams)


# ============================================================================== MCAP writer (tests / synthetic bags)
def write_mcap(path, channels):
    """Minimal uncompressed MCAP: channels = {topic: [(t_s, payload bytes)]}. Enough for read_mcap (no schema,
    no index, no chunks)."""
    def rec(op, body):
        return bytes([op]) + struct.pack("<Q", len(body)) + body

    def s(x):
        e = x.encode()
        return struct.pack("<I", len(e)) + e
    out = bytearray(MAGIC)
    out += rec(0x01, s("ros2") + s("hydroid_ros"))           # Header: profile, library
    for cid, (topic, msgs) in enumerate(channels.items(), start=1):
        out += rec(0x04, struct.pack("<HH", cid, 0) + s(topic) + s("cdr") + struct.pack("<I", 0))
        for seq, (t, data) in enumerate(msgs):
            ns = int(round(t * 1e9))
            out += rec(0x05, struct.pack("<HIQQ", cid, seq, ns, ns) + data)
    out += rec(0x0F, struct.pack("<I", 0))                   # DataEnd (crc 0 = not computed)
    out += rec(0x02, struct.pack("<QQI", 0, 0, 0))           # Footer: no summary section
    out += MAGIC
    with open(path, "wb") as fh:
        fh.write(out)
    return path
