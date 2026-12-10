"""ROS 2 bags (MCAP) -> hydroid Log, using the vehicle's ``io`` topics. Pure Python (stdlib + numpy): no rclpy and
no mcap package, so ``hydroid fit`` works on a laptop without ROS.

Reads UNCOMPRESSED MCAP (astro records uncompressed chunks); a compressed chunk is refused with the fix (decompress
with ``ros2 bag convert`` or the mcap CLI). Frames are converted once, as in hydroid.ros.convert. Time: header
stamps when the message has one and it is nonzero, else the bag's log time.
"""
from __future__ import annotations

import glob
import math
import os
import struct

import numpy as np

from .log import Log, Stream
from .io.pwm import PwmMap
from .ros import convert as CV

MAGIC = b"\x89MCAP0\r\n"


# ============================================================================== MCAP reader
def _string(b, o):
    n = struct.unpack_from("<I", b, o)[0]
    return b[o + 4:o + 4 + n].decode("utf-8", "replace"), o + 4 + n


def _records(b, start, end):
    """(opcode, body offset, body length) of each record in b[start:end]. Stops at a record cut short: a recording
    whose recorder was killed, or a partly copied file, keeps every complete record before the cut."""
    end = min(end, len(b))
    pos = start
    while pos + 9 <= end:
        op = b[pos]
        n = struct.unpack_from("<Q", b, pos + 1)[0]
        if pos + 9 + n > end:
            if op == 0x06:                       # a cut Chunk: its complete inner records are still usable
                yield op, pos + 9, end - pos - 9
            return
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
                scan(buf, p + 8, min(p + 8 + rl, o + n))
            elif op == 0x0F:                                 # DataEnd: summary section follows
                return False
        return True
    scan(b, 8, len(b))
    out["__channels__"] = {t: e for t, e in channels.values()}
    return out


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



def dec_odometry(data):
    c = CDRReader(data)
    stamp, frame = c.header()
    c.string()
    pos, q = c.arr("d", 8, 3), c.arr("d", 8, 4)
    c.arr("d", 8, 36)
    lin, ang = c.arr("d", 8, 3), c.arr("d", 8, 3)
    return dict(stamp=stamp, pos=pos, q=q, lin=lin, ang=ang)


def dec_imu(data):
    c = CDRReader(data)
    stamp, _ = c.header()
    c.arr("d", 8, 4)
    c.arr("d", 8, 9)
    w = c.arr("d", 8, 3)
    c.arr("d", 8, 9)
    return dict(stamp=stamp, gyro=w, acc=c.arr("d", 8, 3))


def dec_battery(data):
    c = CDRReader(data)
    stamp, _ = c.header()
    return dict(stamp=stamp, voltage=c.get("f", 4))


def dec_multiarray(data, fmt, size):
    c = CDRReader(data)
    for _ in range(c.get("I", 4)):
        c.string()
        c.get("I", 4)
        c.get("I", 4)
    c.get("I", 4)
    return dict(stamp=0.0, data=c.arr(fmt, size, c.get("I", 4)))


def dec_twist(data):
    c = CDRReader(data)
    return dict(stamp=0.0, lin=c.arr("d", 8, 3), ang=c.arr("d", 8, 3))


def dec_float64(data):
    return dict(stamp=0.0, value=CDRReader(data).get("d", 8))


def dec_pressure(data):
    c = CDRReader(data)
    stamp, _ = c.header()
    return dict(stamp=stamp, value=c.get("d", 8))


def _times(msgs, dec):
    tl = np.array([t for t, _ in msgs])
    ts = np.array([d.get("stamp", 0.0) for d in dec])
    return np.where(ts > 0, ts, tl)


def _topic(v):
    return v["topic"] if isinstance(v, dict) else v


def bag_files(path):
    """A .mcap file, or every .mcap in a rosbag2 directory (split bags), in order."""
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.mcap")))
        if not files:
            raise ValueError(f"{path}: no .mcap files")
        return files
    return [path]


def to_log(path, spec):
    """A Log from a bag, with the streams the vehicle's io names (odom required)."""
    io = spec.io or {}
    want = {}
    if "odom" not in io:
        raise ValueError(f"{spec.source}: io.odom is required to read a bag")
    want[_topic(io["odom"])] = "odom"
    for key in ("thrusters", "observed", "battery", "imu", "depth"):
        if io.get(key):
            want[_topic(io[key])] = key
    if io.get("command"):
        want[_topic(io["command"])] = "command"
    msgs = {}
    for f in bag_files(path):
        got = read_mcap(f, set(want))
        for t, m in got.items():
            if t != "__channels__":
                msgs.setdefault(t, []).extend(m)
    if _topic(io["odom"]) not in msgs:
        raise ValueError(f"{path}: no messages on {_topic(io['odom'])} (io.odom)")
    streams, info = {}, {}
    for topic, role in want.items():
        m = msgs.get(topic)
        if not m:
            continue
        m.sort(key=lambda x: x[0])
        info[topic] = f"{len(m)} msgs"
        if role == "odom":
            dec = [dec_odometry(d) for _, d in m]
            fr = [CV.odom_to_frd(d["pos"], d["q"], d["lin"], d["ang"]) for d in dec]
            streams["odom"] = Stream(_times(m, dec), {k: np.array([x[k] for x in fr]) for k in fr[0]})
        elif role == "thrusters":
            t = io["thrusters"]
            kind = t.get("type", "pwm") if isinstance(t, dict) else "pwm"
            dec = [dec_multiarray(d, "H", 2) if kind == "pwm" else dec_multiarray(d, "d", 8) for _, d in m]
            raw = np.array([d["data"] for d in dec], float)
            order = t.get("order") if isinstance(t, dict) else None
            if order is not None:          # spec thruster i is array element order[i] (wiring/driver channel order)
                raw = raw[:, list(order)]
            a = PwmMap.of(t).readback(raw, kind)
            streams["thrusters"] = Stream(_times(m, dec), {"a": a})
        elif role in ("observed", "command"):
            dec = [dec_twist(d) for _, d in m]
            e = np.array([CV.twist_to_effort(d["lin"], d["ang"]) for d in dec])
            name = "body_applied" if role == "observed" else "body"
            streams[name] = Stream(_times(m, dec), {"e": e})
        elif role == "battery":
            dec = [dec_battery(d) for _, d in m]
            streams["battery"] = Stream(_times(m, dec), {"v": np.array([d["voltage"] for d in dec])})
        elif role == "imu":
            dec = [dec_imu(d) for _, d in m]
            streams["imu"] = Stream(_times(m, dec), {"acc": CV.FLIP3 * np.array([d["acc"] for d in dec]),
                                                     "gyro": CV.FLIP3 * np.array([d["gyro"] for d in dec])})
        elif role == "depth":
            d0 = io["depth"]
            pressure = isinstance(d0, dict) and d0.get("type") == "pressure"
            dec = [dec_pressure(d) if pressure else dec_float64(d) for _, d in m]
            z = np.array([CV.depth_from_pressure(d["value"]) if pressure else d["value"] for d in dec])
            streams["depth"] = Stream(_times(m, dec), {"z": z})
    return Log(dict(source=f"bag: {path}", vehicle=spec.name, topics=info, plan="bag"), streams)


# ------------------------------------------------------------------ writer (tests and synthetic bags)
def write_mcap(path, channels):
    """Minimal uncompressed MCAP: channels = {topic: [(t_s, payload bytes)]}. Enough for read_mcap (no schema,
    no index, no chunks)."""
    def rec(op, body):
        return bytes([op]) + struct.pack("<Q", len(body)) + body

    def s(x):
        e = x.encode()
        return struct.pack("<I", len(e)) + e
    out = bytearray(MAGIC)
    out += rec(0x01, s("ros2") + s("hydroid"))           # Header: profile, library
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
