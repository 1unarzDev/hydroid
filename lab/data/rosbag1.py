"""A small streaming ROS 1 bag (format 2.0) reader: reads records sequentially from any binary stream (a file or a
pipe from curl), so a 15 GB camera bag can be reduced to a few topics without being stored. Uncompressed chunks and
bz2 chunks are supported (lz4 chunks are skipped with a count). Untrusted input: lengths are bounds-checked and a
truncated stream ends the read.

    for topic, t_rx, raw, conn in messages(stream, topics={'/mavros/rc/out'}): ...

Deserialisers for the few message types the loaders need are below (little-endian ROS 1 serialisation).
"""
from __future__ import annotations

import bz2
import struct

MAGIC = b'#ROSBAG V2.0\n'
MAX_RECORD = 1 << 31


def _fields(h):
    out, i, n = {}, 0, len(h)
    while i + 4 <= n:
        ln = struct.unpack_from('<I', h, i)[0]
        i += 4
        if ln > n - i:
            break
        k, _, v = h[i:i + ln].partition(b'=')
        out[k.decode('ascii', 'replace')] = v
        i += ln
    return out


def _records(buf):
    """Records inside a chunk's bytes: (header fields, data)."""
    i, n = 0, len(buf)
    while i + 4 <= n:
        hl = struct.unpack_from('<I', buf, i)[0]
        i += 4
        if hl > n - i:
            return
        h = _fields(buf[i:i + hl])
        i += hl
        if i + 4 > n:
            return
        dl = struct.unpack_from('<I', buf, i)[0]
        i += 4
        if dl > n - i:
            return
        yield h, buf[i:i + dl]
        i += dl


def _read_exact(f, n):
    parts, got = [], 0
    while got < n:
        b = f.read(n - got)
        if not b:
            return None
        parts.append(b)
        got += len(b)
    return b''.join(parts)


def messages(f, topics=None, stats=None):
    """Yield (topic, receive time s, raw bytes, connection dict) for messages on ``topics`` (None = all)."""
    if _read_exact(f, len(MAGIC)) != MAGIC:
        raise ValueError('not a ROS bag 2.0 stream')
    conns, want = {}, set()
    stats = stats if stats is not None else {}
    stats.setdefault('lz4_chunks', 0)

    def handle(h, data):
        op = h.get('op', b'\0')[:1]
        if op == b'\x07':                                   # connection
            cid = struct.unpack('<I', h['conn'])[0]
            c = _fields(data)
            c['topic'] = h.get('topic', c.get('topic', b''))
            conns[cid] = {k: v.decode('utf-8', 'replace') for k, v in c.items() if k in ('topic', 'type', 'md5sum')}
            if topics is None or conns[cid]['topic'] in topics:
                want.add(cid)
        elif op == b'\x02':                                 # message data
            cid = struct.unpack('<I', h['conn'])[0]
            if cid in want:
                s, ns = struct.unpack('<II', h['time'])
                return (conns[cid]['topic'], s + ns * 1e-9, data, conns[cid])
        return None

    while True:
        b = _read_exact(f, 4)
        if b is None:
            return
        hl = struct.unpack('<I', b)[0]
        if hl > 1 << 20:
            raise ValueError(f'record header too long ({hl})')
        hb = _read_exact(f, hl)
        b = _read_exact(f, 4) if hb is not None else None
        if b is None:
            stats['truncated'] = True
            return
        dl = struct.unpack('<I', b)[0]
        if dl > MAX_RECORD:
            raise ValueError(f'record data too long ({dl})')
        data = _read_exact(f, dl)
        if data is None:
            stats['truncated'] = True
            return
        h = _fields(hb)
        op = h.get('op', b'\0')[:1]
        if op == b'\x05':                                   # chunk
            comp = h.get('compression', b'none')
            if comp == b'bz2':
                data = bz2.decompress(data)
            elif comp != b'none':
                stats['lz4_chunks'] += 1
                continue
            for h2, d2 in _records(data):
                m = handle(h2, d2)
                if m is not None:
                    yield m
        else:
            m = handle(h, data)
            if m is not None:
                yield m


# ------------------------------------------------------------------------------------------------ deserialisers
class _R:
    def __init__(self, b):
        self.b, self.i = b, 0

    def u(self, fmt):
        v = struct.unpack_from('<' + fmt, self.b, self.i)
        self.i += struct.calcsize('<' + fmt)
        return v

    def string(self):
        n = self.u('I')[0]
        s = self.b[self.i:self.i + n]
        self.i += n
        return s.decode('utf-8', 'replace')

    def header(self):
        seq, s, ns = self.u('III')
        frame = self.string()
        return s + ns * 1e-9, frame


def header_stamp(raw):
    return _R(raw).header()[0]


def rcout(raw):
    """mavros_msgs/RCOut -> (stamp, [channels us])."""
    r = _R(raw)
    t, _ = r.header()
    n = r.u('I')[0]
    return t, list(r.u('%dH' % n)) if n else []


def imu(raw):
    """sensor_msgs/Imu -> (stamp, quat xyzw, gyro, acc)."""
    r = _R(raw)
    t, _ = r.header()
    q = r.u('4d')
    r.u('9d')
    w = r.u('3d')
    r.u('9d')
    a = r.u('3d')
    return t, q, w, a


def fluid_pressure(raw):
    r = _R(raw)
    t, _ = r.header()
    return t, r.u('d')[0]


def pose_stamped(raw):
    """geometry_msgs/PoseStamped -> (stamp, position xyz, quat xyzw)."""
    r = _R(raw)
    t, _ = r.header()
    p = r.u('3d')
    q = r.u('4d')
    return t, p, q


def odometry(raw):
    """nav_msgs/Odometry -> (stamp, position, quat xyzw, twist linear, twist angular)."""
    r = _R(raw)
    t, _ = r.header()
    r.string()
    p = r.u('3d')
    q = r.u('4d')
    r.u('36d')
    lin = r.u('3d')
    ang = r.u('3d')
    return t, p, q, lin, ang
