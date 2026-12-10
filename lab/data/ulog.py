"""A small PX4 ULog reader (no pyulog dependency): definitions, info, parameters, logged strings and the data of
selected topics as numpy structured arrays. Spec: https://docs.px4.io/main/en/dev_log/ulog_file_format.html

    u = read(path, topics={'sensor_combined', 'actuator_outputs'})
    u.info['ver_hw'], u.params['SYS_AUTOSTART'], u.data[('sensor_combined', 0)]['gyro_rad']

The file is untrusted input: every length is bounds-checked, unknown message types are skipped, and a truncated tail
ends the read (``u.truncated``). Nested types are flattened to dotted names; arrays keep their shape.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = b'ULog\x01\x12\x35'
BASIC = {'int8_t': 'i1', 'uint8_t': 'u1', 'int16_t': '<i2', 'uint16_t': '<u2', 'int32_t': '<i4', 'uint32_t': '<u4',
         'int64_t': '<i8', 'uint64_t': '<u8', 'float': '<f4', 'double': '<f8', 'bool': 'u1', 'char': 'S1'}
SIZE = {'int8_t': 1, 'uint8_t': 1, 'int16_t': 2, 'uint16_t': 2, 'int32_t': 4, 'uint32_t': 4, 'int64_t': 8,
        'uint64_t': 8, 'float': 4, 'double': 8, 'bool': 1, 'char': 1}
MAX_MSG = 1 << 16


@dataclass
class ULog:
    start_us: int = 0
    info: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    formats: dict = field(default_factory=dict)          # name -> [(type, name)]
    subs: dict = field(default_factory=dict)             # msg_id -> (topic, multi_id)
    data: dict = field(default_factory=dict)             # (topic, multi_id) -> structured array
    strings: list = field(default_factory=list)          # (timestamp us, level, text)
    dropouts_ms: int = 0
    truncated: bool = False

    def topics(self):
        return sorted({k for k in self.data})

    def get(self, topic, multi=0):
        return self.data.get((topic, multi))


def _parse_format(s):
    name, _, body = s.partition(':')
    fields = []
    for f in body.split(';'):
        f = f.strip()
        if not f:
            continue
        typ, _, fname = f.rpartition(' ')
        fields.append((typ.strip(), fname.strip()))
    return name, fields


def _split_type(typ):
    if '[' in typ and typ.endswith(']'):
        base, n = typ[:-1].split('[', 1)
        return base, int(n)
    return typ, 1


def _dtype(fmt_name, formats, depth=0):
    """(numpy dtype fields list, size) for a format; trailing padding dropped (as the logger omits it)."""
    if depth > 8 or fmt_name not in formats:
        raise ValueError(f'unknown or recursive format {fmt_name!r}')
    flds = list(formats[fmt_name])
    while flds and flds[-1][1].startswith('_padding'):
        flds.pop()
    out, off = [], 0
    for typ, fname in flds:
        base, n = _split_type(typ)
        if base in BASIC:
            dt = np.dtype(BASIC[base])
            sz = SIZE[base]
        else:
            sub, sz = _dtype(base, formats, depth + 1)
            dt = np.dtype(sub) if sub else np.dtype('V0')
        if fname.startswith('_padding'):
            out.append((f'{fname}_{off}', 'V%d' % (sz * n)))
        elif n > 1:
            out.append((fname, dt, (n,)))
        else:
            out.append((fname, dt))
        off += sz * n
    return out, off


def _value(typ, raw):
    base, n = _split_type(typ)
    if base == 'char':
        return raw.split(b'\0', 1)[0].decode('utf-8', 'replace')
    if base in BASIC and len(raw) == SIZE[base] * n:
        a = np.frombuffer(raw, dtype=BASIC[base])
        return a.item() if n == 1 else a.tolist()
    return raw


def read(path, topics=None, max_bytes=None):
    """Parse a .ulg file; ``topics``: names whose data to keep (None = all)."""
    u = ULog()
    with open(path, 'rb') as f:
        buf = f.read() if max_bytes is None else f.read(max_bytes)
    if len(buf) < 16 or buf[:7] != MAGIC:
        raise ValueError('not a ULog file')
    u.start_us = struct.unpack_from('<Q', buf, 8)[0]
    pos, n = 16, len(buf)
    chunks = {}                                          # msg_id -> list of bytes
    sizes = {}
    while pos + 3 <= n:
        size, typ = struct.unpack_from('<HB', buf, pos)
        body0, body1 = pos + 3, pos + 3 + size
        if body1 > n:
            u.truncated = True
            break
        b = buf[body0:body1]
        pos = body1
        t = chr(typ)
        try:
            if t == 'D':
                if len(b) < 2:
                    continue
                mid = struct.unpack_from('<H', b, 0)[0]
                if mid in chunks:
                    chunks[mid].append(b[2:])
            elif t == 'A':
                multi, mid = struct.unpack_from('<BH', b, 0)
                name = b[3:].decode('ascii', 'replace')
                u.subs[mid] = (name, multi)
                if topics is None or name in topics:
                    chunks.setdefault(mid, [])
            elif t == 'F':
                name, flds = _parse_format(b.decode('ascii', 'replace'))
                u.formats[name] = flds
            elif t in 'IPM':
                k = 1 if t == 'M' else 0
                kl = b[k]
                key = b[k + 1:k + 1 + kl].decode('ascii', 'replace')
                ktyp, _, kname = key.rpartition(' ')
                val = _value(ktyp, b[k + 1 + kl:])
                if t == 'P':
                    u.params[kname] = val
                elif t == 'M' and kname in u.info and b[0]:
                    if isinstance(u.info[kname], str) and isinstance(val, str):
                        u.info[kname] += val
                else:
                    u.info[kname] = val
            elif t == 'L':
                lvl, ts = struct.unpack_from('<BQ', b, 0)
                u.strings.append((ts, lvl, b[9:].decode('utf-8', 'replace')))
            elif t == 'C':
                lvl, tag, ts = struct.unpack_from('<BHQ', b, 0)
                u.strings.append((ts, lvl, b[11:].decode('utf-8', 'replace')))
            elif t == 'O':
                u.dropouts_ms += struct.unpack_from('<H', b, 0)[0]
        except (struct.error, IndexError, UnicodeDecodeError):
            continue
    for mid, parts in chunks.items():
        if not parts:
            continue
        name, multi = u.subs[mid]
        try:
            flds, sz = _dtype(name, u.formats)
        except ValueError:
            continue
        dt = np.dtype(flds) if flds else None
        if dt is None or dt.itemsize != sz:
            continue
        good = [p[:sz] for p in parts if len(p) >= sz]
        if not good:
            continue
        u.data[(name, multi)] = np.frombuffer(b''.join(good), dtype=dt).copy()
        sizes[mid] = sz
    return u
