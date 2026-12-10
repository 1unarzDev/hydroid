"""A minimal MessagePack decoder (spec: github.com/msgpack/msgpack/blob/master/spec.md) for the Rock pocolog2msgpack
exports of the DFKI DeepLeng logs. No dependency; untrusted input is bounds-checked (struct raises on overrun).

``top_level(path, keep)`` walks the top-level map {port name: value} and decodes only the ports in ``keep``,
skipping the rest without building objects, so a 560 MB IMU file costs memory only for the ports asked for.
``flatten(sample)`` turns one decoded sample into {dotted.path: number} (lists of numbers become 'path[i]').
"""
from __future__ import annotations

import mmap
import struct


class _D:
    def __init__(self, buf):
        self.b, self.i = buf, 0

    def _n(self, fmt, size):
        v = struct.unpack_from(fmt, self.b, self.i)[0]
        self.i += size
        return v

    def _head(self):
        c = self.b[self.i]
        self.i += 1
        return c

    def decode(self):
        c = self._head()
        if c <= 0x7f:
            return c
        if c >= 0xe0:
            return c - 0x100
        if 0x80 <= c <= 0x8f:
            return self._map(c & 0x0f)
        if 0x90 <= c <= 0x9f:
            return self._arr(c & 0x0f)
        if 0xa0 <= c <= 0xbf:
            return self._str(c & 0x1f)
        if c == 0xc0:
            return None
        if c == 0xc2:
            return False
        if c == 0xc3:
            return True
        if c in (0xc4, 0xc5, 0xc6):
            n = self._n(('>B', '>H', '>I')[c - 0xc4], (1, 2, 4)[c - 0xc4])
            v = bytes(self.b[self.i:self.i + n])
            self.i += n
            return v
        if c in (0xc7, 0xc8, 0xc9):                         # ext: skip payload
            n = self._n(('>B', '>H', '>I')[c - 0xc7], (1, 2, 4)[c - 0xc7])
            self.i += 1 + n
            return None
        if c == 0xca:
            return self._n('>f', 4)
        if c == 0xcb:
            return self._n('>d', 8)
        if 0xcc <= c <= 0xcf:
            return self._n(('>B', '>H', '>I', '>Q')[c - 0xcc], (1, 2, 4, 8)[c - 0xcc])
        if 0xd0 <= c <= 0xd3:
            return self._n(('>b', '>h', '>i', '>q')[c - 0xd0], (1, 2, 4, 8)[c - 0xd0])
        if 0xd4 <= c <= 0xd8:                               # fixext
            self.i += 1 + (1, 2, 4, 8, 16)[c - 0xd4]
            return None
        if c in (0xd9, 0xda, 0xdb):
            return self._str(self._n(('>B', '>H', '>I')[c - 0xd9], (1, 2, 4)[c - 0xd9]))
        if c in (0xdc, 0xdd):
            return self._arr(self._n(('>H', '>I')[c - 0xdc], (2, 4)[c - 0xdc]))
        if c in (0xde, 0xdf):
            return self._map(self._n(('>H', '>I')[c - 0xde], (2, 4)[c - 0xde]))
        raise ValueError(f'bad msgpack byte 0x{c:02x} at {self.i - 1}')

    def _str(self, n):
        if self.i + n > len(self.b):
            raise ValueError('string past end')
        v = bytes(self.b[self.i:self.i + n]).decode('utf-8', 'replace')
        self.i += n
        return v

    def _arr(self, n):
        return [self.decode() for _ in range(n)]

    def _map(self, n):
        out = {}
        for _ in range(n):
            k = self.decode()
            out[k if isinstance(k, (str, int, float, bool)) or k is None else str(k)] = self.decode()
        return out

    def array_len(self):
        """If the next object is an array, consume its header and return its length, else None (no consume)."""
        c = self.b[self.i]
        if 0x90 <= c <= 0x9f:
            self.i += 1
            return c & 0x0f
        if c in (0xdc, 0xdd):
            self.i += 1
            return self._n(('>H', '>I')[c - 0xdc], (2, 4)[c - 0xdc])
        return None

    def map_len(self):
        c = self._head()
        if 0x80 <= c <= 0x8f:
            return c & 0x0f
        if c in (0xde, 0xdf):
            return self._n(('>H', '>I')[c - 0xde], (2, 4)[c - 0xde])
        raise ValueError('top level is not a map')

    def skip(self):
        """Skip one object (iteratively for containers)."""
        todo = 1
        while todo:
            todo -= 1
            c = self._head()
            if c <= 0x7f or c >= 0xe0 or c in (0xc0, 0xc2, 0xc3):
                continue
            if 0x80 <= c <= 0x8f:
                todo += 2 * (c & 0x0f)
            elif 0x90 <= c <= 0x9f:
                todo += c & 0x0f
            elif 0xa0 <= c <= 0xbf:
                self.i += c & 0x1f
            elif c in (0xc4, 0xc5, 0xc6, 0xd9, 0xda, 0xdb):
                k = (0xc4, 0xc5, 0xc6).index(c) if c < 0xd0 else (0xd9, 0xda, 0xdb).index(c)
                n = self._n(('>B', '>H', '>I')[k], (1, 2, 4)[k])
                self.i += n                                 # (not `self.i += self._n(..)`: _n moves self.i)
            elif c in (0xc7, 0xc8, 0xc9):
                n = self._n(('>B', '>H', '>I')[c - 0xc7], (1, 2, 4)[c - 0xc7])
                self.i += 1 + n
            elif c in (0xca, 0xcb):
                self.i += 4 if c == 0xca else 8
            elif 0xcc <= c <= 0xd3:
                self.i += (1, 2, 4, 8)[(c - 0xcc) % 4]
            elif 0xd4 <= c <= 0xd8:
                self.i += 1 + (1, 2, 4, 8, 16)[c - 0xd4]
            elif c in (0xdc, 0xdd):
                todo += self._n(('>H', '>I')[c - 0xdc], (2, 4)[c - 0xdc])
            elif c in (0xde, 0xdf):
                todo += 2 * self._n(('>H', '>I')[c - 0xde], (2, 4)[c - 0xde])
            else:
                raise ValueError(f'bad msgpack byte 0x{c:02x}')
            if self.i > len(self.b):
                raise ValueError('object past end')


def flatten(x, prefix='', out=None):
    out = {} if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            flatten(v, f'{prefix}.{k}' if prefix else str(k), out)
    elif isinstance(x, list):
        if x and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
            for i, v in enumerate(x):
                out[f'{prefix}[{i}]'] = float(v)
        else:
            for i, v in enumerate(x):
                flatten(v, f'{prefix}[{i}]', out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out[prefix] = float(x)
    elif isinstance(x, bool):
        out[prefix] = float(x)
    return out


def ports(path):
    """{port name: number of samples (or None if not an array)} without decoding the samples."""
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        d = _D(m)
        out = {}
        for _ in range(d.map_len()):
            k = d.decode()
            n = d.array_len()
            out[k] = n
            if n is None:
                d.skip()
            else:
                for _ in range(n):
                    d.skip()
        return out


def top_level(path, keep, sample=None):
    """{port: [decoded samples]} for ports in ``keep``; ``sample`` optionally maps each decoded sample (e.g. flatten,
    or a field picker) to keep memory small."""
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        d = _D(m)
        out = {}
        for _ in range(d.map_len()):
            k = d.decode()
            if k in keep:
                n = d.array_len()
                if n is None:
                    out[k] = d.decode()
                else:
                    out[k] = [sample(d.decode()) if sample else d.decode() for _ in range(n)]
            else:
                d.skip()
        return out
