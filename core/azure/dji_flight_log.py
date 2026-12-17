"""Read a DJI flight record (``DJIFlightRecord_*.txt``) into a GPS track.

Supports format versions 6 to 12. Their records are XOR-scrambled but not encrypted; version 13
and later are AES-encrypted with keys held by DJI, so they are reported as unsupported.

Layout used here (as documented by the open-source dji-log-parser project):

* a 100-byte header: ``u64`` end of the record area, ``u16`` details length, ``u8`` version;
* records from byte 100: ``u8 type``, ``u8 length``, ``length`` bytes, then ``0xFF``;
* each record's first byte is a seed. The other bytes are XORed with an 8-byte key, the CRC-64
  (Jones polynomial, reflected) of ``0x123456789ABCDEF0 * seed`` (little-endian) with initial
  value ``type + seed``;
* OSD records (type 1): longitude and latitude as ``f64`` radians, height above take-off as
  ``i16`` decimetres at byte 16, and flight time as ``u16`` tenths of a second at byte 42;
* gimbal records (type 3): pitch, roll and yaw as ``i16`` tenths of a degree.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, Iterator, List, Tuple

SUPPORTED_VERSIONS = range(6, 13)
_HEADER = 100
_MAGIC = 0x123456789ABCDEF0
_MASK64 = (1 << 64) - 1


class FlightLogError(ValueError):
    """The file is not a flight record this module can read."""


def _crc64_table() -> List[int]:
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x95AC9329AC4BC9B5 if c & 1 else c >> 1
        table.append(c)
    return table


_TABLE = _crc64_table()


def _key(record_type: int, seed: int) -> bytes:
    c = record_type + seed
    for x in ((_MAGIC * seed) & _MASK64).to_bytes(8, "little"):
        c = _TABLE[(c ^ x) & 0xFF] ^ (c >> 8)
    return c.to_bytes(8, "little")


def version(raw: bytes) -> int:
    if len(raw) < _HEADER:
        raise FlightLogError("too short to be a DJI flight record")
    return raw[10]


def records(raw: bytes) -> Iterator[Tuple[int, bytes]]:
    """Every intact record as ``(type, descrambled payload)``; damaged bytes are skipped."""
    ver = version(raw)
    if ver not in SUPPORTED_VERSIONS:
        raise FlightLogError(f"flight record version {ver} is not supported (versions 6 to 12 are)")
    end = min(struct.unpack_from("<Q", raw, 0)[0], len(raw))
    pos = _HEADER
    while pos + 2 < end:
        rtype, n = raw[pos], raw[pos + 1]
        if n and pos + 2 + n < len(raw) and raw[pos + 2 + n] == 0xFF:
            body = raw[pos + 2: pos + 2 + n]
            key = _key(rtype, body[0])
            yield rtype, bytes(x ^ key[i % 8] for i, x in enumerate(body[1:]))
            pos += 3 + n
        else:
            pos += 1


def track(raw: bytes) -> Dict[str, Any]:
    """The flight's GPS fixes and gimbal pitch, in flight time order.

    Returns ``{"version", "fixes": [{"t", "lat", "lon", "h"}], "gimbal": [(t, pitch_deg)]}``.
    Fixes without a GPS position, out-of-order or implausible records (resynchronisation on
    damaged bytes can produce them) are dropped.
    """
    fixes: List[Dict[str, float]] = []
    gimbal: List[Tuple[float, float]] = []
    last_t = -1.0
    for rtype, d in records(raw):
        if rtype == 1 and len(d) >= 44:
            lon, lat = struct.unpack_from("<dd", d, 0)
            h = struct.unpack_from("<h", d, 16)[0] / 10
            t = struct.unpack_from("<H", d, 42)[0] / 10
            if not (math.isfinite(lat) and math.isfinite(lon)) or abs(lat) > math.pi / 2 or abs(lon) > math.pi:
                continue
            if (abs(lat) < 1e-9 and abs(lon) < 1e-9) or abs(h) > 1000:
                continue
            if t < last_t or (last_t >= 0 and t > last_t + 5):
                continue
            fixes.append({"t": t, "lat": math.degrees(lat), "lon": math.degrees(lon), "h": h})
            last_t = t
        elif rtype == 3 and len(d) >= 6 and last_t >= 0:
            pitch = struct.unpack_from("<h", d, 0)[0] / 10
            if -91 <= pitch <= 31:
                gimbal.append((last_t, pitch))
    if len(fixes) < 2:
        raise FlightLogError("the flight record has no GPS track")
    return {"version": version(raw), "fixes": fixes, "gimbal": gimbal}
