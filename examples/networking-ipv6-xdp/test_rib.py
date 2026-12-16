# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import io
import struct
import unittest

from extract_rib import HEADER, networks


def record(subtype, length, prefix, count=1):
    data = (bytes(4) + bytes([length]) + prefix + struct.pack(">H", count)
            + (bytes(6) + b"\0\2ab") * count)
    return HEADER.pack(1, 13, subtype, len(data)) + data


class RibTest(unittest.TestCase):
    def test_canonical(self):
        v4 = record(2, 25, b"\xc0\x00\x02\xff", 2)
        v6 = record(4, 65, b"\x20\x01" + bytes(6) + b"\x80")
        raw = (v4 + v6 + record(2, 25, b"\xc0\x00\x02\x80")
               + record(4, 0, b"") + record(4, 8, b"\xff", 0))
        self.assertEqual(networks(io.BytesIO(raw), 4), {b"\x19\xc0\0\x02\x80"})
        self.assertEqual(networks(io.BytesIO(raw), 6),
                         {bytes(17), b"\x41\x20\x01" + bytes(6) + b"\x80" + bytes(7)})

    def test_reject(self):
        valid = record(2, 0, b"")
        for bad in (b"", valid[:-1], valid[:10], record(8, 0, b""),
                    record(2, 33, bytes(5)), valid[:-4] + b"\0\3ab",
                    record(4, 96, b""), record(4, 0, b"")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                networks(io.BytesIO(bad), 4)


if __name__ == "__main__":
    unittest.main()
