# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise both object formats even on hosts with only one native toolchain."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract_rvas


class ExtractTests(unittest.TestCase):
    def test_elf_base_and_symbols(self):
        data = bytearray(176)
        data[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<Q", data, 32, 64)
        struct.pack_into("<HH", data, 54, 56, 2)
        struct.pack_into("<I12xQ", data, 64, 1, 0x400000)
        struct.pack_into("<I", data, 120, 2)
        symbols = """
00401080 l     F .text 000000000000000b __fentry__
00401000 l     F .text 000000000000000a local
00401010 g    DF .text 0000000000000012 Base exported
00404100 g     O .data 0000000000000004 variable
00000000  w   DF *UND* 0000000000000000 (GLIBC_2.13) __fentry__
00403000 R_X86_64_GLOB_DAT __fentry__@GLIBC_2.13
00403008 R_X86_64_RELATIVE *ABS*+0x401080
00403010 R_X86_64_RELATIVE *ABS*+0x401000
"""
        with patch("extract_rvas.tool_output", return_value=symbols):
            base, names, got = extract_rvas.elf_metadata(data, "app", "objdump")
        self.assertEqual(base, 0x400000)
        self.assertEqual(
            names, {0x401000: "local", 0x401010: "exported", 0x401080: "__fentry__"}
        )
        self.assertEqual(got, {0x403000, 0x403008})

    def test_calls_match_return_ip_minus_five(self):
        lines = [
            " 401000: e8 fb 0f 00 00     call 402000 <__fentry__>",
            " 401010: 67 e8 ea 0f 00 00  addr32 callq 0x402000",
            " 401020: ff 15 da 1f 00 00  callq *0x1fda(%rip)",
            " 401030: e8 cb 00 00 00     call 401100 <__fentry__@plt>",
            " 401040: e8 00 00 00 00     call 401045 <other>",
            " 401050: ff 15 00 00 00 00  callq *0(%rip) # <__fentry__+0x5>",
            " 401060: 83 f8 e8           cmp $0xe8,%eax",
        ]
        self.assertEqual(
            list(extract_rvas.call_sites(lines, 0x400000, {0x402000}, {0x403000})),
            [0x1000, 0x1011, 0x1021, 0x1030],
        )
        dumpbin = ["  0000000180001100: E8 FB FE FF FF  call 0000000180001000"]
        self.assertEqual(
            list(extract_rvas.call_sites(dumpbin, 0x180000000, {0x180001000}, set())),
            [0x1100],
        )

    def pe_fixture(self):
        # One section mapping file offset 0x200 to RVA 0x1000.
        data = bytearray(1024)
        data[:2] = b"MZ"
        struct.pack_into("<I", data, 60, 64)
        struct.pack_into("<4sHH", data, 64, b"PE\0\0", 0x8664, 1)
        struct.pack_into("<H", data, 84, 240)
        struct.pack_into("<H", data, 88, 0x20B)
        struct.pack_into("<Q", data, 112, 0x180000000)
        struct.pack_into("<I", data, 196, 16)
        struct.pack_into("<III", data, 340, 0x1000, 512, 0x200)
        struct.pack_into("<II", data, 200, 0x1000, 80)
        struct.pack_into("<IIII", data, 0x218, 1, 0x1030, 0x1034, 0x1038)
        struct.pack_into("<IIH", data, 0x230, 0x11A0, 0x1040, 0)
        data[0x240:0x248] = b"_penter\0"
        struct.pack_into("<II", data, 280, 0x1080, 148)
        struct.pack_into("<I", data, 0x280, 148)
        struct.pack_into("<QQI", data, 0x300, 0x180001120, 2, 0x10000400)
        struct.pack_into("<IBIB", data, 0x320, 0x11A0, 0, 0x1180, 0)
        return data

    def test_pe_after_inline_data(self):
        data = self.pe_fixture()
        # One runtime function followed by a leaf without unwind info.
        struct.pack_into("<II", data, 224, 0x1140, 12)
        struct.pack_into("<III", data, 0x340, 0x1180, 0x11D0, 0x1150)
        data[0x351] = 24
        # The third apparent call is just data inside the function.
        for site in (0x1198, 0x11D0, 0x11B0):
            struct.pack_into("<Bi", data, site - 0xE00, 0xE8, 0x11A0 - site - 5)
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "sample.dll"
            image.write_bytes(data)
            linker_map = image.with_suffix(".map")
            linker_map.write_text(
                " 0001:00000180 work 0000000180001180 f sample.obj\n"
                " 0001:000001D0 leaf 00000001800011D0 f sample.obj\n"
            )
            with patch("extract_rvas.subprocess.Popen") as popen:
                proc = popen.return_value.__enter__.return_value
                proc.stdout = ["  1800011CF: 02 E8  add ch,al"]
                proc.wait.return_value = 0
                result = extract_rvas.extract(image, "penter", map_file=linker_map)
            self.assertEqual(result, {0x1198: "work", 0x11D0: "leaf"})

    def test_pe_exports_and_cfg(self):
        data = self.pe_fixture()
        self.assertEqual(extract_rvas.PeImage(data).exports(), {0x1800011A0: "_penter"})
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "test.dll"
            image.write_bytes(data)
            keys = Path(tmp) / "image.keys"
            names = Path(tmp) / "symbols.json"
            linker_map = Path(tmp) / "test.map"
            linker_map.write_text(" 0001:00000180 work 0000000180001180 f sample.obj")
            subprocess.run(
                [
                    sys.executable,
                    extract_rvas.__file__,
                    image,
                    "--mode",
                    "cfg",
                    "--keys",
                    keys,
                    "--symbols",
                    names,
                    "--map",
                    linker_map,
                ],
                check=True,
            )
            self.assertEqual(keys.read_bytes(), struct.pack("<II", 0x1180, 0x11A0))
            self.assertEqual(
                json.loads(names.read_text()), {"4480": "work", "4512": "_penter"}
            )

    def test_invalid_key_sets(self):
        for symbols in ({}, {-1: "bad"}, {1 << 32: "large"}):
            with self.assertRaises(ValueError):
                extract_rvas.write_outputs(symbols, None, None)


if __name__ == "__main__":
    unittest.main()
