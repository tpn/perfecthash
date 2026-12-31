# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Build the same packet and snapshot fixtures for uBPF and the Linux guest."""

import subprocess
from ipaddress import ip_address
from struct import pack, unpack

DROP, PASS, TX = 1, 2, 3
TCP, UDP = 6, 17
Q, AD = 0x8100, 0x88A8
MACS = bytes.fromhex("020000000001 020000000002")


def tagged(frame, *tags):
    return frame[:12] + b"".join(pack("!HH", tag, 37) for tag in tags) + frame[12:]


def ipv4(source, dest, protocol=UDP, payload=None):
    if payload is None:
        payload = pack("!HHHH", 12345, 53, 30, 0) + bytes(22)
    header = pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(payload), 0, 0, 64,
                  protocol, 0, source, dest)
    total = sum(unpack("!10H", header))
    total = (total & 0xFFFF) + (total >> 16)
    checksum = ~(total + (total >> 16)) & 0xFFFF
    header = header[:10] + pack("!H", checksum) + header[12:]
    return MACS + b"\x08\x00" + header + payload


def ipv6(source):
    header = pack("!IHBB", 6 << 28, 8, 59, 64)
    dest = ip_address("2001:db8::f").packed
    return MACS + b"\x86\xdd" + header + source + dest + bytes(8)


def flow(key, tail=None):
    protocol = key[-1]
    if tail is None:
        tail = pack("!HH", 8, 0) if protocol == UDP else bytes(8) + b"\x50" + bytes(7)
    return ipv4(key[:4], key[4:8], protocol, key[8:12] + tail)


def alias(key):
    # An odd multiplier preserves the high-bit toggle in the low 64 bits.
    # Flip bit 63 of both halves to cancel the change in the XOR fold.
    other = bytearray(key)
    other[0] ^= 0x80
    other[8] ^= 0x80
    return bytes(other)


def changed(frame, offset, value):
    return frame[:offset] + bytes([value]) + frame[offset + 1:]


def build_cases(emit, out):
    names = []

    def write(name, rules, packets):
        keys = out / f"{name}.keys"
        keys.write_bytes(b"".join(rules))
        subprocess.run([*emit, name, keys, out / f"{name}.report",
                        out / f"{name}.map", str(43 + len(names))], check=True)
        with (out / f"{name}.packets").open("xb") as stream:
            for frame, action in packets:
                stream.write(pack("<II", len(frame), action) + frame)
        names.append(name)

    # The same two 64-byte veth probes exchange verdicts at publication.
    chm = [ip_address(f"192.0.2.{i}").packed for i in range(1, 17)]
    pilot = [ip_address(f"198.51.100.{i}").packed for i in range(1, 32)]
    dest = [ip_address(f"203.0.113.{i}").packed for i in range(1, 9)]
    first = ipv4(chm[0], dest[0])
    second = ipv4(pilot[0], dest[0])
    for name, rules, hit, miss in (("chm", chm, first, second),
                                   ("pilot", pilot, second, first)):
        double = tagged(hit, AD, Q)
        write(name, rules, [
            (hit, DROP), (miss, PASS),
            (tagged(hit, Q), DROP), (tagged(hit, AD), DROP), (double, DROP),
            (tagged(miss, Q), PASS), (tagged(miss, AD, Q), PASS),
            (tagged(hit, AD, Q, Q), PASS), (double[:17], PASS), (double[:21], PASS),
            (hit[:33], PASS), (hit[:-1], PASS), (changed(hit, 14, 0x46), PASS),
            (changed(hit, 17, 19), PASS), (changed(hit, 20, 0x20), PASS),
            (changed(hit, 21, 1), PASS), (ipv4(rules[0][::-1], dest[0]), PASS),
        ])
    write("dest", dest, [(first, DROP), (ipv4(dest[0], chm[0]), PASS),
                         (tagged(second, Q, AD), DROP)])

    actions = (DROP, TX, PASS, DROP)
    hosts = [ip_address(f"2001:db8:abcd:1234:5678:9abc:def0:{i}").packed
             for i in range(1, len(actions) + 1)]
    v6 = ipv6(hosts[0])
    rules = [hosts[i] + bytes([action]) for i, action in enumerate(actions)]
    write("ipv6", rules, [
        (v6, DROP), (tagged(ipv6(hosts[1]), AD, Q), TX), (ipv6(hosts[2]), PASS),
        (tagged(ipv6(hosts[3]), Q), DROP), (ipv6(alias(hosts[0])), PASS),
        (ipv6(hosts[0][::-1]), PASS), (first, PASS), (v6[:53], PASS),
        (v6[:-1], PASS), (changed(v6, 14, 0x40), PASS),
    ])

    ports = pack("!HH", 0x1234, 0xABCD)
    pair = chm[1] + dest[1] + ports
    udp = pair + bytes([UDP])
    tcp = pair + bytes([TCP])
    allow = chm[2] + dest[1] + ports + bytes([TCP])
    u, t = flow(udp), flow(tcp)
    write("flow", [udp + bytes([DROP]), tcp + bytes([TX]), allow + bytes([PASS])], [
        (u, DROP), (t, TX), (flow(allow), PASS), (tagged(u, Q), DROP),
        (flow(udp, pack("!HH", 8, 0) + bytes(4)), DROP),
        (tagged(t, AD, Q), TX), (flow(alias(udp)), PASS),
        (flow(udp[:8] + ports[::-1] + udp[-1:]), PASS),
        (changed(u, 33, 17), PASS), (changed(u, 23, 1), PASS),
        (u[:-1], PASS), (t[:-1], PASS), (flow(udp, bytes(3)), PASS),
        (flow(tcp, bytes(15)), PASS), (changed(u, 39, 7), PASS),
        (changed(u, 39, 9), PASS), (changed(t, 46, 0x40), PASS),
        (changed(t, 46, 0x60), PASS), (changed(t, 20, 0x20), PASS),
    ])
    # Aliases are legal negative queries but cannot both be members of
    # the same projected table. Refuse unrepresentable input up front.
    for mode, key in (("ipv6", hosts[0]), ("flow", udp)):
        rule = key + bytes([DROP])
        rejections = [
            (alias(key) + bytes([TX]), b"folded collision"),
            (key + b"\x00", b"invalid XDP action"),
            (key, b"invalid wide fixture"),
        ]
        if mode == "flow":
            rejections.append((pair + bytes([1, DROP]), b"expected a TCP or UDP rule"))
        for other, diagnostic in rejections:
            invalid = out / "invalid.keys"
            invalid.write_bytes(rule + other)
            report, image = out / "bad.txt", out / "bad.map"
            result = subprocess.run([*emit, mode, invalid, report, image],
                                    capture_output=True)
            if (result.returncode != 1 or diagnostic not in result.stderr
                    or report.exists() or image.exists()):
                raise ValueError(f"failed to reject {mode} {diagnostic!r}")
    return names
