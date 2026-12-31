# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check one reusable XDP section before offline replay."""

import argparse
import hashlib
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from make_flows import permute
from packet_cases import DROP, PASS, TX, build_cases
from test_commands import commands
from test_rules import synthetic_rules


def check_graph(code):
    """Decode the supported little-endian BPF jump subset in instruction slots."""
    slots = list(struct.iter_unpack("<BBhi", code))
    if not slots or len(slots) > 4096:
        raise ValueError("unexpected program size")
    edges = {}
    calls = 0
    pc = 0
    while pc < len(slots):
        op, registers, offset, immediate = slots[pc]
        following = pc + (2 if op == 0x18 else 1)
        if op == 0x18 and (following > len(slots) or slots[pc + 1][:3] != (0, 0, 0)):
            raise ValueError("bad immediate continuation")
        if op == 0x95:
            edges[pc] = []
        elif op == 0x85:
            if registers or immediate != 1:
                raise ValueError("only map lookup is expected")
            calls += 1
            edges[pc] = [following]
        elif op & 7 in (5, 6):
            if op >> 4 in (8, 9):
                raise ValueError("unsupported transfer")
            delta = immediate if op == 0x06 else offset
            edges[pc] = [following + delta]
            if op >> 4:
                edges[pc].append(following)
        else:
            edges[pc] = [following]
        pc = following

    # Count LDDW as one instruction and two slots. Walk in topological
    # order rather than treating every backward jump as a cycle.
    degree = dict.fromkeys(edges, 0)
    for targets in edges.values():
        for target in targets:
            if target not in edges:
                raise ValueError("invalid instruction target")
            degree[target] += 1
    if calls != 3 or [pc for pc in edges if not degree[pc]] != [0]:
        raise ValueError("expected three lookups and a single entry point")
    ready = [0]
    depths = {0: 1}
    visited = 0
    while ready:
        pc = ready.pop()
        visited += 1
        for target in edges[pc]:
            depths[target] = max(depths.get(target, 0), depths[pc] + 1)
            degree[target] -= 1
            if not degree[target]:
                ready.append(target)
    if visited != len(edges):
        raise ValueError("cycle in XDP section")
    longest = max(depths.values())
    print(f"instructions={len(edges)} slots={len(slots)} "
          f"longest={longest} calls={calls} back_edges=0 loops=0",
          flush=True)


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("elf", "objdump", "objcopy"):
        parser.add_argument(name)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--keys", type=Path)
    inputs.add_argument("--synthetic", action="store_true")
    inputs.add_argument("--packets", action="store_true")
    inputs.add_argument("--multipart", action="store_true")
    inputs.add_argument("--occupied", action="store_true")
    parser.add_argument("--commands", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args()
    args.emit, args.replay = commands(args.commands)
    with tempfile.TemporaryDirectory(dir=".") as directory:
        out = Path(directory).resolve()
        if args.synthetic or args.occupied:
            args.keys = out / "rules.bin"
            args.keys.write_bytes(synthetic_rules())
            if args.synthetic:
                check_rejections(args, out)
        elif args.multipart:
            args.keys = out / "multipart.bin"
            with args.keys.open("xb") as stream:
                for index in range(262144):
                    stream.write(permute(index).to_bytes(4, "big"))
        exercise(args, out)


def check_rejections(args, out):
    # A rejected image name must leave the existing file and allow retry.
    header = out / "chm.txt"
    image = out / "chm.bin"
    malformed = out / "malformed.bin"
    keys = args.keys.read_bytes()
    for suffix, message in ((b"x", b"invalid IPv4 fixture"),
                            (keys[:4], b"duplicate address")):
        malformed.write_bytes(keys + suffix)
        result = subprocess.run([*args.emit, "chm", malformed, header, image],
                                capture_output=True)
        if (result.returncode != 1 or message not in result.stderr
                or header.exists() or image.exists()):
            raise ValueError("failed to reject malformed keys before writing")

    # The emitter rejects case-only variants even on case-sensitive
    # filesystems. This avoids a visible probe file to test case folding.
    for alias in (str(header), str(out) + "/./" + header.name,
                  str(out / header.name.upper())):
        before = set(out.iterdir())
        result = subprocess.run([*args.emit, "chm", args.keys, header, alias],
                                capture_output=True)
        if (result.returncode != 1 or set(out.iterdir()) != before
                or b"distinct" not in result.stderr):
            raise ValueError("aliased destinations should not publish either file")

    before = set(out.iterdir())
    result = subprocess.run([*args.emit, "chm", args.keys, bytes(out) + b"/caf\xc3\xa9",
                             bytes(out) + b"/CAF\xc3\x89"], capture_output=True)
    if (result.returncode != 1 or set(out.iterdir()) != before
            or b"ASCII output names" not in result.stderr):
        raise ValueError("possible Unicode aliases should not publish either file")

    image.write_bytes(b"original")
    result = subprocess.run([*args.emit, "chm", args.keys, header, image],
                            capture_output=True)
    if result.returncode != 1 or header.exists() or image.read_bytes() != b"original":
        raise ValueError("failed to preserve existing outputs")
    image.unlink()

    # A pre-exec limit would constrain the launcher and its own log
    # writes. Exercise this failure only on direct emitter invocations.
    if len(args.emit) != 1:
        print("Skipping file size limit for a wrapped emitter", flush=True)
        return

    # Match direct file creation even if the mask restricts directories.
    for mask in (0o027, 0o277):
        reference = out / f"reference-{mask}"
        original = os.umask(mask)
        try:
            reference.write_bytes(b"reference")
            run(*args.emit, "chm", args.keys, header, image)
        finally:
            os.umask(original)
        for path in (header, image):
            if path.stat().st_mode != reference.stat().st_mode:
                raise ValueError("unexpected output permissions")
            path.unlink()

    # A Linux default ACL can remove read access even from the owner.
    # Keep the permission test in a separate directory so the generated
    # BPF inputs used by the compiler retain their normal access modes.
    for owner in ("--x", "-wx"):
        if not shutil.which("setfacl"):
            break
        acl = out / f"acl-{owner}"
        acl.mkdir()
        acl.chmod(0o2700)
        result = subprocess.run(
            ["setfacl", "-m", f"d:u::{owner},d:g::r-x,d:o::---", acl],
            capture_output=True,
        )
        if result.returncode == 0:
            reference = acl / "direct"
            reference.write_bytes(b"reference")
            expected = reference.stat()
            run(*args.emit, "chm", args.keys, acl / header.name, acl / image.name)
            for name in (header.name, image.name):
                actual = (acl / name).stat()
                if (actual.st_mode != expected.st_mode
                        or actual.st_gid != expected.st_gid):
                    raise ValueError("emitter changed inherited file mode or group")

    # Permit the header but fail partway through the map. The next
    # exercise() call retries at the same two paths without a limit.
    import resource

    def limit_file_size():
        resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))

    before = set(out.iterdir())
    result = subprocess.run([*args.emit, "chm", args.keys, header, image],
                            capture_output=True, preexec_fn=limit_file_size)
    if (result.returncode != 1 or b"failed to write output" not in result.stderr
            or set(out.iterdir()) != before):
        raise ValueError("failed to clean up size-limited outputs")


def check_replay_keys(replay, keys, malformed):
    # A subset can pass every sampled verdict. Drop a complete record,
    # then preserve the count but duplicate another member.
    data = keys.read_bytes()
    command = [*replay[:-1], malformed, "--all-hits"]
    for contents, message in ((data[:-4], b"rule count mismatch"),
                              (data[:-4] + data[:4], b"duplicate address")):
        malformed.write_bytes(contents)
        result = subprocess.run(command, capture_output=True)
        if result.returncode != 1 or message not in result.stderr:
            raise ValueError(f"expected replay to reject rules with {message!r}")
    with malformed.open("wb") as stream:
        stream.truncate(5000001 * 4)
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 1 or b"invalid fixture size" not in result.stderr:
        raise ValueError("replay missed the fixture size limit")


def check_replay_image(replay, image, malformed):
    data = image.read_bytes()
    # Keep the count and all classifier reads intact when appending.
    # Removing the index entirely also tests the nonempty index guard.
    count, words = struct.unpack_from("<II", data)
    if not words or len(data) != 96 + 4 * (words + 2 * count):
        raise ValueError("unexpected emitted map dimensions")
    empty = struct.pack("<II", count, 0) + data[8:96] + data[96 + 4 * words:]
    # Invalid geometry whose byte count would also wrap in 32 bits.
    huge = struct.pack("<II", count, words + (1 << 30)) + data[8:]
    command = [*replay[:-2], malformed, replay[-1]]
    for contents in (data + b"x", data + b"xxxx", data[:-4], empty, huge):
        malformed.write_bytes(contents)
        result = subprocess.run(command, capture_output=True)
        if result.returncode != 1 or b"invalid map size" not in result.stderr:
            raise ValueError("replay missed an invalid map size")
    malformed.write_bytes(data[:4])
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 1 or b"short map header" not in result.stderr:
        raise ValueError("replay missed a short map header")


def check_report_error(command, message=b"failed to write XDP report"):
    with open(os.devnull, "rb") as sink:
        failed = subprocess.run(command, stdout=sink, stderr=subprocess.PIPE)
    if failed.returncode != 1 or message not in failed.stderr:
        raise ValueError("missing XDP report failure")


def snapshot_elf(source, out):
    # Pin disassembly, relocation and every replay to the same bytes
    # even if a concurrent build replaces the input object.
    elf = out / "classifier.o"
    shutil.copyfile(source, elf)
    digest = hashlib.sha256(elf.read_bytes()).hexdigest()
    print("classifier_sha256=" + digest, flush=True)
    return elf


def check_seeds(args, elf, out):
    keys = out / "pilot.keys"
    images = []
    for label, seed in (("default", []), ("43", ["43"]), ("44", ["44"])):
        image = out / f"seed-{label}.map"
        run(*args.emit, "pilot", keys, out / f"seed-{label}.report", image, *seed)
        run(*args.replay, elf, image, out / "pilot.packets", "--packets")
        images.append(image.read_bytes())
    default, fixed, changed = images
    # Seed1 and Seed2 occupy bytes 48..55 of the shared image header.
    if default != fixed or fixed[48:56] == changed[48:56]:
        raise ValueError("unexpected CompactPilot seed selection")

    report, image = out / "bad-seed.report", out / "bad-seed.map"
    for seed in ("-1", "43x", str(1 << 64)):
        result = subprocess.run([*args.emit, "pilot", keys, report, image, seed],
                                capture_output=True)
        if (result.returncode != 1 or b"unsigned decimal seed" not in result.stderr
                or report.exists() or image.exists()):
            raise ValueError(f"emitter accepted invalid seed {seed}")


def check_wide_keys(replay, elf, out, name):
    # Keep each query and the hash index intact. Change just one word
    # of every stored key, so all former DROP and TX hits must miss.
    packets = (out / f"{name}.packets").read_bytes()
    misses = out / f"{name}.misses"
    actions = set()
    with misses.open("xb") as stream:
        pos = 0
        while pos < len(packets):
            size, action = struct.unpack_from("<II", packets, pos)
            pos += 8
            if action in (DROP, TX):
                actions.add(action)
                stream.write(struct.pack("<II", size, PASS))
                stream.write(packets[pos:pos + size])
            pos += size
    if actions != {DROP, TX}:
        raise ValueError(f"missing {name} hit fixtures")

    original = (out / f"{name}.map").read_bytes()
    count, words = struct.unpack_from("<II", original)
    altered = out / f"{name}.altered"
    for word in range(4):
        data = bytearray(original)
        for slot in range(count):
            data[96 + 4 * (words + 4 * slot + word)] ^= 1
        altered.write_bytes(data)
        run(*replay, elf, altered, misses, "--packets")


def check_packet_records(replay, elf, out):
    path = out / "invalid.packets"
    invalid = b"invalid packet fixture"
    for contents, message in (
        (bytes(7), b"short packet header"),
        (struct.pack("<II", 64, 2) + bytes(63), invalid),
        (struct.pack("<II", 2049, 2) + bytes(2049), invalid),
        (struct.pack("<II", 64, 4) + bytes(64), invalid),
    ):
        path.write_bytes(contents)
        result = subprocess.run([*replay, elf, out / "chm.map", path, "--packets"],
                                capture_output=True)
        if result.returncode != 1 or message not in result.stderr:
            raise ValueError(f"replay missed {message!r}")


def exercise(args, out):
    modes = ("pilot",) if args.multipart else ("chm", "pilot")
    elf = snapshot_elf(args.elf, out)
    raw = out / "classifier.insns"
    run(args.objdump, "-dr", elf)
    run(args.objcopy, "--dump-section", f"xdp={raw}", elf, out / "copy.o")
    check_graph(raw.read_bytes())
    if args.packets:
        for name in build_cases(args.emit, out):
            run(*args.replay, elf, out / f"{name}.map", out / f"{name}.packets",
                "--packets")
        for name in ("ipv6", "flow"):
            check_wide_keys(args.replay, elf, out, name)
        check_packet_records(args.replay, elf, out)
        check_seeds(args, elf, out)
        return
    for mode in modes:
        prefix = out / mode
        header = prefix.with_suffix(".txt")
        image = prefix.with_suffix(".bin")
        print(mode, flush=True)
        run(*args.emit, mode, args.keys, header, image)
        if args.multipart:
            match = re.search(r"^parts=(\d+)$", header.read_text(), re.MULTILINE)
            if not match or int(match.group(1)) < 2:
                raise ValueError("expected a multipart CompactPilot table")
            print(f"parts={match.group(1)}", flush=True)
        replay = [*args.replay, elf, image, args.keys]
        if args.occupied:
            result = subprocess.run([*replay, "--reserve-hints"])
            if result.returncode == 77:
                raise SystemExit(77)
            result.check_returncode()
        else:
            run(*replay)
            if args.synthetic:
                run(*replay, "--all-hits")
                check_replay_keys(replay, args.keys, out / "bad-rules.bin")
                check_replay_image(replay, image, out / "bad-map.bin")
                if len(args.replay) == 1:
                    check_report_error(replay)
                    missing = [*replay, "--test-missing-hint"]
                    skipped = subprocess.run(missing, capture_output=True)
                    if (skipped.returncode != 77
                            or b"Skipping occupied" not in skipped.stdout):
                        raise ValueError("missing preferred hint did not report a skip")
                    check_report_error(missing, b"failed to write XDP skip report")
                if len(args.emit) == 1:
                    other, data = out / "result.txt", out / "result.bin"
                    check_report_error([*args.emit, mode, args.keys, other, data])
                    if (other.read_bytes() != header.read_bytes()
                            or data.read_bytes() != image.read_bytes()):
                        raise ValueError(
                            "report failure changed the published artifacts")
                    other.unlink()
                    data.unlink()


if __name__ == "__main__":
    main()
