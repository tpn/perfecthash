/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#include <PerfectHash/PerfectHashOnlineRawdog.h>

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

std::string ToHex(int32_t hr) {
  std::ostringstream stream;
  stream << "0x" << std::uppercase << std::hex
         << static_cast<uint32_t>(hr);
  return stream.str();
}

bool Succeeded(int32_t hr) { return hr >= 0; }

bool IsSupportedHashName(const std::string &name) {
  return (
      name == "multiplyshiftr" ||
      name == "multiplyshiftrx" ||
      name == "mulshrolate2rx" ||
      name == "mulshrolate4rx" ||
      name == "xorshiftmultiplyrx" ||
      name == "multiplyxorshiftmultiplyrx"
  );
}

PH_ONLINE_RAWDOG_HASH_FUNCTION ParseHashFunction(const std::string &name) {
  if (name == "multiplyshiftr") {
    return PhOnlineRawdogHashMultiplyShiftR;
  } else if (name == "multiplyshiftrx") {
    return PhOnlineRawdogHashMultiplyShiftRX;
  } else if (name == "mulshrolate2rx") {
    return PhOnlineRawdogHashMulshrolate2RX;
  } else if (name == "mulshrolate4rx") {
    return PhOnlineRawdogHashMulshrolate4RX;
  } else if (name == "xorshiftmultiplyrx") {
    return PhOnlineRawdogHashXorShiftMultiplyRX;
  } else if (name == "multiplyxorshiftmultiplyrx") {
    return PhOnlineRawdogHashMultiplyXorShiftMultiplyRX;
  }

  return PhOnlineRawdogHashMulshrolate2RX;
}

void PrintUsage(const char *argv0) {
  std::cout << "Usage: " << argv0
            << " [--hash <name>] [--vector-width <0|1|2|4|8|16>]\n";
  std::cout << "Hash names: multiplyshiftr, multiplyshiftrx, mulshrolate2rx,\n";
  std::cout << "            mulshrolate4rx, xorshiftmultiplyrx,\n";
  std::cout << "            multiplyxorshiftmultiplyrx\n";
}

}  // namespace

int main(int argc, char **argv) {
  constexpr int32_t kPhNotImplemented = static_cast<int32_t>(0xE0040230u);
  std::string hash_name = "mulshrolate2rx";
  uint32_t vector_width = 16;

  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return 0;
    }

    if (arg == "--hash" && index + 1 < argc) {
      hash_name = argv[++index];
      continue;
    }

    if (arg == "--vector-width" && index + 1 < argc) {
      vector_width = static_cast<uint32_t>(std::stoul(argv[++index]));
      continue;
    }

    std::cerr << "Unknown argument: " << arg << "\n";
    PrintUsage(argv[0]);
    return 2;
  }

  if (!IsSupportedHashName(hash_name)) {
    std::cerr << "Unsupported hash: " << hash_name << "\n";
    PrintUsage(argv[0]);
    return 2;
  }

  const std::vector<uint32_t> keys = {
      1,   3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,
      43,  47,  53,  59,  61,  67,  71,  73,  79,  83,  89,  97,  101,
      103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167,
      173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239,
      241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311,
  };

  PH_ONLINE_RAWDOG_CONTEXT *context = nullptr;
  PH_ONLINE_RAWDOG_TABLE *table = nullptr;
  PH_ONLINE_RAWDOG_CREATE_FLAGS flags = {0};
  flags.KeysAreSorted = 1;

  if (PhOnlineRawdogGetHashAbiVersion() != PH_ONLINE_RAWDOG_HASH_ABI_VERSION) {
    std::cerr << "RawDog hash ABI version mismatch.\n";
    return 1;
  }

  int32_t result = PhOnlineRawdogOpen(&context);
  if (!Succeeded(result)) {
    std::cerr << "PhOnlineRawdogOpen() failed: " << ToHex(result) << "\n";
    return 1;
  }

  result = PhOnlineRawdogCreateTable32Ex(context,
                                         ParseHashFunction(hash_name),
                                         keys.data(),
                                         static_cast<uint64_t>(keys.size()),
                                         &flags,
                                         &table);
  if (!Succeeded(result)) {
    std::cerr << "PhOnlineRawdogCreateTable32Ex() failed: " << ToHex(result)
              << "\n";
    PhOnlineRawdogClose(context);
    return 1;
  }

  result = PhOnlineRawdogCompileTable(context,
                                      table,
                                      vector_width,
                                      PhOnlineRawdogJitMaxIsaAuto);
  bool rawdog_jit_enabled = Succeeded(result);
  if (!rawdog_jit_enabled) {
    if (result == kPhNotImplemented) {
      std::cerr
          << "RawDog JIT is not available for this host/table combination; "
             "continuing with the non-JIT path.\n";
    } else {
      std::cerr << "PhOnlineRawdogCompileTable() failed: " << ToHex(result)
                << "\n";
      PhOnlineRawdogReleaseTable(table);
      PhOnlineRawdogClose(context);
      return 1;
    }
  }

  std::unordered_set<uint32_t> seen;
  seen.reserve(keys.size());

  for (const uint32_t key : keys) {
    uint32_t index = 0;
    result = PhOnlineRawdogIndex32(table, key, &index);
    if (!Succeeded(result)) {
      std::cerr << "PhOnlineRawdogIndex32(" << key
                << ") failed: " << ToHex(result) << "\n";
      PhOnlineRawdogReleaseTable(table);
      PhOnlineRawdogClose(context);
      return 1;
    }
    if (!seen.insert(index).second) {
      std::cerr << "Duplicate index detected for key " << key << ": " << index
                << "\n";
      PhOnlineRawdogReleaseTable(table);
      PhOnlineRawdogClose(context);
      return 1;
    }
  }

  std::cout << "Success: " << keys.size()
            << " keys mapped to unique indices with hash=" << hash_name
            << ", vector-width=" << vector_width << ", mode="
            << (rawdog_jit_enabled ? "rawdog-jit" : "slow-index-fallback")
            << ".\n";

  PhOnlineRawdogReleaseTable(table);
  PhOnlineRawdogClose(context);
  return 0;
}
