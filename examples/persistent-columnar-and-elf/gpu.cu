// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "device.cuh"
#include <iostream>
#include <string_view>

using namespace persistent;

int main(int Argc, char **Argv)
try {
    Require(Argc == 5, "dictionary-gpu probe index.ph probes.u64 rows.u32");
    const std::string_view Method(Argv[1]);
    const Mapping File(Argv[2]);
    const View Index(File.Data, File.Size);
    const auto Keys = Load<Key>(Argv[3]);
    std::vector<Row> Rows(Keys.size());
    Stream Queue;
    Buffer<Key> Probes(Keys.size());
    Buffer<Row> Output(Keys.size());
    Buffer<uint8_t> Image(File.Size + 4095);
    auto *Base = reinterpret_cast<uint8_t *>(Align(uintptr_t(Image.Data), 4096));
    if (Method == "probe") {
        Check(cudaMemcpyAsync(Base, File.Data, File.Size,
                              cudaMemcpyHostToDevice, Queue.Handle));
#ifdef PH_WITH_CUFILE
    } else if (Method == "cufile") {
        ReadFile(File.Fd, Base, File.Size);
#endif
    } else {
        throw std::runtime_error("Unknown transfer method");
    }
    Check(cudaMemcpyAsync(Probes.Data, Keys.data(), Keys.size() * sizeof(Key),
                          cudaMemcpyHostToDevice, Queue.Handle));
    Launch(DeviceIndex(Index, Base), Probes.Data, Output.Data, Keys.size(),
           Queue.Handle);
    Check(cudaMemcpyAsync(Rows.data(), Output.Data, Rows.size() * sizeof(Row),
                          cudaMemcpyDeviceToHost, Queue.Handle));
    Check(cudaStreamSynchronize(Queue.Handle));
    Save(Argv[4], Rows);
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}
