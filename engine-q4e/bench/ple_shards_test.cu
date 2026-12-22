#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#define CK(x) do { auto err = (x); if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err)); } while (0)
#include "../src/gguf_min.hpp"
namespace q4e {
// Compare the exact encoded row handed to the upstream dequantizer.
void table_row(int type, const uint8_t* src, int n, float* dst) {
    const auto format = gtype_info(type);
    std::memcpy(dst, src, n / format.block * format.bytes);
}
// Exercise up to four independent allocations and streams on available devices.
int physical_devices;
cudaError_t select_test_device(int logical) {
    return cudaSetDevice(logical % physical_devices);
}
#define cudaSetDevice select_test_device
#include "../src/ple_shards.cuh"
#undef cudaSetDevice
}
int main(int argc, char** argv) {
    using namespace q4e;
    constexpr int n = 97, width = 128;
    std::vector<float> data(n * width);
    for (size_t i = 0; i < data.size(); ++i) data[i] = float(i);
    GTensor t;
    t.type = G_F32;
    t.ne[0] = width;
    t.ne[1] = n;
    t.data = reinterpret_cast<const uint8_t*>(data.data());
    t.nbytes = data.size() * sizeof(float);
    int devices;
    CK(cudaGetDeviceCount(&devices));
    if (!devices) return 1;
    physical_devices = devices;
    for (int count = 1; count <= 4; ++count) {
        for (size_t budget : {size_t(SIZE_MAX), size_t(7 * width * sizeof(float))}) {
            PleShards shards;
            shards.load(t, count, 0, budget);
            for (int start = 0; start < n; ++start) {
                size_t rows[16];
                float result[16 * width];
                for (int h = 0; h < 16; ++h) rows[h] = (start + h * 13) % n;
                shards.read(rows, t.type, result);
                for (int h = 0; h < 16; ++h)
                    if (std::memcmp(data.data() + width * rows[h], result + width * h, width * sizeof(float))) return 1;
            }
        }
        std::printf("%d shard(s): all 97 rows matched\n", count);
    }
    for (int file = 1; file < argc; ++file) {
        GgufMin model(argv[file]);
        const auto& table = model.t("per_layer_token_embd.weight");
        const size_t rb = table.row_bytes();
        if (table.ne[0] != width || rb > width * sizeof(float)) return 1;
        for (int count = 1; count <= 4; ++count) {
            PleShards shards;
            shards.load(table, count, 0, rb * 7);
            size_t rows[16];
            for (int h = 0; h < 16; ++h) {
                const auto& shard = shards.shards[h % count];
                switch (h / count % 4) {
                    case 0: rows[h] = shard.first; break;
                    case 1: rows[h] = shard.first + shard.resident - 1; break;
                    case 2: rows[h] = shard.first + shard.resident; break;
                    default: rows[h] = shard.end - 1;
                }
            }
            float result[16 * width];
            shards.read(rows, table.type, result);
            for (int h = 0; h < 16; ++h)
                if (std::memcmp(table.data + rb * rows[h], result + width * h, rb)) return 1;
        }
        std::printf("GGUF type %u: device and mapped boundary rows matched for 1..4 shards\n", table.type);
    }
}
