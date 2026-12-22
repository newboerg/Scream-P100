// Lookup on optional P100s, in the original GGUF row representation.
// One invocation gathers the 16 heads needed for a token.
struct PleJobs {
    size_t rows[16]{};
    int heads[16]{}, count = 0;
};

__global__ void gather_ple_rows(const uint8_t* table, size_t width, PleJobs jobs, uint8_t* out) {
    const int job = blockIdx.x;
    for (size_t byte = threadIdx.x; byte < width; byte += blockDim.x)
        out[job * width + byte] = table[jobs.rows[job] * width + byte];
}

struct PleShard {
    int dev = -1;
    size_t first = 0, end = 0;
    uint8_t *table = nullptr, *out = nullptr, *host = nullptr;
    cudaStream_t stream{};
    ~PleShard() {
        if (dev < 0) return;
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(dev) != cudaSuccess) return;
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(table);
        cudaFree(out);
        if (host) cudaFreeHost(host);
        if (stream) cudaStreamDestroy(stream);
        cudaSetDevice(previous);
    }
};

struct PleShards {
    PleShard shards[4];
    int count = 0;
    size_t width = 0;
    void load(const GTensor& t, int helpers, int first_device = 2) {
        count = helpers;
        width = t.row_bytes();
        if (!width || t.nbytes % width) throw std::runtime_error("invalid PLE row size");
        const size_t rows = t.nbytes / width;
        int previous;
        CK(cudaGetDevice(&previous));
        for (int i = 0; i < count; ++i) {
            auto& s = shards[i];
            s.first = i ? shards[i-1].end : 0;
            s.end = s.first + rows / count + (size_t(i) < rows % count);
            s.dev = first_device + i;
            CK(cudaSetDevice(s.dev));
            size_t bytes = (s.end - s.first) * width;
            CK(cudaMalloc(&s.table, bytes));
            CK(cudaMemcpy(s.table, t.data + s.first * width, bytes, cudaMemcpyHostToDevice));
            CK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
            CK(cudaMalloc(&s.out, 16 * width));
            CK(cudaMallocHost(&s.host, 16 * width));
        }
        CK(cudaSetDevice(previous));
    }
    void read(const size_t rows[16], int type, float* dst) {
        PleJobs jobs[4];
        int previous;
        CK(cudaGetDevice(&previous));
        for (int h = 0; h < 16; ++h) {
            int i = 0;
            while (i < count && rows[h] >= shards[i].end) ++i;
            if (i == count) throw std::runtime_error("PLE row outside GGUF table");
            auto& j = jobs[i];
            j.rows[j.count] = rows[h] - shards[i].first;
            j.heads[j.count++] = h;
        }
        for (int i = 0; i < count; ++i) {
            auto& s = shards[i];
            auto& j = jobs[i];
            if (!j.count) continue;
            CK(cudaSetDevice(s.dev));
            gather_ple_rows<<<j.count,128,0,s.stream>>>(s.table, width, j, s.out);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(s.host, s.out, width * j.count, cudaMemcpyDeviceToHost, s.stream));
        }
        for (int i = 0; i < count; ++i) {
            auto& s = shards[i];
            auto& j = jobs[i];
            if (!j.count) continue;
            CK(cudaSetDevice(s.dev));
            CK(cudaStreamSynchronize(s.stream));
            for (int k = 0; k < j.count; ++k)
                table_row(type, s.host + k * width, 128, dst + 128 * j.heads[k]);
        }
        CK(cudaSetDevice(previous));
    }
};
