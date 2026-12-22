// Q8_0 experts stay in GGUF layout. One warp per output, one lane
// per group of 32 consecutive inputs, two groups per lane.
__global__ void layer_q8_gu(const uint8_t* gate, const uint8_t* up, const int* ids,
                            const float* x, float* hidden) {
    const int t = blockIdx.y, lane = threadIdx.x % 32;
    const int w = blockIdx.x * 8 + threadIdx.x / 32;
    const int pick = w / FFH;
    const size_t offset = (size_t(ids[t*TOPK+pick])*FFH+w%FFH)*(N/32*34);
    float a = 0, b = 0;
    for (int g=lane; g<N/32; g+=32) {
        a += dot32<T_Q8_0>(gate+offset,g,x+t*N);
        b += dot32<T_Q8_0>(up+offset,g,x+t*N);
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (!lane) hidden[t*TOPK*FFH+w] = silu(a)*b;
}

__global__ void layer_q8_down(const uint8_t* down, const int* ids, const float* weights,
                              const float* hidden, float* out) {
    const int t = blockIdx.y, lane = threadIdx.x % 32;
    const int row = blockIdx.x*8 + threadIdx.x/32;
    float sum = 0;
    for (int g=lane; g<TOPK*(FFH/32); g+=32) {
        const int pick = t*TOPK+g/(FFH/32);
        const size_t offset = (size_t(ids[pick])*N+row)*(FFH/32*34);
        sum += weights[pick]*dot32<T_Q8_0>(down+offset,g%(FFH/32),hidden+pick*FFH);
    }
    sum = warp_sum(sum);
    if (!lane) out[t*N+row] = sum;
}
