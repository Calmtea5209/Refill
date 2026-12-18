// Minimal use of Refill: sort 2^28 random 32-bit keys in place and check the result.
// Build: scripts/build.sh sort_keys   (or nvcc -O3 -std=c++17 --extended-lambda -I include/refill plus the
// third_party/cccl include paths)
#include "driver.cuh"
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
using namespace ip;
__global__ void fill(uint32_t *a, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        a[i] = (uint32_t)((i * 0x9E3779B97F4A7C15ull) >> 32);
}
int main() {
    const uint64_t n = 1ull << 28;
    uint32_t *keys;
    CK(cudaMalloc(&keys, n * 4));
    fill<<<2048, 256>>>(keys, n);
    CK(cudaDeviceSynchronize());
    none *vals = nullptr;  // keys only; pass a V* for key-value pairs
    // template arguments: key type, value type, log2 chunk size in keys (14 = 64 KB), keys per thread, MODE 1 = near in
    // place
    Stats s = sort<uint32_t, none, 14, 44, 1>(keys, vals, nullptr, nullptr,
                                              n);  // keys now points to the sorted, contiguous result
    bool ok = thrust::is_sorted(thrust::device, keys, keys + n);
    printf("sorted %llu keys in %.2f ms with %.1f MB of extra memory: %s\n", (unsigned long long)n, s.total * 1e3,
           s.extra / 1e6, ok ? "ok" : "NOT SORTED");
    return ok ? 0 : 1;
}
