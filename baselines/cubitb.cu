// Baseline: cubit, the published in-place bitonic sort of I. Wald (unchanged header).  usage: cubitb n dist
#include <cuda.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) {                                                 \
            printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); \
            exit(1);                                                             \
        }                                                                        \
    } while (0)
typedef uint32_t K;
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#include "cubit/cubit.h"
__global__ void gen(K *a, uint64_t n, int dist) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        auto mix = [&](uint64_t x) {
            x += 0x9E3779B97F4A7C15ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            return x ^ (x >> 31);
        };
        uint64_t r = mix(i);
        K k = (K)r;
        if (dist == 1)
            k = (K)(r & mix(i * 31 + 7));
        if (dist == 2)
            k = (K)(r & mix(i * 31 + 7) & mix(i * 17 + 3) & mix(i * 13 + 1));
        if (dist == 3)
            k = (K)i;
        if (dist == 4)
            k = (K)(n - i);
        if (dist == 5)
            k = 42;
        if (dist == 6)
            k = (K)(r % 10);
        if (dist == 7) {
            double u = ((r >> 11) + 1) * (1.0 / 9007199254740993.0);
            double z = 1.0 / u;
            k = z >= 4.2e9 ? ~0u : (K)z;
        }
        a[i] = k;
    }
}
__global__ void chk(const K *a, uint64_t n, unsigned long long *b) {
    unsigned long long c = 0, s = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        if (i + 1 < n)
            c += a[i] > a[i + 1];
        uint64_t x = a[i];
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        s += x ^ (x >> 27);
    }
    atomicAdd(b, c);
    atomicAdd(b + 1, s);
}
int main(int c, char **v) {
    uint64_t n = strtoull(v[1], 0, 10);
    int dist = atoi(v[2]);
    K *a;
    if (cudaMalloc(&a, n * 4)) {
        printf("cubit: input does not fit\n");
        return 3;
    }
    unsigned long long *cur, o[4];
    CK(cudaMalloc(&cur, 48));
    std::vector<double> tt;
    for (int rep = 0; rep < 4; rep++) {
        gen<<<2048, 256>>>(a, n, dist);
        CK(cudaMemset(cur, 0, 48));
        chk<<<2048, 256>>>(a, n, cur);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        cubit::sort(a, n);
        CK(cudaDeviceSynchronize());
        if (rep)
            tt.push_back(now() - t0);
        chk<<<2048, 256>>>(a, n, cur + 2);
        CK(cudaMemcpy(o, cur, 32, cudaMemcpyDeviceToHost));
        if (o[2] || o[1] != o[3]) {
            printf("cubit FAIL dist=%d n=%lu bad %llu sum %s\n", dist, n, o[2], o[1] == o[3] ? "ok" : "differs");
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    printf("cubit dist=%d n=%lu (%.1f GB) %.1f ms verified\n", dist, n, n * 4e-9, tt[1] * 1e3);
}
