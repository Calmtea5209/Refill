// Baseline: sort built on the published in-place two-way partition of Koopman et al. (Euro-Par 2025, Zenodo 15576891,
// unchanged partition.h).
// Splits by the highest remaining bit until a segment fits a side buffer of D MB, then sorts the segment with CUB.
// usage: kpart n dist D_MB [pivot]   (pivot: split at the median of 1023 sampled keys instead of at a bit)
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
#include "partition.h"
struct BitZero {
    int b;
    __host__ __device__ bool operator()(const K &x) const { return !((x >> b) & 1); }
};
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
struct Less {
    K p;
    __host__ __device__ bool operator()(const K &x) const { return x < p; }
};
struct LessEq {
    K p;
    __host__ __device__ bool operator()(const K &x) const { return x <= p; }
};
__global__ void sample(const K *x, uint64_t n, K *o) {
    for (int i = threadIdx.x; i < 1023; i += 256) {
        uint64_t h = (i + 1) * 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        o[i] = x[(h ^ (h >> 27)) % n];
    }
}
struct Seg {
    uint64_t s, n;
    int bits;
};
int main(int c, char **v) {
    uint64_t n = strtoull(v[1], 0, 10);
    int dist = atoi(v[2]);
    const bool piv = c > 4;
    uint64_t D = (uint64_t)(atof(v[3]) * 1e6 / 4);
    K *a;
    if (cudaMalloc(&a, n * 4)) {
        printf("kpart: input does not fit\n");
        return 3;
    }
    size_t *dm;
    CK(cudaMalloc(&dm, 8));
    size_t tb = 0;
    partition((void *)nullptr, tb, a, a + n, dm, BitZero{0});
    void *tmp;
    CK(cudaMalloc(&tmp, tb));
    size_t ex = tb + 8;
    K *alt;
    if (cudaMalloc(&alt, D * 4)) {
        printf("kpart: side buffer does not fit\n");
        return 2;
    }
    size_t cb = 0;
    {
        cub::DoubleBuffer<K> db(a, alt);
        CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, cb, db, D, 0, 32));
    }
    void *ct;
    CK(cudaMalloc(&ct, cb));
    ex += D * 4 + cb;
    K *sm;
    CK(cudaMalloc(&sm, 4096));
    ex += 4096;
    std::vector<K> hs(1023);
    unsigned long long *cur;
    CK(cudaMalloc(&cur, 48));
    std::vector<double> tt;
    int parts = 0, sorts = 0;
    double tp = 0;
    unsigned long long o[4];
    for (int rep = 0; rep < 4; rep++) {
        gen<<<2048, 256>>>(a, n, dist);
        CK(cudaMemset(cur, 0, 48));
        chk<<<2048, 256>>>(a, n, cur);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        parts = sorts = 0;
        tp = 0;
        std::vector<Seg> q{{0, n, 32}};
        while (!q.empty()) {
            Seg j = q.back();
            q.pop_back();
            if (j.n < 2 || j.bits == 0)
                continue;
            K *x = a + j.s;
            if (j.n <= D) {
                cub::DoubleBuffer<K> db(x, alt);
                size_t t2 = cb;
                CK(cub::DeviceRadixSort::SortKeys(ct, t2, db, j.n, 0, j.bits));
                if (db.Current() != x)
                    CK(cudaMemcpyAsync(x, alt, j.n * 4, cudaMemcpyDeviceToDevice, 0));
                sorts++;
                continue;
            }
            double t = now();
            size_t m;
            if (piv) {
                sample<<<1, 256>>>(x, j.n, sm);
                CK(cudaMemcpy(hs.data(), sm, 1023 * 4, cudaMemcpyDeviceToHost));
                std::nth_element(hs.begin(), hs.begin() + 511, hs.end());
                K p = hs[511];
                partition(tmp, tb, x, x + j.n, dm, Less{p});
                CK(cudaMemcpy(&m, dm, 8, cudaMemcpyDeviceToHost));
                parts++;
                if (m > j.n) {
                    printf("kpart: bad split\n");
                    return 1;
                }
                uint64_t eq = 0;
                if (std::count(hs.begin(), hs.end(), p) > 2) { /* many equal keys: cut them off */
                    size_t e;
                    partition(tmp, tb, x + m, x + j.n, dm, LessEq{p});
                    CK(cudaMemcpy(&e, dm, 8, cudaMemcpyDeviceToHost));
                    eq = e;
                    parts++;
                } else if (m == 0) {
                    partition(tmp, tb, x, x + j.n, dm, LessEq{p});
                    size_t e;
                    CK(cudaMemcpy(&e, dm, 8, cudaMemcpyDeviceToHost));
                    eq = e;
                    parts++;
                }
                tp += now() - t;
                q.push_back({j.s, m, 32});
                q.push_back({j.s + m + eq, j.n - m - eq, 32});
                continue;
            }
            partition(tmp, tb, x, x + j.n, dm, BitZero{j.bits - 1});
            CK(cudaMemcpy(&m, dm, 8, cudaMemcpyDeviceToHost));
            tp += now() - t;
            parts++;
            if (m > j.n) {
                printf("kpart: bad split %zu of %lu\n", m, j.n);
                return 1;
            }
            q.push_back({j.s, m, j.bits - 1});
            q.push_back({j.s + m, j.n - m, j.bits - 1});
        }
        CK(cudaDeviceSynchronize());
        double t = now() - t0;
        if (rep)
            tt.push_back(t);
        chk<<<2048, 256>>>(a, n, cur + 2);
        CK(cudaMemcpy(o, cur, 32, cudaMemcpyDeviceToHost));
        if (o[2] || o[1] != o[3]) {
            printf("kpart FAIL dist=%d n=%lu D=%.0f MB bad %llu sum %s\n", dist, n, D * 4e-6, o[2],
                   o[1] == o[3] ? "ok" : "differs");
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    printf(
        "kpart%s dist=%d n=%lu (%.1f GB) D=%.0f MB %.1f ms partitions %d cub-sorts %d (partition %.0f ms) extra %.1f MB verified\n",
        piv ? "-pivot" : "-bit", dist, n, n * 4e-9, D * 4e-6, tt[1] * 1e3, parts, sorts, tp * 1e3, ex / 1e6);
}
