// 64-bit version that sorts the packed Friendster edges (the sort step of csr.cu).  usage: kpart64 file D_MB [pivot]
// Baseline: sort built on the published in-place two-way partition of Koopman et al. (Euro-Par 2025, Zenodo 15576891,
// unchanged partition.h).
// Splits by the highest remaining bit until a segment fits a side buffer of D MB, then sorts the segment with CUB.
// (pivot: split at the median of 1023 sampled keys instead of at a bit)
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
typedef uint64_t K;
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#include "partition.h"
struct BitZero {
    int b;
    __host__ __device__ bool operator()(const K &x) const { return !((x >> b) & 1); }
};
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
    FILE *fp = fopen(v[1], "rb");
    fseeko(fp, 0, SEEK_END);
    uint64_t n = ftello(fp) / 8;
    int dist = 0;
    const bool piv = c > 3;
    std::vector<uint32_t> fb(1 << 25);
    uint64_t D = (uint64_t)(atof(v[2]) * 1e6 / 8);
    K *a;
    if (cudaMalloc(&a, n * 8)) {
        printf("kpart64: input does not fit\n");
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
    if (cudaMalloc(&alt, D * 8)) {
        printf("kpart64: side buffer does not fit\n");
        return 2;
    }
    size_t cb = 0;
    {
        cub::DoubleBuffer<K> db(a, alt);
        CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, cb, db, D, 0, 64));
    }
    void *ct;
    CK(cudaMalloc(&ct, cb));
    ex += D * 8 + cb;
    K *sm;
    CK(cudaMalloc(&sm, 8192));
    ex += 8192;
    std::vector<K> hs(1023);
    unsigned long long *cur;
    CK(cudaMalloc(&cur, 48));
    std::vector<double> tt;
    int parts = 0, sorts = 0;
    double tp = 0;
    unsigned long long o[4];
    for (int rep = 0; rep < 4; rep++) {
        rewind(fp);
        for (uint64_t p = 0; p < n;) {
            uint64_t k = std::min<uint64_t>(n - p, fb.size() / 2);
            if (fread(fb.data(), 8, k, fp) != k)
                return 9;
            for (uint64_t i = 0; i < k; i++) {
                uint64_t s = fb[2 * i], d = fb[2 * i + 1];
                ((uint64_t *)fb.data())[i] = (s << 32) | d;
            }
            CK(cudaMemcpy(a + p, fb.data(), k * 8, cudaMemcpyHostToDevice));
            p += k;
        }
        CK(cudaMemset(cur, 0, 48));
        chk<<<2048, 256>>>(a, n, cur);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        parts = sorts = 0;
        tp = 0;
        std::vector<Seg> q{{0, n, 64}};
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
                    CK(cudaMemcpyAsync(x, alt, j.n * 8, cudaMemcpyDeviceToDevice, 0));
                sorts++;
                continue;
            }
            double t = now();
            size_t m;
            if (piv) {
                sample<<<1, 256>>>(x, j.n, sm);
                CK(cudaMemcpy(hs.data(), sm, 1023 * 8, cudaMemcpyDeviceToHost));
                std::nth_element(hs.begin(), hs.begin() + 511, hs.end());
                K p = hs[511];
                partition(tmp, tb, x, x + j.n, dm, Less{p});
                CK(cudaMemcpy(&m, dm, 8, cudaMemcpyDeviceToHost));
                parts++;
                if (m > j.n) {
                    printf("kpart64: bad split\n");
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
                q.push_back({j.s, m, 64});
                q.push_back({j.s + m + eq, j.n - m - eq, 64});
                continue;
            }
            partition(tmp, tb, x, x + j.n, dm, BitZero{j.bits - 1});
            CK(cudaMemcpy(&m, dm, 8, cudaMemcpyDeviceToHost));
            tp += now() - t;
            parts++;
            if (m > j.n) {
                printf("kpart64: bad split %zu of %lu\n", m, j.n);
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
            printf("kpart64 FAIL dist=%d n=%lu D=%.0f MB bad %llu sum %s\n", dist, n, D * 8e-6, o[2],
                   o[1] == o[3] ? "ok" : "differs");
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    printf(
        "kpart64%s dist=%d n=%lu (%.1f GB) D=%.0f MB %.1f ms partitions %d cub-sorts %d (partition %.0f ms) extra %.1f MB verified\n",
        piv ? "-pivot" : "-bit", dist, n, n * 8e-9, D * 8e-6, tt[1] * 1e3, parts, sorts, tp * 1e3, ex / 1e6);
}
