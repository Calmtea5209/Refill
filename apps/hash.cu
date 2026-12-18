// usage: hash agg n groups [load factor] | hash join nR nS [load factor]
// Hash-based alternatives. agg: open addressing, keys and sums; for few groups each block pre-aggregates in shared
// memory. join: build a table on S (64-bit slots), probe with R. Same inputs, aggregates and checks as groupby.cu and
// join.cu.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#define CK(x)                                                           \
    do {                                                                \
        cudaError_t e_ = (x);                                           \
        if (e_) {                                                       \
            printf("%s:%d %s\n", #x, __LINE__, cudaGetErrorString(e_)); \
            exit(1);                                                    \
        }                                                               \
    } while (0)
typedef uint32_t K;
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
__device__ __forceinline__ uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ uint64_t slot(K k, uint64_t cap) {
    return (uint64_t)(((unsigned __int128)mix(k + 0x9E3779B97F4A7C15ull) * cap) >> 64);
}
__global__ void genG(K *k, uint32_t *v, uint64_t n, uint64_t G) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = mix(i + 0x9E3779B97F4A7C15ull);
        k[i] = (K)((x % G) * 2654435761u);
        v[i] = (uint32_t)(x >> 40);
    }
}
__global__ void agg(const K *k, const uint32_t *v, uint64_t n, K *tk, uint32_t *ts, uint64_t cap) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        K x = k[i];
        uint64_t h = slot(x, cap);
        while (1) {
            K c = *(volatile K *)(tk + h);
            if (c == x)
                break;
            if (c == 0xffffffffu) {
                c = atomicCAS(tk + h, 0xffffffffu, x);
                if (c == 0xffffffffu || c == x)
                    break;
            }
            if (++h == cap)
                h = 0;
        }
        atomicAdd(ts + h, v[i]);
    }
}
constexpr int SC = 2048;
__global__ void aggS(const K *k, const uint32_t *v, uint64_t n, K *tk, uint32_t *ts, uint64_t cap) {
    __shared__ K sk[SC];
    __shared__ uint32_t ss[SC];
    for (int i = threadIdx.x; i < SC; i += blockDim.x) {
        sk[i] = 0xffffffffu;
        ss[i] = 0;
    }
    __syncthreads();
    auto glob = [&](K x, uint32_t w) {
        uint64_t h = slot(x, cap);
        while (1) {
            K c = *(volatile K *)(tk + h);
            if (c == x)
                break;
            if (c == 0xffffffffu) {
                c = atomicCAS(tk + h, 0xffffffffu, x);
                if (c == 0xffffffffu || c == x)
                    break;
            }
            if (++h == cap)
                h = 0;
        }
        atomicAdd(ts + h, w);
    };
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        K x = k[i];
        uint32_t h = (uint32_t)(mix(x) >> 53);
        int t = 0;
        for (; t < 8; t++) {
            K c = *(volatile K *)(sk + h);
            if (c == x)
                break;
            if (c == 0xffffffffu) {
                c = atomicCAS(sk + h, 0xffffffffu, x);
                if (c == 0xffffffffu || c == x)
                    break;
            }
            h = (h + 1) & (SC - 1);
        }
        if (t < 8)
            atomicAdd(ss + h, v[i]);
        else
            glob(x, v[i]);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < SC; i += blockDim.x)
        if (sk[i] != 0xffffffffu)
            glob(sk[i], ss[i]);
}
__global__ void hs(const K *k, const uint32_t *v, uint64_t n, unsigned long long *h, int skip) {
    unsigned long long s = 0, c = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        if (skip && k[i] == 0xffffffffu)
            continue;
        c++;
        uint64_t x = k[i];
        x = (x ^ (x >> 15)) * 0xBF58476D1CE4E5B9ull;
        x ^= x >> 29;
        s += (uint32_t)(x | 1) * v[i];
    }
    atomicAdd(h, s & 0xffffffffu);
    atomicAdd(h + 1, c);
}
__global__ void genS(K *k, K *v, uint64_t n, uint64_t mul) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        k[i] = (K)(((unsigned __int128)i * mul + 12345) % n);
        v[i] = k[i] % 1000u + 1;
    }
}
__global__ void genR(K *k, K *v, uint64_t n, uint64_t ns) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = mix(i + 0x9E3779B97F4A7C15ull);
        k[i] = (K)(x % ns);
        v[i] = (K)(x >> 40) & 0xffffu;
    }
}
__global__ void expect(const K *k, const K *v, uint64_t n, unsigned long long *o) {
    unsigned long long s = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        s += (unsigned long long)v[i] * (k[i] % 1000u + 1);
    atomicAdd(o, s);
}
__global__ void build(const K *k, const K *v, uint64_t n, unsigned long long *t, uint64_t cap) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        unsigned long long e = ((unsigned long long)k[i] << 32) | v[i];
        uint64_t h = slot(k[i], cap);
        while (atomicCAS(t + h, ~0ull, e) != ~0ull)
            if (++h == cap)
                h = 0;
    }
}
__global__ void probe(const K *k, const K *v, uint64_t n, const unsigned long long *t, uint64_t cap,
                      unsigned long long *o) {
    unsigned long long c = 0, s = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t h = slot(k[i], cap);
        while (1) {
            unsigned long long e = t[h];
            if (e == ~0ull)
                break;
            if ((K)(e >> 32) == k[i]) {
                c++;
                s += (unsigned long long)v[i] * (K)e;
                break;
            }
            if (++h == cap)
                h = 0;
        }
    }
    atomicAdd(o, c);
    atomicAdd(o + 1, s);
}
int main(int c, char **a) {
    std::string w = a[1];
    double lf = c > 4 ? atof(a[4]) : .6;
    std::vector<double> tt;
    if (w == "agg") {
        uint64_t n = strtoull(a[2], 0, 10), G = strtoull(a[3], 0, 10);
        uint64_t cap = (uint64_t)(G / lf) + 64;
        K *k;
        uint32_t *v;
        if (cudaMalloc(&k, n * 4) || cudaMalloc(&v, n * 4)) {
            printf("agg: input does not fit\n");
            return 3;
        }
        K *tk;
        uint32_t *ts;
        if (cudaMalloc(&tk, cap * 4) || cudaMalloc(&ts, cap * 4)) {
            printf("hash agg n=%lu (%.1f GB) G=%lu: table does not fit (OOM)\n", n, n * 8e-9, G);
            return 2;
        }
        unsigned long long *d, h[4];
        CK(cudaMalloc(&d, 32));
        for (int r = 0; r < 5; r++) {
            genG<<<2048, 256>>>(k, v, n, G);
            CK(cudaMemset(d, 0, 32));
            hs<<<2048, 256>>>(k, v, n, d, 0);
            CK(cudaDeviceSynchronize());
            double t = now();
            CK(cudaMemsetAsync(tk, 255, cap * 4, 0));
            CK(cudaMemsetAsync(ts, 0, cap * 4, 0));
            if (G <= 1200)
                aggS<<<4096, 256>>>(k, v, n, tk, ts, cap);
            else
                agg<<<4096, 256>>>(k, v, n, tk, ts, cap);
            CK(cudaDeviceSynchronize());
            tt.push_back(now() - t);
            hs<<<2048, 256>>>(tk, ts, cap, d + 2, 1);
            CK(cudaMemcpy(h, d, 32, cudaMemcpyDeviceToHost));
            if ((uint32_t)h[0] != (uint32_t)h[2]) {
                printf("agg FAIL\n");
                return 1;
            }
        }
        std::sort(tt.begin(), tt.end());
        printf("hash agg n=%lu (%.1f GB) G=%lu groups=%llu %.1f ms table %.1f MB peak %.2f GB verified\n", n, n * 8e-9,
               G, h[3], tt[2] * 1e3, cap * 8e-6, (n * 8 + cap * 8) * 1e-9);
    } else {
        uint64_t nr = strtoull(a[2], 0, 10), ns = strtoull(a[3], 0, 10);
        uint64_t mul = 2654435761u;
        while (std::__gcd<uint64_t>(mul, ns) != 1)
            mul += 2;
        uint64_t cap = (uint64_t)(ns / lf) + 64;
        K *rk, *rv, *sk, *sv;
        unsigned long long *t;
        if (cudaMalloc(&rk, nr * 4) || cudaMalloc(&rv, nr * 4) || cudaMalloc(&sk, ns * 4) || cudaMalloc(&sv, ns * 4)) {
            printf("input does not fit\n");
            return 3;
        }
        if (cudaMalloc(&t, cap * 8)) {
            printf("hash join R=%lu S=%lu (%.1f GB): table does not fit (OOM)\n", nr, ns, (nr + ns) * 8e-9);
            return 2;
        }
        unsigned long long *o, h[3];
        CK(cudaMalloc(&o, 24));
        double tb = 0;
        for (int r = 0; r < 5; r++) {
            genS<<<2048, 256>>>(sk, sv, ns, mul);
            genR<<<2048, 256>>>(rk, rv, nr, ns);
            CK(cudaMemset(o, 0, 24));
            expect<<<2048, 256>>>(rk, rv, nr, o + 2);
            CK(cudaDeviceSynchronize());
            double t0 = now();
            CK(cudaMemsetAsync(t, 255, cap * 8, 0));
            build<<<4096, 256>>>(sk, sv, ns, t, cap);
            CK(cudaDeviceSynchronize());
            tb = now() - t0;
            probe<<<4096, 256>>>(rk, rv, nr, t, cap, o);
            CK(cudaDeviceSynchronize());
            tt.push_back(now() - t0);
            CK(cudaMemcpy(h, o, 24, cudaMemcpyDeviceToHost));
            if (h[0] != nr || h[1] != h[2]) {
                printf("hash join FAIL %llu\n", h[0]);
                return 1;
            }
        }
        std::sort(tt.begin(), tt.end());
        printf("hash join R=%lu S=%lu (%.1f GB) %.1f ms (build %.1f) table %.1f MB peak %.2f GB verified\n", nr, ns,
               (nr + ns) * 8e-9, tt[2] * 1e3, tb * 1e3, cap * 8e-6, ((nr + ns) * 8 + cap * 8) * 1e-9);
    }
}
