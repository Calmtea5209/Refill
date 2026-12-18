// Partitioned group-by (Figure 7a, -Hash).  usage: gbpart cub|refill n groups
#ifndef IPTP
#define IPTP 40
#endif
// Partitioned hash GROUP BY k -> SUM(v): two radix passes on the low 16 key bits, then every block aggregates one
// partition in a shared-memory table.  Partition passes from CUB (two buffers) or Refill (chunked).  The result is a
// new contiguous table.
#include "driver.cuh"
using namespace ip;
typedef uint32_t K;
constexpr int SS = 14;
constexpr uint32_t CM = (1u << SS) - 1;
constexpr int NSL = 5632;
constexpr uint32_t NP = 65536;
template <int PG> struct Col {
    Chan<K> c;
    K *p;
    __device__ __forceinline__ K &at(uint64_t i) const {
        if constexpr (PG)
            return paddr<K, SS>(c, c.min[i >> SS])[i & CM];
        else
            return p[i];
    }
};
template <int PG>
__global__ __launch_bounds__(256) void agg(Col<PG> k, Col<PG> v, uint64_t n, uint64_t *start, uint32_t *cnt,
                                           uint32_t *fail) {
    __shared__ uint32_t tag[NSL], sum[NSL];
    __shared__ uint64_t bd[2];
    const uint32_t p = blockIdx.x;
    auto lb = [&](uint32_t x) {
        uint64_t lo = 0, hi = n;
        while (lo < hi) {
            uint64_t m = (lo + hi) / 2;
            if ((k.at(m) & 0xffffu) < x)
                lo = m + 1;
            else
                hi = m;
        }
        return lo;
    };
    if (threadIdx.x == 0)
        bd[0] = lb(p);
    if (threadIdx.x == 1)
        bd[1] = lb(p + 1);
    for (int i = threadIdx.x; i < NSL; i += 256) {
        tag[i] = ~0u;
        sum[i] = 0;
    }
    __syncthreads();
    const uint64_t a = bd[0], e = bd[1];
    if (threadIdx.x == 0)
        start[p] = a;
    for (uint64_t i = a + threadIdx.x; i < e; i += 256) {
        uint32_t t = k.at(i) >> 16, h = (uint32_t)(((uint64_t)(t * 2654435761u) * NSL) >> 32);
        int pr = 0;
        for (;;) {
            uint32_t q = tag[h];
            if (q == ~0u)
                q = atomicCAS(tag + h, ~0u, t);
            if (q == ~0u || q == t)
                break;
            if (++h == NSL)
                h = 0;
            if (++pr >= NSL) {
                *fail = 1;
                return;
            }
        }
        atomicAdd(sum + h, v.at(i));
    }
    // all rows of the partition are in the table now; the result overwrites the first of them (groups <= rows)
    __syncthreads();
    uint32_t m = 0;
    for (int i = threadIdx.x; i < NSL; i += 256)
        m += tag[i] != ~0u;
    __shared__ uint32_t off[256];
    off[threadIdx.x] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t s = 0;
        for (int i = 0; i < 256; i++) {
            uint32_t x = off[i];
            off[i] = s;
            s += x;
        }
        cnt[p] = s;
    }
    __syncthreads();
    uint64_t o = a + off[threadIdx.x];
    for (int i = threadIdx.x; i < NSL; i += 256)
        if (tag[i] != ~0u) {
            k.at(o) = (tag[i] << 16) | p;
            v.at(o) = sum[i];
            o++;
        }
}
template <int PG>
__global__ void pack(Col<PG> k, Col<PG> v, const uint64_t *start, const uint32_t *cnt, const uint64_t *off, K *ok,
                     K *ov) {
    uint32_t p = blockIdx.x;
    for (uint32_t i = threadIdx.x; i < cnt[p]; i += blockDim.x) {
        ok[off[p] + i] = k.at(start[p] + i);
        ov[off[p] + i] = v.at(start[p] + i);
    }
}
__global__ void gen(K *k, K *v, uint64_t n, uint64_t G) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = i + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        x ^= x >> 31;
        k[i] = (K)((x % G) * 2654435761u);
        v[i] = (uint32_t)(x >> 40);
    }
}
__global__ void hsh(const K *k, const K *v, uint64_t n, unsigned long long *h) {
    unsigned long long s = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = k[i];
        x = (x ^ (x >> 15)) * 0xBF58476D1CE4E5B9ull;
        x ^= x >> 29;
        s += (uint32_t)((uint32_t)(x | 1) * v[i]);
    }
    atomicAdd(h, s);
}
int main(int c, char **a) {
    std::string w = a[1];
    uint64_t n = strtoull(a[2], 0, 10), G = strtoull(a[3], 0, 10);
    const bool rf = w == "refill";
    K *k, *v, *bk = 0, *bv = 0;
    if (cudaMalloc(&k, n * 4) || cudaMalloc(&v, n * 4)) {
        printf("input does not fit\n");
        return 3;
    }
    if (!rf && (cudaMalloc(&bk, n * 4) || cudaMalloc(&bv, n * 4))) {
        printf("gbpart cub n=%lu (%.1f GB) OOM\n", n, n * 8e-9);
        return 2;
    }
    uint64_t *st, *of;
    uint32_t *ct, *fl;
    unsigned long long *d, h[2];
    CK(cudaMalloc(&st, 8 * NP));
    CK(cudaMalloc(&of, 8 * NP));
    CK(cudaMalloc(&ct, 4 * NP));
    CK(cudaMalloc(&fl, 4));
    CK(cudaMalloc(&d, 16));
    std::vector<double> tt, tp;
    size_t ex = 0;
    uint64_t groups = 0;
    std::vector<uint32_t> hc(NP);
    std::vector<uint64_t> ho(NP);
    for (int r = 0; r < 9; r++) {
        gen<<<2048, 256>>>(k, v, n, G);
        CK(cudaMemset(d, 0, 16));
        CK(cudaMemset(fl, 0, 4));
        hsh<<<2048, 256>>>(k, v, n, d);
        gsync();
        double t0 = now();
        ChanHost<K, 14> A, B;
        Col<1> ck, cv;
        Col<0> pk, pv;
        if (rf) {
            K *x = k;
            uint32_t *y = v;
            Stats s = sort<K, uint32_t, 14, IPTP, 1>(x, y, nullptr, nullptr, n, false, 2 * R - 1, 2, 0, &A, &B);
            ex = s.extra;
            ck = Col<1>{A.c, nullptr};
            cv = Col<1>{B.c, nullptr};
        } else {
            cub::DoubleBuffer<K> dk(k, bk), dv(v, bv);
            size_t tb;
            CK(cub::DeviceRadixSort::SortPairs((void *)nullptr, tb, dk, dv, n, 0, 16));
            void *t;
            CK(cudaMalloc(&t, tb));
            CK(cub::DeviceRadixSort::SortPairs(t, tb, dk, dv, n, 0, 16));
            gsync();
            cudaFree(t);
            ex = tb + n * 8;
            if (dk.Current() != k)
                std::swap(k, bk);
            if (dv.Current() != v)
                std::swap(v, bv);
            Chan<K> z{};
            pk = Col<0>{z, k};
            pv = Col<0>{z, v};
        }
        gsync();
        tp.push_back(now() - t0);
        if (rf)
            agg<1><<<NP, 256>>>(ck, cv, n, st, ct, fl);
        else
            agg<0><<<NP, 256>>>(pk, pv, n, st, ct, fl);
        gsync();
        CK(cudaMemcpy(hc.data(), ct, 4 * NP, cudaMemcpyDeviceToHost));
        uint64_t s = 0;
        for (uint32_t p = 0; p < NP; p++) {
            ho[p] = s;
            s += hc[p];
        }
        groups = s;
        CK(cudaMemcpy(of, ho.data(), 8 * NP, cudaMemcpyHostToDevice));
        K *ok = 0, *ov = 0;
        bool own = rf;
        if (rf) {
            if (cudaMalloc(&ok, s * 4 + 4) || cudaMalloc(&ov, s * 4 + 4)) {
                printf("gbpart refill n=%lu (%.1f GB) groups=%lu result table does not fit\n", n, n * 8e-9, s);
                return 2;
            }
        } else {
            ok = bk;
            ov = bv;
        }  // CUB: the second buffer is free again
        if (rf)
            pack<1><<<NP, 256>>>(ck, cv, st, ct, of, ok, ov);
        else
            pack<0><<<NP, 256>>>(pk, pv, st, ct, of, ok, ov);
        gsync();
        tt.push_back(now() - t0);
        hsh<<<2048, 256>>>(ok, ov, groups, d + 1);
        CK(cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost));
        uint32_t f;
        CK(cudaMemcpy(&f, fl, 4, cudaMemcpyDeviceToHost));
        if (own) {
            cudaFree(ok);
            cudaFree(ov);
            A.free();
            B.free();
        }
        if (f) {
            printf("gbpart %s: a partition has too many groups\n", w.c_str());
            return 1;
        }
        if ((uint32_t)h[0] != (uint32_t)h[1]) {
            printf("gbpart %s FAIL\n", w.c_str());
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    std::sort(tp.begin(), tp.end());
    printf("gbpart %s n=%lu (%.1f GB) groups=%lu  %.1f ms (partition %.1f)  extra %.1f MB + result %.1f MB  verified\n",
           w.c_str(), n, n * 8e-9, groups, tt[4] * 1e3, tp[4] * 1e3, ex / 1e6, groups * 8e-6);
}
