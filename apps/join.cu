// usage: join refillpart|cubpart|refill|cub nR nS   (*part: two radix passes on the low 16 bits, then shared-memory
// hash per partition)
#ifndef IPTP
#define IPTP 40
#endif
// Sort-merge join R(k,v) with S(k,v), S.k unique. The join kernel reads sorted runs through a chunk map (Refill) or
// plainly (CUB).
#include "driver.cuh"
using namespace ip;
typedef uint32_t K;
constexpr int SS = 14;
constexpr uint32_t CM = (1u << SS) - 1;
template <int PAGED> struct Col {
    Chan<K> c;
    const K *p;
    __device__ __forceinline__ K operator[](uint64_t i) const {
        if constexpr (PAGED)
            return paddr<K, SS>(c, c.min[i >> SS])[i & CM];
        else
            return p[i];
    }
};
// each block: one tile of R rows; narrow the S range with the first and last key of the tile, then a forward merge per
// thread
template <int PAGED>
__global__ __launch_bounds__(256) void joinK(Col<PAGED> rk, Col<PAGED> rv, uint64_t nr, Col<PAGED> sk, Col<PAGED> sv,
                                             uint64_t ns, unsigned long long *out) {
    constexpr int IPT = 16, T = 256 * IPT;
    __shared__ uint64_t lohi[2];
    const uint64_t o = (uint64_t)blockIdx.x * T;
    const uint64_t e = min(o + T, nr);
    auto lb = [&](K k, uint64_t lo, uint64_t hi) {
        while (lo < hi) {
            uint64_t m = (lo + hi) / 2;
            if (sk[m] < k)
                lo = m + 1;
            else
                hi = m;
        }
        return lo;
    };
    if (threadIdx.x == 0)
        lohi[0] = lb(rk[o], 0, ns);
    if (threadIdx.x == 1)
        lohi[1] = lb(rk[e - 1], 0, ns) + 1;
    __syncthreads();
    const uint64_t L = lohi[0], H = min(lohi[1], ns);
    unsigned long long cnt = 0, sum = 0;
    uint64_t i = o + threadIdx.x * IPT, ie = min(i + IPT, e);
    if (i < e) {
        K k = rk[i];
        uint64_t j = lb(k, L, H);
        K sj = j < H ? sk[j] : 0;
        for (; i < ie; i++) {
            k = rk[i];
            while (j < H && sj < k) {
                j++;
                if (j < H)
                    sj = sk[j];
            }
            if (j < H && sj == k) {
                cnt++;
                sum += (unsigned long long)rv[i] * sv[j];
            }
        }
    }
    if (cnt) {
        atomicAdd(out, cnt);
        atomicAdd(out + 1, sum);
    }
}
// ---- partitioned hash join: both tables are partitioned by the low 16 key bits (two radix passes); every block joins
// one partition with a table in shared memory. slot = (key>>16)<<16 | position in the round; partitions with more S
// rows than CAPR are joined in several rounds.
constexpr int NSL = 11264, CAPR = 7168;
template <int PAGED>
__global__ __launch_bounds__(256) void partJoin(Col<PAGED> rk, Col<PAGED> rv, uint64_t nr, Col<PAGED> sk, Col<PAGED> sv,
                                                uint64_t ns, unsigned long long *out) {
    __shared__ uint32_t tb[NSL];
    __shared__ uint64_t bd[4];
    const uint32_t p = blockIdx.x;
    auto lb = [&](const Col<PAGED> &c, uint32_t k, uint64_t n) {
        uint64_t lo = 0, hi = n;
        while (lo < hi) {
            uint64_t m = (lo + hi) / 2;
            if ((c[m] & 0xffffu) < k)
                lo = m + 1;
            else
                hi = m;
        }
        return lo;
    };
    if (threadIdx.x == 0)
        bd[0] = lb(rk, p, nr);
    if (threadIdx.x == 1)
        bd[1] = lb(rk, p + 1, nr);
    if (threadIdx.x == 2)
        bd[2] = lb(sk, p, ns);
    if (threadIdx.x == 3)
        bd[3] = lb(sk, p + 1, ns);
    __syncthreads();
    const uint64_t r0 = bd[0], r1 = bd[1], s0 = bd[2], s1 = bd[3];
    unsigned long long cnt = 0, sum = 0;
    auto hs = [](uint32_t t) {
        return (uint32_t)(((uint64_t)(t * 2654435761u) * NSL) >> 32);
    };
    for (uint64_t q = s0; q < s1; q += CAPR) {
        const uint64_t qe = min(q + CAPR, s1);
        for (int i = threadIdx.x; i < NSL; i += 256)
            tb[i] = 0xffffffffu;
        __syncthreads();
        for (uint64_t i = q + threadIdx.x; i < qe; i += 256) {
            uint32_t t = sk[i] >> 16, e = (t << 16) | (uint32_t)(i - q), h = hs(t);
            while (atomicCAS(tb + h, 0xffffffffu, e) != 0xffffffffu)
                if (++h == NSL)
                    h = 0;
        }
        __syncthreads();
        for (uint64_t i = r0 + threadIdx.x; i < r1; i += 256) {
            uint32_t t = rk[i] >> 16, h = hs(t), e;
            while ((e = tb[h]) != 0xffffffffu) {
                if ((e >> 16) == t) {
                    cnt++;
                    sum += (unsigned long long)rv[i] * sv[q + (e & 0xffffu)];
                    break;
                }
                if (++h == NSL)
                    h = 0;
            }
        }
        __syncthreads();
    }
    if (cnt) {
        atomicAdd(out, cnt);
        atomicAdd(out + 1, sum);
    }
}
// S.k = permutation of [0,ns) (bijective mix on a power-of-two domain is avoided: use affine map mod ns with ns odd
// multiplier coprime); R.k uniform in [0,ns)
__global__ void genS(K *k, K *v, uint64_t n, uint64_t mul) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        k[i] = (K)(((unsigned __int128)i * mul + 12345) % n);
        v[i] = k[i] % 1000u + 1;
    }
}
__global__ void genR(K *k, K *v, uint64_t n, uint64_t ns) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = i + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        x ^= x >> 31;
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
int main(int c, char **a) {
    std::string w = a[1];
    uint64_t nr = strtoull(a[2], 0, 10), ns = strtoull(a[3], 0, 10);
    uint64_t mul = 2654435761u;
    while (std::__gcd<uint64_t>(mul, ns) != 1)
        mul += 2;
    K *rk, *rv, *sk, *sv, *bk = nullptr, *bv = nullptr;
    if (cudaMalloc(&rk, nr * 4) || cudaMalloc(&rv, nr * 4) || cudaMalloc(&sk, ns * 4) || cudaMalloc(&sv, ns * 4)) {
        printf("join %s: input does not fit\n", w.c_str());
        return 3;
    }
    uint64_t mx = std::max(nr, ns);
    const bool part = w == "cubpart" || w == "refillpart";
    const int ND = part ? 2 : 4;
    if ((w == "cub" || w == "cubpart") && (cudaMalloc(&bk, mx * 4) || cudaMalloc(&bv, mx * 4))) {
        printf("join cub R=%lu S=%lu (%.1f GB) OOM\n", nr, ns, (nr + ns) * 8e-9);
        return 2;
    }
    unsigned long long *o, h[3];
    CK(cudaMalloc(&o, 24));
    std::vector<double> tt;
    double ts = 0;
    size_t ex = 0;
    for (int r = 0; r < 5; r++) {
        genS<<<2048, 256>>>(sk, sv, ns, mul);
        genR<<<2048, 256>>>(rk, rv, nr, ns);
        CK(cudaMemset(o, 0, 24));
        expect<<<2048, 256>>>(rk, rv, nr, o + 2);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        uint32_t nt = (uint32_t)((nr + 4095) / 4096);
        if (w == "refill" || w == "refillpart") {
            ChanHost<K, 14> RK, RV, SK, SV;
            K *x = rk;
            uint32_t *y = rv;
            Stats s1 = sort<K, uint32_t, 14, IPTP, 1>(x, y, nullptr, nullptr, nr, false, 2 * R - 1, ND, 0, &RK, &RV);
            x = sk;
            y = sv;
            Stats s2 = sort<K, uint32_t, 14, IPTP, 1>(x, y, nullptr, nullptr, ns, false, 2 * R - 1, ND, 0, &SK, &SV);
            gsync();
            ts = now() - t0;
            ex = s1.extra + s2.extra;
            Col<1> A{RK.c, nullptr}, B{RV.c, nullptr}, C{SK.c, nullptr}, D{SV.c, nullptr};
            if (part)
                partJoin<1><<<65536, 256>>>(A, B, nr, C, D, ns, o);
            else
                joinK<1><<<nt, 256>>>(A, B, nr, C, D, ns, o);
            gsync();
            tt.push_back(now() - t0);
            RK.free();
            RV.free();
            SK.free();
            SV.free();
        } else {
            auto so = [&](K *&k, K *&v, uint64_t n) {
                cub::DoubleBuffer<K> dk(k, bk), dv(v, bv);
                size_t tb;
                CK(cub::DeviceRadixSort::SortPairs((void *)nullptr, tb, dk, dv, n, 0, 8 * ND));
                void *t;
                CK(cudaMalloc(&t, tb));
                CK(cub::DeviceRadixSort::SortPairs(t, tb, dk, dv, n, 0, 8 * ND));
                CK(cudaDeviceSynchronize());
                cudaFree(t);
                ex = tb;
                if (dk.Current() != k)
                    std::swap(k, bk);
                if (dv.Current() != v)
                    std::swap(v, bv);
            };
            so(rk, rv, nr);
            if (mx == nr && ns < nr) {
            }
            so(sk, sv, ns);
            gsync();
            ts = now() - t0;
            ex += mx * 8;
            Chan<K> z{};
            Col<0> A{z, rk}, B{z, rv}, C{z, sk}, D{z, sv};
            if (part)
                partJoin<0><<<65536, 256>>>(A, B, nr, C, D, ns, o);
            else
                joinK<0><<<nt, 256>>>(A, B, nr, C, D, ns, o);
            gsync();
            tt.push_back(now() - t0);
        }
        CK(cudaMemcpy(h, o, 24, cudaMemcpyDeviceToHost));
        if (h[0] != nr || h[1] != h[2]) {
            printf("join FAIL count %llu of %lu sum %s\n", h[0], nr, h[1] == h[2] ? "ok" : "differs");
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    printf("join %s R=%lu S=%lu (%.1f GB) %.1f ms (sorts %.1f) %.2f Grows/s extra %.1f MB verified min %.1f max %.1f\n",
           w.c_str(), nr, ns, (nr + ns) * 8e-9, tt[2] * 1e3, ts * 1e3, (nr + ns) / tt[2] / 1e9, ex / 1e6, tt[0] * 1e3,
           tt.back() * 1e3);
}
