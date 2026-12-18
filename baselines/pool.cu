// usage: pool n slice_KB blocks | pool stab
// Lower bound for a stable LSD pass with per-block pools: every block owns R open slices of BK keys in GPU memory and a
// contiguous stripe of the input.
// Full slices go back into the part of the stripe that has been read. Timed: one 8-bit pass.
#include "driver.cuh"
#include <string>
using namespace ip;
typedef uint32_t K;
constexpr int IPT = 32, T = 256 * IPT;
template <int B>
__global__ __launch_bounds__(256) void pass1(K *a, uint64_t n, uint64_t stripe, int sh, K *buf, uint32_t *fill,
                                             uint8_t *tag, uint32_t *nblk) {
    using Rank = cub::BlockRadixRankMatchEarlyCounts<256, 8, false, cub::BLOCK_SCAN_RAKING_MEMOIZE,
                                                     cub::WARP_MATCH_ATOMIC_OR, 1>;
    struct S1 {
        union {
            K k[T];
            typename Rank::TempStorage r;
        };
        uint32_t f[R], c[R], slot[R], ex[R], pre[R];
    };
    __shared__ cub::Uninitialized<S1> raw;
    S1 &s = raw.Alias();
    using BS = cub::BlockScan<uint32_t, 256>;
    __shared__ BS::TempStorage ts;
    const int w = blockIdx.x, t = threadIdx.x;
    const uint64_t o = (uint64_t)w * stripe;
    K *mybuf = buf + (uint64_t)w * R * B;
    uint32_t front = 0;
    s.f[t] = 0;
    __syncthreads();
    for (uint64_t q = o; q < o + stripe && q < n; q += T) {
        const int items = (int)min((uint64_t)T, n - q);
        K key[IPT];
        int rank[IPT], excl[1];
        const K *src = a + q;
        int warp = t / 32, lane = t & 31;
        for (int u = 0; u < IPT; u++) {
            int i = warp * 32 * IPT + u * 32 + lane;
            key[u] = i < items ? src[i] : 0xffffffffu;
        }
        struct CB {
            uint32_t *c;
            __device__ __forceinline__ void operator()(int (&b)[1]) { c[threadIdx.x] = b[0]; }
        } cb{s.c};
        cub::BFEDigitExtractor<K> de(sh, 8);
        Rank(s.r).RankKeys(key, rank, de, excl, cb);
        __syncthreads();
        for (int u = 0; u < IPT; u++)
            s.k[rank[u]] = key[u];
        s.ex[t] = excl[0];
        if (t == R - 1)
            s.c[t] -= T - items;
        __syncthreads();
        uint32_t nb = (s.f[t] + s.c[t]) / B, off, tot;
        BS(ts).ExclusiveSum(nb, off, tot);
        s.slot[t] = front + off;
        __syncthreads();
        {
            uint32_t mv = nb ? s.f[t] : 0, po, pt;
            BS(ts).ExclusiveSum(mv, po, pt);
            s.pre[t] = po;
            for (uint32_t z = 0; z < nb; z++)
                tag[o / B + s.slot[t] + z] = (uint8_t)t;
            __syncthreads();
            for (uint32_t x = t; x < pt; x += 256) {
                int lo = 0, hi = 255;
                while (lo < hi) {
                    int m = (lo + hi + 1) / 2;
                    if (s.pre[m] <= x)
                        lo = m;
                    else
                        hi = m - 1;
                }
                uint32_t y = x - s.pre[lo];
                a[o + (uint64_t)s.slot[lo] * B + y] = mybuf[lo * B + y];
            }
        }
        __syncthreads();
        for (int u = 0; u < IPT; u++) {
            int i = t + u * 256;
            if (i < items) {
                K k = s.k[i];
                uint32_t d = (k >> sh) & 255, p = s.f[d] + (uint32_t)i - s.ex[d], z = p / B, n2 = (s.f[d] + s.c[d]) / B;
                if (z < n2)
                    a[o + (uint64_t)(s.slot[d] + z) * B + p % B] = k;
                else
                    mybuf[d * B + (p - n2 * B)] = k;
            }
        }
        __syncthreads();
        s.f[t] = (s.f[t] + s.c[t]) % B;
        front += tot;
        __syncthreads();
    }
    fill[(uint64_t)w * R + t] = s.f[t];
    if (t == 0)
        nblk[w] = front;
}
__global__ void gen(K *a, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = i + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        a[i] = (K)(x ^ (x >> 31));
    }
}
__device__ uint64_t hs(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    return x ^ (x >> 27);
}
__global__ void sumA(const K *a, uint64_t n, unsigned long long *o) {
    unsigned long long s = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        s += hs(a[i]);
    atomicAdd(o, s);
}
template <int B>
__global__ void chk(const K *a, uint64_t stripe, int sh, const K *buf, const uint32_t *fill, const uint8_t *tag,
                    const uint32_t *nblk, unsigned long long *o) {
    const int w = blockIdx.x;
    unsigned long long s = 0, bad = 0;
    uint64_t st = (uint64_t)w * stripe;
    for (uint64_t i = threadIdx.x; i < (uint64_t)nblk[w] * B; i += blockDim.x) {
        K k = a[st + i];
        s += hs(k);
        bad += ((k >> sh) & 255) != tag[(st + i) / B];
    }
    for (int d = 0; d < R; d++)
        for (uint32_t i = threadIdx.x; i < fill[(uint64_t)w * R + d]; i += blockDim.x) {
            K k = buf[((uint64_t)w * R + d) * B + i];
            s += hs(k);
            bad += ((k >> sh) & 255) != d;
        }
    atomicAdd(o + 1, s);
    atomicAdd(o + 2, bad);
}
template <int B> int stab(uint32_t P) {
    uint64_t n = 1u << 24;
    K *a;
    CK(cudaMalloc(&a, n * 4));
    std::vector<K> h(n);
    uint64_t x = 88172645463325252ull;
    for (uint64_t i = 0; i < n; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        h[i] = ((uint32_t)i << 8) | (uint32_t)(x & 255);
    }
    CK(cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice));
    uint64_t u = std::max<uint64_t>(T, B), stripe = ((n + P - 1) / P + u - 1) / u * u;
    uint32_t Pu = (uint32_t)((n + stripe - 1) / stripe);
    size_t ex = 0;
    K *buf = dalloc<K>((uint64_t)P * R * B, ex);
    uint8_t *tag = dalloc<uint8_t>(n / B + P + 2, ex);
    uint32_t *fill = dalloc<uint32_t>((uint64_t)P * R, ex), *nb = dalloc<uint32_t>(P, ex);
    pass1<B><<<Pu, 256>>>(a, n, stripe, 0, buf, fill, tag, nb);
    CK(cudaDeviceSynchronize());
    std::vector<K> ha(n), hb((uint64_t)P * R * B);
    std::vector<uint8_t> ht(n / B + P + 2);
    std::vector<uint32_t> hf((uint64_t)P * R), hn(P);
    CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), buf, hb.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ht.data(), tag, ht.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hf.data(), fill, hf.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hn.data(), nb, P * 4, cudaMemcpyDeviceToHost));
    uint64_t bad = 0, cnt = 0;
    std::vector<int64_t> last(R, -1);
    for (uint32_t w = 0; w < Pu; w++) {
        auto see = [&](K k, int d) {
            cnt++;
            if ((k & 255) != (uint32_t)d || (int64_t)(k >> 8) <= last[d])
                bad++;
            last[d] = k >> 8;
        };
        for (uint32_t z = 0; z < hn[w]; z++)
            for (int i = 0; i < B; i++)
                see(ha[(uint64_t)w * stripe + (uint64_t)z * B + i], ht[(uint64_t)w * stripe / B + z]);
        for (int d = 0; d < R; d++)
            for (uint32_t i = 0; i < hf[(uint64_t)w * R + d]; i++)
                see(hb[((uint64_t)w * R + d) * B + i], d);
    }
    printf("pool stability: slice %d KB blocks %u keys %lu seen %lu out of order %lu\n", B / 256, P, n, cnt, bad);
    return bad || cnt != n;
}
template <int B> int run(uint64_t n, uint32_t P) {
    K *a;
    CK(cudaMalloc(&a, n * 4));
    uint64_t u = std::max<uint64_t>(T, B), stripe = ((n + P - 1) / P + u - 1) / u * u;
    uint32_t Pu = (uint32_t)((n + stripe - 1) / stripe);
    size_t ex = 0;
    K *buf = dalloc<K>((uint64_t)P * R * B, ex);
    uint8_t *tag = dalloc<uint8_t>(n / B + P + 2, ex);
    uint32_t *fill = dalloc<uint32_t>((uint64_t)P * R, ex), *nb = dalloc<uint32_t>(P, ex);
    unsigned long long *o, h[3];
    CK(cudaMalloc(&o, 24));
    std::vector<double> tt;
    for (int r = 0; r < 6; r++) {
        gen<<<2048, 256>>>(a, n);
        CK(cudaMemset(o, 0, 24));
        sumA<<<2048, 256>>>(a, n, o);
        CK(cudaDeviceSynchronize());
        double t = now();
        pass1<B><<<Pu, 256>>>(a, n, stripe, 0, buf, fill, tag, nb);
        CK(cudaDeviceSynchronize());
        if (r)
            tt.push_back(now() - t);
        chk<B><<<Pu, 256>>>(a, stripe, 0, buf, fill, tag, nb, o);
        CK(cudaMemcpy(h, o, 24, cudaMemcpyDeviceToHost));
        if (h[0] != h[1] || h[2]) {
            printf("pool FAIL sum %d bad %llu\n", h[0] == h[1], h[2]);
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    printf(
        "pool n=%lu slice %d KB blocks %u  one pass %.2f ms, four passes %.1f ms %.2f GK/s  open slices %.1f MB (1x) , 3tR rule %.1f MB, tags %.1f MB verified\n",
        n, B / 256, P, tt[2] * 1e3, tt[2] * 4e3, n / (tt[2] * 4) / 1e9, (double)P * R * B * 4 / 1e6,
        3.0 * P * R * B * 4 / 1e6, (ex - (double)P * R * B * 4) / 1e6);
    return 0;
}
int main(int c, char **v) {
    if (c > 1 && std::string(v[1]) == "stab") {
        int r = 0;
        for (uint32_t P : {16u, 64u, 256u}) {
            r |= stab<256>(P);
            r |= stab<1024>(P);
            r |= stab<4096>(P);
            if (P <= 64)
                r |= stab<16384>(P);
        }
        return r;
    }
    uint64_t n = strtoull(v[1], 0, 10);
    int kb = atoi(v[2]);
    uint32_t P = atoi(v[3]);
    if (kb == 1)
        return run<256>(n, P);
    if (kb == 4)
        return run<1024>(n, P);
    if (kb == 16)
        return run<4096>(n, P);
    return run<16384>(n, P);
}
