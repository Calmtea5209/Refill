// usage: msd n dist side_buffer_MB blocks
// Complete recursive in-place MSD radix sort (IPS4o-style block partitioning), GPU only, bounded memory. Unstable.
//  budget D = largest range handed to CUB with a side buffer of D keys. Larger ranges are partitioned in place (8 bits)
//  and recursed on.
//  Digits that are constant over a range are skipped (one read). Small neighbouring buckets are sorted together.
#include "driver.cuh"
using namespace ip;
typedef uint32_t K;
constexpr int B = 256, IPT = 32, T = 256 * IPT;
__global__ __launch_bounds__(256) void classify(K *a, uint64_t n, uint64_t stripe, int sh, K *buf, uint32_t *fill,
                                                uint8_t *tag, uint32_t *nblk, uint32_t *cntS) {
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
    uint32_t front = 0, total = 0;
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
        total += s.c[t];
        BS(ts).ExclusiveSum(nb, off, tot);
        s.slot[t] = front + off;
        __syncthreads();
        {
            uint32_t mv = nb ? s.f[t] : 0, po, pt;
            BS(ts).ExclusiveSum(mv, po, pt);
            s.pre[t] = po;
            for (uint32_t z = 0; z < nb; z++)
                tag[((o / B) + s.slot[t]) + z] = (uint8_t)t;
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
                uint32_t d = (k >> sh) & 255;
                uint32_t p = s.f[d] + (uint32_t)i - s.ex[d];
                uint32_t z = p / B, n2 = (s.f[d] + s.c[d]) / B;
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
    cntS[(uint64_t)w * R + t] = total;
    if (t == 0)
        nblk[w] = front;
}
__global__ void assign(uint32_t stripeB, uint32_t P, const uint32_t *nblk, const uint8_t *tag, uint32_t *dst,
                       uint32_t *base) {
    const uint32_t w = threadIdx.x + blockIdx.x * blockDim.x;
    if (w >= P)
        return;
    uint32_t *b = base + (uint64_t)w * R;
    for (uint32_t i = 0; i < nblk[w]; i++) {
        uint32_t x = w * stripeB + i;
        dst[x] = b[tag[x]]++;
    }
}
__global__ void perm(K *a, const uint32_t *dst, uint32_t *st, uint64_t NB, unsigned long long *cur) {
    __shared__ uint32_t sv[8];
    const int lane = threadIdx.x & 31, wp = threadIdx.x / 32;
    while (1) {
        uint64_t g;
        if (lane == 0) {
            while (1) {
                g = atomicAdd(cur, 1ull);
                if (g >= NB)
                    break;
                uint32_t cb = 1u << ((g & 15) * 2);
                if ((((volatile uint32_t *)st)[g >> 4] & cb) == 0 && !(atomicOr(st + (g >> 4), cb) & cb))
                    break;
            }
        }
        g = __shfl_sync(~0u, g, 0);
        if (g >= NB)
            return;
        uint64_t p = g;
        K h[B / 32], t[B / 32];
        for (int u = 0; u < B / 32; u++)
            h[u] = a[p * B + u * 32 + lane];
        __syncwarp();
        if (lane == 0) {
            __threadfence();
            atomicOr(st + (p >> 4), 2u << ((p & 15) * 2));
        }
        while (1) {
            uint64_t d = dst[p];
            uint32_t db = 1u << ((d & 15) * 2);
            if (lane == 0)
                sv[wp] = !(atomicOr(st + (d >> 4), db) & db);
            __syncwarp();
            bool own = sv[wp];
            if (own) {
                for (int u = 0; u < B / 32; u++)
                    t[u] = a[d * B + u * 32 + lane];
                __syncwarp();
            } else {
                volatile uint32_t *f = st + (d >> 4);
                while (!(*f & (db << 1)))
                    ;
                __threadfence();
            }
            for (int u = 0; u < B / 32; u++)
                a[d * B + u * 32 + lane] = h[u];
            __syncwarp();
            if (!own)
                break;
            for (int u = 0; u < B / 32; u++)
                h[u] = t[u];
            if (lane == 0) {
                __threadfence();
                atomicOr(st + (d >> 4), db << 1);
            }
            p = d;
        }
    }
}
__global__ void initState(uint32_t *st, uint64_t NB, uint32_t stripeB, uint32_t P, const uint32_t *nblk,
                          const uint32_t *dst) {
    for (uint64_t w = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; w < (NB + 15) / 16;
         w += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t v = 0;
        for (int k = 0; k < 16; k++) {
            uint64_t x = w * 16 + k;
            bool fr = x >= NB || x / stripeB >= P || (x % stripeB) >= nblk[x / stripeB];
            if (fr || dst[x] == x)
                v |= 3u << (k * 2);
        }
        st[w] = v;
    }
}
__global__ void saveOver(const K *a, const uint64_t *ds, const uint32_t *S, const uint32_t *Fb, K *side,
                         uint32_t *nside, uint64_t n) {
    const int d = blockIdx.x;
    uint64_t e = (uint64_t)(S[d] + Fb[d]) * B, en = d + 1 < R ? ds[d + 1] : n;
    uint32_t k = Fb[d] && e > en ? (uint32_t)(e - en) : 0;
    if (threadIdx.x == 0)
        nside[d] = k;
    for (uint32_t i = threadIdx.x; i < k; i += blockDim.x)
        side[d * B + i] = a[en + i];
}
__global__ void cleanup(K *a, const uint64_t *ds, const uint32_t *S, const uint32_t *Fb, const K *side,
                        const uint32_t *nside, const K *buf, const uint32_t *fill, uint32_t P, uint64_t n) {
    const int d = blockIdx.x;
    uint64_t st = ds[d], en = d + 1 < R ? ds[d + 1] : n;
    if (en <= st)
        return;
    uint64_t fs = (uint64_t)S[d] * B, fe = (uint64_t)(S[d] + Fb[d]) * B;
    uint64_t h = Fb[d] ? min(fs, en) - st : en - st;
    auto put = [&](uint64_t i, K k) {
        a[i < h ? st + i : fe + (i - h)] = k;
    };
    uint32_t k0 = nside[d];
    for (uint32_t i = threadIdx.x; i < k0; i += blockDim.x)
        put(i, side[d * B + i]);
    __syncthreads();
    uint64_t base = k0;
    for (uint32_t w = 0; w < P; w++) {
        uint32_t f = fill[(uint64_t)w * R + d];
        for (uint32_t i = threadIdx.x; i < f; i += blockDim.x)
            put(base + i, buf[((uint64_t)w * R + d) * B + i]);
        base += f;
    }
}
__global__ void bitsK(const K *a, uint64_t n, uint32_t *o) {
    uint32_t x = 0, y = ~0u;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        x |= a[i];
        y &= a[i];
    }
    atomicOr(o, x);
    atomicAnd(o + 1, y);
}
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
struct Job {
    uint64_t s, n;
    int sh;
};
int main(int c, char **v) {
    uint64_t n = strtoull(v[1], 0, 10);
    int dist = atoi(v[2]);
    uint64_t D = (uint64_t)(atof(v[3]) * 1e6 / 4);
    const uint32_t P = c > 4 ? atoi(v[4]) : 256;
    K *a;
    if (cudaMalloc(&a, (n + B) * 4)) {
        printf("msd: input does not fit\n");
        return 3;
    }
    size_t ex = 4 * B;
    const uint64_t NBm = n / B + 2;
    K *buf = dalloc<K>((uint64_t)P * R * B, ex);
    uint32_t *fill = dalloc<uint32_t>(P * R, ex), *cn = dalloc<uint32_t>(P * R, ex), *nblk = dalloc<uint32_t>(P, ex),
             *base = dalloc<uint32_t>(P * R, ex);
    uint8_t *tag = dalloc<uint8_t>(NBm, ex);
    uint32_t *dst = dalloc<uint32_t>(NBm, ex), *st = dalloc<uint32_t>(NBm / 16 + 2, ex);
    uint64_t *ds = dalloc<uint64_t>(R, ex);
    uint32_t *Sd = dalloc<uint32_t>(R, ex), *Fd = dalloc<uint32_t>(R, ex), *nsd = dalloc<uint32_t>(R, ex);
    K *side = dalloc<K>(R * B, ex), *ov = dalloc<K>(B, ex);
    unsigned long long *cur = dalloc<unsigned long long>(6, ex);
    uint32_t *bo = dalloc<uint32_t>(2, ex);
    K *alt;
    if (cudaMalloc(&alt, D * 4)) {
        printf("msd: side buffer does not fit\n");
        return 2;
    }
    size_t tbcap = 0;
    {
        cub::DoubleBuffer<K> db(a, alt);
        CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, tbcap, db, D, 0, 32));
    }
    void *ct;
    CK(cudaMalloc(&ct, tbcap));
    ex += D * 4 + tbcap;
    std::vector<double> tt;
    unsigned long long o[4];
    int parts = 0, sorts = 0;
    double tp = 0, ts = 0;
    const int RE = getenv("REPS") ? atoi(getenv("REPS")) : 3;
    std::vector<double> vp, vs;
    for (int rep = 0; rep < RE; rep++) {
        gen<<<2048, 256>>>(a, n, dist);
        CK(cudaMemset(cur, 0, 48));
        chk<<<2048, 256>>>(a, n, cur + 1);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        parts = sorts = 0;
        tp = ts = 0;
        std::vector<Job> q{{0, n, 24}};
        auto cubs = [&](uint64_t s, uint64_t m, int bits) {
            if (m < 2)
                return;
            double t = now();
            cub::DoubleBuffer<K> db(a + s, alt);
            size_t tb;
            CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, tb, db, m, 0, bits));
            CK(cub::DeviceRadixSort::SortKeys(ct, tb, db, m, 0, bits));
            if (db.Current() != a + s)
                CK(cudaMemcpyAsync(a + s, alt, m * 4, cudaMemcpyDeviceToDevice, 0));
            sorts++;
            ts += now() - t;
        };
        while (!q.empty()) {
            Job j = q.back();
            q.pop_back();
            K *x = a + j.s;
            if (j.n <= D) {
                cubs(j.s, j.n, j.sh + 8);
                continue;
            }
            // skip digits that are constant in this range
            uint32_t ib[2] = {0, ~0u};
            CK(cudaMemcpy(bo, ib, 8, cudaMemcpyHostToDevice));
            bitsK<<<2048, 256>>>(x, j.n, bo);
            CK(cudaMemcpy(ib, bo, 8, cudaMemcpyDeviceToHost));
            uint32_t df = ib[0] ^ ib[1];
            if (j.sh < 24)
                df &= (1u << (j.sh + 8)) - 1;
            if (!df)
                continue;
            int hb = 31 - __builtin_clz(df);
            j.sh = std::max(0, hb - 7);
            parts++;
            double t = now();
            uint64_t stripe = ((j.n + P - 1) / P + T - 1) / T * T;
            uint32_t stripeB = (uint32_t)(stripe / B), Pu = (uint32_t)((j.n + stripe - 1) / stripe);
            uint64_t NB = j.n / B + 2;
            CK(cudaMemcpy(ov, x + j.n, B * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemsetAsync(cur, 0, 8, 0));
            classify<<<Pu, 256>>>(x, j.n, stripe, j.sh, buf, fill, tag, nblk, cn);
            gsync();
            std::vector<uint32_t> hc(Pu * R), hf(Pu * R);
            CK(cudaMemcpy(hc.data(), cn, 4ull * Pu * R, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hf.data(), fill, 4ull * Pu * R, cudaMemcpyDeviceToHost));
            std::vector<uint64_t> start(R + 1, 0);
            std::vector<uint32_t> F(R, 0), S(R), bs(Pu * R);
            for (int d = 0; d < R; d++) {
                uint64_t k = 0;
                for (uint32_t w = 0; w < Pu; w++) {
                    k += hc[w * R + d];
                    F[d] += (hc[w * R + d] - hf[w * R + d]) / B;
                }
                start[d + 1] = start[d] + k;
                S[d] = (uint32_t)((start[d] + B - 1) / B);
            }
            for (int d = 0; d < R; d++) {
                uint32_t z = S[d];
                for (uint32_t w = 0; w < Pu; w++) {
                    bs[w * R + d] = z;
                    z += (hc[w * R + d] - hf[w * R + d]) / B;
                }
            }
            if (start[R] != j.n) {
                printf("msd count mismatch\n");
                return 1;
            }
            CK(cudaMemcpy(base, bs.data(), 4ull * Pu * R, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds, start.data(), 8 * R, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(Sd, S.data(), 4 * R, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(Fd, F.data(), 4 * R, cudaMemcpyHostToDevice));
            assign<<<(Pu + 31) / 32, 32>>>(stripeB, Pu, nblk, tag, dst, base);
            initState<<<1024, 256>>>(st, NB, stripeB, Pu, nblk, dst);
            perm<<<2048, 256>>>(x, dst, st, NB, cur);
            saveOver<<<R, 256>>>(x, ds, Sd, Fd, side, nsd, j.n);
            cleanup<<<R, 256>>>(x, ds, Sd, Fd, side, nsd, buf, fill, Pu, j.n);
            CK(cudaMemcpyAsync(x + j.n, ov, B * 4, cudaMemcpyDeviceToDevice, 0));
            gsync();
            tp += now() - t;
            if (j.sh == 0)
                continue;  // children: group small neighbours
            for (int d = 0; d < R;) {
                uint64_t m = start[d + 1] - start[d];
                if (m > D) {
                    q.push_back({j.s + start[d], m, j.sh - 8 < 0 ? 0 : j.sh - 8});
                    if (j.sh < 8) {
                        q.back().sh = 0;
                    }
                    d++;
                    continue;
                }
                if (m < std::min<uint64_t>(D / 16, 1u << 20)) {
                    int e = d;
                    uint64_t tot = 0;
                    while (e < R && start[e + 1] - start[e] < std::min<uint64_t>(D / 16, 1u << 20) &&
                           tot + start[e + 1] - start[e] <= D) {
                        tot += start[e + 1] - start[e];
                        e++;
                    }
                    if (e > d + 1) {
                        cubs(j.s + start[d], tot, j.sh + 8);
                        d = e;
                        continue;
                    }
                }
                cubs(j.s + start[d], m, j.sh);
                d++;
            }
        }
        gsync();
        tt.push_back(now() - t0);
        vp.push_back(tp);
        chk<<<2048, 256>>>(a, n, cur + 3);
        CK(cudaMemcpy(o, cur + 1, 32, cudaMemcpyDeviceToHost));
        if (o[2] || o[1] != o[3]) {
            printf("msd FAIL dist=%d n=%lu bad %llu sum %s\n", dist, n, o[2], o[1] == o[3] ? "ok" : "differs");
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    std::sort(vp.begin(), vp.end());
    tp = vp[vp.size() / 2];
    printf(
        "msd dist=%d n=%lu (%.1f GB) D=%.0f MB %.1f ms %.2f GK/s partitions %d cub-sorts %d (part %.0f ms) extra %.1f MB (%.2f%%) verified min %.1f max %.1f\n",
        dist, n, n * 4e-9, D * 4e-6, tt[RE / 2] * 1e3, n / tt[RE / 2] / 1e9, parts, sorts, tp * 1e3, ex / 1e6,
        100.0 * ex / (n * 4.0), tt[0] * 1e3, tt.back() * 1e3);
}
