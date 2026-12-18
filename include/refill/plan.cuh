// Planned placement (Refill-P). Memory is always cut into about 65,536 = 256*256 chunks of C keys (C any integer). The
// k-th chunk of bucket b prefers the physical chunk that held input chunk 256*(k-G)+b. After four passes over
// well-mixed keys nearly all chunks sit at one common shift, so there is (almost) nothing to restore. own[p]: 1 = free,
// 0 = in use, 2 = in use and its planned taker gave up (joins the reserve when freed). own[] decides ownership; both
// rings are only hints.
#pragma once
#include "driver.cuh"
namespace ip {
namespace plan {
static std::vector<uint32_t> g_lastfree;
constexpr int G = 2, NG = R * G;
struct PCfg {
    uint32_t *slab;
    uint64_t n;
    uint32_t C, L, P;
    uint32_t *min, *mout;
    int *rem;
    uint32_t *own;
    uint32_t *ring, *head, *tail;
    uint32_t ringN;
    uint32_t *rsv, *rhead, *rtail;
    uint32_t rsvN;
    uint32_t *vfree;
    unsigned long long *stat;
    int useRsv;
    uint64_t first;
    uint32_t ntiles;
    int bit;
    uint32_t *ticket, *lb;
    const uint64_t *binsIn;
    uint64_t *binsOut;
};
__device__ __forceinline__ bool take(const PCfg &f, uint32_t p) {
    return atomicCAS(f.own + p, 1u, 0u) == 1u;
}
__device__ __forceinline__ void pushRing(uint32_t *ring, uint32_t *tail, uint32_t N, uint32_t p) {
    uint32_t t = atomicAdd(tail, 1u) % N;
    ast(ring + t, p);
}
__device__ __forceinline__ void give(const PCfg &f, uint32_t p) {
    __threadfence();
    uint32_t o = atomicExch(f.own + p, 1u);
    __threadfence();
    pushRing(f.ring, f.tail, f.ringN, p);
    if (o == 2u && f.useRsv)
        pushRing(f.rsv, f.rtail, f.rsvN, p);
}
__device__ __forceinline__ uint32_t popAny(const PCfg &f) {  // blocking; skips entries whose chunk was claimed directly
    while (1) {
        uint32_t t = atomicAdd(f.head, 1u) % f.ringN, v;
        uint32_t *s = f.ring + t;
        while ((v = ald(s)) == EMPTY)
            ;
        ast(s, EMPTY);
        __threadfence();
        if (take(f, v))
            return v;
    }
}
__device__ __forceinline__ bool popRsv(const PCfg &f, uint32_t &v) {  // non-blocking
    for (int it = 0; it < 64; it++) {
        uint32_t h = ald(f.rhead), t = ald(f.rtail);
        if (h >= t)
            return false;
        if (atomicCAS(f.rhead, h, h + 1) != h)
            continue;
        uint32_t *s = f.rsv + h % f.rsvN;
        while ((v = ald(s)) == EMPTY)
            ;
        ast(s, EMPTY);
        __threadfence();
        if (take(f, v))
            return true;
    }
    return false;
}
__device__ __forceinline__ uint32_t getChunk(const PCfg &f, uint32_t j) {
    int64_t i = (int64_t)R * ((int)(j % 256) - G) + (j >> 8);
    uint32_t v = EMPTY;
    uint32_t tgt = i < 0 ? f.vfree[i + NG] : (i < f.L ? f.min[i] : EMPTY);
    if (tgt != EMPTY) {
        if (take(f, tgt)) {
            __threadfence();
            return tgt;
        }
        if (atomicCAS(f.own + tgt, 0u, 2u) == 1u && take(f, tgt)) {
            __threadfence();
            return tgt;
        }
    }
    atomicAdd(f.stat, 1ull);
    if (f.useRsv && popRsv(f, v)) {
        __threadfence();
        return v;
    }
    atomicAdd(f.stat + 1, 1ull);
    v = popAny(f);
    __threadfence();
    return v;
}
template <int IPT> __global__ void __launch_bounds__(BT) ppass(PCfg f) {
    constexpr int T = BT * IPT;
    typedef uint32_t K;
    using Rank =
        cub::BlockRadixRankMatchEarlyCounts<BT, 8, false, cub::BLOCK_SCAN_RAKING_MEMOIZE, cub::WARP_MATCH_ATOMIC_OR, 1>;
    struct Sh {
        union {
            K k[T];
            typename Rank::TempStorage r;
        };
        union {
            struct {
                uint32_t lo[R], p0[R], p1[R];
            };
            uint32_t tid;
        };
    };
    __shared__ cub::Uninitialized<Sh> raw;
    Sh &s = raw.Alias();
    if (threadIdx.x == 0)
        s.tid = atomicAdd(f.ticket, 1u);
    __syncthreads();
    const uint32_t tid = s.tid;
    __syncthreads();
    const uint32_t C = f.C;
    const uint64_t off = f.first + (uint64_t)tid * T;
    const int items = off + T <= f.n ? T : (int)(f.n - off);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, wbase = warp * 32 * IPT + lane;
    const uint32_t c0 = (uint32_t)(off / C), o0 = (uint32_t)(off - (uint64_t)c0 * C);
    const int sw = (int)(C - o0);
    K key[IPT];
    {
        const K *a = f.slab + (uint64_t)f.min[c0] * C + o0;
        const K *b = sw < items ? f.slab + (uint64_t)f.min[c0 + 1] * C - sw : a;
        for (int u = 0; u < IPT; u++) {
            int i = wbase + u * 32;
            key[u] = i < items ? (i < sw ? a[i] : b[i]) : 0xffffffffu;
        }
    }
    int rank[IPT], excl[1], cnt[1];
    struct CB {
        int *cnt;
        const PCfg *f;
        uint32_t tid;
        __device__ __forceinline__ void operator()(int (&b)[1]) {
            cnt[0] = b[0];
            ast(f->lb + (uint64_t)tid * R + threadIdx.x, (uint32_t)b[0] | 0x40000000u);
        }
    } cb{cnt, &f, tid};
    cub::BFEDigitExtractor<K> de(f.bit, 8);
    Rank(s.r).RankKeys(key, rank, de, excl, cb);
    __syncthreads();
    for (int u = 0; u < IPT; u++)
        s.k[rank[u]] = key[u];
    if (threadIdx.x == 0) {
        __threadfence();
        int m = items < sw ? items : sw;
        if (atomicSub(f.rem + c0, m) == m)
            give(f, f.min[c0]);
        if (items > sw) {
            m = items - sw;
            if (atomicSub(f.rem + c0 + 1, m) == m)
                give(f, f.min[c0 + 1]);
        }
    }
    const int b = threadIdx.x;
    uint32_t sum = 0;
    for (int64_t j = (int64_t)tid - 1; j >= 0; --j) {
        uint32_t *l = f.lb + j * R + b;
        uint32_t v;
        do {
            __threadfence_block();
            v = ald(l);
        } while (v == 0);
        sum += v & 0x3fffffffu;
        if (v & 0x80000000u)
            break;
    }
    ast(f.lb + (uint64_t)tid * R + b, (uint32_t)((sum + cnt[0]) | 0x80000000u));
    int real = cnt[0];
    if (items < T && b == R - 1)
        real -= T - items;
    const uint64_t g = f.binsIn[b] + sum;
    if (tid + 1 == f.ntiles)
        f.binsOut[b] = g + real;
    __syncthreads();
    {
        uint32_t P0 = EMPTY, P1 = EMPTY, gm = 0;
        if (real > 0) {
            uint32_t lc = (uint32_t)(g / C);
            gm = (uint32_t)(g - (uint64_t)lc * C);
            uint32_t hc = (uint64_t)gm + real - 1 >= C ? lc + 1 : lc;
            uint32_t ow = gm == 0 ? lc : lc + 1;
            if (ow <= hc) {
                uint32_t *m = f.mout + ow;
                if (ald(m) == EMPTY)
                    ast(m, getChunk(f, ow));
            }
            uint32_t *m = f.mout + lc;
            while ((P0 = ald(m)) == EMPTY)
                ;
            if (hc != lc)
                P1 = ald(f.mout + hc);
            __threadfence();
        }
        s.lo[b] = gm - (uint32_t)excl[0];
        s.p0[b] = P0;
        s.p1[b] = P1;
    }
    __syncthreads();
    if (items == T) {
        const int per = T / (BT / 32);
        int o = warp * per, e = o + per;
        while (o < e) {
            int n = e - o < 32 ? e - o : 32;
            int i = o + (lane < n ? lane : n - 1);
            K k = s.k[i];
            uint32_t d = (k >> f.bit) & 255, x = i + s.lo[d];
            bool hi = x >= C;
            uint64_t ad = (uint64_t)(hi ? s.p1[d] : s.p0[d]) * C + (hi ? x - C : x);
            int w = n;
            if (n == 32) {
                int l = 0;
                if (lane == 31)
                    l = 32 - (int)((ad + 1) & 7);
                w = __shfl_sync(~0u, l, 31);
                if (w <= 0)
                    w = 32;
            }
            if (lane < w)
                f.slab[ad] = k;
            o += w;
        }
    } else
        for (int u = 0; u < IPT; u++) {
            int i = threadIdx.x + u * BT;
            if (i < items) {
                K k = s.k[i];
                uint32_t d = (k >> f.bit) & 255, x = i + s.lo[d];
                bool hi = x >= C;
                f.slab[(uint64_t)(hi ? s.p1[d] : s.p0[d]) * C + (hi ? x - C : x)] = k;
            }
        }
}
__global__ void pprol(PCfg f) {
    for (uint32_t i = threadIdx.x + blockIdx.x * blockDim.x; i < f.L; i += gridDim.x * blockDim.x) {
        f.mout[i] = EMPTY;
        uint64_t e = ((uint64_t)i + 1) * f.C;
        f.rem[i] = (int)(e <= f.n ? f.C : f.n - (uint64_t)i * f.C);
    }
}
__global__ void ppre(PCfg f, const uint64_t *bins) {
    __shared__ uint32_t ch[R];
    const int b = threadIdx.x;
    uint64_t s = bins[b], e = b + 1 < R ? bins[b + 1] : f.n;
    ch[b] = e > s ? (uint32_t)(s / f.C) : EMPTY;
    __syncthreads();
    if (ch[b] != EMPTY) {
        bool first = true;
        for (int q = 0; q < b; q++)
            if (ch[q] == ch[b]) {
                first = false;
                break;
            }
        if (first)
            f.mout[ch[b]] = getChunk(f, ch[b]);
    }
}
// hand the remaining free chunks of a pass to the next one: first NG in order of address as the planned start, the rest
// as reserve
__global__ void phist(const uint32_t *a, uint64_t n, uint64_t *h, uint64_t *cur) {
    __shared__ uint32_t sh[4][R];
    __shared__ uint64_t at;
    for (int d = 0; d < 4; d++)
        sh[d][threadIdx.x] = 0;
    __syncthreads();
    constexpr int PER = 1 << 14;
    while (1) {
        __syncthreads();
        if (threadIdx.x == 0)
            at = atomicAdd((unsigned long long *)cur, (unsigned long long)PER);
        __syncthreads();
        uint64_t q = at;
        __syncthreads();
        if (q >= n)
            break;
        for (int i = threadIdx.x; i < PER; i += BT)
            if (q + i < n) {
                uint32_t k = a[q + i];
                for (int d = 0; d < 4; d++)
                    atomicAdd(&sh[d][(k >> (8 * d)) & 255], 1u);
            }
    }
    __syncthreads();
    for (int d = 0; d < 4; d++)
        if (sh[d][threadIdx.x])
            atomicAdd((unsigned long long *)h + d * R + threadIdx.x, (unsigned long long)sh[d][threadIdx.x]);
}
// final fix-up: occ[p]=logical chunk at slot p; every chunk belongs at slot j+delta. Slices of SI keys; same
// claim/vacate protocol as permRun.
constexpr int SIP = BT * 16;
__global__ __launch_bounds__(BT) void pfix(uint32_t *slab, uint32_t C, const uint32_t *occ, uint32_t *st, uint64_t ntk,
                                           int SL, int32_t delta, unsigned long long *cur, unsigned long long *mv) {
    __shared__ unsigned long long g;
    __shared__ uint32_t won;
    auto claim = [&](uint64_t x) {
        uint32_t b = 1u << ((x & 15) * 2);
        return !(atomicOr(st + (x >> 4), b) & b);
    };
    auto vac = [&](uint64_t x) {
        __threadfence();
        atomicOr(st + (x >> 4), 2u << ((x & 15) * 2));
    };
    unsigned long long cntm = 0;
    while (1) {
        __syncthreads();
        if (threadIdx.x == 0) {
            while (1) {
                g = atomicAdd(cur, 1ull);
                if (g >= ntk)
                    break;
                if (!(ald(st + (g >> 4)) & (1u << ((g & 15) * 2))) && claim(g))
                    break;
            }
        }
        __syncthreads();
        const unsigned long long t = g;
        __syncthreads();
        if (t >= ntk) {
            if (cntm)
                atomicAdd(mv, cntm);
            return;
        }
        uint32_t p = (uint32_t)(t / SL);
        const int q = (int)(t % SL);
        const uint32_t so = q * SIP + threadIdx.x;
        uint32_t hold[16], tmp[16];
        for (int u = 0; u < 16; u++)
            if (so + u * BT < C)
                hold[u] = slab[(uint64_t)p * C + so + u * BT];
        __syncthreads();
        if (threadIdx.x == 0)
            vac(t);
        while (1) {
            const uint32_t d = occ[p] + delta;
            const uint64_t ds = (uint64_t)d * SL + q;
            if (threadIdx.x == 0) {
                won = claim(ds);
                cntm++;
            }
            __syncthreads();
            const bool w = won;
            __syncthreads();
            if (w) {
                for (int u = 0; u < 16; u++)
                    if (so + u * BT < C)
                        tmp[u] = slab[(uint64_t)d * C + so + u * BT];
            } else {
                uint32_t *fl = st + (ds >> 4);
                const uint32_t vb = 2u << ((ds & 15) * 2);
                while (!(ald(fl) & vb))
                    ;
                __threadfence();
            }
            for (int u = 0; u < 16; u++)
                if (so + u * BT < C)
                    slab[(uint64_t)d * C + so + u * BT] = hold[u];
            if (!w)
                break;
            for (int u = 0; u < 16; u++)
                hold[u] = tmp[u];
            __syncthreads();
            p = d;
        }
    }
}
__global__ void pstate(uint32_t *st, const uint32_t *occ, uint32_t P, int SL, int32_t delta) {
    const uint64_t W = ((uint64_t)P * SL + 15) / 16;
    for (uint64_t w = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; w < W; w += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t v = 0;
        for (int k = 0; k < 16; k++) {
            uint64_t x = w * 16 + k;
            uint32_t p = (uint32_t)(x / SL);
            if (p >= P || occ[p] == EMPTY || (int64_t)occ[p] + delta == (int64_t)p)
                v |= 3u << (k * 2);
        }
        st[w] = v;
    }
}
struct PStats {
    bool planned = true;
    double hist = 0, pass = 0, fix = 0, total = 0;
    size_t extra = 0;
    uint64_t miss = 0, steal = 0, moved = 0;
    uint32_t C = 0, L = 0;
};
// windows of 64Ki consecutive keys: largest share of any digit value, for each of the four digits (1.0 = constant)
__global__ void pwin(const uint32_t *a, uint64_t n, uint32_t *o) {
    __shared__ uint32_t sh[4][R];
    for (int d = 0; d < 4; d++)
        sh[d][threadIdx.x] = 0;
    __syncthreads();
    constexpr int W = 1 << 16;
    const uint64_t st = (n - W) / (gridDim.x > 1 ? gridDim.x - 1 : 1) * blockIdx.x;
    for (int i = threadIdx.x; i < W; i += BT) {
        uint32_t k = a[st + i];
        for (int d = 0; d < 4; d++)
            atomicAdd(&sh[d][(k >> (8 * d)) & 255], 1u);
    }
    __syncthreads();
    for (int d = 0; d < 4; d++)
        atomicMax(o + d, sh[d][threadIdx.x]);
}
static size_t need(uint64_t n, uint32_t &C, uint32_t &L, uint32_t H, uint32_t X) {
    C = (uint32_t)((n + 65535) / 65536);
    L = (uint32_t)((n + C - 1) / C);
    return ((size_t)L + H + X) * C;
}
// slab holds (H+L+X)*C keys; the input starts at slab+H*C. H>=1028+... ; returns pointer to the sorted array.
template <int IPT> uint32_t *psort(uint32_t *slab, uint64_t n, uint32_t H, uint32_t X, PStats &st) {
    constexpr int T = BT * IPT;
    if (g_portion_log2 > 29) {
        fprintf(stderr, "launch too large for 30-bit counts\n");
        exit(1);
    }
    double t0 = now();
    g_arena.off = 0;
    uint32_t C, L;
    need(n, C, L, H, X);
    const uint32_t P = H + L + X;
    st.C = C;
    st.L = L;
    std::vector<void *> fr;
    auto A = [&](size_t b) {
        size_t z = 0;
        void *p = dalloc<char>(b, z);
        st.extra += b;
        fr.push_back(p);
        return p;
    };
    PCfg f;
    f.useRsv = !getenv("NO_RESERVE");
    f.slab = slab;
    f.n = n;
    f.C = C;
    f.L = L;
    f.P = P;
    f.min = (uint32_t *)A(4ull * P);
    f.mout = (uint32_t *)A(4ull * P);
    f.rem = (int *)A(4ull * L);
    f.own = (uint32_t *)A(4ull * P);
    f.ringN = P + 64;
    f.rsvN = P + 64;
    f.ring = (uint32_t *)A(4ull * f.ringN);
    f.head = (uint32_t *)A(4);
    f.tail = (uint32_t *)A(4);
    f.rsv = (uint32_t *)A(4ull * f.rsvN);
    f.rhead = (uint32_t *)A(4);
    f.rtail = (uint32_t *)A(4);
    f.vfree = (uint32_t *)A(4 * NG);
    f.stat = (unsigned long long *)A(16);
    CK(cudaMemset(f.stat, 0, 16));
    uint64_t *h = (uint64_t *)A(8 * (4 * R + 1));
    CK(cudaMemset(h, 0, 8 * (4 * R + 1)));
    phist<<<1024, BT>>>(slab + (uint64_t)H * C, n, h, h + 4 * R);
    gsync();
    std::vector<uint64_t> hh(4 * R);
    CK(cudaMemcpy(hh.data(), h, 8 * 4 * R, cudaMemcpyDeviceToHost));
    for (int d = 0; d < 4; d++) {
        uint64_t s = 0;
        for (int b = 0; b < R; b++) {
            uint64_t c = hh[d * R + b];
            hh[d * R + b] = s;
            s += c;
        }
    }
    CK(cudaMemcpy(h, hh.data(), 8 * 4 * R, cudaMemcpyHostToDevice));
    st.hist = now() - t0;
    // planned placement is worth it only if every digit is spread evenly over the whole input and inside small windows
    {
        bool ok = C >= T;
        for (int d = 0; d < 4 && ok; d++)
            for (int b = 0; b < R; b++) {
                double w = (double)((b + 1 < R ? hh[d * R + b + 1] : n) - hh[d * R + b]);
                if (std::abs(w - n / 256.0) > C)
                    ok = false;
            }
        if (ok) {
            uint32_t *wd = (uint32_t *)A(16);
            CK(cudaMemset(wd, 0, 16));
            pwin<<<32, BT>>>(slab + (uint64_t)H * C, n, wd);
            uint32_t w[4];
            CK(cudaMemcpy(w, wd, 16, cudaMemcpyDeviceToHost));
            for (int d = 0; d < 4; d++)
                if (w[d] > 600)
                    ok = false;
        }  // expected 256 per value, standard deviation 16
        if (!ok) {
            st.planned = false;
            for (void *p : fr)
                dfree(p);
            uint32_t *x = slab + (uint64_t)H * C;
            none *nv = nullptr;
            g_prehist = hh.data();
            Stats q = ip::sort<uint32_t, none, 14, 44, 1>(x, nv, nullptr, nullptr, n);
            g_prehist = nullptr;
            st.extra = q.extra + (size_t)(P - L) * C * 4;
            st.total = now() - t0;
            return slab + (uint64_t)H * C;
        }
    }
    std::vector<uint32_t> m(L);
    for (uint32_t i = 0; i < L; i++)
        m[i] = H + i;
    CK(cudaMemcpy(f.min, m.data(), 4ull * L, cudaMemcpyHostToDevice));
    const uint64_t portion = std::max<uint64_t>(1, (1ull << g_portion_log2) / T), tiles = (n + T - 1) / T,
                   pt = std::min(portion, tiles);
    f.lb = (uint32_t *)A(4ull * pt * R);
    f.ticket = (uint32_t *)A(4);
    uint64_t *bt = (uint64_t *)A(8 * R * 2);
    double t1 = now();
    std::vector<uint32_t> own(P), ring(f.ringN, EMPTY), rsv(f.rsvN, EMPTY), vf(NG), mh(L);
    std::vector<char> used(P);
    for (int d = 0; d < 4; d++) {
        // free chunks: planned start = the NG free slots that come first in address order just below the input of this
        // pass; rest is reserve
        if (d == 0)
            mh = m;
        else
            CK(cudaMemcpy(mh.data(), f.min, 4ull * L, cudaMemcpyDeviceToHost));
        std::fill(used.begin(), used.end(), 0);
        for (uint32_t i = 0; i < L; i++)
            used[mh[i]] = 1;
        std::vector<uint32_t> fl;
        for (uint32_t p = 0; p < P; p++)
            if (!used[p])
                fl.push_back(p);
        for (uint32_t p = 0; p < P; p++)
            own[p] = !used[p];
        std::fill(ring.begin(), ring.end(), EMPTY);
        std::fill(rsv.begin(), rsv.end(), EMPTY);
        uint32_t ns = 0, rt = 0;
        if (d == 0) {
            for (uint32_t i = 0; i < NG; i++)
                vf[i] = H - NG + i;
        } else {  // the chunks released last in the previous pass, in the order they were released
            std::vector<uint32_t> o = g_lastfree;
            std::vector<char> isf(P, 0);
            for (uint32_t p : fl)
                isf[p] = 1;
            uint32_t k = 0;
            std::vector<uint32_t> v;
            for (uint32_t p : o)
                if (isf[p])
                    v.push_back(p);
            std::vector<char> inv(P, 0);
            for (uint32_t p : v)
                inv[p] = 1;
            for (uint32_t p : fl)
                if (!inv[p] && v.size() < NG)
                    v.push_back(p);
            for (uint32_t i = 0; i < NG; i++)
                vf[i] = v[v.size() - NG + i];
            (void)k;
        }
        std::vector<char> inVf(P, 0);
        for (uint32_t x : vf)
            inVf[x] = 1;
        for (uint32_t p : fl)
            ring[ns++] = p;
        if (!getenv("NO_RESERVE"))
            for (uint32_t p : fl)
                if (!inVf[p])
                    rsv[rt++] = p;
        CK(cudaMemcpy(f.own, own.data(), 4ull * P, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.ring, ring.data(), 4ull * f.ringN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.rsv, rsv.data(), 4ull * f.rsvN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.vfree, vf.data(), 4 * NG, cudaMemcpyHostToDevice));
        uint32_t z = 0;
        CK(cudaMemcpy(f.head, &z, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.tail, &ns, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.rhead, &z, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(f.rtail, &rt, 4, cudaMemcpyHostToDevice));
        pprol<<<1024, 256>>>(f);
        ppre<<<1, R>>>(f, h + d * R);
        int cur = 0;
        CK(cudaMemcpyAsync(bt, h + d * R, 8 * R, cudaMemcpyDeviceToDevice, 0));
        f.bit = 8 * d;
        for (uint64_t a = 0; a < tiles; a += portion) {
            uint32_t mm = (uint32_t)std::min(portion, tiles - a);
            CK(cudaMemsetAsync(f.lb, 0, 4ull * mm * R, 0));
            CK(cudaMemsetAsync(f.ticket, 0, 4, 0));
            f.first = a * T;
            f.ntiles = mm;
            f.binsIn = bt + cur * R;
            f.binsOut = bt + (cur ^ 1) * R;
            ppass<IPT><<<mm, BT>>>(f);
            cur ^= 1;
        }
        gsync();
        g_lastfree.assign(mh.end() - std::min<size_t>(mh.size(), 2 * NG), mh.end());
        std::swap(f.min, f.mout);
    }
    st.pass = now() - t1;
    double t2 = now();
    unsigned long long sv[2];
    CK(cudaMemcpy(sv, f.stat, 16, cudaMemcpyDeviceToHost));
    st.miss = sv[0];
    st.steal = sv[1];
    CK(cudaMemcpy(mh.data(), f.min, 4ull * L, cudaMemcpyDeviceToHost));  // most common shift
    std::vector<std::pair<int32_t, uint32_t>> cv;
    {
        std::vector<int32_t> dv(L);
        for (uint32_t j = 0; j < L; j++)
            dv[j] = (int32_t)mh[j] - (int32_t)j;
        std::sort(dv.begin(), dv.end());
        int32_t best = 0;
        uint32_t bc = 0;
        for (uint32_t i = 0; i < L;) {
            uint32_t k = i;
            while (k < L && dv[k] == dv[i])
                k++;
            if (k - i > bc && dv[i] >= 0 && dv[i] + (int64_t)L <= P) {
                bc = k - i;
                best = dv[i];
            }
            i = k;
        }
        int32_t delta = best;
        std::vector<uint32_t> occ(P, EMPTY);
        for (uint32_t j = 0; j < L; j++)
            occ[mh[j]] = j;
        uint32_t *do_ = f.mout;
        CK(cudaMemcpy(do_, occ.data(), 4ull * P, cudaMemcpyHostToDevice));
        int SL = (int)((C + SIP - 1) / SIP);
        uint64_t ntk = (uint64_t)P * SL;
        uint32_t *s2 = (uint32_t *)A((ntk / 16 + 2) * 4);
        unsigned long long *cu = (unsigned long long *)A(16);
        CK(cudaMemset(cu, 0, 16));
        pstate<<<1024, 256>>>(s2, do_, P, SL, delta);
        pfix<<<2048, BT>>>(slab, C, do_, s2, ntk, SL, delta, cu, cu + 1);
        gsync();
        unsigned long long mvv;
        CK(cudaMemcpy(&mvv, cu + 1, 8, cudaMemcpyDeviceToHost));
        st.moved = mvv;
        st.fix = now() - t2;
        st.total = now() - t0;
        for (void *p : fr)
            dfree(p);
        st.extra += (size_t)(P - L) * C * 4;
        return slab + (uint64_t)delta * C;
    }
}
}  // namespace plan
}  // namespace ip
