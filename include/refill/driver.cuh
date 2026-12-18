// Host side of Refill: workspace, chunk channels, the passes and ip::sort (see examples/sort_keys.cu).
#pragma once
#include "ipsort.cuh"
#include <chrono>
#include <algorithm>
namespace ip {
static const uint64_t *g_prehist =
    nullptr;                     // bucket starts of all digits, if the caller has them already (4-byte keys)
static int g_portion_log2 = 28;  // keys per kernel launch; fixes the size of the look-back table
static inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void gsync() {
    CK(cudaStreamSynchronize(0));
}
// Optional pre-allocated workspace (same two-phase convention as CUB: query size, allocate, run). Without it, plain
// cudaMalloc is used.
struct Arena {
    char *base = nullptr;
    size_t cap = 0, off = 0;
    bool in(void *p) { return base && (char *)p >= base && (char *)p < base + cap; }
};
static Arena g_arena;
template <class T> T *dalloc(size_t n, size_t &acct) {
    size_t b = std::max<size_t>(1, n) * sizeof(T);
    acct += n * sizeof(T);
    if (g_arena.base) {
        size_t a = (b + 511) / 512 * 512;
        if (g_arena.off + a > g_arena.cap) {
            fprintf(stderr, "arena too small\n");
            exit(1);
        }
        void *p = g_arena.base + g_arena.off;
        g_arena.off += a;
        return (T *)p;
    }
    void *p;
    CK(cudaMalloc(&p, b));
    return (T *)p;
}
static void dfree(void *p) {
    if (!g_arena.in(p))
        CK(cudaFree(p));
}
static void reserve(size_t b) {
    void *p;
    CK(cudaMalloc(&p, b));
    g_arena.base = (char *)p;
    g_arena.cap = b;
    g_arena.off = 0;
}
static void unreserve() {
    if (g_arena.base)
        CK(cudaFree(g_arena.base));
    g_arena = Arena();
}
struct Stats {
    size_t extra = 0, b_spare = 0, b_maps = 0, b_lb = 0, b_misc = 0;
    double t_hist = 0, t_pass = 0, t_perm = 0;
    uint64_t moved = 0;
    uint32_t nstart = 0;
    size_t permextra = 0;
    double total = 0;
};

template <class T, int S> struct ChanHost {
    Chan<T> c;
    uint32_t L, N0, NS;
    uint64_t n;
    std::vector<void *> fr;
    void init(T *user, uint64_t n_, int slack, size_t &acct) {
        n = n_;
        N0 = n >> S;
        L = (n + ((1ull << S) - 1)) >> S;
        NS = slack + (L - N0);
        uint32_t P = N0 + NS;
        auto A = [&](auto *tag, size_t k) {
            using U = std::remove_pointer_t<decltype(tag)>;
            U *p = dalloc<U>(k, acct);
            fr.push_back(p);
            return p;
        };
        c.user = user;
        c.N0 = N0;
        c.spare = A((T *)0, (size_t)NS << S);
        c.min = A((uint32_t *)0, P);
        c.mout = A((uint32_t *)0, P);
        c.rem = A((int *)0, L);
        c.ring = A((uint32_t *)0, P);
        c.head = A((uint32_t *)0, 1);
        c.tail = A((uint32_t *)0, 1);
        c.ringN = P;
        std::vector<uint32_t> m(L), r(P, EMPTY);
        for (uint32_t i = 0; i < L; i++)
            m[i] = i;  // tail logical chunk -> first spare id (=N0)
        uint32_t t = 0;
        for (uint32_t p = L; p < P; p++)
            r[t++] = p;
        CK(cudaMemcpy(c.min, m.data(), 4ull * L, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(c.ring, r.data(), 4ull * P, cudaMemcpyHostToDevice));
        uint32_t z = 0;
        CK(cudaMemcpy(c.head, &z, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(c.tail, &t, 4, cudaMemcpyHostToDevice));
        if (L > N0)
            CK(cudaMemcpy(c.spare, user + ((uint64_t)N0 << S), (n - ((uint64_t)N0 << S)) * sizeof(T),
                          cudaMemcpyDeviceToDevice));
    }
    void begin(const uint64_t *bins) {
        prologue<T, S><<<std::min<uint32_t>(1024, (L + 255) / 256), 256>>>(c, L, n);
        preopen<T, S><<<1, R>>>(c, bins, n);
    }
    void end() { std::swap(c.min, c.mout); }
    // MODE 3: spare area is a full second buffer; maps are simply the two halves
    void init3(T *user, T *alt, uint64_t n_, size_t &acct) {
        n = n_;
        N0 = n >> S;
        L = N0;
        NS = L;
        c.user = user;
        c.N0 = N0;
        c.spare = alt;
        auto A = [&](size_t k) {
            uint32_t *p = dalloc<uint32_t>(k, acct);
            fr.push_back(p);
            return p;
        };
        c.min = A(L);
        c.mout = A(L);
        std::vector<uint32_t> m(L);
        for (uint32_t i = 0; i < L; i++)
            m[i] = i;
        CK(cudaMemcpy(c.min, m.data(), 4ull * L, cudaMemcpyHostToDevice));
        for (uint32_t i = 0; i < L; i++)
            m[i] = N0 + i;
        CK(cudaMemcpy(c.mout, m.data(), 4ull * L, cudaMemcpyHostToDevice));
    }
    void contiguous(Stats &st) {
        constexpr int IPT = sizeof(T) == 8 ? 8 : 16;
        constexpr int SI = BT * IPT, SL = (1 << S) >= SI ? (1 << S) / SI : 1;
        static_assert((1 << S) % SI == 0);
        const uint32_t P = N0 + NS;
        const uint64_t ntk = (uint64_t)P * SL;
        // occ reuses the (now idle) second map; the state needs two bits per slice
        uint32_t *occ = c.mout, *s;
        unsigned long long *ct;
        size_t z = 0;
        s = dalloc<uint32_t>(ntk / 16 + 1, z);
        ct = dalloc<unsigned long long>(2, z);
        CK(cudaMemset(ct, 0, 16));
        st.permextra = z;
        const uint32_t B = std::min<uint32_t>(1024, (P + 255) / 256);
        permInit<T, S><<<B, 256>>>(c, L, P, occ, nullptr, 0);
        permInit<T, S><<<B, 256>>>(c, L, P, occ, nullptr, 1);
        permState<<<B, 256>>>(s, occ, P, SL, ct + 1);
        permRun<T, S, IPT><<<2048, BT>>>(c, occ, s, ntk, ct);
        gsync();
        unsigned long long mv;
        CK(cudaMemcpy(&mv, ct + 1, 8, cudaMemcpyDeviceToHost));
        st.moved += mv;
        if (L > N0)
            CK(cudaMemcpy(c.user + ((uint64_t)N0 << S), c.spare, (n - ((uint64_t)N0 << S)) * sizeof(T),
                          cudaMemcpyDeviceToDevice));
        dfree(s);
        dfree(ct);
    }
    T *paddrH(uint32_t p) { return p < N0 ? c.user + ((uint64_t)p << S) : c.spare + ((uint64_t)(p - N0) << S); }
    void free() {
        for (void *p : fr)
            dfree(p);
        fr.clear();
    }
};

// Sort keys (and values). MODE 1: near in place, contiguous result. MODE 0: same kernel with a second buffer (result
// copied pointer returned)
template <class K, class V, int S, int IPT, int MODE, bool LOOP = false>
Stats sort(K *&keys, V *&vals, K *kalt, V *valt, uint64_t n, bool contiguous = true, int slackR = 2 * R - 1,
           int digits = sizeof(K), uint32_t workers = 0, ChanHost<K, S> *KeepK = nullptr,
           ChanHost<std::conditional_t<std::is_same_v<V, none>, uint32_t, V>, S> *KeepV = nullptr) {
    constexpr int T = BT * IPT;
    constexpr bool KV = !std::is_same_v<V, none>;
    constexpr int DIG = sizeof(K);
    using VV = std::conditional_t<KV, V, uint32_t>;
    Stats st;
    g_arena.off = 0;
    double t0 = now();
    ChanHost<K, S> k;
    ChanHost<VV, S> v;
    std::vector<void *> fr;
    auto A = [&](size_t b) {
        size_t z = 0;
        void *p = dalloc<char>(b, z);
        st.extra += b;
        fr.push_back(p);
        return p;
    };
    if constexpr (MODE == 3) {
        k.init3(keys, kalt, n, st.extra);
    } else if constexpr (MODE) {
        k.init(keys, n, slackR, st.extra);
        if (KV)
            v.init((VV *)vals, n, slackR, st.extra);
    }
    if constexpr (MODE) {
        st.b_spare = ((size_t)k.NS << S) * sizeof(K) + (KV ? ((size_t)v.NS << S) * sizeof(VV) : 0);
        st.b_maps = st.extra - st.b_spare;
    } else {
        k.c.in = keys;
        k.c.out = kalt;
        v.c.in = (VV *)vals;
        v.c.out = (VV *)valt;
    }
    uint64_t *h = (uint64_t *)A(8 * (DIG * R + 1));
    CK(cudaMemset(h, 0, 8 * (DIG * R + 1)));
    std::vector<uint64_t> hh(DIG * R);
    if (g_prehist && DIG == 4) {
        hh.assign(g_prehist, g_prehist + DIG * R);
    } else {
        hist<K, DIG, S, MODE><<<1024, BT>>>(k.c, n, h, h + DIG * R);
        gsync();
        CK(cudaMemcpy(hh.data(), h, 8 * DIG * R, cudaMemcpyDeviceToHost));
        for (int d = 0; d < DIG; d++) {
            uint64_t s = 0;
            for (int b = 0; b < R; b++) {
                uint64_t c = hh[d * R + b];
                hh[d * R + b] = s;
                s += c;
            }
            if (s != n) {
                fprintf(stderr, "hist mismatch %lu %lu\n", s, n);
                exit(1);
            }
        }
    }
    CK(cudaMemcpy(h, hh.data(), 8 * DIG * R, cudaMemcpyHostToDevice));
    st.t_hist = now() - t0;
    double t1 = now();
    if (g_portion_log2 > 29) {
        fprintf(stderr, "launch too large for 30-bit counts\n");
        exit(1);
    }
    const uint64_t portion = std::max<uint64_t>(1, (1ull << g_portion_log2) / T);
    uint64_t tiles = (n + T - 1) / T;
    uint64_t pt = std::min(portion, tiles);
    uint32_t *lb = (uint32_t *)A(4ull * pt * R);
    st.b_lb = 4ull * pt * R;
    uint32_t *tick = (uint32_t *)A(4);
    uint64_t *bt = (uint64_t *)A(8 * R * 2);
    for (int d = 0; d < digits; d++) {
        {
            int nz = 0;
            for (int b = 0; b < R; b++)
                if ((b + 1 < R ? hh[d * R + b + 1] : n) > hh[d * R + b])
                    nz++;
            if (nz <= 1 && !LOOP)
                continue;
        }  // all keys share this digit: the pass would not move anything
        if constexpr (MODE != 3 && MODE != 0) {
            k.begin(h + d * R);
            if (KV)
                v.begin(h + d * R);
        }
        int cur = 0;
        CK(cudaMemcpyAsync(bt, h + d * R, 8 * R, cudaMemcpyDeviceToDevice, 0));
        for (uint64_t a = 0; a < tiles; a += portion) {
            uint32_t m = (uint32_t)std::min(portion, tiles - a);
            CK(cudaMemsetAsync(lb, 0, 4ull * m * R, 0));
            CK(cudaMemsetAsync(tick, 0, 4, 0));
            Cfg f{n, a * T, m, 8 * d, tick, lb, bt + cur * R, bt + (cur ^ 1) * R};
            pass<K, V, S, IPT, MODE, LOOP><<<LOOP ? workers : m, BT>>>(k.c, *(Chan<V> *)&v.c, f);
            cur ^= 1;
        }
#ifdef EXP
        gsync();
        {
            unsigned ab;
            CK(cudaMemcpyFromSymbol(&ab, g_abort, 4));
            if (ab) {
                k.free();
                v.free();
                for (void *p : fr)
                    dfree(p);
                return st;
            }
        }
#endif
        if constexpr (MODE) {
            k.end();
            if (KV)
                v.end();
        } else {
            std::swap(k.c.in, k.c.out);
            std::swap(v.c.in, v.c.out);
        }
    }
    gsync();
    st.t_pass = now() - t1;
    double t2 = now();
    if constexpr (MODE == 3) {
        k.free();
    } else if constexpr (MODE) {
        if (contiguous) {
            k.contiguous(st);
            size_t pe = st.permextra;
            if (KV) {
                v.contiguous(st);
                pe = std::max(pe, st.permextra);
            }
            st.extra += pe;
        }
        if (KeepK) {
            *KeepK = k;
            if (KV && KeepV)
                *KeepV = v;
        } else {
            k.free();
            v.free();
        }
    } else {
        keys = k.c.in;
        vals = (V *)v.c.in;
        st.extra += n * sizeof(K) + (KV ? n * sizeof(VV) : 0);
    }
    gsync();
    st.t_perm = now() - t2;
    for (void *p : fr)
        dfree(p);
    st.total = now() - t0;
    return st;
}
}  // namespace ip
