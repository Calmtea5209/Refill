// Near-in-place stable LSD radix sort for GPUs ("load-before-wait" chunk recycling).
// Extra device memory: 2R-1 chunks (+1 for a partial last chunk) per channel, about 16 bytes of metadata per chunk,
// restore state, and a look-back table of fixed size.
#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>
// every word that blocks use to synchronize: cuda::atomic_ref, relaxed, device scope; ordering comes from the fences.
namespace ip {
template <class U> __device__ __forceinline__ U ald(const U *p) {
    return cuda::atomic_ref<U, cuda::thread_scope_device>(*const_cast<U *>(p)).load(cuda::memory_order_relaxed);
}
template <class U> __device__ __forceinline__ void ast(U *p, U v) {
    cuda::atomic_ref<U, cuda::thread_scope_device>(*p).store(v, cuda::memory_order_relaxed);
}
}  // namespace ip
#include <cub/cub.cuh>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)
namespace ip {
constexpr uint32_t EMPTY = 0xffffffffu;
#ifdef EXP  // watchdog: lets the slack experiments detect a real deadlock instead of hanging the GPU
__device__ unsigned int g_abort;
#define SPIN(cond)                                      \
    do {                                                \
        unsigned it_ = 0;                               \
        while (cond) {                                  \
            if ((++it_ & 0xfff) == 0) {                 \
                if (*(volatile unsigned *)&g_abort)     \
                    break;                              \
                if (it_ > (1u << 24)) {                 \
                    *(volatile unsigned *)&g_abort = 1; \
                    break;                              \
                }                                       \
            }                                           \
        }                                               \
    } while (0)
#elif defined( \
    WDFLAG)  // watchdog that only reports: after 2^24 spins it raises a flag the host can poll, and keeps waiting
__device__ unsigned int g_stall;
#define SPIN(cond)                                  \
    do {                                            \
        unsigned it_ = 0;                           \
        while (cond) {                              \
            if (++it_ == (1u << 24))                \
                *(volatile unsigned *)&g_stall = 1; \
        }                                           \
    } while (0)
#else
#define SPIN(cond)   \
    do {             \
        while (cond) \
            ;        \
    } while (0)
#endif
constexpr int R = 256, BT = 256;
#ifdef TRACE  // records when each physical chunk is released and taken (used for the memory-over-time figure)
struct TraceEv {
    unsigned p, kind;
    unsigned long long t;
};
__device__ TraceEv *g_tr;
__device__ unsigned g_trn;
__device__ __forceinline__ void trace(unsigned p, unsigned kind) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    unsigned i = atomicAdd(&g_trn, 1u);
    g_tr[i] = TraceEv{p, kind, t};
}
#else
#define trace(p, k) \
    do {            \
    } while (0)
#endif
// Memory ordering follows the PTX model.  fence.acq_rel before a relaxed atomic/volatile write is a release pattern; a
// relaxed read followed by fence.acq_rel is an acquire pattern.  -DNO_FENCE removes the hand-over fences (ablation
// only: not correct under the model).
#ifdef NO_FENCE
#define HFENCE() \
    do {         \
    } while (0)
// acquire-release fence (PTX fence.acq_rel.gpu) instead of __threadfence (membar.gl = fence.sc.gpu); timing comparison
// only
#elif defined(FENCE_AR)
#define HFENCE()                                         \
    do {                                                 \
        asm volatile("fence.acq_rel.gpu;" ::: "memory"); \
    } while (0)
#else
#define HFENCE() __threadfence()
#endif
// REL_POS 0: release before look-back, 1: after look-back (both before any wait for memory), 2: right after the loads
// (ablation)
#ifndef REL_POS
#define REL_POS 0
#endif
struct none {};

// One recyclable array. mode INPLACE: chunked; otherwise plain in/out pointers.
template <class T> struct Chan {
    T *user, *spare;
    uint32_t N0;  // phys id<N0 -> user chunk, else spare chunk
    uint32_t *min, *mout;
    int *rem;
    uint32_t *ring, *head, *tail;
    uint32_t ringN;
    T *in, *out;  // out-of-place mode
};
template <class T, int S> __device__ __forceinline__ T *paddr(const Chan<T> &c, uint32_t p) {
#ifdef EXP
    if (p == EMPTY)
        p = 0;
#endif
    return p < c.N0 ? c.user + ((uint64_t)p << S) : c.spare + ((uint64_t)(p - c.N0) << S);
}
template <bool F = true, class T> __device__ __forceinline__ uint32_t pop(const Chan<T> &c) {
    uint32_t t = atomicAdd(c.head, 1u) % c.ringN, v;
    uint32_t *s = c.ring + t;
    SPIN((v = ald(s)) == EMPTY);
#ifdef EXP
    if (v == EMPTY)
        return 0;
#endif
    ast(s, EMPTY);
    if (F)
        HFENCE();
    trace(v, 1);
    return v;
}
template <class T> __device__ __forceinline__ void push(const Chan<T> &c, uint32_t p) {
    HFENCE();
    uint32_t t = atomicAdd(c.tail, 1u) % c.ringN;
    trace(p, 0);
    ast(c.ring + t, p);
}

struct Cfg {
    uint64_t n;
    uint64_t first;
    uint32_t ntiles;
    int bit;
    uint32_t *ticket;
    uint32_t *lb;
    const uint64_t *binsIn;
    uint64_t *binsOut;
};

#ifdef PROFILE  // cycles spent by thread 0 of every tile in each step, and the largest number of tiles resident at once
__device__ unsigned long long g_prof[10];
__device__ int g_live, g_maxlive;
#define PT(i)                                                        \
    do {                                                             \
        if (threadIdx.x == 0) {                                      \
            long long t_ = clock64();                                \
            atomicAdd(g_prof + (i), (unsigned long long)(t_ - tp_)); \
            tp_ = t_;                                                \
        }                                                            \
    } while (0)
#define PBEGIN()                            \
    long long tp_ = clock64();              \
    if (threadIdx.x == 0) {                 \
        int l_ = atomicAdd(&g_live, 1) + 1; \
        atomicMax(&g_maxlive, l_);          \
    }
#define PEND()            \
    if (threadIdx.x == 0) \
    atomicSub(&g_live, 1)
#else
#define PT(i) \
    do {      \
    } while (0)
#define PBEGIN() \
    do {         \
    } while (0)
#define PEND() \
    do {       \
    } while (0)
#endif
// MODE 3 (ablation): chunk maps are used for input and output but nothing is recycled (second buffer, maps filled in
// advance)
// S = log2(items per chunk), IPT = items per thread, MODE: 0 out-of-place, 1 in-place recycling (load-before-wait), 2
// in-place but release only after write
// LOOP: blocks are persistent workers (used to control the degree of parallelism)
template <class K, class V, int S, int IPT, int MODE, bool LOOP = false>
__global__ void __launch_bounds__(BT) pass(Chan<K> ck, Chan<V> cv, Cfg f) {
    constexpr int T = BT * IPT;
    constexpr bool KV = !std::is_same_v<V, none>;
    constexpr uint32_t CM = (1u << S) - 1;
    static_assert(MODE == 0 || T <= (1 << S));
    using Rank =
        cub::BlockRadixRankMatchEarlyCounts<BT, 8, false, cub::BLOCK_SCAN_RAKING_MEMOIZE, cub::WARP_MATCH_ATOMIC_OR, 1>;
    struct Sh {
        union {
            K k[T];
            char v[KV ? sizeof(std::conditional_t<KV, V, int>) * T : 1];
            typename Rank::TempStorage r;
        };
        union {
            struct {
                uint32_t lo[R], p0[R], p1[R];
            };
            uint64_t go[R];
            uint32_t tid;
        };
    };
    __shared__ cub::Uninitialized<Sh> raw;
    Sh &s = raw.Alias();
    PBEGIN();
    do {
        __syncthreads();
        if (threadIdx.x == 0)
            s.tid = atomicAdd(f.ticket, 1u);
        __syncthreads();
        const uint32_t tid = s.tid;
        __syncthreads();
        if constexpr (LOOP)
            if (tid >= f.ntiles)
                return;
        const uint64_t off = f.first + (uint64_t)tid * T;
        const int items = off + T <= f.n ? T : (int)(f.n - off);
        const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
        const int wbase = warp * 32 * IPT + lane;
        // ---- load (warp-striped). The only read of this input range; released immediately afterwards.
        K key[IPT];
        const uint32_t c0 = (uint32_t)(off >> S), o0 = (uint32_t)(off & CM);
        const int sw = (int)((1u << S) - o0);  // items before chunk switch
        if constexpr (MODE) {
            const K *a = paddr<K, S>(ck, ck.min[c0]) + o0;
            const K *b = (sw < items) ? paddr<K, S>(ck, ck.min[c0 + 1]) - sw : a;
            for (int u = 0; u < IPT; u++) {
                int i = wbase + u * 32;
                key[u] = i < items ? (i < sw ? a[i] : b[i]) : (K) ~(K)0;
            }
        } else {
            const K *a = ck.in + off;
            for (int u = 0; u < IPT; u++) {
                int i = wbase + u * 32;
                key[u] = i < items ? a[i] : (K) ~(K)0;
            }
        }
        // Executed by thread 0 after a block-wide barrier that follows all loads of the tile: barrier + fence + RMW is
        // a release pattern for every thread's loads.
        // The thread that takes a counter to zero has read every earlier decrement (RMW chain); push() starts with a
        // fence, which completes the acquire pattern.
        auto release = [&](auto &c) {
            HFENCE();
            int m = items < sw ? items : sw;
            if (atomicSub(c.rem + c0, m) == m)
                push(c, c.min[c0]);
            if (items > sw) {
                m = items - sw;
                if (atomicSub(c.rem + c0 + 1, m) == m)
                    push(c, c.min[c0 + 1]);
            }
        };
        if constexpr (MODE == 1 && REL_POS == 2) {
            __syncthreads();
            if (threadIdx.x == 0)
                release(ck);
        }  // ablation: give the chunks back right after the loads
        // ---- rank; counts are published early for look-back
        int rank[IPT], excl[1];
        int cnt[1];
        struct CB {
            int *cnt;
            Cfg *f;
            uint32_t tid;
            __device__ __forceinline__ void operator()(int (&b)[1]) {
                cnt[0] = b[0];
                uint32_t *l = f->lb + (uint64_t)tid * R + threadIdx.x;
                ast(l, (uint32_t)b[0] | 0x40000000u);
            }
        } cb{cnt, &f, tid};
        cub::BFEDigitExtractor<K> de(f.bit, 8);
        PT(0);
        Rank(s.r).RankKeys(key, rank, de, excl, cb);
        __syncthreads();
        for (int u = 0; u < IPT; u++)
            s.k[rank[u]] = key[u];
        PT(1);
        if constexpr (MODE == 1 && REL_POS == 0) {
            if (threadIdx.x == 0)
                release(ck);
        }
        PT(2);
        // ---- look-back (one bin per thread)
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
        // padded keys (only in the very last tile) fall into bin 255 of that digit; they are excluded from counts below
        ast(f.lb + (uint64_t)tid * R + b, (uint32_t)((sum + cnt[0]) | 0x80000000u));
        int real = cnt[0];
        if (items < T && b == R - 1)
            real -= (T - items);
        PT(3);
        const uint64_t g = f.binsIn[b] + sum;  // logical global start for this bin
        if (tid + 1 == f.ntiles)
            f.binsOut[b] = g + real;
        if constexpr (MODE == 1 && REL_POS == 1) {
            if (threadIdx.x == 0)
                release(ck);
        }  // still before anything that waits for memory
#ifdef DELAY  // experiment: an unlucky schedule in which the first tile of a pass is slow before it opens its chunks
        if (tid == 0 && f.first == 0) {
            long long t0_ = clock64();
            while (clock64() - t0_ < (long long)DELAY)
                ;
        }
#endif
        // ---- resolve output chunks
        auto open = [&](auto &c, uint32_t &P0, uint32_t &P1) {
            P0 = P1 = EMPTY;
            if (real <= 0)
                return;
            uint32_t lc = (uint32_t)(g >> S), hc = (uint32_t)((g + real - 1) >> S);
            uint32_t own = (g & CM) == 0 ? lc : lc + 1;  // chunk whose first slot lies in our range (if any)
            if (MODE != 3 && own <= hc) {
                uint32_t *m = c.mout + own;
                if (ald(m) == EMPTY) {
#ifdef ONEFENCE
                    uint32_t p = pop<false>(c);
                    HFENCE();
                    ast(m, p);  // one fence: acquire the slot and release the map
#else
                    uint32_t p = pop(c);
                    HFENCE();
                    ast(m, p);
#endif
                }
            }
            uint32_t *m = c.mout + lc;
            SPIN((P0 = ald(m)) == EMPTY);
            if (hc != lc)
                P1 = ald(c.mout + hc);
            HFENCE();
        };  // acquire: the chunk may have been opened by another tile
        __syncthreads();
        // NOTE: s.k is live; offsets live in the other union
        if constexpr (MODE) {
            uint32_t P0, P1;
            s.lo[b] = (uint32_t)(g & CM) - (uint32_t)excl[0];
            open(ck, P0, P1);
            s.p0[b] = P0;
            s.p1[b] = P1;
        } else
            s.go[b] = g - (uint64_t)(int64_t)excl[0];
        __syncthreads();
        PT(4);
        auto scatter = [&](auto *sh, auto *out, auto &c, const uint8_t *dg) {
            using X = std::remove_reference_t<decltype(*out)>;
            if (sizeof(X) == 4 && items == T && dg == nullptr) {  // aligned warp writes
                const int per = T / (BT / 32);
                int o = warp * per, e = o + per;
                while (o < e) {
                    int n = e - o < 32 ? e - o : 32;
                    int i = o + (lane < n ? lane : n - 1);
                    K k = ((K *)sh)[i];
                    uint32_t d = (uint32_t)(k >> f.bit) & 255u;
                    uint32_t x;
                    X *dst;
                    if constexpr (MODE) {
                        x = i + s.lo[d];
                        dst = paddr<X, S>(c, x < (1u << S) ? s.p0[d] : s.p1[d]) + (x & CM);
                    } else {
                        uint64_t gx = i + s.go[d];
                        x = (uint32_t)gx;
                        dst = out + gx;
                    }
                    int w = n;
                    if (n == 32) {
                        int l = 0;
                        if (lane == 31)
                            l = 32 - (int)((x + 1) & 7);
                        w = __shfl_sync(~0u, l, 31);
                        if (w <= 0)
                            w = 32;
                    }
                    if (lane < w)
                        *dst = (X)sh[i];
                    o += w;
                }
            } else
                for (int u = 0; u < IPT; u++) {
                    int i = threadIdx.x + u * BT;
                    if (i < items) {
                        uint32_t d = dg ? dg[u] : (uint32_t)(((K *)sh)[i] >> f.bit) & 255u;
                        if constexpr (MODE) {
                            uint32_t x = i + s.lo[d];
                            paddr<X, S>(c, x < (1u << S) ? s.p0[d] : s.p1[d])[x & CM] = sh[i];
                        } else
                            out[i + s.go[d]] = sh[i];
                    }
                }
        };
        scatter(s.k, ck.out, ck, (const uint8_t *)nullptr);
        if constexpr (MODE == 2) {
            __syncthreads();
            if (threadIdx.x == 0)
                release(ck);
        }
        if constexpr (KV) {
            uint8_t dg[IPT];
            for (int u = 0; u < IPT; u++)
                dg[u] = (uint8_t)((s.k[threadIdx.x + u * BT] >> f.bit) & 255u);
            V val[IPT];
            if constexpr (MODE) {
                const V *a = paddr<V, S>(cv, cv.min[c0]) + o0;
                const V *bb = (sw < items) ? paddr<V, S>(cv, cv.min[c0 + 1]) - sw : a;
                for (int u = 0; u < IPT; u++) {
                    int i = wbase + u * 32;
                    if (i < items)
                        val[u] = i < sw ? a[i] : bb[i];
                }
            } else {
                const V *a = cv.in + off;
                for (int u = 0; u < IPT; u++) {
                    int i = wbase + u * 32;
                    if (i < items)
                        val[u] = a[i];
                }
            }
            __syncthreads();
            V *sv = (V *)s.v;
            for (int u = 0; u < IPT; u++)
                if (wbase + u * 32 < items)
                    sv[rank[u]] = val[u];
            if constexpr (MODE == 1 || MODE == 2) {
                __syncthreads();
                if (threadIdx.x == 0)
                    release(cv);
            }
            if constexpr (MODE) {
                uint32_t P0, P1;
                open(cv, P0, P1);
                s.p0[b] = P0;
                s.p1[b] = P1;
            }
            __syncthreads();
            scatter(sv, cv.out, cv, dg);
        }
        __syncthreads();
        PT(5);
    } while (LOOP);
    PEND();
}

template <class K, int DIG, int S, int MODE> __global__ void hist(Chan<K> c, uint64_t n, uint64_t *h, uint64_t *cur) {
    constexpr int PER = 1 << 14;  // keys per grab, must divide chunk
    __shared__ uint32_t sh[DIG][R];
    for (int d = 0; d < DIG; d++)
        sh[d][threadIdx.x] = 0;
    __shared__ uint64_t at;
    __syncthreads();
    uint64_t done = 0;
    while (1) {
        __syncthreads();
        if (threadIdx.x == 0)
            at = atomicAdd((unsigned long long *)cur, (unsigned long long)PER);
        __syncthreads();
        uint64_t a = at;
        __syncthreads();
        if (a >= n)
            break;
        const K *p;
        if constexpr (MODE)
            p = paddr<K, S>(c, c.min[a >> S]) + (a & ((1u << S) - 1));
        else
            p = c.in + a;
        for (int i = threadIdx.x; i < PER; i += BT)
            if (a + i < n) {
                K k = p[i];
                for (int d = 0; d < DIG; d++)
                    atomicAdd(&sh[d][(k >> (8 * d)) & 255], 1u);
            }
        done += PER;
        if (done >= (1ull << 31) - PER) {
            __syncthreads();
            for (int d = 0; d < DIG; d++) {
                atomicAdd((unsigned long long *)h + d * R + threadIdx.x, (unsigned long long)sh[d][threadIdx.x]);
                sh[d][threadIdx.x] = 0;
            }
            done = 0;
            __syncthreads();
        }
    }
    __syncthreads();
    for (int d = 0; d < DIG; d++)
        if (sh[d][threadIdx.x])
            atomicAdd((unsigned long long *)h + d * R + threadIdx.x, (unsigned long long)sh[d][threadIdx.x]);
}
// pass prologue: rem[] init, preopen the chunk holding each bucket start
template <class T, int S> __global__ void prologue(Chan<T> c, uint32_t L, uint64_t n) {
    for (uint32_t i = threadIdx.x + blockIdx.x * blockDim.x; i < L; i += gridDim.x * blockDim.x) {
        c.mout[i] = EMPTY;
        uint64_t e = ((uint64_t)i + 1) << S;
        c.rem[i] = (int)(e <= n ? (1u << S) : n - ((uint64_t)i << S));
    }
}
template <class T, int S>
__global__ void preopen(Chan<T> c, const uint64_t *bins, uint64_t n) {  // one block of R threads; bins holds R starts
    __shared__ uint32_t ch[R];
    const int b = threadIdx.x;
    const uint64_t s = bins[b], e = b + 1 < R ? bins[b + 1] : n;
    ch[b] = e > s ? (uint32_t)(s >> S) : EMPTY;
    __syncthreads();
    if (ch[b] != EMPTY) {
        bool first = true;
        for (int q = 0; q < b; q++)
            if (ch[q] == ch[b]) {
                first = false;
                break;
            }
        if (first)
            c.mout[ch[b]] = pop(c);
    }
}
// ---- in-place chunk permutation with on-chip cycle following ("load-before-wait" again) ----
// occ[p]=logical chunk currently at physical p (EMPTY if none). dest(j)=j for j<N0 (its home), tail chunk -> phys N0.
// st[p*SL+q]: 0 = data still there and unclaimed, 1 = claimed (being loaded), 2 = vacated / free / already home.
template <class T, int S>
__global__ void permInit(Chan<T> c, uint32_t L, uint32_t P, uint32_t *occ, uint8_t *, int phase) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (phase == 0) {
        for (; i < P; i += gridDim.x * blockDim.x)
            occ[i] = EMPTY;
    } else
        for (; i < L; i += gridDim.x * blockDim.x)
            occ[c.min[i]] = i;
}
// st holds two bits per slice: bit 0 = claimed, bit 1 = vacated.  Free homes and chunks that are already home start
// with both bits set.
__global__ void permState(uint32_t *st, const uint32_t *occ, uint32_t P, int SL, unsigned long long *moved) {
    unsigned long long m = 0;
    const uint64_t W = ((uint64_t)P * SL + 15) / 16;
    for (uint64_t w = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; w < W; w += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t v = 0;
        for (int k = 0; k < 16; k++) {
            uint64_t x = w * 16 + k;
            uint32_t p = (uint32_t)(x / SL);
            bool f = p >= P || occ[p] == EMPTY || occ[p] == p;
            if (f)
                v |= 3u << (k * 2);
            else if (x % SL == 0)
                m++;
        }
        st[w] = v;
    }
    if (m)
        atomicAdd(moved, m);
}
template <class T, int S, int IPT>
__global__ __launch_bounds__(BT) void permRun(Chan<T> c, const uint32_t *occ, uint32_t *st, uint64_t ntk,
                                              unsigned long long *cur) {
    constexpr int SI = BT * IPT, SL = (1 << S) / SI;
    static_assert(SI * SL == (1 << S));
    __shared__ unsigned long long g;
    __shared__ uint32_t won;
    auto claim = [&](uint64_t x) {
        uint32_t b = 1u << ((x & 15) * 2);
        return !(atomicOr(st + (x >> 4), b) & b);
    };
    auto vacate = [&](uint64_t x) {
        __threadfence();
        atomicOr(st + (x >> 4), 2u << ((x & 15) * 2));
    };  // release pattern: fence + RMW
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
        if (t >= ntk)
            return;
        uint32_t p = (uint32_t)(t / SL);
        const int q = (int)(t % SL);
        const uint64_t so = (uint64_t)q * SI + threadIdx.x;
        T hold[IPT], tmp[IPT];
        {
            const T *a = paddr<T, S>(c, p) + so;
            for (int u = 0; u < IPT; u++)
                hold[u] = a[u * BT];
        }
        __syncthreads();
        if (threadIdx.x == 0)
            vacate(t);  // load before wait: the contents are on the chip
        while (1) {
            const uint32_t j = occ[p];
            const uint32_t d = j < c.N0 ? j : c.N0;
            const uint64_t ds = (uint64_t)d * SL + q;
            if (threadIdx.x == 0)
                won = claim(ds);
            __syncthreads();
            const bool w = won;
            __syncthreads();
            T *a = paddr<T, S>(c, d) + so;
            if (w) {
                for (int u = 0; u < IPT; u++)
                    tmp[u] = a[u * BT];
            }  // we claimed the occupant, nobody else touches it
            else {
                uint32_t *f = st + (ds >> 4);
                const uint32_t vb = 2u << ((ds & 15) * 2);
                while (!(ald(f) & vb))
                    ;
                __threadfence();
            }  // acquire pattern
            for (int u = 0; u < IPT; u++)
                a[u * BT] = hold[u];  // same thread loaded a[u*BT] above when w
            if (!w)
                break;
            for (int u = 0; u < IPT; u++)
                hold[u] = tmp[u];
            __syncthreads();
            p = d;
        }
    }
}
}  // namespace ip
