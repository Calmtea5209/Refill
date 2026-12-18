// usage: pool3 n slice_KB blocks dist digit_shift   (spare slices per block: $SPARE)
// pool2 with any number of new slices per bucket and tile (skewed keys), key distributions 0, 2 and 7 and a digit
// argument.
// Controlled comparison: the Refill pass with per-block ownership of free slices and open slices (as the threads of
// Typhoon, a CPU sort that recycles input memory, do; Section 5.2).
#include "driver.cuh"
using namespace ip;
typedef uint32_t K;
constexpr int IPT = 44, T = 256 * IPT;
template <int S>
__global__ __launch_bounds__(256) void ppool(const K *in, uint64_t n, uint64_t stripe, int sh, K *mem, uint32_t *stk,
                                             uint32_t cap, uint32_t spare, uint32_t *log, uint32_t *fail,
                                             uint32_t *fin) {
    constexpr uint32_t B = 1u << S, BM = B - 1;
    using Rank = cub::BlockRadixRankMatchEarlyCounts<256, 8, false, cub::BLOCK_SCAN_RAKING_MEMOIZE,
                                                     cub::WARP_MATCH_ATOMIC_OR, 1>;
    struct Sh {
        union {
            K k[T];
            typename Rank::TempStorage r;
        };
        struct {
            uint32_t lo[R], p0[R], p1[R], p2[R];
        };
    };
    __shared__ cub::Uninitialized<Sh> raw;
    Sh &s = raw.Alias();
    const int w = blockIdx.x, b = threadIdx.x, warp = b / 32, lane = b & 31;
    const uint64_t o = (uint64_t)w * stripe, e = min(o + stripe, n);
    uint32_t *st =
        stk +
        (uint64_t)w *
            // ring of free slices owned by this block: R open at start, then the slices of the stripe as they are read
            cap;
    uint32_t cur = st[b], f = 0, head = R,
             tail = 0;  // tail counts the pushed slices of the stripe (written below), head the popped ones
    uint32_t pushed = cap - 0;
    pushed = 0;
    const uint32_t init = spare;
    tail = init;
    for (uint64_t q = o; q < e; q += T) {
        const int items = (int)min((uint64_t)T, e - q);
        const int wbase = warp * 32 * IPT + lane;
        K key[IPT];
        for (int u = 0; u < IPT; u++) {
            int i = wbase + u * 32;
            key[u] = i < items ? in[q + i] : (K)~0u;
        }
        int rank[IPT], excl[1];
        uint32_t cn = 0;
        struct CB {
            uint32_t *c;
            __device__ __forceinline__ void operator()(int (&x)[1]) { *c = x[0]; }
        } cb{&cn};
        cub::BFEDigitExtractor<K> de(sh, 8);
        Rank(s.r).RankKeys(key, rank, de, excl, cb);
        __syncthreads();
        for (int u = 0; u < IPT; u++)
            s.k[rank[u]] = key[u];
        uint32_t real = cn;
        if (b == R - 1)
            real -= T - items;
        // slices of this stripe that are completely read can be reused by this block (load before wait, inside one
        // block)
        {
            uint32_t done = (uint32_t)((q + items - o) >> S), was = (uint32_t)((q - o) >> S);
            if (q + items == e)
                done = (uint32_t)((e - o) >> S);
            for (uint32_t z = was; z < done; z++)
                if ((z & 255) == (uint32_t)b)
                    st[(init + z) % cap] = (uint32_t)((o >> S) + z);
            __syncthreads();
            tail = init + done;
        }
        uint32_t nw = (f + real) >> S, off, tot;
        {
            uint32_t v = nw;
            for (int k = 1; k < 32; k *= 2) {
                uint32_t t = __shfl_up_sync(~0u, v, k);
                if (lane >= k)
                    v += t;
            }
            if (lane == 31)
                s.lo[warp] = v;
            __syncthreads();
            off = v - nw;
            tot = 0;
            for (int u = 0; u < 8; u++) {
                uint32_t c = s.lo[u];
                tot += c;
                if (u < warp)
                    off += c;
            }
        }
        __syncthreads();
        if (b == 0 && head + tot > tail)
            *fail = 2;
        for (uint32_t j = 0; j < nw; j++)
            log[((uint64_t)w * cap) + (head + off + j) % cap] =
                ((j ? st[(head + off + j - 1) % cap] : cur) << 8) | (uint32_t)b;
        s.lo[b] = f - (uint32_t)excl[0];
        s.p0[b] = cur;
        s.p1[b] = nw ? st[(head + off) % cap] : EMPTY;
        s.p2[b] = head + off;
        uint32_t nx = nw ? st[(head + off + nw - 1) % cap] : EMPTY;
        __syncthreads();
        head += tot;
        if (items == T) {
            const int per = T / 8;
            int a = warp * per, z = a + per;
            while (a < z) {
                int nn = z - a < 32 ? z - a : 32;
                int i = a + (lane < nn ? lane : nn - 1);
                K k = s.k[i];
                uint32_t d = (k >> sh) & 255, x = i + s.lo[d];
                K *dst = mem +
                         ((uint64_t)(x < B       ? s.p0[d]
                                     : x < 2 * B ? s.p1[d]
                                                 : st[(s.p2[d] + (x >> S) - 1) % cap])
                          << S) +
                         (x & BM);
                int ww = nn;
                if (nn == 32) {
                    int l = 0;
                    if (lane == 31)
                        l = 32 - (int)((x + 1) & 7);
                    ww = __shfl_sync(~0u, l, 31);
                    if (ww <= 0)
                        ww = 32;
                }
                if (lane < ww)
                    *dst = k;
                a += ww;
            }
        } else
            for (int u = 0; u < IPT; u++) {
                int i = b + u * 256;
                if (i < items) {
                    K k = s.k[i];
                    uint32_t d = (k >> sh) & 255, x = i + s.lo[d];
                    mem[((uint64_t)(x < B       ? s.p0[d]
                                    : x < 2 * B ? s.p1[d]
                                                : st[(s.p2[d] + (x >> S) - 1) % cap])
                         << S) +
                        (x & BM)] = k;
                }
            }
        __syncthreads();
        f = (f + real) & BM;
        if (nw)
            cur = nx;
        __syncthreads();
    }
    fin[((uint64_t)w * R + b) * 2] = cur;
    fin[((uint64_t)w * R + b) * 2 + 1] = f;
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
        if (dist == 2)
            k = (K)(r & mix(i * 31 + 7) & mix(i * 17 + 3) & mix(i * 13 + 1));
        if (dist == 7) {
            double u = ((r >> 11) + 1) * (1.0 / 9007199254740993.0);
            double z = 1.0 / u;
            k = z >= 4.2e9 ? ~0u : (K)z;
        }
        a[i] = k;
    }
}
__global__ void sumA(const K *a, uint64_t n, unsigned long long *o) {
    unsigned long long s = 0, h[2] = {0, 0};
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        s += a[i];
    atomicAdd(o, s);
}
template <int S>
__global__ void chk(const K *mem, int sh, const uint32_t *log, uint64_t nl, const uint32_t *fin, uint32_t Pu,
                    unsigned long long *o) {  // one block per log entry range
    unsigned long long s = 0, c = 0, bad = 0;
    const uint64_t j = blockIdx.x;
    for (uint64_t e = j; e < nl; e += gridDim.x) {
        uint32_t x = log[e];
        if (x == 0xffffffffu)
            continue;
        uint32_t d = x & 255, p = x >> 8;
        for (uint32_t i = threadIdx.x; i < (1u << S); i += blockDim.x) {
            K k = mem[((uint64_t)p << S) + i];
            s += k;
            c++;
            bad += ((k >> sh) & 255) != d;
        }
    }
    for (uint64_t e = j; e < (uint64_t)Pu * R; e += gridDim.x) {
        uint32_t p = fin[e * 2], f = fin[e * 2 + 1], d = (uint32_t)(e % R);
        for (uint32_t i = threadIdx.x; i < f; i += blockDim.x) {
            K k = mem[((uint64_t)p << S) + i];
            s += k;
            c++;
            bad += ((k >> sh) & 255) != d;
        }
    }
    atomicAdd(o, s);
    atomicAdd(o + 1, c);
    atomicAdd(o + 2, bad);
}
template <int S> int run(uint64_t n, uint32_t P, int dist, int sh) {
    uint64_t B = 1ull << S;
    uint64_t stripe = ((n + P - 1) / P + B - 1) / B * B;
    uint32_t Pu = (uint32_t)((n + stripe - 1) / stripe);
    uint64_t L = (stripe * Pu) >> S;
    const uint32_t SPARE = getenv("SPARE") ? atoi(getenv("SPARE")) : 2 * R;
    uint32_t cap = (uint32_t)((stripe >> S) + SPARE);
    uint64_t P2 = L + (uint64_t)Pu * SPARE;
    K *mem;
    if (cudaMalloc(&mem, P2 * B * 4)) {
        printf("pool3 slice %lu KB blocks %u: %.1f GB does not fit\n", B / 256, P, P2 * B * 4e-9);
        return 2;
    }
    uint32_t *stk, *lg, *fl;
    CK(cudaMalloc(&stk, 4ull * Pu * cap));
    CK(cudaMalloc(&lg, 4ull * Pu * cap));
    CK(cudaMalloc(&fl, 4));
    std::vector<uint32_t> hs((uint64_t)Pu * cap, 0);
    for (uint32_t w = 0; w < Pu; w++)
        for (uint32_t i = 0; i < SPARE; i++)
            hs[(uint64_t)w * cap + i] = (uint32_t)(L + (uint64_t)w * SPARE + i);
    std::vector<double> t;
    unsigned long long *o, h0, h1;
    uint32_t *fin;
    CK(cudaMalloc(&fin, 8ull * Pu * R));
    CK(cudaMalloc(&o, 48));
    CK(cudaMemset(o, 0, 48));
    for (int r = 0; r < 16; r++) {
        gen<<<2048, 256>>>(mem, n, dist);
        CK(cudaMemcpy(stk, hs.data(), 4ull * Pu * cap, cudaMemcpyHostToDevice));
        CK(cudaMemset(lg, 255, 4ull * Pu * cap));
        CK(cudaMemset(fl, 0, 4));
        CK(cudaMemset(o, 0, 48));
        sumA<<<2048, 256>>>(mem, n, o);
        CK(cudaDeviceSynchronize());
        double x = now();
        ppool<S><<<Pu, 256>>>(mem, n, stripe, sh, mem, stk, cap, SPARE, lg, fl, fin);
        CK(cudaDeviceSynchronize());
        if (r)
            t.push_back(now() - x);
        chk<S><<<4096, 256>>>(mem, sh, lg, (uint64_t)Pu * cap, fin, Pu, o + 1);
        unsigned long long q[4];
        CK(cudaMemcpy(q, o, 32, cudaMemcpyDeviceToHost));
        uint32_t f;
        CK(cudaMemcpy(&f, fl, 4, cudaMemcpyDeviceToHost));
        if (!f && (q[0] != q[1] || q[2] != n || q[3])) {
            printf("pool3 WRONG sum %d count %llu bad %llu\n", q[0] == q[1], q[2], q[3]);
            return 1;
        }
        if (f) {
            printf("pool3 dist %d shift %d slice %lu KB blocks %u spare %u FAIL flag %u\n", dist, sh, B / 256, P, SPARE,
                   f);
            return 1;
        }
    }
    std::sort(t.begin(), t.end());
    printf(
        "pool3 dist %d shift %d n=%lu slice %lu KB blocks %u  one pass %.2f ms  spare slices %.1f MB (%u per block), log %.1f MB, checked min %.2f max %.2f runs %zu\n",
        dist, sh, n, B / 256, P, t[t.size() / 2] * 1e3, (double)Pu * SPARE * B * 4 / 1e6, SPARE, 4.0 * Pu * cap / 1e6,
        t[0] * 1e3, t.back() * 1e3, t.size());
    return 0;
}
int main(int c, char **v) {
    uint64_t n = strtoull(v[1], 0, 10);
    int kb = atoi(v[2]);
    uint32_t P = atoi(v[3]);
    int dist = atoi(v[4]), sh = atoi(v[5]);
    if (kb == 1)
        return run<8>(n, P, dist, sh);
    if (kb == 2)
        return run<9>(n, P, dist, sh);
    if (kb == 4)
        return run<10>(n, P, dist, sh);
    if (kb == 16)
        return run<12>(n, P, dist, sh);
    return run<14>(n, P, dist, sh);
}
