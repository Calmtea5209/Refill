// usage: groupby ipp|ip|cub n groups dist   (ipp: Refill with chunked passes, ip: Refill, cub: CUB with two buffers)
#ifndef IPTP
#define IPTP 40
#endif
// Near-in-place GROUP BY k -> SUM(v) mod 2^32 on uint32 columns: recycling sort + in-place reduce-by-key.
// The reduction writes group r-1 when it sees the r-th head, so output index < input index; tiles load, raise a flag,
// and only then wait for the tiles whose input they overwrite (load-before-wait again).
#include "driver.cuh"
using namespace ip;
typedef uint32_t K;
struct St {
    uint32_t h, s;
};
struct Op {
    __host__ __device__ St operator()(const St &a, const St &b) const { return St{a.h + b.h, b.h ? b.s : a.s + b.s}; }
};
constexpr int IPT = 16, T = 256 * IPT;
__global__ void pre(const K *k, const uint32_t *v, uint64_t n, uint32_t nt, St *st, K *lastk) {
    __shared__ St sh[256];
    uint64_t o = (uint64_t)blockIdx.x * T;
    St a{0, 0};
    for (int u = 0; u < IPT; u++) {
        uint64_t i = o + threadIdx.x * IPT + u;
        if (i < n) {
            bool hd = i == 0 || k[i] != k[i - 1];
            a = Op()(a, St{hd, v[i]});
        }
    }
    sh[threadIdx.x] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        St r{0, 0};
        for (int i = 0; i < 256; i++)
            r = Op()(r, sh[i]);
        st[blockIdx.x] = r;
        lastk[blockIdx.x] = k[min(o + T, n) - 1];
    }
}
__global__ __launch_bounds__(256) void shrink(K *k, uint32_t *v, uint64_t n, uint32_t nt, const St *st, const K *lastk,
                                              uint32_t *tick, uint8_t *ld) {
    using BS = cub::BlockScan<St, 256>;
    __shared__ typename BS::TempStorage ts;
    __shared__ uint32_t sid;
    __shared__ K lk[256];
    __shared__ K ok[T + 1];
    __shared__ uint32_t ov[T + 1];
    if (threadIdx.x == 0)
        sid = atomicAdd(tick, 1u);
    __syncthreads();
    const uint32_t t = sid;
    uint64_t o = (uint64_t)t * T;
    K kk[IPT];
    uint32_t vv[IPT];
    int m = 0;
    for (int u = 0; u < IPT; u++) {
        uint64_t i = o + threadIdx.x * IPT + u;
        if (i < n) {
            kk[u] = k[i];
            vv[u] = v[i];
            m = u + 1;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        ip::ast(ld + t, (uint8_t)1);
    }
    lk[threadIdx.x] = m ? kk[m - 1] : 0;
    __syncthreads();
    K prev = threadIdx.x ? lk[threadIdx.x - 1] : (t ? lastk[t - 1] : 0);
    St a{0, 0};
    K p = prev;
    bool hd[IPT];
    for (int u = 0; u < m; u++) {
        hd[u] = (o + threadIdx.x * IPT + u == 0) || kk[u] != p;
        p = kk[u];
        a = Op()(a, St{hd[u], vv[u]});
    }
    St c;
    BS(ts).ExclusiveScan(a, c, St{0, 0}, Op());
    c = Op()(st[t], c);
    // victims: outputs of this tile lie in [st[t].h-1 , st[t].h+T) ; wait until those input tiles are loaded
    {
        uint64_t lo = st[t].h ? st[t].h - 1 : 0, hi = min(lo + T + 1, o + T - 1);
        for (uint32_t q = (uint32_t)(lo / T); q <= min((uint32_t)(hi / T), t); q++) {
            uint8_t *f = ld + q;
            while (!ip::ald(f))
                ;
        }
        __threadfence();
    }
    const uint64_t L0 = st[t].h ? st[t].h - 1 : 0;
    uint32_t nloc = 0;
    __syncthreads();
    p = prev;
    for (int u = 0; u < m; u++) {
        if (hd[u]) {
            if (c.h) {
                int q = (int)(c.h - 1 - L0);
                ok[q] = p;
                ov[q] = c.s;
            }
            c.h++;
            c.s = vv[u];
        } else
            c.s += vv[u];
        p = kk[u];
        if (o + threadIdx.x * IPT + u + 1 == n) {
            int q = (int)(c.h - 1 - L0);
            ok[q] = p;
            ov[q] = c.s;
        }
    }
    if (threadIdx.x == 255)
        sid = (uint32_t)c.h;
    __syncthreads();  // total heads after this tile
    nloc = (uint32_t)((uint64_t)sid - L0) - ((uint64_t)o + T >= n ? 0 : 1);
    if (sid == 0)
        nloc = 0;
    __syncthreads();
    for (uint32_t q = threadIdx.x; q < nloc; q += 256)
        k[L0 + q] = ok[q];
    for (uint32_t q = threadIdx.x; q < nloc; q += 256)
        v[L0 + q] = ov[q];
}
// ---- paged variant: input is the chunked sort result, output goes to recycled chunks, only the output is made
// contiguous at the end
constexpr int SS = 14;
constexpr uint32_t CM = (1u << SS) - 1;
static_assert((1 << SS) % T == 0);
__global__ void preP(Chan<K> ck, Chan<uint32_t> cv, uint64_t n, uint32_t nt, St *st, K *lastk) {
    __shared__ St sh[256];
    uint64_t o = (uint64_t)blockIdx.x * T;
    const K *k = paddr<K, SS>(ck, ck.min[o >> SS]) + (o & CM);
    const uint32_t *v = paddr<uint32_t, SS>(cv, cv.min[o >> SS]) + (o & CM);
    K pv = o ? paddr<K, SS>(ck, ck.min[(o - 1) >> SS])[(o - 1) & CM] : 0;
    St a{0, 0};
    for (int u = 0; u < IPT; u++) {
        int x = threadIdx.x * IPT + u;
        uint64_t i = o + x;
        if (i < n) {
            bool hd = i == 0 || k[x] != (x ? k[x - 1] : pv);
            a = Op()(a, St{hd, v[x]});
        }
    }
    sh[threadIdx.x] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        St r{0, 0};
        for (int i = 0; i < 256; i++)
            r = Op()(r, sh[i]);
        st[blockIdx.x] = r;
        lastk[blockIdx.x] = k[min((uint64_t)T, n - o) - 1];
    }
}
__global__ __launch_bounds__(256) void shrinkP(Chan<K> ck, Chan<uint32_t> cv, uint64_t n, uint32_t nt, const St *st,
                                               const St *own, const K *lastk, uint32_t *tick) {
    using BS = cub::BlockScan<St, 256>;
    __shared__ typename BS::TempStorage ts;
    __shared__ uint32_t sid;
    __shared__ K lk[256];
    __shared__ K ok[T + 1];
    __shared__ uint32_t ov[T + 1];
    if (threadIdx.x == 0)
        sid = atomicAdd(tick, 1u);
    __syncthreads();
    const uint32_t t = sid;
    uint64_t o = (uint64_t)t * T;
    const uint32_t c0 = (uint32_t)(o >> SS);
    const int items = (int)min((uint64_t)T, n - o);
    const K *kin = paddr<K, SS>(ck, ck.min[c0]) + (o & CM);
    const uint32_t *vin = paddr<uint32_t, SS>(cv, cv.min[c0]) + (o & CM);
    K kk[IPT];
    uint32_t vv[IPT];
    int m = 0;
    for (int u = 0; u < IPT; u++) {
        int x = threadIdx.x * IPT + u;
        if (x < items) {
            kk[u] = kin[x];
            vv[u] = vin[x];
            m = u + 1;
        }
    }
    __syncthreads();
    lk[threadIdx.x] = m ? kk[m - 1] : 0;
    __syncthreads();
    K prev = threadIdx.x ? lk[threadIdx.x - 1] : (t ? lastk[t - 1] : 0);
    St a{0, 0};
    K p = prev;
    bool hd[IPT];
    for (int u = 0; u < m; u++) {
        hd[u] = (o + threadIdx.x * IPT + u == 0) || kk[u] != p;
        p = kk[u];
        a = Op()(a, St{hd[u], vv[u]});
    }
    __syncthreads();  // keys and values were used above, so their loads have returned
    if (threadIdx.x == 0) {
        HFENCE();
        if (atomicSub(ck.rem + c0, items) == items)
            push(ck, ck.min[c0]);
    }
    if (threadIdx.x == 1) {
        HFENCE();
        if (atomicSub(cv.rem + c0, items) == items)
            push(cv, cv.min[c0]);
    }  // load before wait
    St c;
    BS(ts).ExclusiveScan(a, c, St{0, 0}, Op());
    c = Op()(st[t], c);
    uint64_t lo = st[t].h ? st[t].h - 1 : 0, hi = (uint64_t)st[t].h + own[t].h;
    hi = hi ? hi - 1 : 0;
    if (o + items == n)
        hi++;  // outputs [lo,hi)
    auto open = [&](auto &ch) {
        if (hi <= lo)
            return;
        uint32_t lc = (uint32_t)(lo >> SS), hc = (uint32_t)((hi - 1) >> SS), ow = (lo & CM) ? lc + 1 : lc;
        for (; ow <= hc; ow++) {
            uint32_t x = pop(ch);
            __threadfence();
            ip::ast(ch.mout + ow, x);
        }
    };
    if (threadIdx.x == 0)
        open(ck);
    if (threadIdx.x == 1)
        open(cv);
    __syncthreads();  // compact on chip, then write whole rows; at most two output chunks per tile
    p = prev;
    for (int u = 0; u < m; u++) {
        if (hd[u]) {
            if (c.h) {
                int q = (int)(c.h - 1 - lo);
                ok[q] = p;
                ov[q] = c.s;
            }
            c.h++;
            c.s = vv[u];
        } else
            c.s += vv[u];
        p = kk[u];
        if (o + threadIdx.x * IPT + u + 1 == n) {
            int q = (int)(c.h - 1 - lo);
            ok[q] = p;
            ov[q] = c.s;
        }
    }
    __syncthreads();
    const int nout = (int)(hi - lo);
    if (hi <= lo)
        return;
    const uint32_t lc = (uint32_t)(lo >> SS), hc = (uint32_t)((hi - 1) >> SS);
    const int o0 = (int)(lo & CM), sw = (1 << SS) - o0;
    uint32_t a0, a1, b0, b1;
    {
        uint32_t *x = ck.mout + lc, *y = cv.mout + lc;
        SPIN((a0 = ip::ald(x)) == EMPTY);
        SPIN((b0 = ip::ald(y)) == EMPTY);
        a1 = a0;
        b1 = b0;
        if (hc != lc) {
            x = ck.mout + hc;
            y = cv.mout + hc;
            SPIN((a1 = ip::ald(x)) == EMPTY);
            SPIN((b1 = ip::ald(y)) == EMPTY);
        }
        HFENCE();
    }
    K *k0 = paddr<K, SS>(ck, a0) + o0, *k1 = hc != lc ? paddr<K, SS>(ck, a1) - sw : k0;
    uint32_t *v0 = paddr<uint32_t, SS>(cv, b0) + o0, *v1 = hc != lc ? paddr<uint32_t, SS>(cv, b1) - sw : v0;
    for (int q = threadIdx.x; q < nout; q += 256) {
        (q < sw ? k0 : k1)[q] = ok[q];
    }
    for (int q = threadIdx.x; q < nout; q += 256) {
        (q < sw ? v0 : v1)[q] = ov[q];
    }
}
__global__ void gen(K *k, uint32_t *v, uint64_t n, uint64_t G, int dist) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = i + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        x ^= x >> 31;
        uint64_t g;
        if (dist == 0)
            g = x % G;
        else {
            double u = ((x >> 11) + 1) * (1.0 / 9007199254740993.0);
            g = (uint64_t)(pow((double)G, u)) - 1;
            if (g >= G)
                g = G - 1;
        }
        k[i] = (K)(g * 2654435761u);
        v[i] = (uint32_t)(x >> 40);
    }
}
__global__ void hsh(const K *k, const uint32_t *v, uint64_t n, unsigned long long *h) {
    unsigned long long s = 0, b = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        if (i + 1 < n)
            b += k[i] >= k[i + 1];
        uint64_t x = k[i];
        x = (x ^ (x >> 15)) * 0xBF58476D1CE4E5B9ull;
        x ^= x >> 29;
        s += (uint32_t)(x | 1) * v[i];
    }
    atomicAdd(h, s & 0xffffffffu);
    atomicAdd(h + 1, b);
}
int main(int c, char **a) {
    std::string w = a[1];
    uint64_t n = strtoull(a[2], 0, 10), G = strtoull(a[3], 0, 10);
    int dist = atoi(a[4]);
    K *k, *kb = nullptr;
    uint32_t *v, *vb = nullptr;
    if (cudaMalloc(&k, n * 4) || cudaMalloc(&v, n * 4)) {
        printf("input does not fit\n");
        return 3;
    }
    if (w == "cub") {
        if (cudaMalloc(&kb, n * 4) || cudaMalloc(&vb, n * 4)) {
            printf("groupby cub n=%lu (%.1f GB) OOM\n", n, n * 8 / 1e9);
            return 2;
        }
    }
    std::vector<double> tt;
    unsigned long long h[4];
    uint64_t groups = 0;
    size_t ex = 0, f0 = 0, peak = 0, ft;
    CK(cudaMemGetInfo(&f0, &ft));
    auto mem = [&] {
        size_t f;
        CK(cudaMemGetInfo(&f, &ft));
        if (f0 > f)
            peak = std::max(peak, f0 - f);
    };
    double tsort = 0;
    for (int r = 0; r < 9; r++) {
        gen<<<2048, 256>>>(k, v, n, G, dist);
        unsigned long long *d;
        CK(cudaMalloc(&d, 32));
        CK(cudaMemset(d, 0, 32));
        hsh<<<2048, 256>>>(k, v, n, d);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        K *kx = k;
        uint32_t *vx = v;
        Stats st;
        ChanHost<K, 14> HK;
        ChanHost<uint32_t, 14> HV;
        if (w == "ip")
            st = sort<K, uint32_t, 14, IPTP, 1>(kx, vx, nullptr, nullptr, n);
        else if (w == "ipp")
            st = sort<K, uint32_t, 14, IPTP, 1>(kx, vx, nullptr, nullptr, n, false, 2 * R - 1, 4, 0, &HK, &HV);
        else {
            cub::DoubleBuffer<K> dk(k, kb);
            cub::DoubleBuffer<uint32_t> dv(v, vb);
            size_t tb;
            CK(cub::DeviceRadixSort::SortPairs((void *)nullptr, tb, dk, dv, n));
            void *t;
            CK(cudaMalloc(&t, tb));
            CK(cub::DeviceRadixSort::SortPairs(t, tb, dk, dv, n));
            CK(cudaDeviceSynchronize());
            cudaFree(t);
            kx = dk.Current();
            vx = dv.Current();
            st.extra = tb + n * 8;
        }
        CK(cudaDeviceSynchronize());
        tsort = now() - t0;
        uint32_t nt = (uint32_t)((n + T - 1) / T);
        size_t z = 0;
        St *s, *s2;
        K *lk;
        uint32_t *tk;
        uint8_t *ld;
        CK(cudaMalloc(&s, 8ull * nt));
        CK(cudaMalloc(&s2, 8ull * nt));
        CK(cudaMalloc(&lk, 4ull * nt));
        CK(cudaMalloc(&tk, 4));
        CK(cudaMalloc(&ld, nt));
        CK(cudaMemset(tk, 0, 4));
        CK(cudaMemset(ld, 0, nt));
        bool pg = w == "ipp";
        if (pg) {
            prologue<K, 14><<<std::min<uint32_t>(1024, (HK.L + 255) / 256), 256>>>(HK.c, HK.L, n);
            prologue<uint32_t, 14><<<std::min<uint32_t>(1024, (HV.L + 255) / 256), 256>>>(HV.c, HV.L, n);
            preP<<<nt, 256>>>(HK.c, HV.c, n, nt, s, lk);
        } else
            pre<<<nt, 256>>>(kx, vx, n, nt, s, lk);
        size_t tb;
        CK(cub::DeviceScan::ExclusiveScan((void *)nullptr, tb, s, s2, Op(), St{0, 0}, nt));
        void *t;
        CK(cudaMalloc(&t, tb));
        CK(cub::DeviceScan::ExclusiveScan(t, tb, s, s2, Op(), St{0, 0}, nt));
        mem();
        if (pg)
            shrinkP<<<nt, 256>>>(HK.c, HV.c, n, nt, s2, s, lk, tk);
        else
            shrink<<<nt, 256>>>(kx, vx, n, nt, s2, lk, tk, ld);
        CK(cudaDeviceSynchronize());
        St l0, l1;
        CK(cudaMemcpy(&l0, s + nt - 1, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&l1, s2 + nt - 1, 8, cudaMemcpyDeviceToHost));
        groups = l0.h + l1.h;
        if (pg) {
            HK.end();
            HV.end();
            for (int z2 = 0; z2 < 2; z2++) {
            }
            HK.n = groups;
            HK.L = (uint32_t)((groups + (1u << 14) - 1) >> 14);
            HV.n = groups;
            HV.L = HK.L;
            HK.contiguous(st);
            size_t pe = st.permextra;
            HV.contiguous(st);
            st.extra += std::max(pe, st.permextra);
            HK.free();
            HV.free();
            CK(cudaDeviceSynchronize());
        }
        double el = now() - t0;
        if (r || 1)
            tt.push_back(el);
        ex = st.extra;
        (void)z;
        cudaFree(s);
        cudaFree(s2);
        cudaFree(lk);
        cudaFree(tk);
        cudaFree(ld);
        cudaFree(t);
        hsh<<<2048, 256>>>(kx, vx, groups, d + 2);
        CK(cudaMemcpy(h, d, 32, cudaMemcpyDeviceToHost));
        cudaFree(d);
        if ((uint32_t)h[0] != (uint32_t)h[2] || h[3]) {
            printf("FAIL sum %x %x bad %llu groups %lu\n", (uint32_t)h[0], (uint32_t)h[2], h[3], groups);
            return 1;
        }
        if (kx != k) {
            std::swap(k, kb);
            std::swap(v, vb);
        }
    }
    std::sort(tt.begin(), tt.end());
    printf(
        "groupby %s n=%lu (%.1f GB) dist=%d groups=%lu  %.1f ms (sort %.1f)  %.2f Grows/s  extra %.1f MB (%.2f%%) min %.1f verified max %.1f peak beyond input %.1f MB\n",
        w.c_str(), n, n * 8 / 1e9, dist, groups, tt[tt.size() / 2] * 1e3, tsort * 1e3, n / tt[tt.size() / 2] / 1e9,
        ex / 1e6, 100.0 * ex / (n * 8.0), tt[0] * 1e3, tt.back() * 1e3, peak / 1e6);
}
