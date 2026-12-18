// Sorts n generated keys and checks the result (order, multiset hash, order of equal keys for pairs).
// usage: test ip|ipraw|oop|cubdb|cub n dist [kind slack reps S portion_log2]
//   ip = Refill (contiguous result), ipraw = Refill-C (chunked result), oop = Refill passes with a second buffer,
//   cubdb/cub = CUB
//   dist 0..8 (uniform, AND of two, AND of four, sorted, reversed, constant, ten values, Pareto, four equal random
//   bytes); kind 0..3 (32-bit keys, 32/32 pairs, 64-bit keys, 64/32 pairs); slack = spare chunks (default 2R-1 = 511);
//   S = log2 of the chunk size in keys (12..16, default 14, kind 0 only).  ipraw leaves a chunked result and is not
//   checked itself; it runs the same passes as ip, which is.
#ifndef IPT4
#define IPT4 44
#endif
#ifndef IPTP
#define IPTP 40
#endif
#ifndef IPT8
#define IPT8 22
#endif
#include "driver.cuh"
using namespace ip;
template <class K> __global__ void gen(K *a, uint64_t n, uint64_t seed, int dist) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        auto mix = [&](uint64_t x) {
            x += 0x9E3779B97F4A7C15ull * (seed + 1);
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            return x ^ (x >> 31);
        };
        uint64_t r = mix(i);
        K k = (K)r;
        if (dist == 1)
            k = (K)(r & mix(i * 31 + 7));  // entropy reduced
        if (dist == 2) {
            k = (K)(r & mix(i * 31 + 7) & mix(i * 17 + 3) & mix(i * 13 + 1));
        }
        if (dist == 3)
            k = (K)i;  // sorted
        if (dist == 4)
            k = (K)(n - i);  // reversed
        if (dist == 5)
            k = (K)42;  // constant
        if (dist == 6)
            k = (K)(r % 10);
        if (dist == 7) {
            double u = ((r >> 11) + 1) * (1.0 / 9007199254740993.0);
            double z = 1.0 / u;
            k = z >= 4.2e9 ? (K) ~(K)0 : (K)z;
        }  // zipf-like (Pareto alpha=1)
        if (dist == 8)
            k = (K)(((r >> 40) & 255) * 0x01010101u);  // four equal random bytes
        a[i] = k;
    }
}
template <class K>
__global__ void check(const K *a, const uint32_t *v, uint64_t n, unsigned long long *bad, unsigned long long *sum,
                      int hasv) {
    unsigned long long b = 0, s = 0, s2 = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        K x = a[i];
        if (i + 1 < n) {
            K y = a[i + 1];
            if (x > y)
                b++;
            if (hasv && x == y && v[i] >= v[i + 1])
                b++;
        }
        uint64_t h = x;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
        s += h ^ (h >> 31);
        if (hasv) {
            uint64_t g = h * 31 + v[i];
            g = (g ^ (g >> 29)) * 0xBF58476D1CE4E5B9ull;
            s2 += g ^ (g >> 32);
        }
    }
    atomicAdd(bad, b);
    atomicAdd(sum, s);
    atomicAdd(sum + 1, s2);
}
template <class K> void chk(const K *a, const uint32_t *v, uint64_t n, unsigned long long *o) {
    unsigned long long *d;
    CK(cudaMalloc(&d, 24));
    CK(cudaMemset(d, 0, 24));
    check<K><<<2048, 256>>>(a, v, n, d, d + 1, v != nullptr);
    CK(cudaMemcpy(o, d, 24, cudaMemcpyDeviceToHost));
    cudaFree(d);
}
__global__ void iota(uint32_t *v, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        v[i] = (uint32_t)i;
}

template <class K, class V, int S, int IPT> void run(uint64_t n, int dist, const char *which, int slack, int reps) {
    constexpr bool KV = !std::is_same_v<V, none>;
    K *a, *b = nullptr;
    uint32_t *va = nullptr, *vb = nullptr;
    CK(cudaMalloc(&a, n * sizeof(K)));
    if (KV)
        CK(cudaMalloc(&va, n * 4));
    std::string w = which;
    bool two = w != "ip" && w != "ipraw" && w != "cub" && w != "merge";
    if (two) {
        CK(cudaMalloc(&b, n * sizeof(K)));
        if (KV)
            CK(cudaMalloc(&vb, n * 4));
    }
    size_t ws = 0;
    if (w == "ip" || w == "ipraw" || w == "oop") {
        uint64_t P = (n >> S) + 1 + 1200 + slack;
        ws = (size_t)(slack + 2) * (1ull << S) * (sizeof(K) + (KV ? 4 : 0)) + (KV ? 2 : 1) * (P * 24) +
             P * 8 * 4 * (KV ? 1 : 1) * 2 + std::min<uint64_t>((1ull << 28) / (BT * IPT), n / (BT * IPT) + 1) * 1024 +
             (8 << 20);
        if (w == "oop")
            ws = std::min<uint64_t>((1ull << 28) / (BT * IPT), n / (BT * IPT) + 1) * 1024 + (1 << 20);
        reserve(ws + (64 << 20));
    }
    std::vector<double> tt;
    Stats st;
    unsigned long long o0[3], o1[3] = {0, 0, 0};
    for (int r = 0; r < reps + 1; r++) {
        gen<K><<<2048, 256>>>(a, n, r, dist);
        if (KV)
            iota<<<2048, 256>>>(va, n);
        chk(a, va, n, o0);
        K *x = a;
        V *y = (V *)va;
        CK(cudaDeviceSynchronize());
        double t = now();
        if (w == "ip")
            st = sort<K, V, S, IPT, 1>(x, y, nullptr, nullptr, n, true, slack);
        else if (w == "ipraw")
            st = sort<K, V, S, IPT, 1>(x, y, nullptr, nullptr, n, false, slack);
        else if (w == "oop")
            st = sort<K, V, S, IPT, 0>(x, y, b, (V *)vb, n);
        else if (w == "cubdb" || w == "cub") {
            size_t tb = 0;
            void *tmp = nullptr;
            cub::DoubleBuffer<K> dk(a, b);
            cub::DoubleBuffer<uint32_t> dv(va, vb);
            for (int ph = 0; ph < 2; ph++) {
                if (KV) {
                    if (two)
                        CK(cub::DeviceRadixSort::SortPairs(tmp, tb, dk, dv, n));
                    else
                        CK(cub::DeviceRadixSort::SortPairs(tmp, tb, (const K *)a, a, (const uint32_t *)va, va, n));
                } else {
                    if (two)
                        CK(cub::DeviceRadixSort::SortKeys(tmp, tb, dk, n));
                    else
                        CK(cub::DeviceRadixSort::SortKeys(tmp, tb, (const K *)a, a, n));
                }
                if (ph == 0) {
                    if (cudaMalloc(&tmp, tb) != cudaSuccess) {
                        printf("%s n=%lu OOM temp=%.1fMB\n", which, n, tb / 1e6);
                        return;
                    }
                    st.extra = tb + (two ? n * (sizeof(K) + (KV ? 4 : 0)) : 0);
                    CK(cudaDeviceSynchronize());
                    t = now();
                }
            }
            CK(cudaDeviceSynchronize());
            st.total = now() - t;
            cudaFree(tmp);
            if (two) {
                x = dk.Current();
                va = va;
                y = (V *)dv.Current();
            }
        }
        if (r)
            tt.push_back(st.total);
        if (r == 0 && (w == "ip" || w == "ipraw")) {
            size_t need = st.extra + (1 << 20) / 4;
            unreserve();
            reserve(need);
        }  // from here on exactly the reported bytes are reserved (plus 0.25 MB of alignment)
        chk(x, (uint32_t *)(KV ? (void *)y : nullptr), n, o1);
        if (w != "ipraw" && (o1[0] || o0[1] != o1[1] || (KV && o0[2] != o1[2]))) {
            printf("FAIL %s n=%lu dist=%d bad=%llu sum %llu/%llu\n", which, n, dist, o1[0], o0[1], o1[1]);
            exit(1);
        }
        if (two) {  // keep a as the primary
            if (x != a)
                std::swap(a, b);
            if (KV && (uint32_t *)y != va)
                std::swap(va, vb);
        }
    }
    std::sort(tt.begin(), tt.end());
    double m = tt[tt.size() / 2];
    printf(
        "%-6s K%zu V%d S%d n=%lu dist=%d  %8.2f ms  %6.2f GK/s  extra %.1f MB (%.2f%%) hist %.2f pass %.2f perm %.2f chains %u  min %.2f max %.2f runs %zu\n",
        which, sizeof(K), KV ? 4 : 0, S, n, dist, m * 1e3, n / m / 1e9, st.extra / 1e6,
        100.0 * st.extra / (n * (sizeof(K) + (KV ? 4 : 0))), st.t_hist * 1e3, st.t_pass * 1e3, st.t_perm * 1e3,
        st.nstart, tt[0] * 1e3, tt.back() * 1e3, tt.size());
    unreserve();
    if (w == "ip" || w == "ipraw")
        printf("  breakdown MB: spare %.2f maps+counters+queue %.2f look-back %.2f restore %.2f\n", st.b_spare / 1e6,
               st.b_maps / 1e6, st.b_lb / 1e6, st.permextra / 1e6);
    fflush(stdout);
    cudaFree(a);
    cudaFree(b);
    cudaFree(va);
    cudaFree(vb);
}
int main(int c, char **v) {
    const char *w = v[1];
    uint64_t n = strtoull(v[2], 0, 10);
    int dist = atoi(v[3]);
    int kind = c > 4 ? atoi(v[4]) : 0;
    int slack = c > 5 ? atoi(v[5]) : 2 * R - 1;
    int reps = c > 6 ? atoi(v[6]) : 5;
    int S = c > 7 ? atoi(v[7]) : 14;
    if (c > 8)
        g_portion_log2 = atoi(v[8]);
    if (kind == 0) {
        if (S == 12)
            run<uint32_t, none, 12, 16>(n, dist, w, slack, reps);
        else if (S == 13)
            run<uint32_t, none, 13, 32>(n, dist, w, slack, reps);
        else if (S == 14)
            run<uint32_t, none, 14, IPT4>(n, dist, w, slack, reps);
        else if (S == 15)
            run<uint32_t, none, 15, IPT4>(n, dist, w, slack, reps);
        else
            run<uint32_t, none, 16, IPT4>(n, dist, w, slack, reps);
    }
    if (kind == 1)
        run<uint32_t, uint32_t, 14, IPTP>(n, dist, w, slack, reps);
    if (kind == 2)
        run<uint64_t, none, 14, IPT8>(n, dist, w, slack, reps);
    if (kind == 3)
        run<uint64_t, uint32_t, 14, IPT8>(n, dist, w, slack, reps);
}
