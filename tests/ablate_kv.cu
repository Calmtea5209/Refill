// As ablate.cu, for 32/32 key-value pairs.  usage: ablate_kv dist [log2 n, default 29]
#ifndef IPTP
#define IPTP 40
#endif
#define IPT4 IPTP
#include "driver.cuh"
using namespace ip;
typedef uint32_t K;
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
__global__ void cpy(const uint4 *a, uint4 *b, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        b[i] = a[i];
}
__global__ void genv(uint32_t *v, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        v[i] = (uint32_t)i;
}
int main(int c, char **v) {
    uint64_t n = (1ull << (c > 2 ? atoi(v[2]) : 29));
    int dist = atoi(v[1]);
    K *a, *b;
    uint32_t *va, *vb;
    CK(cudaMalloc(&a, n * 4));
    CK(cudaMalloc(&b, n * 4));
    CK(cudaMalloc(&va, n * 4));
    CK(cudaMalloc(&vb, n * 4));
    reserve(400u << 20);
    auto med = [&](auto f) {
        std::vector<double> t;
        for (int r = 0; r < 16; r++) {
            gen<<<2048, 256>>>(a, n, dist);
            genv<<<2048, 256>>>(va, n);
            CK(cudaDeviceSynchronize());
            double x = f();
            if (r)
                t.push_back(x);
        }
        std::sort(t.begin(), t.end());
        printf("[min %.2f max %.2f runs %zu] ", t[0] * 1e3, t.back() * 1e3, t.size());
        return t[t.size() / 2] * 1e3;
    };
    {
        double t = 1e9;
        for (int r = 0; r < 8; r++) {
            CK(cudaDeviceSynchronize());
            double s = now();
            cpy<<<4096, 256>>>((uint4 *)a, (uint4 *)b, n / 4);
            CK(cudaDeviceSynchronize());
            t = std::min(t, now() - s);
        }
        printf("copy kernel: %.1f GB/s (read+write)\n", 2 * n * 4e-9 / t);
    }
    Stats st;
    auto run = [&](auto mode, bool contig) {
        return med([&] {
            K *x = a;
            uint32_t *nv = va;
            st = sort<K, uint32_t, 14, IPT4, decltype(mode)::value>(x, nv, b, vb, n, contig);
            return st.t_pass;
        });
    };
    printf("dist %d, 2^%d pairs, time of the passes in ms\n", dist, (int)__builtin_ctzll(n));
    printf("two buffers          %.2f\n", run(std::integral_constant<int, 0>{}, false));
    {
        double x = med([&] {
            K *q = a;
            uint32_t *nv = va;
            st = sort<K, uint32_t, 14, IPT4, 2>(q, nv, nullptr, nullptr, n, false,
                                                getenv("RAW") ? atoi(getenv("RAW")) : 1023);
            return st.t_pass;
        });
        printf("release after write, %s chunks  %.2f\n", getenv("RAW") ? getenv("RAW") : "1023", x);
    }
    printf("recycling (this build) %.2f  restore %.2f hist %.2f\n", run(std::integral_constant<int, 1>{}, false), 0.0,
           st.t_hist * 1e3);
    K *x = a;
    uint32_t *nv = va;
    gen<<<2048, 256>>>(a, n, dist);
    genv<<<2048, 256>>>(va, n);
    CK(cudaDeviceSynchronize());
    st = sort<K, uint32_t, 14, IPT4, 1>(x, nv, nullptr, nullptr, n, true);
    printf("restore %.2f\n", st.t_perm * 1e3);
#ifdef PROFILE
    unsigned long long z[10] = {0};
    int zi = 0;
    CK(cudaMemcpyToSymbol(g_prof, z, 80));
    CK(cudaMemcpyToSymbol(g_live, &zi, 4));
    CK(cudaMemcpyToSymbol(g_maxlive, &zi, 4));
    gen<<<2048, 256>>>(a, n, dist);
    genv<<<2048, 256>>>(va, n);
    x = a;
    nv = va;
    sort<K, uint32_t, 14, IPT4, 1>(x, nv, nullptr, nullptr, n, false);
    CK(cudaMemcpyFromSymbol(z, g_prof, 80));
    CK(cudaMemcpyFromSymbol(&zi, g_maxlive, 4));
    double tot = 0;
    for (int i = 0; i < 6; i++)
        tot += z[i];
    const char *nm[] = {"load", "rank", "release", "look-back", "open", "write"};
    printf("profile: max resident tiles %d;", zi);
    for (int i = 0; i < 6; i++)
        printf(" %s %.1f%%", nm[i], 100.0 * z[i] / tot);
    printf("  (cycles per tile %.0f)\n", tot / (4.0 * ((n + 256 * IPTP - 1) / (256 * IPTP))));
#endif
}
