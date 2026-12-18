// Refill-P (planned placement), checked.  usage: ptest n dist [chunks before the input, default 1100] [after, default
// 256]
//   dist 11/13: Friendster destinations (hashed / raw) from the file in $FRIENDSTER
#include "plan.cuh"
using namespace ip;
typedef uint32_t K;
__global__ void gen(K *a, uint64_t n, int dist, int seed) {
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
            k = (K)(r & mix(i * 31 + 7));
        if (dist == 2)
            k = (K)(r & mix(i * 31 + 7) & mix(i * 17 + 3) & mix(i * 13 + 1));
        if (dist == 4)
            k = (K)(n - i);
        if (dist == 6)
            k = (K)(r % 10);
        if (dist == 3)
            k = (K)i;
        if (dist == 7) {
            double u = ((r >> 11) + 1) * (1.0 / 9007199254740993.0);
            double z = 1.0 / u;
            k = z >= 4.2e9 ? ~0u : (K)z;
        }
        if (dist == 8) {
            uint32_t b = (uint32_t)(r >> 40) & 255;
            k = b * 0x01010101u;
        }
        if (dist == 9)
            k = (K)mix(r % 1000000);
        if (dist == 10)
            k = (K)(((uint32_t)i * 2654435761u) ^ (((uint32_t)i * 2654435761u) >> 16)) * 0x85ebca6bu;
        if (dist == 12)
            k = (K)mix(r % 100000000);
        a[i] = k;
    }
}
__global__ void hashk(K *a, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t h = a[i];
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        h *= 0xc2b2ae35u;
        h ^= h >> 16;
        a[i] = h;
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
int main(int c, char **v) {
    uint64_t n = strtoull(v[1], 0, 10);
    int dist = atoi(v[2]);
    uint32_t H = c > 3 ? atoi(v[3]) : 1100, X = c > 4 ? atoi(v[4]) : 256;
    uint32_t C, L;
    size_t k = plan::need(n, C, L, H, X);
    K *slab;
    CK(cudaMalloc(&slab, k * 4));
    reserve(400u << 20);
    unsigned long long *o, h[4];
    CK(cudaMalloc(&o, 32));
    std::vector<double> t;
    plan::PStats s;
    for (int r = 0; r < 6; r++) {
        K *in = slab + (uint64_t)H * C;
        if (dist == 11 || dist == 13) {
            static std::vector<uint32_t> hv;
            if (hv.empty()) {
                hv.resize(n);
                FILE *fp = fopen(getenv("FRIENDSTER") ? getenv("FRIENDSTER") : "data/friendster.bin", "rb");
                if (!fp) {
                    printf("set FRIENDSTER to the edge file from apps/parse\n");
                    return 1;
                }
                std::vector<uint32_t> b(1 << 22);
                size_t k = 0, g;
                while (k < n && (g = fread(b.data(), 4, b.size(), fp)) > 0)
                    for (size_t q = 1; q < g && k < n; q += 2)
                        hv[k++] = b[q];
                fclose(fp);
                if (k < n) {
                    printf("not enough edges %zu\n", k);
                    return 3;
                }
            }
            CK(cudaMemcpy(in, hv.data(), n * 4, cudaMemcpyHostToDevice));
            if (dist == 11)
                hashk<<<2048, 256>>>(in, n);
        } else
            gen<<<2048, 256>>>(in, n, dist, r);
        CK(cudaMemset(o, 0, 32));
        chk<<<2048, 256>>>(in, n, o);
        CK(cudaDeviceSynchronize());
        s = plan::PStats();
        K *out = plan::psort<44>(slab, n, H, X, s);
        if (r)
            t.push_back(s.total);
        else {
            size_t w = s.extra - (s.planned ? (size_t)(k - n) * 4 / 4 * 4 : 0);
            w = s.extra > (k - (size_t)s.L * s.C) * 4 ? s.extra - (k - (size_t)s.L * s.C) * 4 : s.extra;
            unreserve();
            reserve(w + (1 << 20));
        }
        chk<<<2048, 256>>>(out, n, o + 2);
        CK(cudaMemcpy(h, o, 32, cudaMemcpyDeviceToHost));
        if (h[2] || h[1] != h[3]) {
            printf("PLAN FAIL bad %llu sum %d\n", h[2], h[1] == h[3]);
            return 1;
        }
    }
    std::sort(t.begin(), t.end());
    printf(
        "plan%s n=%lu dist=%d C=%u L=%u H=%u X=%u  %.2f ms %.2f GK/s  hist %.2f pass %.2f fix %.2f  misses %lu steals %lu moved slices %lu  extra %.1f MB (%.2f%%) verified\n",
        s.planned ? "" : "-fallback", n, dist, s.C, s.L, H, X, t[2] * 1e3, n / t[2] / 1e9, s.hist * 1e3, s.pass * 1e3,
        s.fix * 1e3, s.miss, s.steal, s.moved, s.extra / 1e6, 100.0 * s.extra / (n * 4.0));
}
