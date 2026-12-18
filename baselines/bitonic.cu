// usage: bitonic log2_n
// In-place bitonic sort (normalized form: first step mirrors). Global steps are combined 4 at a time (16-way, as in
// Peters et al.); last steps in shared memory.
#include "driver.cuh"
using namespace ip;
typedef uint32_t K;
constexpr int LB = 13, TB = 1 << LB;  // 8192 keys per block
__global__ void gen(K *a, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = i + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        a[i] = (K)(x ^ (x >> 31));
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
__global__ void local(K *a, int from) {
    __shared__ K s[TB];
    uint64_t o = (uint64_t)blockIdx.x * TB;
    const int t = threadIdx.x;  // from=LB: merge steps LB-1..0 ; from=0: full sort
    for (int u = 0; u < TB / 512; u++)
        s[u * 512 + t] = a[o + u * 512 + t];
    __syncthreads();
    auto ce = [&](uint32_t i, uint32_t j) {
        K x = s[i], y = s[j];
        if (x > y) {
            s[i] = y;
            s[j] = x;
        }
    };
    auto steps = [&](int top) {
        for (int q = top; q >= 0; q--) {
            for (int u = 0; u < TB / 1024; u++) {
                uint32_t p = u * 512 + t;
                uint32_t i = ((p >> q) << (q + 1)) | (p & ((1u << q) - 1));
                ce(i, i | (1u << q));
            }
            __syncthreads();
        }
    };
    if (from)
        steps(LB - 1);
    else
        for (int p = 0; p < LB; p++) {
            for (int u = 0; u < TB / 1024; u++) {
                uint32_t x = u * 512 + t;
                uint32_t lo = ((x >> p) << (p + 1)) | (x & ((1u << p) - 1));
                uint32_t base = (lo >> (p + 1)) << (p + 1);
                ce(lo, base + (1u << (p + 1)) - 1 - (lo & ((1u << p) - 1)));
            }
            __syncthreads();
            steps(p - 1);
        }
    for (int u = 0; u < TB / 512; u++)
        a[o + u * 512 + t] = s[u * 512 + t];
}
__global__ void mirror(K *a, uint64_t n, int p) {
    for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n / 2;
         x += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t lo = ((x >> p) << (p + 1)) | (x & ((1ull << p) - 1));
        uint64_t base = (lo >> (p + 1)) << (p + 1);
        uint64_t hi = base + (1ull << (p + 1)) - 1 - (lo & ((1ull << p) - 1));
        K u = a[lo], v = a[hi];
        if (u > v) {
            a[lo] = v;
            a[hi] = u;
        }
    }
}
template <int M>
__global__ void multi(K *a, uint64_t n, int q) {  // steps q, q-1, .., q-M+1 (bit positions) in one pass
    constexpr int W = 1 << M;
    const int l = q - M + 1;
    for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < (n >> M);
         x += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t b = ((x >> l) << (q + 1)) | (x & ((1ull << l) - 1));
        K v[W];
        for (int i = 0; i < W; i++)
            v[i] = a[b + ((uint64_t)i << l)];
        for (int h = W / 2; h; h >>= 1)
            for (int i = 0; i < W; i++)
                if (!(i & h)) {
                    K p = v[i], r = v[i | h];
                    if (p > r) {
                        v[i] = r;
                        v[i | h] = p;
                    }
                }
        for (int i = 0; i < W; i++)
            a[b + ((uint64_t)i << l)] = v[i];
    }
}
int main(int c, char **v) {
    int lg = atoi(v[1]);
    uint64_t n = 1ull << lg;
    K *a;
    CK(cudaMalloc(&a, n * 4));
    unsigned long long *d;
    CK(cudaMalloc(&d, 32));
    std::vector<double> tt;
    unsigned long long r[4];
    for (int rep = 0; rep < 3; rep++) {
        CK(cudaMemset(d, 0, 32));
        gen<<<2048, 256>>>(a, n);
        chk<<<2048, 256>>>(a, n, d);
        CK(cudaDeviceSynchronize());
        double t = now();
        local<<<n / TB, 512>>>(a, 0);
        for (int p = LB; p < lg; p++) {
            mirror<<<4096, 256>>>(a, n, p);
            int q = p - 1;
            while (q >= LB) {
                int m = min(4, q - LB + 1);
                if (m == 4)
                    multi<4><<<4096, 256>>>(a, n, q);
                else if (m == 3)
                    multi<3><<<4096, 256>>>(a, n, q);
                else if (m == 2)
                    multi<2><<<4096, 256>>>(a, n, q);
                else
                    multi<1><<<4096, 256>>>(a, n, q);
                q -= m;
            }
            local<<<n / TB, 512>>>(a, 1);
        }
        CK(cudaDeviceSynchronize());
        tt.push_back(now() - t);
        chk<<<2048, 256>>>(a, n, d + 2);
        CK(cudaMemcpy(r, d, 32, cudaMemcpyDeviceToHost));
        if (r[2] || r[1] != r[3]) {
            printf("FAIL %llu\n", r[2]);
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    printf("bitonic n=%lu %.1f ms %.2f GK/s extra 0 ok\n", n, tt[1] * 1e3, n / tt[1] / 1e9);
}
