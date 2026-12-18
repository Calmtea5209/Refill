// usage: csr ip|cub|hostalt edgefile sym [limit]   (edge file from apps/parse; hostalt = CUB with its buffer in host
// memory)
// Edge list -> CSR on the GPU. Edges are packed (src<<32|dst). Steps: sort, row offsets, in-place u64 -> u32
// compaction.
#include "driver.cuh"
#include <cuda/std/functional>
#include <thrust/iterator/reverse_iterator.h>
using namespace ip;
typedef uint64_t E;
#define T_ (256 * 32)
// shrink u64 -> u32 in place: tile i overwrites bytes of input tile i/2. Load-before-wait: tiles load, flag, then wait
// for the victim tile.
__global__ __launch_bounds__(256) void shrink(E *a, uint64_t n, uint32_t *ticket, uint32_t nt, uint8_t *loaded) {
    uint32_t *o = (uint32_t *)a;
    __shared__ uint32_t st;
    uint32_t v[32];
    if (threadIdx.x == 0)
        st = atomicAdd(ticket, 1u);
    __syncthreads();
    uint32_t t = st;
    uint64_t b = (uint64_t)t * T_;
    for (int u = 0; u < 32; u++) {
        uint64_t i = b + u * 256 + threadIdx.x;
        v[u] = i < n ? (uint32_t)a[i] : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        ip::ast(loaded + t, (uint8_t)1);
    }
    {
        uint8_t *f = loaded + t / 2;
        while (!ip::ald(f))
            ;
        __threadfence();
    }
    for (int u = 0; u < 32; u++) {
        uint64_t i = b + u * 256 + threadIdx.x;
        if (i < n)
            o[i] = v[u];
    }
}
__global__ void rows(const E *a, uint64_t n, uint64_t *off) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t s = (uint32_t)(a[i] >> 32);
        if (i == 0 || (uint32_t)(a[i - 1] >> 32) != s)
            off[s] = i;
    }
}
__global__ void filll(uint64_t *off, uint32_t V, uint64_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i <= V; i += gridDim.x * blockDim.x)
        off[i] = n;
}
__global__ void genr(E *a, uint64_t n, int scale) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t s = 0, d = 0;
        for (int l = 0; l < scale; l++) {
            uint64_t x = i * 64 + l + 0x9E3779B97F4A7C15ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            x ^= x >> 31;
            double u = (x >> 11) * (1.0 / 9007199254740992.0);
            int q = u < 0.57 ? 0 : u < 0.76 ? 1 : u < 0.95 ? 2 : 3;
            s = s * 2 + (q >> 1);
            d = d * 2 + (q & 1);
        }
        a[i] = (s << 32) | d;
    }
}
__global__ void swapdir(const E *a, E *b, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        E x = a[i];
        b[i] = (x << 32) | (x >> 32);
    }
}
__global__ void hashE(const E *a, uint64_t n, unsigned long long *h) {
    unsigned long long s = 0, bad = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        if (i + 1 < n)
            bad += a[i] > a[i + 1];
        uint64_t x = a[i];
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        s += x ^ (x >> 31);
    }
    atomicAdd(h, s);
    atomicAdd(h + 1, bad);
}
__global__ void hashC(const uint32_t *d, const uint64_t *off, uint32_t V, uint64_t n,
                      unsigned long long *h) {  // re-hash from the CSR: for edge i find its source by binary search
    unsigned long long s = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t lo = 0, hi = V;
        while (hi - lo > 1) {
            uint32_t m = lo + (hi - lo) / 2;
            if (off[m] <= i)
                lo = m;
            else
                hi = m;
        }
        uint64_t x = ((uint64_t)lo << 32) | d[i];
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        s += x ^ (x >> 31);
    }
    atomicAdd(h, s);
}
unsigned long long one(void (*)()) {
    return 0;
}
int main(int c, char **v) {
    std::string w = v[1];
    std::string src = v[2];
    int sym = atoi(v[3]);
    uint64_t lim = c > 4 ? strtoull(v[4], 0, 10) : 0;  // src: file or rmatNN
    uint64_t n0;
    uint32_t V;
    FILE *f = nullptr;
    int scale = 0;
    if (src.rfind("rmat", 0) == 0) {
        scale = atoi(src.c_str() + 4);
        n0 = lim;
        V = 1u << scale;
    } else {
        f = fopen(src.c_str(), "rb");
        fseeko(f, 0, SEEK_END);
        n0 = ftello(f) / 8;
        rewind(f);
        if (lim && lim < n0)
            n0 = lim;
        V = 0;  // set below from the largest vertex id in the file
    }
    uint64_t n = n0 * (sym ? 2 : 1);
    E *a, *b = nullptr;
    if (cudaMalloc(&a, n * 8) != cudaSuccess) {
        printf("%s input itself does not fit\n", w.c_str());
        return 3;
    }
    bool host = w == "hostalt";
    if (w == "cub" || host) {
        cudaError_t e = host ? cudaMallocHost(&b, n * 8) : cudaMalloc(&b, n * 8);
        if (e != cudaSuccess) {
            printf("%s %s sym=%d edges=%lu (%.1f GB): OOM (second buffer)\n", w.c_str(), src.c_str(), sym, n,
                   n * 8 / 1e9);
            return 2;
        }
    }
    if (f) {
        std::vector<uint32_t> buf(1 << 25);
        uint64_t p = 0, maxid = 0;
        while (p < n0) {
            uint64_t k = std::min<uint64_t>(n0 - p, buf.size() / 2);
            if (fread(buf.data(), 8, k, f) != k)
                return 9;
            uint64_t m = 0;
#pragma omp parallel for reduction(max : m)
            for (uint64_t i = 0; i < k; i++) {
                uint64_t s = buf[2 * i], d = buf[2 * i + 1];
                m = std::max(m, std::max(s, d));
                ((uint64_t *)buf.data())[i] = (s << 32) | d;
            }
            maxid = std::max(maxid, m);
            CK(cudaMemcpy(a + p, buf.data(), k * 8, cudaMemcpyHostToDevice));
            p += k;
        }
        if (maxid >= 0xFFFFFFFFull) {
            printf("vertex ids must be below 2^32 - 1\n");
            return 9;
        }
        V = (uint32_t)maxid + 1;  // vertices 0..maxid (Friendster: 124836180)
    } else
        genr<<<2048, 256>>>(a, n0, scale);
    if (sym)
        swapdir<<<2048, 256>>>(a, a + n0, n0);
    unsigned long long *h;
    CK(cudaMalloc(&h, 32));
    CK(cudaMemset(h, 0, 32));
    hashE<<<2048, 256>>>(a, n, h);
    size_t fm, tm;
    CK(cudaMemGetInfo(&fm, &tm));
    CK(cudaDeviceSynchronize());
    double t0 = now();
    Stats st;
    E *x = a;
    none *nv = nullptr;
    double ts;
    // digits of 8 bits: dst 4 digits + src 4 digits, skipping nothing (CUB gets the same 64 bits)
    if (w == "ip")
        st = sort<E, none, 14, 22, 1>(x, nv, nullptr, nullptr, n);
    else {
        cub::DoubleBuffer<E> d(a, b);
        size_t tb;
        CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, tb, d, n));
        void *t;
        CK(cudaMalloc(&t, tb));
        CK(cub::DeviceRadixSort::SortKeys(t, tb, d, n));
        CK(cudaDeviceSynchronize());
        cudaFree(t);
        x = d.Current();
        if (host && x != a) {
            CK(cudaMemcpy(a, x, n * 8, cudaMemcpyHostToDevice));
            x = a;
        }
        st.extra = tb + (host ? 0 : n * 8);
    }
    gsync();
    ts = now() - t0;
    hashE<<<2048, 256>>>(x, n, h + 2);
    uint64_t *off;
    if (b && !host) {
        cudaFree(x == a ? b : a);
    }
    CK(cudaMalloc(&off, 8ull * (V + 1)));
    CK(cudaDeviceSynchronize());
    double t1 = now();
    filll<<<1024, 256>>>(off, V, n);
    rows<<<2048, 256>>>(x, n, off);
    auto rit = thrust::make_reverse_iterator(off + V + 1);
    size_t tb;
    CK(cub::DeviceScan::InclusiveScan((void *)nullptr, tb, rit, rit, ::cuda::minimum<uint64_t>{}, (size_t)V + 1));
    void *t;
    CK(cudaMalloc(&t, tb));
    CK(cub::DeviceScan::InclusiveScan(t, tb, rit, rit, ::cuda::minimum<uint64_t>{}, (size_t)V + 1));
    CK(cudaDeviceSynchronize());
    cudaFree(t);
    uint32_t nt = (uint32_t)((n + T_ - 1) / T_);
    uint32_t *tk;
    uint8_t *ld;
    CK(cudaMalloc(&tk, 4));
    CK(cudaMalloc(&ld, nt));
    CK(cudaMemset(tk, 0, 4));
    CK(cudaMemset(ld, 0, nt));
    shrink<<<nt, 256>>>(x, n, tk, nt, ld);
    CK(cudaDeviceSynchronize());
    double tc = now() - t1;
    unsigned long long r[4];
    CK(cudaMemcpy(r, h, 32, cudaMemcpyDeviceToHost));
    unsigned long long z = 0;
    CK(cudaMemcpy(h, &z, 8, cudaMemcpyHostToDevice));
    hashC<<<2048, 256>>>((uint32_t *)x, off, V, n, h);
    unsigned long long q;
    CK(cudaMemcpy(&q, h, 8, cudaMemcpyDeviceToHost));
    bool ok = r[0] == r[2] && r[3] == 0 && q == r[0];
    printf(
        "%s %s sym=%d V=%u edges=%lu (%.1f GB) sort %.1f ms, offsets+compact %.1f ms, total %.1f ms, %.2f GEdges/s, extra %.1f MB, %s\n",
        w.c_str(), src.c_str(), sym, V, n, n * 8 / 1e9, ts * 1e3, tc * 1e3, (ts + tc) * 1e3, n / (ts + tc) / 1e9,
        st.extra / 1e6, ok ? "CSR verified" : "FAIL");
}
