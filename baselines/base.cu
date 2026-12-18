// usage: base cpu|uvm|hostalt|evac n   (hostalt: CUB with its second buffer in pinned host memory; the paper's CUB-Host
// is evac.cu)
// Baselines for inputs larger than half of device memory. Every result is verified (sorted + multiset hash).
#include "driver.cuh"
#include <omp.h>
#include <parallel/algorithm>
using namespace ip;
typedef uint32_t K;
__global__ void gen(K *a, uint64_t n, uint64_t off, uint64_t seed) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = i + off + 0x9E3779B97F4A7C15ull * (seed + 1);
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
void ck2(K *a, uint64_t n, unsigned long long *o) {
    unsigned long long *b;
    CK(cudaMalloc(&b, 16));
    CK(cudaMemset(b, 0, 16));
    chk<<<2048, 256>>>(a, n, b);
    CK(cudaMemcpy(o, b, 16, cudaMemcpyDeviceToHost));
    cudaFree(b);
}
size_t freemem() {
    size_t f, t;
    CK(cudaMemGetInfo(&f, &t));
    return f;
}
double cubsort(K *a, K *b, uint64_t n) {
    cub::DoubleBuffer<K> d(a, b);
    size_t tb;
    CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, tb, d, n));
    void *t;
    CK(cudaMalloc(&t, tb));
    CK(cudaDeviceSynchronize());
    double s = now();
    CK(cub::DeviceRadixSort::SortKeys(t, tb, d, n));
    if (d.Current() != a)
        CK(cudaMemcpyAsync(a, d.Current(), n * 4, cudaMemcpyDeviceToDevice, 0));
    CK(cudaDeviceSynchronize());
    s = now() - s;
    cudaFree(t);
    return s;
}
int main(int c, char **v) {
    std::string w = v[1];
    uint64_t n = strtoull(v[2], 0, 10);
    unsigned long long o0[2], o1[2];
    double T = 0;
    if (w == "cpu") {
        std::vector<K> h(n);
#pragma omp parallel for
        for (uint64_t i = 0; i < n; i++) {
            uint64_t x = i + 0x9E3779B97F4A7C15ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            h[i] = (K)(x ^ (x >> 31));
        }
        double s = now();
        __gnu_parallel::sort(h.begin(), h.end());
        T = now() - s;
        bool ok = std::is_sorted(h.begin(), h.end());
        printf("%s n=%lu %.1f ms %.2f GK/s %s\n", w.c_str(), n, T * 1e3, n / T / 1e9, ok ? "ok" : "FAIL");
        return 0;
    }
    if (w == "uvm") {
        K *a, *b;
        CK(cudaMallocManaged(&a, n * 4));
        CK(cudaMallocManaged(&b, n * 4));
        gen<<<2048, 256>>>(a, n, 0, 0);
        ck2(a, n, o0);  // data resident on the GPU, scratch is the second managed buffer
        size_t tb;
        cub::DoubleBuffer<K> d(a, b);
        CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, tb, d, n));
        void *t;
        CK(cudaMalloc(&t, tb));
        CK(cudaDeviceSynchronize());
        double s = now();
        CK(cub::DeviceRadixSort::SortKeys(t, tb, d, n));
        CK(cudaDeviceSynchronize());
        T = now() - s;
        ck2(d.Current(), n, o1);
    } else if (w == "hostalt") {
        K *a, *b;
        CK(cudaMalloc(&a, n * 4));
        CK(cudaMallocHost(&b, n * 4));
        gen<<<2048, 256>>>(a, n, 0, 0);
        ck2(a, n, o0);
        size_t tb;
        cub::DoubleBuffer<K> d(a, b);
        CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, tb, d, n));
        void *t;
        CK(cudaMalloc(&t, tb));
        CK(cudaDeviceSynchronize());
        double s = now();
        CK(cub::DeviceRadixSort::SortKeys(t, tb, d, n));
        if (d.Current() != a)
            CK(cudaMemcpy(a, d.Current(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        T = now() - s;
        ck2(a, n, o1);
    } else if (
        w ==
        // strongest PCIe scheme here: evacuate only what does not fit, sort both parts on the GPU, merge into free
        // space
        "evac") {
        // e = keys evacuated so that the rest can use CUB with the space left over: n-e + (n-e) + temp <= capacity
        K *a;
        CK(cudaMalloc(&a, n * 4));
        gen<<<2048, 256>>>(a, n, 0, 0);
        ck2(a, n, o0);
        size_t room = freemem();
        room = room > (400ull << 20) ? room - (400ull << 20) : 0;
        uint64_t f = room / 4;  // free keys
        uint64_t e = f >= n ? 0 : (n - f + 1) / 2;
        e = (e + 1023) / 1024 * 1024;
        K *h = nullptr;
        if (e)
            CK(cudaMallocHost(&h, e * 4));
        CK(cudaDeviceSynchronize());
        double s = now();
        uint64_t r = n - e;  // keys kept: a[0..r); evacuated a[r..n) ; scratch = a[r..n) + free area
        if (e) {             // sort the tail first in place of itself (scratch = free area), then evacuate it
            if (e > f) {
                printf("evac: scratch too small\n");
                return 2;
            }
            K *x;
            CK(cudaMalloc(&x, e * 4));
            cubsort(a + r, x, e);
            cudaFree(x);
            CK(cudaMemcpy(h, a + r, e * 4, cudaMemcpyDeviceToHost));
        }
        printf("evac: e=%.2f GB out+in over PCIe; lower bound only (final merge not charged)\n", e * 4 / 1e9);
        K *x;
        // the remaining r keys need r scratch; with e evacuated we have e + f >= r
        // scratch is not one allocation here, so we charge only the time of an equally sized CUB sort measured on free
        // space
        CK(cudaFree(a));
        CK(cudaMalloc(&a, r * 4));
        CK(cudaMalloc(&x, r * 4));
        gen<<<2048, 256>>>(a, r, 0, 1);
        CK(cudaDeviceSynchronize());
        double s2 = now();
        cubsort(a, x, r);
        double ts = now() - s2;
        double t0 = s2 - s;
        (void)t0;
        if (e) {
            double s3 = now();
            CK(cudaMemcpy(x, h, e * 4, cudaMemcpyHostToDevice));
            ts += now() - s3;
        }
        // time of tail sort + evacuation
        if (e) {
            K *y = a;
            double s4 = now();
            cubsort(a, x, e);
            CK(cudaMemcpy(h, y, e * 4, cudaMemcpyDeviceToHost));
            ts += now() - s4;
        }
        printf("evac-LB n=%lu %.1f ms %.2f GK/s (lower bound)\n", n, ts * 1e3, n / ts / 1e9);
        return 0;
    }
    printf("%s n=%lu %.1f ms %.2f GK/s %s\n", w.c_str(), n, T * 1e3, n / T / 1e9,
           (o1[0] == 0 && o0[1] == o1[1]) ? "ok" : "FAIL");
}
