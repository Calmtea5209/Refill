// CUB-Merge.  usage: bmerge n budget_MB
// CUB + bounded-memory merge, GPU only, stable. Budget covers the side buffer, the merge block and CUB's temporary
// storage.
//  Runs of A keys are sorted with a side buffer of A keys, then merged one after another into the growing prefix,
//  backward and in place.
#include "driver.cuh"
#include <cub/device/device_merge.cuh>
using namespace ip;
typedef uint32_t K;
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
__global__ void diag(const K *a, uint64_t na, const K *b, uint64_t nb, uint64_t d, uint64_t *r) {
    uint64_t lo = d > nb ? d - nb : 0, hi = min(d, na);
    while (lo < hi) {
        uint64_t m = (lo + hi) / 2;
        if (!(b[d - 1 - m] < a[m]))
            lo = m + 1;
        else
            hi = m;
    }
    *r = lo;
}
int main(int c, char **v) {
    uint64_t n = strtoull(v[1], 0, 10);
    double budget = atof(v[2]) * 1e6;
    K *a;
    if (cudaMalloc(&a, n * 4)) {
        printf("bmerge: input does not fit\n");
        return 3;
    }
    size_t TB = 0;
    {
        cub::DoubleBuffer<K> d(a, a);
        CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, TB, d, std::min<uint64_t>(n, (uint64_t)(budget / 4))));
    }
    TB = std::max<size_t>(TB, 24u << 20);
    if (TB > budget * .7) {
        printf("bmerge: budget %.0f MB below CUB temporary storage\n", budget / 1e6);
        return 2;
    }
    uint64_t rest = (uint64_t)((budget - TB) / 4);
    uint64_t X = std::min<uint64_t>(std::max<uint64_t>(rest / 9, 1u << 20), 32u << 20);
    uint64_t A = rest - X;
    if (A >= n) {
        A = n;
        X = 1u << 20;
    }
    K *buf, *w;
    void *tmp;
    if (cudaMalloc(&buf, A * 4) || cudaMalloc(&w, X * 4) || cudaMalloc(&tmp, TB)) {
        printf("bmerge: budget does not fit\n");
        return 2;
    }
    uint64_t *dr;
    CK(cudaMallocHost(&dr, 8));
    unsigned long long *h, o[4];
    CK(cudaMalloc(&h, 32));
    std::vector<double> tt;
    double ts = 0;
    size_t k = 0;
    for (int rep = 0; rep < 5; rep++) {
        gen<<<2048, 256>>>(a, n);
        CK(cudaMemset(h, 0, 32));
        chk<<<2048, 256>>>(a, n, h);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        k = 0;
        for (uint64_t s = 0; s < n; s += A) {
            uint64_t m = std::min(A, n - s);
            cub::DoubleBuffer<K> d(a + s, buf);
            size_t tb;
            CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, tb, d, m));
            CK(cub::DeviceRadixSort::SortKeys(tmp, tb, d, m));
            if (d.Current() != a + s)
                CK(cudaMemcpyAsync(a + s, buf, m * 4, cudaMemcpyDeviceToDevice, 0));
            k++;
        }
        CK(cudaDeviceSynchronize());
        ts = now() - t0;
        for (uint64_t s = A; s < n; s += A) {
            uint64_t m = std::min(A, n - s), na = s, nb = m;
            CK(cudaMemcpyAsync(buf, a + s, m * 4, cudaMemcpyDeviceToDevice, 0));
            while (nb) {
                uint64_t x = std::min(
                    X * 4,
                    na +
                        // direct output when the target does not overlap unread input, otherwise through the block w
                        nb);
                diag<<<1, 1>>>(a, na, buf, nb, na + nb - x, dr);
                CK(cudaDeviceSynchronize());
                uint64_t i = *dr, j = na + nb - x - i;
                bool direct = i + j >= na;
                if (!direct && x > X) {
                    x = std::min(X, na + nb);
                    diag<<<1, 1>>>(a, na, buf, nb, na + nb - x, dr);
                    CK(cudaDeviceSynchronize());
                    i = *dr;
                    j = na + nb - x - i;
                    direct = i + j >= na;
                }
                K *out = direct ? a + i + j : w;
                size_t tb;
                CK(cub::DeviceMerge::MergeKeys((void *)nullptr, tb, a + i, na - i, buf + j, nb - j, out));
                if (tb > TB) {
                    printf("merge temp %zu\n", tb);
                    return 1;
                }
                CK(cub::DeviceMerge::MergeKeys(tmp, tb, a + i, na - i, buf + j, nb - j, out));
                if (!direct)
                    CK(cudaMemcpyAsync(a + i + j, w, x * 4, cudaMemcpyDeviceToDevice, 0));
                na = i;
                nb = j;
            }
        }
        CK(cudaDeviceSynchronize());
        tt.push_back(now() - t0);
        chk<<<2048, 256>>>(a, n, h + 2);
        CK(cudaMemcpy(o, h, 32, cudaMemcpyDeviceToHost));
        if (o[2] || o[1] != o[3]) {
            printf("bmerge FAIL bad %llu sum %d\n", o[2], o[1] == o[3]);
            return 1;
        }
    }
    std::sort(tt.begin(), tt.end());
    size_t ex = A * 4 + X * 4 + TB;
    printf(
        "bmerge n=%lu (%.1f GB) runs %zu %.1f ms %.2f GK/s (run sorts %.0f ms) extra %.1f MB (%.2f%%) verified min %.1f max %.1f\n",
        n, n * 4e-9, k, tt[2] * 1e3, n / tt[2] / 1e9, ts * 1e3, ex / 1e6, 100.0 * ex / (n * 4.0), tt[0] * 1e3,
        tt.back() * 1e3);
}
