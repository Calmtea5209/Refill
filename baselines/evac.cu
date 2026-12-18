// CUB-Host.  usage: evac n [budget_MB]
// Real "move part to host" sort, data starts and ends on the GPU. n keys in one arena of C keys.
//  e = keys that must leave so the rest r=n-e can use CUB with a second buffer (2r <= C). The evacuated keys are sorted
//  in pieces that fit
//  the free space, sent to host, the rest is sorted, and the runs come back through a backward in-place merge
//  (cub::DeviceMerge + block temp).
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
__global__ void lbound(const K *a, uint64_t na, const K *b, uint64_t *r) {
    K k = b[0];
    uint64_t lo = 0, hi = na;
    while (lo < hi) {
        uint64_t m = (lo + hi) / 2;
        if (a[m] < k)
            lo = m + 1;
        else
            hi = m;
    }
    *r = lo;
}
int main(int c, char **v) {
    uint64_t n = strtoull(v[1], 0, 10);
    uint64_t X = 32ull << 20;
    unsigned long long *h, o[4];
    CK(cudaMalloc(&h, 32));
    uint64_t *dr;
    CK(cudaMallocHost(&dr, 8));
    size_t TB = 96ull << 20;
    void *tmp;
    CK(cudaMalloc(&tmp, TB));
    size_t fr, tt;
    CK(cudaMemGetInfo(&fr, &tt));
    uint64_t C = (fr - (160ull << 20)) / 4;
    if (c > 2)
        C = std::min<uint64_t>(C, n + (uint64_t)(atof(v[2]) * 1e6 - TB) / 4);
    K *a;
    while (cudaMalloc(&a, C * 4) != cudaSuccess)
        C -= 8 << 20;
    if (n + 2 * X + (1 << 20) > C) {
        printf("evac n=%lu: free space too small\n", n);
        return 2;
    }
    uint64_t r = 2 * n <= C ? n : C / 2 / 1024 * 1024, e = n - r;
    uint64_t f = C - n;
    K *host = nullptr;
    if (e)
        CK(cudaMallocHost(&host, e * 4));
    auto sortk = [&](K *x, K *y, uint64_t m) -> K * {
        cub::DoubleBuffer<K> d(x, y);
        size_t tb;
        CK(cub::DeviceRadixSort::SortKeys((void *)nullptr, tb, d, m));
        if (tb > TB) {
            printf("temp %zu\n", tb);
            exit(1);
        }
        CK(cub::DeviceRadixSort::SortKeys(tmp, tb, d, m));
        return d.Current();
    };
    cudaStream_t sup;
    CK(cudaStreamCreateWithFlags(&sup, cudaStreamNonBlocking));
    cudaEvent_t ev[2];
    CK(cudaEventCreate(&ev[0]));
    CK(cudaEventCreate(&ev[1]));
    std::vector<double> T;
    double tp = 0, ts = 0, tm = 0;
    int pieces = 0;
    for (int rep = 0; rep < 3; rep++) {
        gen<<<2048, 256>>>(a, n);
        CK(cudaMemset(h, 0, 32));
        chk<<<2048, 256>>>(a, n, h);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        tp = ts = tm = 0;
        pieces = 0;
        std::vector<std::pair<uint64_t, uint64_t>>
            pc;  // sorted host runs; each evacuated run doubles the free space for the next one
        for (uint64_t hi = n; hi > r;) {
            uint64_t m = std::min(hi - r, C - hi);
            double t = now();
            K *s = sortk(a + hi - m, a + hi, m);
            CK(cudaDeviceSynchronize());
            ts += now() - t;
            t = now();
            CK(cudaMemcpy(host + (hi - m - r), s, m * 4, cudaMemcpyDeviceToHost));
            tp += now() - t;
            pc.push_back({hi - m - r, m});
            hi -= m;
            pieces++;
        }
        double t = now();
        K *s = sortk(a, a + r, r);
        CK(cudaDeviceSynchronize());
        if (s != a) {  // result landed in the second buffer: move back
            CK(cudaMemcpy(a, s, r * 4, cudaMemcpyDeviceToDevice));
        }
        CK(cudaDeviceSynchronize());
        ts += now() - t;
        uint64_t sz = r;
        std::reverse(pc.begin(), pc.end());  // largest run first, while free space is largest
        // return path is pipelined: the next chunk travels over PCIe on a second stream while the current one is merged
        for (auto &q : pc) {
            uint64_t m = q.second, left = m, na = sz, room = C - (sz + m);
            uint64_t k0 = (room - X) / 2;
            if (k0 < (4u << 20)) {
                k0 = room - X;
            }
            const bool two = k0 < room - X;
            int cur = 0;
            K *slot[2] = {a + C - k0, a + C - 2 * k0};
            K *w = (two ? a + C - 2 * k0 : a + C - k0) - X;
            auto up = [&](int s, uint64_t l, uint64_t k) {
                CK(cudaMemcpyAsync(slot[s] + (k0 - k), host + q.first + l - k, k * 4, cudaMemcpyHostToDevice, sup));
                CK(cudaEventRecord(ev[s], sup));
            };
            uint64_t k = std::min(k0, left);
            t = now();
            up(0, left, k);
            CK(cudaEventSynchronize(ev[0]));
            tp += now() - t;
            while (left) {
                K *b = slot[cur] + (k0 - k);
                left -= k;
                uint64_t kn = std::min(k0, left);
                if (two && kn)
                    up(cur ^ 1, left, kn);
                t = now();
                lbound<<<1, 1>>>(a, na, b, dr);
                CK(cudaStreamSynchronize(0));
                uint64_t i0 = *dr, ra = na - i0, nb = k;
                while (ra + nb) {
                    uint64_t x = std::min(X, ra + nb);
                    diag<<<1, 1>>>(a + i0, ra, b, nb, ra + nb - x, dr);
                    CK(cudaStreamSynchronize(0));
                    uint64_t i = *dr, j = ra + nb - x - i;
                    size_t tb;
                    K *dstp = a + left + i0 + i + j;
                    bool direct = left + i + j >= ra;
                    K *out = direct ? dstp : w;
                    CK(cub::DeviceMerge::MergeKeys((void *)nullptr, tb, a + i0 + i, ra - i, b + j, nb - j, out));
                    if (tb > TB) {
                        printf("mtemp\n");
                        exit(1);
                    }
                    CK(cub::DeviceMerge::MergeKeys(tmp, tb, a + i0 + i, ra - i, b + j, nb - j, out));
                    if (!direct)
                        CK(cudaMemcpyAsync(dstp, w, x * 4, cudaMemcpyDeviceToDevice, 0));
                    ra = i;
                    nb = j;
                }
                na = i0;
                CK(cudaStreamSynchronize(0));
                tm += now() - t;
                if (kn) {
                    t = now();
                    if (!two)
                        up(cur, left, kn);
                    else
                        cur ^= 1;
                    CK(cudaEventSynchronize(ev[cur]));
                    tp += now() - t;
                }
                k = kn;
            }
            sz += m;
        }
        T.push_back(now() - t0);
        chk<<<2048, 256>>>(a, n, h + 2);
        CK(cudaMemcpy(o, h, 32, cudaMemcpyDeviceToHost));
        if (o[2] || o[1] != o[3]) {
            printf("FAIL bad %llu sum %d\n", o[2], o[1] == o[3]);
            return 1;
        }
    }
    std::sort(T.begin(), T.end());
    printf(
        "evac n=%lu (%.1f GB of %.1f) e=%.2f GB pieces=%d  %.1f ms %.2f GK/s  [sort %.0f pcie %.0f merge %.0f] verified\n",
        n, n * 4e-9, tt * 1e-9, e * 4e-9, pieces, T[1] * 1e3, n / T[1] / 1e9, ts * 1e3, tp * 1e3, tm * 1e3);
}
