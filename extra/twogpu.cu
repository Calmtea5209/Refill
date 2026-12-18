// Two-GPU split sort, for comparison with sorting on one GPU: n uniform 32-bit keys start on GPU g0.
// Half goes to GPU g1; each GPU sorts its half with CUB (two buffers); the GPUs swap the keys
// that cross the median; each merges its two runs with CUB; g1 sends its half back.
// The result is one contiguous sorted array on g0.  Timed from the first copy to the last.
// Usage: twogpu n runs [g0 g1]
#include <cub/cub.cuh>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <chrono>
#define CK(x)                                                                               \
    do {                                                                                    \
        cudaError_t e_ = (x);                                                               \
        if (e_ != cudaSuccess) {                                                            \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            exit(1);                                                                        \
        }                                                                                   \
    } while (0)
typedef uint32_t K;

__device__ __forceinline__ uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}
__global__ void gen(K *a, int64_t n, uint64_t seed) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        a[i] = (K)mix(seed + (uint64_t)i);
}
// order-independent checksums: sum of keys and sum of mixed keys
__global__ void csum(const K *a, int64_t n, unsigned long long *s) {
    unsigned long long s0 = 0, s1 = 0;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        s0 += a[i];
        s1 += mix(a[i]);
    }
    atomicAdd(&s[0], s0);
    atomicAdd(&s[1], s1);
}
__global__ void unsorted(const K *a, int64_t n, unsigned long long *bad) {
    unsigned long long c = 0;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i + 1 < n; i += (int64_t)gridDim.x * blockDim.x)
        c += a[i] > a[i + 1];
    if (c)
        atomicAdd(bad, c);
}
static K rd(int dev, const K *p) {
    K v;
    CK(cudaSetDevice(dev));
    CK(cudaMemcpy(&v, p, sizeof(K), cudaMemcpyDeviceToHost));
    return v;
}
static void sync2(int g0, int g1) {
    CK(cudaSetDevice(g0));
    CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(g1));
    CK(cudaDeviceSynchronize());
}
static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("usage: twogpu n runs [g0 g1]\n");
        return 1;
    }
    int64_t n = atoll(argv[1]);
    int runs = atoi(argv[2]);
    int g0 = argc > 3 ? atoi(argv[3]) : 0, g1 = argc > 4 ? atoi(argv[4]) : 1;
    if (n % 2)
        n++;
    const int64_t h = n / 2;
    cudaDeviceProp p0, p1;
    CK(cudaGetDeviceProperties(&p0, g0));
    CK(cudaGetDeviceProperties(&p1, g1));
    int acc01 = 0, acc10 = 0;
    CK(cudaDeviceCanAccessPeer(&acc01, g0, g1));
    CK(cudaDeviceCanAccessPeer(&acc10, g1, g0));
    int perf = -1;
    if (g0 != g1)
        cudaDeviceGetP2PAttribute(&perf, cudaDevP2PAttrPerformanceRank, g0, g1);
    printf("g0 %d %s, g1 %d %s, peer access %d/%d, p2p perf rank %d, n=%lld (%.2f GB)\n", g0, p0.name, g1, p1.name,
           acc01, acc10, perf, (long long)n, n * 4e-9);
    if (g0 != g1 && acc01 && acc10) {
        CK(cudaSetDevice(g0));
        cudaDeviceEnablePeerAccess(g1, 0);
        CK(cudaSetDevice(g1));
        cudaDeviceEnablePeerAccess(g0, 0);
        cudaGetLastError();
    }

    // GPU g0: the input, n keys = regions R0 = A[0,h) and R1 = A[h,n).  GPU g1: two buffers of h keys.
    K *A, *B0, *B1;
    void *t0 = nullptr, *t1 = nullptr, *m0 = nullptr, *m1 = nullptr;
    size_t ts0 = 0, ts1 = 0, ms0 = 0, ms1 = 0;
    unsigned long long *s0, *s1;
    CK(cudaSetDevice(g0));
    CK(cudaMalloc(&A, n * sizeof(K)));
    CK(cudaMalloc(&s0, 4 * sizeof(unsigned long long)));
    cudaStream_t q0, q1;
    CK(cudaStreamCreateWithFlags(&q0, cudaStreamNonBlocking));
    {
        cub::DoubleBuffer<K> d(A, A + h);
        CK(cub::DeviceRadixSort::SortKeys(nullptr, ts0, d, h, 0, 32, q0));
        CK(cub::DeviceMerge::MergeKeys(nullptr, ms0, A, h / 2, A + h / 2, h - h / 2, A + h, cuda::std::less<>{}, q0));
        CK(cudaMalloc(&t0, ts0));
        CK(cudaMalloc(&m0, ms0 + 256));
    }
    CK(cudaSetDevice(g1));
    CK(cudaMalloc(&B0, h * sizeof(K)));
    CK(cudaMalloc(&B1, h * sizeof(K)));
    CK(cudaMalloc(&s1, 4 * sizeof(unsigned long long)));
    CK(cudaStreamCreateWithFlags(&q1, cudaStreamNonBlocking));
    {
        cub::DoubleBuffer<K> d(B0, B1);
        CK(cub::DeviceRadixSort::SortKeys(nullptr, ts1, d, h, 0, 32, q1));
        CK(cub::DeviceMerge::MergeKeys(nullptr, ms1, B0, h / 2, B0 + h / 2, h - h / 2, B1, cuda::std::less<>{}, q1));
        CK(cudaMalloc(&t1, ts1));
        CK(cudaMalloc(&m1, ms1 + 256));
    }
    double extra0 = (ts0 + ms0) * 1e-6, extra1 = (ts1 + ms1) * 1e-6;
    printf("extra on g0 %.1f MB (CUB temp), on g1 %.2f GB (two buffers) + %.1f MB\n", extra0, 2.0 * h * 4e-9, extra1);

    std::vector<double> T, Tsend, Tsort, Tsplit, Tswap, Tlocal, Tmerge, Tback, Tcopy;
    int wrong = 0;
    for (int r = -1; r < runs; r++) {  // r = -1: warm-up
        CK(cudaSetDevice(g0));
        gen<<<4096, 256, 0, q0>>>(A, n, 0x9e3779b97f4a7c15ULL * (r + 7));
        CK(cudaMemsetAsync(s0, 0, 32, q0));
        csum<<<4096, 256, 0, q0>>>(A, n, s0);
        CK(cudaStreamSynchronize(q0));
        unsigned long long before[2];
        CK(cudaMemcpy(before, s0, 16, cudaMemcpyDeviceToHost));
        sync2(g0, g1);

        double ta = now(), tb;
        // 1. send R1 = A[h,n) to g1
        CK(cudaMemcpyPeerAsync(B0, g1, A + h, g0, h * sizeof(K), q0));
        CK(cudaStreamSynchronize(q0));
        tb = now();
        double tsend = tb - ta;
        ta = tb;
        // 2. both sort h keys
        CK(cudaSetDevice(g0));
        cub::DoubleBuffer<K> d0(A, A + h);
        CK(cub::DeviceRadixSort::SortKeys(t0, ts0, d0, h, 0, 32, q0));
        CK(cudaSetDevice(g1));
        cub::DoubleBuffer<K> d1(B0, B1);
        CK(cub::DeviceRadixSort::SortKeys(t1, ts1, d1, h, 0, 32, q1));
        CK(cudaStreamSynchronize(q0));
        CK(cudaStreamSynchronize(q1));
        tb = now();
        double tsort = tb - ta;
        ta = tb;
        K *X0 = d0.Current(), *Y0 = d0.Alternate(), *X1 = d1.Current(), *Y1 = d1.Alternate();
        // 3. split: k keys of g1 and h-k keys of g0 are the lowest h
        int64_t lo = 0, hi = h, k = 0;
        while (true) {
            k = (lo + hi) / 2;
            int64_t i = h - k;
            if (k > 0 && i < h && rd(g1, X1 + k - 1) > rd(g0, X0 + i))
                hi = k - 1;
            else if (i > 0 && k < h && rd(g0, X0 + i - 1) > rd(g1, X1 + k))
                lo = k + 1;
            else
                break;
        }
        tb = now();
        double tsplit = tb - ta;
        ta = tb;
        // The merge on g0 writes to Y0, so g0 keeps the lower half if Y0 = R0 and the upper half otherwise.
        bool keepLow = (Y0 == A);
        int64_t i = h - k, m = keepLow ? k : i;  // m keys go each way
        // 4. swap m keys each way into the free buffers
        if (keepLow) {
            CK(cudaMemcpyPeerAsync(Y1, g1, X0 + i, g0, m * sizeof(K), q0));
            CK(cudaMemcpyPeerAsync(Y0, g0, X1, g1, m * sizeof(K), q1));
        } else {
            CK(cudaMemcpyPeerAsync(Y1, g1, X0, g0, m * sizeof(K), q0));
            CK(cudaMemcpyPeerAsync(Y0, g0, X1 + k, g1, m * sizeof(K), q1));
        }
        CK(cudaStreamSynchronize(q0));
        CK(cudaStreamSynchronize(q1));
        tb = now();
        double tswap = tb - ta;
        ta = tb;
        // 5. put the received keys where the sent ones were
        CK(cudaSetDevice(g0));
        CK(cudaMemcpyAsync(keepLow ? X0 + i : X0, Y0, m * sizeof(K), cudaMemcpyDeviceToDevice, q0));
        CK(cudaSetDevice(g1));
        CK(cudaMemcpyAsync(keepLow ? X1 : X1 + k, Y1, m * sizeof(K), cudaMemcpyDeviceToDevice, q1));
        CK(cudaStreamSynchronize(q0));
        CK(cudaStreamSynchronize(q1));
        tb = now();
        double tlocal = tb - ta;
        ta = tb;
        // 6. merge the two sorted runs on each GPU
        int64_t c0 = i, c1 = k;  // length of the first run on g0 and on g1, in both cases
        CK(cudaSetDevice(g0));
        CK(cub::DeviceMerge::MergeKeys(m0, ms0, X0, c0, X0 + c0, h - c0, Y0, cuda::std::less<>{}, q0));
        CK(cudaSetDevice(g1));
        CK(cub::DeviceMerge::MergeKeys(m1, ms1, X1, c1, X1 + c1, h - c1, Y1, cuda::std::less<>{}, q1));
        CK(cudaStreamSynchronize(q0));
        CK(cudaStreamSynchronize(q1));
        tb = now();
        double tmerge = tb - ta;
        ta = tb;
        // 7. g1's half back into the other region of A
        K *dst = keepLow ? A + h : A;
        CK(cudaMemcpyPeerAsync(dst, g0, Y1, g1, h * sizeof(K), q0));
        CK(cudaStreamSynchronize(q0));
        tb = now();
        double tback = tb - ta;
        double tot = tsend + tsort + tsplit + tswap + tlocal + tmerge + tback;

        // check: sorted, same multiset
        CK(cudaSetDevice(g0));
        CK(cudaMemsetAsync(s0, 0, 32, q0));
        csum<<<4096, 256, 0, q0>>>(A, n, s0);
        unsorted<<<4096, 256, 0, q0>>>(A, n, s0 + 2);
        CK(cudaStreamSynchronize(q0));
        unsigned long long after[3];
        CK(cudaMemcpy(after, s0, 24, cudaMemcpyDeviceToHost));
        bool ok = after[0] == before[0] && after[1] == before[1] && after[2] == 0;
        if (!ok)
            wrong++;
        printf(
            "run %d: %s total %.2f ms  send %.2f sort %.2f split %.2f swap %.2f (%lld keys each way) local %.2f merge %.2f back %.2f  keepLow %d%s\n",
            r, r < 0 ? "warm-up" : "", tot, tsend, tsort, tsplit, tswap, (long long)m, tlocal, tmerge, tback,
            (int)keepLow, ok ? "" : "  WRONG");
        if (r >= 0) {
            T.push_back(tot);
            Tsend.push_back(tsend);
            Tsort.push_back(tsort);
            Tsplit.push_back(tsplit);
            Tswap.push_back(tswap);
            Tlocal.push_back(tlocal);
            Tmerge.push_back(tmerge);
            Tback.push_back(tback);
            Tcopy.push_back(tsend + tswap + tback);
        }
    }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    };
    printf(
        "TWOGPU n=%lld %.2f GB  median %.2f ms (min %.2f max %.2f, %d runs)  send %.2f sort %.2f split %.2f swap %.2f local %.2f merge %.2f back %.2f  copies between GPUs %.2f  %s\n",
        (long long)n, n * 4e-9, med(T), *std::min_element(T.begin(), T.end()), *std::max_element(T.begin(), T.end()),
        runs, med(Tsend), med(Tsort), med(Tsplit), med(Tswap), med(Tlocal), med(Tmerge), med(Tback), med(Tcopy),
        wrong ? "WRONG" : "all correct");
    return wrong != 0;
}
