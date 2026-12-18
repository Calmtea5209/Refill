// remap.cpp: time to rearrange 2 MB pages with cuMemMap instead of copying.  usage: remap <GB>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <random>
#define CK(x)                          \
    do {                               \
        CUresult r = (x);              \
        if (r != CUDA_SUCCESS) {       \
            const char *s;             \
            cuGetErrorString(r, &s);   \
            printf("%s: %s\n", #x, s); \
            exit(1);                   \
        }                              \
    } while (0)
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int c, char **v) {
    double gb = c > 1 ? atof(v[1]) : 8;
    CK(cuInit(0));
    CUdevice d;
    CK(cuDeviceGet(&d, 0));
    CUcontext x;
    CK(cuDevicePrimaryCtxRetain(&x, d));
    CK(cuCtxSetCurrent(x));
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = d;
    size_t g;
    CK(cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t n = (size_t)(gb * 1e9) / g, sz = n * g;
    std::vector<CUmemGenericAllocationHandle> h(n);
    for (auto &q : h)
        CK(cuMemCreate(&q, g, &p, 0));
    CUdeviceptr va;
    CK(cuMemAddressReserve(&va, sz, 0, 0, 0));
    CUmemAccessDesc a = {};
    a.location = p.location;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (size_t i = 0; i < n; i++)
        CK(cuMemMap(va + i * g, g, 0, h[i], 0));
    CK(cuMemSetAccess(va, sz, &a, 1));
    for (size_t i = 0; i < n; i++)
        CK(cuMemsetD32(va + i * g, (unsigned)i, g / 4));
    CK(cuCtxSynchronize());
    std::mt19937 rng(1);
    std::vector<size_t> perm(n);
    for (size_t i = 0; i < n; i++)
        perm[i] = i;
    std::vector<double> tu, tm, ta, tt;
    std::vector<size_t> last;
    for (int r = 0; r < 5; r++) {
        std::shuffle(perm.begin(), perm.end(), rng);
        double t0 = now();
        CK(cuMemUnmap(va, sz));
        double t1 = now();
        for (size_t i = 0; i < n; i++)
            CK(cuMemMap(va + i * g, g, 0, h[perm[i]], 0));
        double t2 = now();
        CK(cuMemSetAccess(va, sz, &a, 1));
        double t3 = now();
        tu.push_back(t1 - t0);
        tm.push_back(t2 - t1);
        ta.push_back(t3 - t2);
        tt.push_back(t3 - t0);
        for (size_t i = 0; i < n; i += n / 64 + 1) {
            unsigned w;
            CK(cuMemcpyDtoH(&w, va + i * g, 4));
            if (w != (unsigned)perm[i]) {
                printf("WRONG page %zu\n", i);
                return 1;
            }
        }
    }
    for (auto *q : {&tu, &tm, &ta, &tt})
        std::sort(q->begin(), q->end());
    printf(
        "remap %.1f GB, %zu pages of %zu KB: unmap %.1f ms, map %.1f ms, access %.1f ms, total %.1f ms (%.2f us per page), checked\n",
        sz * 1e-9, n, g / 1024, tu[2] * 1e3, tm[2] * 1e3, ta[2] * 1e3, tt[2] * 1e3, tt[2] * 1e6 / n);
}
