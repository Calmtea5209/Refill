// cost of backing the planned-placement room with physical memory through the CUDA VMM API,
// inside an address range reserved around the input.  usage: vmm <input bytes> <room fraction, e.g. 0.021>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <algorithm>
#define CU(x)                                            \
    do {                                                 \
        CUresult r_ = (x);                               \
        if (r_ != CUDA_SUCCESS) {                        \
            const char *s;                               \
            cuGetErrorString(r_, &s);                    \
            printf("%s:%d %s\n", __FILE__, __LINE__, s); \
            exit(1);                                     \
        }                                                \
    } while (0)
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int c, char **v) {
    size_t in = strtoull(v[1], 0, 10);
    double fr = atof(v[2]);
    cudaFree(0);
    CUdevice d;
    CU(cuCtxGetDevice(&d));
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = d;
    size_t g;
    CU(cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    auto up = [&](size_t x) {
        return (x + g - 1) / g * g;
    };
    size_t room = up((size_t)(in * fr)), inb = up(in);
    CUdeviceptr base;
    CU(cuMemAddressReserve(&base, room + inb, 0, 0, 0));
    CUmemAccessDesc a = {};
    a.location = p.location;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUmemGenericAllocationHandle hin;
    CU(cuMemCreate(&hin, inb, &p, 0));
    CU(cuMemMap(base + room, inb, 0, hin, 0));
    CU(cuMemSetAccess(base + room, inb, &a, 1));
    std::vector<double> tm, tu, tc;
    for (int r = 0; r < 11; r++) {
        cudaDeviceSynchronize();
        double s = now();
        CUmemGenericAllocationHandle h;
        CU(cuMemCreate(&h, room, &p, 0));
        CU(cuMemMap(base, room, 0, h, 0));
        CU(cuMemSetAccess(base, room, &a, 1));
        cudaDeviceSynchronize();
        double m = now();
        CU(cuMemUnmap(base, room));
        CU(cuMemRelease(h));
        cudaDeviceSynchronize();
        double e = now();
        void *q;
        double s2 = now();
        cudaMalloc(&q, room);
        cudaDeviceSynchronize();
        double e2 = now();
        cudaFree(q);
        if (r) {
            tm.push_back(m - s);
            tu.push_back(e - m);
            tc.push_back(e2 - s2);
        }
    }
    std::sort(tm.begin(), tm.end());
    std::sort(tu.begin(), tu.end());
    std::sort(tc.begin(), tc.end());
    printf(
        "vmm input %.1f GB room %.1f MB granularity %zu KB: create+map+access %.3f ms, unmap+release %.3f ms, cudaMalloc same size %.3f ms (medians of 10)\n",
        in / 1e9, room / 1e6, g >> 10, tm[5] * 1e3, tu[5] * 1e3, tc[5] * 1e3);
}
