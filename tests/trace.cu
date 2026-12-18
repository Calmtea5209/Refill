// Figure 1: records every chunk release and take during one whole sort and prints the events.  usage: trace n
#define TRACE
#include "driver.cuh"
using namespace ip;
__global__ void gen(uint32_t *a, uint64_t n) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = i + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        a[i] = (uint32_t)(x ^ (x >> 31));
    }
}
__global__ void tnow(unsigned long long *o) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    *o = t;
}
int main(int c, char **v) {
    uint64_t n = strtoull(v[1], 0, 10);
    uint32_t *a;
    CK(cudaMalloc(&a, n * 4));
    gen<<<2048, 256>>>(a, n);
    TraceEv *ev;
    size_t cap = 40u << 20;
    CK(cudaMalloc(&ev, cap * sizeof(TraceEv)));
    CK(cudaMemcpyToSymbol(g_tr, &ev, 8));
    unsigned z = 0;
    uint32_t *x = a;
    none *nv = nullptr;
    reserve(200u << 20);
    sort<uint32_t, none, 14, 44, 1>(x, nv, nullptr, nullptr, n);
    gen<<<2048, 256>>>(a, n);
    CK(cudaMemcpyToSymbol(g_trn, &z, 4));
    CK(cudaDeviceSynchronize());
    unsigned long long *tt;
    CK(cudaMalloc(&tt, 16));
    tnow<<<1, 1>>>(tt);
    x = a;
    Stats st = sort<uint32_t, none, 14, 44, 1>(x, nv, nullptr, nullptr, n);
    tnow<<<1, 1>>>(tt + 1);
    unsigned k;
    CK(cudaMemcpyFromSymbol(&k, g_trn, 4));
    std::vector<TraceEv> h(k);
    CK(cudaMemcpy(h.data(), ev, k * sizeof(TraceEv), cudaMemcpyDeviceToHost));
    unsigned long long t2[2];
    CK(cudaMemcpy(t2, tt, 16, cudaMemcpyDeviceToHost));
    printf("# n %lu chunks %lu events %u start %llu end %llu hist %.3f pass %.3f perm %.3f ms\n", n, (n + 16383) >> 14,
           k, t2[0], t2[1], st.t_hist * 1e3, st.t_pass * 1e3, st.t_perm * 1e3);
    for (auto &e : h)
        printf("%u %u %llu\n", e.p, e.kind, e.t);
}
