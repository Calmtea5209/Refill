// usage: slack one dist blocks | slack scat blocks... | slack stress reps | slack dep ...
//   one: smallest number of spare chunks that completes a sort with this many concurrent blocks (Figure 6)
//   scat: the same for the input of Proposition 4.9; build with -DDELAY=8000000 to delay the first tile
//   stress: sorts at exactly the predicted need sigma with 1 to 1024 blocks
#define EXP
#include "driver.cuh"
using namespace ip;
typedef uint32_t K;
constexpr int S = 14, IPT = 44, T = BT * IPT;
__global__ void gen(K *a, uint64_t n, int dist) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t x = i + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        x ^= x >> 31;
        K k = (K)x;
        if (dist == 1)
            k = (K)i;
        if (dist == 2)
            k = (K)(x % 10);
        if (dist == 3) {
            k = ((uint32_t)((i / (16384 * 1)) % 256)) * 0x01010101u;
        }
        if (dist == 4)
            k = (K)(x & (x >> 7) & (x >> 17));
        if (dist == 5)
            k = (K)(n - i);
        a[i] = k;
    }
}
__global__ void chk(const K *a, uint64_t n, unsigned long long *b) {
    unsigned long long c = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i + 1 < n; i += (uint64_t)gridDim.x * blockDim.x)
        c += a[i] > a[i + 1];
    atomicAdd(b, c);
}
// sequential requirement sigma: simulate tile-by-tile on the host for all 4 passes
int sigma(const std::vector<K> &in, int mode, int nd = 4) {
    std::vector<K> a = in, o(in.size());
    uint64_t n = a.size();
    uint32_t L = (n + ((1u << S) - 1)) >> S;
    int best = 0;
    for (int d = 0; d < nd; d++) {
        std::vector<uint64_t> st(R + 1, 0);
        for (K k : a)
            st[((k >> (8 * d)) & 255) + 1]++;
        for (int b = 0; b < R; b++)
            st[b + 1] += st[b];
        std::vector<char> op(L, 0);
        int used = 0;
        for (int b = 0; b < R; b++)
            if (st[b + 1] > st[b]) {
                uint32_t c = st[b] >> S;
                if (!op[c]) {
                    op[c] = 1;
                    used++;
                }
            }
        best = std::max(best, used);
        std::vector<uint64_t> cur(st.begin(), st.begin() + R);
        uint32_t freed = 0;
        for (uint64_t t = 0; t * T < n; t++) {
            uint64_t e = std::min(n, (t + 1) * T);
            uint32_t fc = e == n ? L : (uint32_t)(e >> S);
            if (mode == 1) {
                used -= fc - freed;
                freed = fc;
            }
            for (uint64_t i = t * T; i < e; i++) {
                int b = (a[i] >> (8 * d)) & 255;
                uint64_t p = cur[b]++;
                o[p] = a[i];
                uint32_t c = p >> S;
                if ((p & ((1u << S) - 1)) == 0 && !op[c]) {
                    op[c] = 1;
                    used++;
                }
            }
            best = std::max(best, used);
            if (mode == 2) {
                used -= fc - freed;
                freed = fc;
            }
        }
        a.swap(o);
    }
    return best;
}
static std::vector<K> g_adv;
static int g_nd = 4;
template <int MODE> bool attempt(K *a, uint64_t n, int dist, int slack, int workers) {
    if (dist == 6)
        CK(cudaMemcpy(a, g_adv.data(), n * 4, cudaMemcpyHostToDevice));
    else
        gen<<<2048, 256>>>(a, n, dist);
    unsigned z = 0;
    CK(cudaMemcpyToSymbol(g_abort, &z, 4));
    K *x = a;
    none *v = nullptr;
    sort<K, none, S, IPT, MODE, true>(x, v, nullptr, nullptr, n, true, slack, g_nd, workers);
    unsigned ab;
    CK(cudaMemcpyFromSymbol(&ab, g_abort, 4));
    if (ab)
        return false;
    unsigned long long *b;
    CK(cudaMalloc(&b, 8));
    CK(cudaMemset(b, 0, 8));
    chk<<<2048, 256>>>(a, n, b);
    unsigned long long r;
    CK(cudaMemcpy(&r, b, 8, cudaMemcpyDeviceToHost));
    cudaFree(b);
    if (r) {
        printf("WRONG RESULT\n");
        exit(1);
    }
    return true;
}
template <int MODE> int minslack(K *a, uint64_t n, int dist, int workers, int hi) {
    int lo = 0;  // largest failing
    while (hi - lo > 1) {
        int m = (lo + hi) / 2;
        bool ok = true;
        for (int r = 0; r < 3 && ok; r++)
            ok = attempt<MODE>(a, n, dist, m, workers);
        if (ok)
            hi = m;
        else
            lo = m;
    }
    return hi;
}
// Adversarial input: every bucket b>=1 begins at position C-1 (mod C) of its own chunk, and the first keys of the input
// are two of each such bucket.
// The pass opens R chunks in advance and R-1 more as soon as the first tile is placed, before a single chunk has been
// read completely: 2R-1 in total.
static void makeAdv(uint64_t C) {
    const uint64_t k = 2;
    std::vector<uint64_t> sz(R);
    sz[0] = k * C + C - 1;
    for (int b = 1; b < R; b++)
        sz[b] = k * C;
    sz[R - 1] = k * C;
    g_adv.clear();
    std::vector<uint64_t> left = sz;
    for (int rep = 0; rep < 2; rep++)
        for (int b = 1; b < R; b++) {
            g_adv.push_back(b);
            left[b]--;
        }
    for (int b = 0; b < R; b++)
        for (uint64_t i = 0; i < left[b]; i++)
            g_adv.push_back(b);
}
// Input on which every other block depends on the first: the first tile opens R-1 chunks; tiles 1..P-1 each hold one
// key for every chunk that the first tile opens, and otherwise keys of bucket 0, which fill new chunks.  If the first
// tile is the last to take its chunks, releasing after the write needs 2R-2+ceil(M0/C) chunks, M0 = keys of bucket 0 in
// the first P tiles.
static void makeDep(uint64_t C, uint64_t P) {
    std::vector<uint64_t> sz(R, 2 * C);
    sz[0] = ((P * T + C - 1) / C + 4) * C + C - 1;
    g_adv.clear();
    std::vector<uint64_t> left = sz;
    auto put = [&](int b, uint64_t k) {
        for (uint64_t i = 0; i < k; i++)
            g_adv.push_back(b);
        left[b] -= k;
    };
    for (int rep = 0; rep < 2; rep++)
        for (int b = 1; b < R; b++)
            put(b, 1);
    put(0, T - 2 * (R - 1));
    for (uint64_t t = 1; t < P; t++) {
        for (int b = 1; b < R; b++)
            put(b, 1);
        put(0, T - (R - 1));
    }
    for (int b = 0; b < R; b++)
        put(b, left[b]);
}
int dep(int c, char **v) {
    for (int i = 2; i < c; i++) {
        uint64_t P = atoi(v[i]);
        makeDep(1u << S, P);
        uint64_t m = g_adv.size();
        g_nd = 1;
        K *a;
        CK(cudaMalloc(&a, m * 4));
        int s1 = sigma(g_adv, 1, 1), s2 = sigma(g_adv, 2, 1);
        uint64_t C = 1u << S, M0 = P * T - 2 * (R - 1) - (P - 1) * (R - 1), o = 2 * R - 1 + (M0 + C - 1) / C - 1;
        printf(
            "dep P %lu n %lu sigma: load-before-wait %d, release-after-write %d; predicted: load-before-wait %lu (all P blocks started, first one last), release-after-write %lu; bounds %d and %lu\n",
            P, m, s1, s2, o - P * T / C, o, 2 * R - 1, 2 * R - 1 + (P * T + C - 1) / C);
        fflush(stdout);
        int m1 = minslack<1>(a, m, 6, P, 900), m2 = minslack<2>(a, m, 6, P, 2600);
        printf("  dep workers %lu  min slack: LBW %d  release-after-write %d\n", P, m1, m2);
        fflush(stdout);
        cudaFree(a);
    }
    return 0;
}
// Like makeDep, but the dependent tiles are spread out: each spans a chunk border, no two touch the same chunk, and the
// tiles between hold only bucket 0 and can finish.
// With the first tile last, releasing after the write keeps two input chunks per dependent tile.  Returns the predicted
// needs.
static void makeScat(uint64_t C, uint64_t P, uint64_t &pL, uint64_t &pR) {
    std::vector<char> dep(1, 1);
    std::vector<char> held(1, 1);
    uint64_t k = 1, t = 0;  // tile 0 is dependent by being first
    while (k < P) {
        t++;
        uint64_t c0 = t * T / C, c1 = ((t + 1) * T - 1) / C;
        bool ok = c1 > c0 && c0 >= held.size();
        dep.push_back(ok);
        if (ok) {
            held.resize(c1 + 1, 0);
            held[c0] = held[c1] = 1;
            k++;
        }
    }
    uint64_t tiles = t + 1, M = tiles * T;
    std::vector<uint64_t> sz(R, 2 * C);
    while (sz[1] < P + 4)
        for (int b = 1; b < R; b++)
            sz[b] += C;
    uint64_t M0 = M - 2 * (R - 1) - (P - 1) * (R - 1);
    sz[0] = (M0 / C + 8) * C + C - 1;
    g_adv.clear();
    std::vector<uint64_t> left = sz;
    auto put = [&](int b, uint64_t q) {
        for (uint64_t i = 0; i < q; i++)
            g_adv.push_back(b);
        left[b] -= q;
    };
    for (int rep = 0; rep < 2; rep++)
        for (int b = 1; b < R; b++)
            put(b, 1);
    put(0, T - 2 * (R - 1));
    for (uint64_t i = 1; i < tiles; i++) {
        if (dep[i]) {
            for (int b = 1; b < R; b++)
                put(b, 1);
            put(0, T - (R - 1));
        } else
            put(0, T);
    }
    for (int b = 0; b < R; b++)
        put(b, left[b]);
    uint64_t full = M / C, h = 0;
    for (uint64_t i = 0; i < full; i++)
        h += i < held.size() && held[i];
    uint64_t o = 2 * R - 1 + (M0 + C - 1) / C - 1;
    pL = o - full;
    pR = o - (full - h);
}
int scat(int c, char **v) {
    for (int i = 2; i < c; i++) {
        uint64_t P = atoi(v[i]), pL, pR;
        makeScat(1u << S, P, pL, pR);
        uint64_t m = g_adv.size();
        g_nd = 1;
        K *a;
        CK(cudaMalloc(&a, m * 4));
        int s1 = sigma(g_adv, 1, 1), s2 = sigma(g_adv, 2, 1);
        uint64_t C = 1u << S;
        printf(
            "scat P %lu n %lu sigma: load-before-wait %d, release-after-write %d; predicted: load-before-wait %lu, release-after-write %lu; bounds %d, %lu (consecutive tiles), %lu (2P)\n",
            P, m, s1, s2, pL, pR, 2 * R - 1, 2 * R - 1 + (P * T + C - 1) / C, 2 * R - 1 + 2 * P);
        fflush(stdout);
        int m1 = minslack<1>(a, m, 6, P, 900), m2 = minslack<2>(a, m, 6, P, 2600);
        printf("  scat workers %lu  min slack: LBW %d  release-after-write %d\n", P, m1, m2);
        fflush(stdout);
        cudaFree(a);
    }
    return 0;
}
// stress: every attempt gets exactly the sequential need sigma of its input (the theorem says this is enough for any
// number of blocks)
int stress(int c, char **v) {
    int reps = atoi(v[2]);
    uint64_t n = 1ull << 27;
    K *a;
    CK(cudaMalloc(&a, n * 4));
    int bad = 0, tot = 0;
    for (int dist : {6, 0, 1, 2, 3, 4, 5}) {
        uint64_t m = n;
        std::vector<K> h;
        if (dist == 6) {
            makeAdv(1u << S);
            m = g_adv.size();
            h = g_adv;
            g_nd = 1;
        } else {
            g_nd = 4;
            gen<<<2048, 256>>>(a, n, dist);
            h.resize(n);
            CK(cudaMemcpy(h.data(), a, n * 4, cudaMemcpyDeviceToHost));
        }
        int s1 = sigma(h, 1, g_nd);
        for (int w : {1, 4, 16, 64, 256, 1024}) {
            int f = 0;
            for (int r = 0; r < reps; r++)
                f += !attempt<1>(a, m, dist, s1, w);
            bad += f;
            tot += reps;
            printf("stress dist %d n %lu spare %d workers %d runs %d stops %d\n", dist, m, s1, w, reps, f);
            fflush(stdout);
        }
    }
    printf("stress total %d stops %d\n", tot, bad);
    return 0;
}
int main(int c, char **v) {
    if (c > 2 && !strcmp(v[1], "stress"))
        return stress(c, v);
    if (c > 2 && !strcmp(v[1], "dep"))
        return dep(c, v);
    if (c > 2 && !strcmp(v[1], "scat"))
        return scat(c, v);
    uint64_t n = 1ull << 27;
    K *a;
    CK(cudaMalloc(&a, n * 4));
    bool only = c > 1 && strcmp(v[1], "one") && atoi(v[1]) == 6;
    int OD = -1, OW = -1;
    if (c > 3 && !strcmp(v[1], "one")) {
        OD = atoi(v[2]);
        OW = atoi(v[3]);
    }
    for (int dist : {6, 0, 1, 2, 3, 4, 5}) {
        if (only && dist != 6)
            continue;
        if (OD >= 0 && dist != OD)
            continue;
        uint64_t m = n;
        std::vector<K> h;
        if (dist == 6) {
            makeAdv(1u << S);
            m = g_adv.size();
            h = g_adv;
            g_nd = 1;
        } else {
            g_nd = 4;
            gen<<<2048, 256>>>(a, n, dist);
            h.resize(n);
            CK(cudaMemcpy(h.data(), a, n * 4, cudaMemcpyDeviceToHost));
        }
        int s1 = sigma(h, 1, g_nd), s2 = sigma(h, 2, g_nd);
        printf("dist %d  n %lu sequential sigma: load-before-wait %d chunks, release-after-write %d; bound 2R-1=%d\n",
               dist, m, s1, s2, 2 * R - 1);
        fflush(stdout);
        for (int w : {1, 4, 16, 64, 256, 512, 1024}) {
            if (OW >= 0) {
                if (w != OW)
                    continue;
            } else if (dist && dist != 6 && (w == 4 || w == 64 || w == 512))
                continue;
            int m1 = minslack<1>(a, m, dist, w, 900);
            int m2 = minslack<2>(a, m, dist, w, 2600);
            printf("  dist %d workers %4d  min slack: LBW %d  release-after-write %d\n", dist, w, m1, m2);
            fflush(stdout);
        }
    }
}
