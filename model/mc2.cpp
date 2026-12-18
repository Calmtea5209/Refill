// Larger explicit-state checker of one pass (extension of mc.cpp): tiles may span two input chunks, the last chunk and
// the last tile may be partial, any small number of buckets.  Every interleaving; same steps as mc.cpp: issue loads,
// perform loads, counter update + push, take a slot, read it, write the map, write keys.
// usage: mc2 NT T C R n FENCE CAP from to     (inputs from..to-1, in base R; CAP = tiles that may be resident)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_set>
#include <algorithm>
using namespace std;
int NT, T, C, R, n, FENCE, CAP, L, P, MODE;
int dig[40];
int cnt[10][4], pre_[10][4], bst[4];
int preC[16];
struct Sys {
    int8_t pc[10], tk[10][4], got[10][4];
    int8_t started, head, tail;
    int8_t rem[16], ring[32], mout[16];
    int8_t mem[96];
    int8_t val[10][4];
};
// program counter: 0 idle, 1 issue loads, 2 release, 3+3b take / 4+3b read slot / 5+3b write map for bucket b, 3+3R
// write keys, 4+3R release after write (mode 2), 99 done
int lo(int t) {
    return t * T;
}
int hi(int t) {
    return min(n, (t + 1) * T);
}
int own(int t, int b) {
    int g = bst[b] + pre_[t][b], c = cnt[t][b];
    if (!c)
        return -1;
    int l = g / C, h = (g + c - 1) / C, o = g % C == 0 ? l : l + 1;
    if (o > h || preC[o])
        return -1;
    return o;
}
bool bad;
void rel(Sys &s, int t) {
    for (int c = lo(t) / C; c <= (hi(t) - 1) / C; c++) {
        int k = 0;
        for (int i = lo(t); i < hi(t); i++)
            k += i / C == c;
        s.rem[c] -= k;
        if (!s.rem[c]) {
            s.ring[s.tail % P] = c;
            s.tail++;
        }
    }
}
int step(Sys &s, int t, bool mem) {
    int pc = s.pc[t], W = 3 + 3 * R;
    if (mem) {
        if (pc < 2 || pc == 99 || s.val[t][0] != -9)
            return 0;
        for (int i = lo(t); i < hi(t); i++) {
            int v = s.mem[(i / C) * C + i % C];
            s.val[t][i - lo(t)] = v;
            if (v != i)
                bad = true;
        }
        return 1;
    }
    if (pc == 0) {
        if (s.started != t)
            return 0;
        int live = 0;
        for (int q = 0; q < NT; q++)
            live += s.pc[q] != 0 && s.pc[q] != 99;
        if (live >= CAP)
            return 0;
        s.started++;
        s.pc[t] = 1;
        return 1;
    }
    if (pc == 1) {
        for (int i = 0; i < T; i++)
            s.val[t][i] = i < hi(t) - lo(t) ? -9 : -1;
        s.pc[t] = MODE == 1 ? 2 : 3;
        return 1;
    }
    if (pc == 2 || pc == W + 1) {
        if ((FENCE || pc == W + 1) && s.val[t][0] == -9)
            return 0;
        rel(s, t);
        s.pc[t] = pc == 2 ? 3 : 99;
        return 1;
    }
    if (pc == W) {
        if (s.val[t][0] == -9)
            return 0;
        for (int b = 0; b < R; b++)
            if (cnt[t][b]) {
                int g = bst[b] + pre_[t][b];
                if (s.mout[g / C] < 0 || s.mout[(g + cnt[t][b] - 1) / C] < 0)
                    return 0;
            }
        int k[4] = {0, 0, 0, 0};
        for (int i = 0; i < hi(t) - lo(t); i++) {
            int lp = s.val[t][i], b = dig[lp], g = bst[b] + pre_[t][b] + k[b]++;
            s.mem[s.mout[g / C] * C + g % C] = lp;
        }
        s.pc[t] = MODE == 1 ? 99 : W + 1;
        return 1;
    }
    int b = (pc - 3) / 3, q = (pc - 3) % 3;
    if (q == 0) {
        int o = own(t, b);
        if (o < 0) {
            s.pc[t] = b + 1 < R ? 3 + 3 * (b + 1) : W;
            return 1;
        }
        s.tk[t][b] = s.head++;
        s.pc[t]++;
        return 1;
    }
    if (q == 1) {
        int sl = s.tk[t][b] % P;
        if (s.ring[sl] < 0)
            return 0;
        s.got[t][b] = s.ring[sl];
        s.ring[sl] = -1;
        s.pc[t]++;
        return 1;
    }
    s.mout[own(t, b)] = s.got[t][b];
    s.pc[t] = b + 1 < R ? 3 + 3 * (b + 1) : W;
    return 1;
}
long long states = 0, queued2 = 0;
int explore(int slack) {
    P = L + slack;
    Sys x;
    memset(&x, 0, sizeof x);
    memset(x.ring, -1, sizeof x.ring);
    memset(x.mout, -1, sizeof x.mout);
    memset(x.mem, -1, sizeof x.mem);
    memset(x.val, -1, sizeof x.val);
    for (int c = 0; c < L; c++)
        x.rem[c] = min(C, n - c * C);
    for (int i = 0; i < n; i++)
        x.mem[i] = i;
    for (int i = 0; i < slack; i++)
        x.ring[i] = L + i;
    x.tail = slack;
    for (int c = 0; c < L; c++)
        if (preC[c]) {
            if (x.head >= slack)
                return 1;
            x.mout[c] = x.ring[x.head];
            x.ring[x.head] = -1;
            x.head++;
        }
    unordered_set<string> seen;
    vector<Sys> st{x};
    auto key = [](const Sys &s) {
        return string((const char *)&s, sizeof s);
    };
    seen.insert(key(x));
    bad = false;
    bool two = false;
    while (!st.empty()) {
        Sys c = st.back();
        st.pop_back();
        states++;
        bool all = true, any = false;
        int wt = 0;
        for (int t = 0; t < NT; t++) {
            all &= c.pc[t] == 99;
            if (c.pc[t] >= 3 && c.pc[t] < 3 + 3 * R && (c.pc[t] - 3) % 3 == 1 &&
                c.ring[c.tk[t][(c.pc[t] - 3) / 3] % P] < 0)
                wt++;
        }
        if (wt >= 2)
            two = true;
        if (all) {
            int w = 0;
            for (int b = 0; b < R; b++)
                for (int i = 0; i < n; i++)
                    if (dig[i] == b) {
                        if (c.mem[c.mout[w / C] * C + w % C] != i)
                            return 2;
                        w++;
                    }
            continue;
        }
        for (int tt = 0; tt < 2 * NT; tt++)
            if (c.pc[tt % NT] != 99) {
                Sys d = c;
                if (step(d, tt % NT, tt >= NT)) {
                    any = true;
                    if (bad)
                        return 2;
                    if (seen.insert(key(d)).second)
                        st.push_back(d);
                }
            }
        if (!any)
            return 1;
    }
    if (two)
        queued2++;
    return 0;
}
int sigma() {
    int u = 0, best, fr = 0;
    for (int c = 0; c < L; c++)
        u += preC[c];
    best = u;
    for (int t = 0; t < NT; t++) {
        int fc = hi(t) == n ? L : hi(t) / C;
        u -= fc - fr;
        fr = fc;
        for (int b = 0; b < R; b++)
            u += own(t, b) >= 0;
        best = max(best, u);
    }
    return best;
}
int main(int c, char **a) {
    NT = atoi(a[1]);
    T = atoi(a[2]);
    C = atoi(a[3]);
    R = atoi(a[4]);
    n = atoi(a[5]);
    FENCE = atoi(a[6]);
    CAP = atoi(a[7]);
    long long fr = atoll(a[8]), to = atoll(a[9]);
    L = (n + C - 1) / C;
    long long in = 0, ok = 0, below = 0, cor = 0, raw = 0, hist[12] = {0}, takes[12] = {0};
    long long q2 = 0;
    for (long long m = fr; m < to; m++) {
        long long z = m;
        for (int i = 0; i < n; i++) {
            dig[i] = z % R;
            z /= R;
        }
        int tot[4] = {0, 0, 0, 0};
        memset(cnt, 0, sizeof cnt);
        for (int t = 0; t < NT; t++) {
            for (int b = 0; b < R; b++)
                pre_[t][b] = tot[b];
            for (int i = lo(t); i < hi(t); i++) {
                cnt[t][dig[i]]++;
                tot[dig[i]]++;
            }
        }
        bst[0] = 0;
        for (int b = 1; b < R; b++)
            bst[b] = bst[b - 1] + tot[b - 1];
        memset(preC, 0, sizeof preC);
        for (int b = 0; b < R; b++)
            if (tot[b])
                preC[bst[b] / C] = 1;
        int tk = 0;
        for (int t = 0; t < NT; t++)
            for (int b = 0; b < R; b++)
                tk += own(t, b) >= 0;
        MODE = 1;
        int sg = sigma();
        in++;
        hist[sg]++;
        takes[tk]++;
        queued2 = 0;
        int r = explore(sg);
        q2 += queued2;
        ok += r == 0;
        cor += r == 2;
        int q = explore(sg - 1);
        below += q == 1;
        cor += q == 2;
        MODE = 2;
        raw += explore(sg) == 1;
    }
    printf(
        "NT %d T %d C %d R %d n %d fence %d cap %d from %lld: inputs %lld ok %lld stop_below %lld raw_stop %lld corrupt %lld two_tiles_wait %lld states %lld | sigma",
        NT, T, C, R, n, FENCE, CAP, fr, in, ok, below, raw, cor, q2, states);
    for (int i = 0; i < 12; i++)
        printf(" %lld", hist[i]);
    printf(" | takes");
    for (int i = 0; i < 12; i++)
        printf(" %lld", takes[i]);
    puts("");
}
