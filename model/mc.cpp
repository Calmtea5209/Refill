// usage: mc tiles [FENCE=1] [CAP=99]   (chunks of four items, tiles of two, two buckets; mc2 is the general version)
// Loads are issued in LOAD and perform at any later time; with FENCE=1 they must have performed before the counter
// update (release pattern).
// Explicit-state model checker for the recycling protocol (one radix pass). Explores EVERY interleaving of the tiles'
// atomic steps.
// Checks: (1) no deadlock, (2) every load reads the original data (chunk not yet overwritten), (3) final output is the
// stable partition.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_set>
#include <algorithm>
using namespace std;
int FENCE = 1, CAP = 99;
int NT, T, C, R, MODE;
int n, L;  // tiles, items per tile, items per chunk
int dig[64];
struct S {  // everything is tiny
    int8_t pc[8], ticket[8][2], got[8][2];
    int8_t opn[8];  // per tile
    int8_t next, started;
    int8_t rem[16];
    int8_t ring[32];
    int8_t head, tail;
    int8_t mout[16];
    int8_t mem[24 * 4];
};
int P;  // physical chunks
vector<vector<int>> cnt, pre;
vector<int> bst;
int preC[16];
static string key(const S &s) {
    return string((const char *)&s, sizeof s);
}
// tile program: 0 idle(take ticket) ->1 load ->2 release ->3.. for each bin: open (pop ticket / wait slot / publish) ->
// write -> done(100)
// MODE 2: release moved after the write
int ownChunk(int t, int b) {
    int g = bst[b] + pre[t][b], c = cnt[t][b];
    if (!c)
        return -1;
    int lc = g / C, hc = (g + c - 1) / C;
    int own = g % C == 0 ? lc : lc + 1;
    if (own > hc)
        return -1;
    if (preC[own])
        return -1;
    return own;
}
int8_t loaded[8][8];
struct Sys {
    S s;
    int8_t val[8][8];
};
string keyS(const Sys &x) {
    return string((const char *)&x, sizeof x);
}
enum { IDLE = 0, LOAD, REL, POP0, WAIT0, PUB0, POP1, WAIT1, PUB1, WRITE, REL2, DONE };
bool bad;
// returns: 0 blocked, 1 stepped
int step(Sys &x, int t, bool mem = false) {
    S &s = x.s;
    int pc = s.pc[t];
    if (mem) {
        if (pc <= LOAD || pc == DONE || x.val[t][0] != -9)
            return 0;
        pc = 50;
    }
    switch (pc) {
    case IDLE: {
        if (s.started != t)
            return 0;
        int live = 0;
        for (int q = 0; q < NT; q++)
            live += (s.pc[q] != IDLE && s.pc[q] != DONE);
        if (live >= CAP)
            return 0;
    }
        s.started++;
        s.pc[t] = LOAD;
        return 1;
    case LOAD:
        for (int i = 0; i < T; i++)
            x.val[t][i] = -9;
        s.pc[t] = MODE == 1 ? REL : POP0;
        return 1;
    case 50:
        for (int i = 0; i < T; i++) {
            int lp = t * T + i;
            int ph = lp / C; /* input map = identity */
            int v = s.mem[ph * C + lp % C];
            x.val[t][i] = v;
            if (v != lp)
                bad = true;
        }
        return 1;
    case REL:
    case REL2: {
        if ((FENCE || pc == REL2) && x.val[t][0] == -9)
            return 0;
        int c = t * T / C;
        s.rem[c] -= T;
        if (s.rem[c] == 0) {
            s.ring[s.tail % P] = c;
            s.tail++;
        }
        s.pc[t] = pc == REL ? POP0 : DONE;
        return 1;
    }
    case POP0:
    case POP1: {
        int b = pc == POP0 ? 0 : 1;
        int o = b < R ? ownChunk(t, b) : -1;
        if (o < 0) {
            s.pc[t] = b == 0 ? POP1 : WRITE;
            return 1;
        }
        s.ticket[t][b] = s.head++;
        s.pc[t] = pc + 1;
        return 1;
    }
    case WAIT0:
    case WAIT1: {
        int b = pc == WAIT0 ? 0 : 1;
        int sl = s.ticket[t][b] % P;
        if (s.ring[sl] < 0)
            return 0;
        s.got[t][b] = s.ring[sl];
        s.ring[sl] = -1;
        s.pc[t] = pc + 1;
        return 1;
    }
    case PUB0:
    case PUB1: {
        int b = pc == PUB0 ? 0 : 1;
        s.mout[ownChunk(t, b)] = s.got[t][b];
        s.pc[t] = b == 0 ? POP1 : WRITE;
        return 1;
    }
    case WRITE: {
        if (x.val[t][0] == -9)
            return 0;
        for (int b = 0; b < R; b++)
            if (cnt[t][b]) {
                int g = bst[b] + pre[t][b];
                if (s.mout[g / C] < 0 || s.mout[(g + cnt[t][b] - 1) / C] < 0)
                    return 0;
            }
        vector<int> k(R, 0);
        for (int i = 0; i < T; i++) {
            int lp = x.val[t][i];
            int b = dig[lp];
            int g = bst[b] + pre[t][b] + k[b]++;
            s.mem[s.mout[g / C] * C + g % C] = lp;
        }
        s.pc[t] = MODE == 1 ? DONE : REL2;
        return 1;
    }
    }
    return 0;
}
long long states = 0;
// returns 0 ok, 1 deadlock reachable, 2 corruption
int explore(int slack) {
    P = L + slack;
    Sys x;
    memset(&x, 0, sizeof x);
    S &s = x.s;
    memset(s.ring, -1, sizeof s.ring);
    memset(s.mout, -1, sizeof s.mout);
    memset(s.mem, -1, sizeof s.mem);
    for (int i = 0; i < L; i++)
        s.rem[i] = C;
    for (int i = 0; i < n; i++)
        s.mem[i] = i;
    for (int i = 0; i < slack; i++) {
        s.ring[i] = L + i;
    }
    s.tail = slack;
    for (int c = 0; c < L; c++)
        if (preC[c]) {
            if (s.head >= slack)
                return 1;
            s.mout[c] = s.ring[s.head];
            s.ring[s.head] = -1;
            s.head++;
        }
    unordered_set<string> seen;
    vector<Sys> st{x};
    seen.insert(keyS(x));
    bad = false;
    while (!st.empty()) {
        Sys c = st.back();
        st.pop_back();
        states++;
        bool any = false, all = true;
        for (int t = 0; t < NT; t++)
            if (c.s.pc[t] != DONE)
                all = false;
        if (all) {  // verify output
            vector<int> want;
            for (int b = 0; b < R; b++)
                for (int i = 0; i < n; i++)
                    if (dig[i] == b)
                        want.push_back(i);
            for (int i = 0; i < n; i++)
                if (c.s.mem[c.s.mout[i / C] * C + i % C] != want[i])
                    return 2;
            continue;
        }
        for (int tt = 0; tt < 2 * NT; tt++)
            if (c.s.pc[tt % NT] != DONE) {
                int t = tt % NT;
                Sys d = c;
                if (step(d, t, tt >= NT)) {
                    any = true;
                    if (bad)
                        return 2;
                    if (seen.insert(keyS(d)).second)
                        st.push_back(d);
                }
            }
        if (!any)
            return 1;
    }
    return 0;
}
int sigma(int mode) {
    int used = 0, best = 0;
    for (int c = 0; c < L; c++)
        used += preC[c];
    best = used;
    int freed = 0;
    for (int t = 0; t < NT; t++) {
        int fc = (t + 1) * T / C;
        if (mode == 1) {
            used -= fc - freed;
            freed = fc;
        }
        for (int b = 0; b < R; b++)
            if (ownChunk(t, b) >= 0)
                used++;
        best = max(best, used);
        if (mode == 2) {
            used -= fc - freed;
            freed = fc;
        }
    }
    return best;
}
int main(int argc, char **argv) {
    NT = atoi(argv[1]);
    FENCE = argc > 2 ? atoi(argv[2]) : 1;
    CAP = argc > 3 ? atoi(argv[3]) : 99;
    T = 2;
    C = 4;
    R = 2;
    n = NT * T;
    L = n / C;
    long long inputs = 0, okS = 0, dlBelow = 0, seqDl = 0, rawDl = 0, corrupt = 0, mode2 = 0, rawInputs = 0;
    for (int mask = 0; mask < (1 << n); mask++) {
        for (int i = 0; i < n; i++)
            dig[i] = mask >> i & 1;
        cnt.assign(NT, vector<int>(R, 0));
        pre = cnt;
        bst.assign(R, 0);
        vector<int> tot(R, 0);
        for (int t = 0; t < NT; t++) {
            for (int b = 0; b < R; b++)
                pre[t][b] = tot[b];
            for (int i = 0; i < T; i++) {
                cnt[t][dig[t * T + i]]++;
                tot[dig[t * T + i]]++;
            }
        }
        bst[1] = tot[0];
        memset(preC, 0, sizeof preC);
        for (int b = 0; b < R; b++)
            if (tot[b])
                preC[bst[b] / C] = 1;
        MODE = 1;
        int sg = sigma(1);
        inputs++;
        int r = explore(sg);
        if (r == 0)
            okS++;
        if (r == 2)
            corrupt++;
        if (sg > 0) {
            int q = explore(sg - 1);
            if (q == 1)
                dlBelow++;
            if (q == 2)
                corrupt++;
        }
        MODE = 2;
        int s2 = explore(sg);
        if (s2 == 1)
            rawDl++;
        if (s2 == 2)
            corrupt++;
    }
    printf(
        "tiles=%d items=%d chunks=%d: inputs %lld | load-before-wait @sigma: deadlock-free+correct %lld | @sigma-1: deadlock reachable %lld | release-after-write @same sigma: deadlock reachable %lld | corruption %lld | states %lld\n",
        NT, n, L, inputs, okS, dlBelow, rawDl, corrupt, states);
}
